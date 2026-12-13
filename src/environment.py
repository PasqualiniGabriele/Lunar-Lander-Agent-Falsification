import gymnasium as gym
from gymnasium.envs.box2d import lunar_lander as ll
import numpy as np
from typing import cast
from src.config import MAX_STEPS, SEED
from gymnasium.envs.box2d.lunar_lander import LunarLander


class LunarLanderEnvironment(gym.Wrapper):
    """
    LunarLander configurabile (gravità, vento, spinta iniziale), compatibile con Gymnasium e SB3.

    initial_force:
        None      -> spinta iniziale casuale originale
        (0, 0)    -> nessuna spinta
        (fx, fy)  -> spinta controllata (Gymnasium usa valori in [-1000, 1000])
    """

    def __init__(self, seed=SEED, continuous=True, max_steps=MAX_STEPS, render_mode=None,
                 gravity=-10.0, enable_wind=False, wind_power=0.0, turbulence_power=0.0,
                 initial_force=None):
        env = gym.make(
            "LunarLander-v3",
            continuous=continuous,
            gravity=gravity,
            enable_wind=enable_wind,
            wind_power=wind_power,
            turbulence_power=turbulence_power,
            render_mode=render_mode,
            max_episode_steps=max_steps,
        )
        super().__init__(env)

        self.default_seed = seed
        self.continuous = continuous
        self.initial_force = initial_force
        self._first_reset = True
        self.action_space.seed(seed)

    def reset(self, *, seed=None, options=None):
        # Il seed di default si usa solo al primo reset: i reset successivi
        # proseguono la sequenza casuale (altrimenti nel training ogni episodio
        # sarebbe identico al precedente).
        if seed is None and self._first_reset:
            seed = self.default_seed
        self._first_reset = False

        if self.initial_force is None:
            return self.env.reset(seed=seed, options=options)

        original = ll.INITIAL_RANDOM
        ll.INITIAL_RANDOM = 0.0
        try:
            obs, info = self.env.reset(seed=seed, options=options)
        finally:
            ll.INITIAL_RANDOM = original

        fx, fy = self.initial_force
        if fx != 0.0 or fy != 0.0:
            self.env.unwrapped.lander.ApplyForceToCenter((fx, fy), True)
        return obs, info

class AdversarialEnv(LunarLanderEnvironment):

    def __init__(self, distributions, ranges, p_adversarial=0.5, **kwargs):
        super().__init__(**kwargs)
        self.distributions = distributions    # list of (centers, cov, n_counterexamples), one per specification
        weights = np.array([d[2] for d in distributions], dtype=float)
        # specifications with more counterexamples are picked more often
        self.spec_probs = weights / weights.sum() if len(weights) else None
        self.ranges = ranges                  # {param: (low, high)}
        self.p_adversarial = p_adversarial
        self.rng = np.random.default_rng(self.default_seed)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        u = cast(LunarLander, self.env.unwrapped)

        if self.distributions and self.rng.random() < self.p_adversarial:
            spec_index = self.rng.choice(len(self.distributions), p=self.spec_probs)
            centers, cov, _ = self.distributions[spec_index]
            center = centers[self.rng.integers(len(centers))]
            sample = self.rng.multivariate_normal(center, cov)
            p = {k: float(np.clip(v, *self.ranges[k])) for k, v in zip(self.ranges, sample)}
            u.wind_power, u.turbulence_power, u.gravity = p["wind_power"], p["turbulence_power"], p["gravity"]
            self.initial_force = (p["initial_fx"], p["initial_fy"])
        else:
            u.wind_power, u.turbulence_power, u.gravity = 0.0, 0.0, -10.0
            self.initial_force = (0.0, 0.0)

        u.enable_wind = u.wind_power > 0 or u.turbulence_power > 0
        return super().reset(seed=seed, options=options)