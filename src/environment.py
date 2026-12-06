import gymnasium as gym

env = gym.make(
    "LunarLander-v3",
    continuous=True,
    gravity=-10.0,
    enable_wind=False,
    wind_power=0.0,
    turbulence_power=0.0,
    render_mode="human"
)

obs, info = env.reset(seed=42)
env.action_space.seed(42)

print("Observation:", obs)
print("Observation space:", env.observation_space)
# 2: il primo è il motore principale, attivo da 0 in su
# il secondo è il motore laterale, sinistra tra -1 e -0.5 e destro 0.5 e 1
print("Action space:", env.action_space)

while True: # fino a 500 passi
    action = env.action_space.sample() # estrae una azione casuale

    # applica l'azione e ritorna l'osservazione
    obs, reward, terminated, truncated, info = env.step(action)

    # terminated: il lander si è schiantato / uscito dallo schermo
    # truncated: limite di tempo
    if terminated or truncated:
        break

env.close()
