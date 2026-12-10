import staliro
import staliro.models as mod
import staliro.optimizers as opt
import staliro.specifications as spec

from agent import PPOAgent

agent = PPOAgent()

params = {
    "wind_power": (0.0, 20.0),
    "gravity": (-11.9, -5.0),
    "turbulence_power": (0.0, 2.0),
}

time_range = (0.0, 20.0) # 1000 steps for
