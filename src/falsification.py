import staliro
import staliro.models as mod
import staliro.optimizers as opt
import staliro.specifications as spec

from agent import PPOAgent
from config import MAX_STEPS
from simulation import DT

agent = PPOAgent()

params = {
    "wind_power": (0.0, 20.0),
    "gravity": (-11.9, -5.0),
    "turbulence_power": (0.0, 2.0),
}

time_range = (0.0, MAX_STEPS * DT)
STATE_NAMES = ["x", "y", "vx", "vy", "angle", "angular_velocity", "left_leg", "right_leg"]

stl_specifications = {
    "LANDING_TIME": "eventually[0:10] always[0:2] ((left_leg > 0.5) and (right_leg > 0.5))",
    "MAX_TILT": "always (abs(angle) < 0.52)",
    "VELOCITY_LAND": "always ((y < 0.2) -> (abs(vy) < 0.3)) ",
    "LANDING_PLACE": "always (((left_leg > 0.5) and (right_leg > 0.5)) -> (abs(x) < 0.2))",
}


