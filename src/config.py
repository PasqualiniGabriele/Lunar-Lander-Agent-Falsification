from pathlib import Path

SEED = 42
MAX_STEPS = 1000
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENTS_DIR = PROJECT_ROOT / "agents"
DQN_PATH = AGENTS_DIR / "dqn_lunar"
PPO_PATH = AGENTS_DIR / "ppo_lunar"


SEEDS = (42, 3, 4)
RUNS = 1
ITERATIONS = 20
OPTIMIZERS = ("dual_annealing", "uniform_random")

REPLAY_SEED = SEEDS[2]
REPLAY_OPTIMIZER = OPTIMIZERS[1]
REPLAY_SPECIFICATION = 6

SPECIFICATIONS = {
    "LANDING_TIME": "eventually[0:10] always[0:2] ((left_leg > 0.5) and (right_leg > 0.5))",                # 0
    "LANDING_TIME2": "eventually[0:10] always ((abs(x) < 0.2) and (abs(y) < 0.2))",                         # 1
    "MAX_TILT": "always (abs(angle) < 0.52)",                                                               # 2
    "STABLE_TILT": "always ((abs(angle) > 0.2) -> eventually[0:2] (abs(angle) < 0.2))",                     # 3
    "LANDING_FLAT": "always ((y<0.2) -> (abs(angle) < 0.26))",                                              # 4
    "VELOCITY_LAND": "always ((y < 0.2) -> (abs(vy) < 0.5))",                                               # 5
    "LANDING_PLACE": "eventually always (((left_leg > 0.5) and (right_leg > 0.5)) -> (abs(x) < 0.2))",      # 6
    "MAX_ACC": "eventually[0:1] always ((y>0.1) -> (abs(ax) < 5) and (abs(ay) < 15))",                      # 7
    "SOFT_LANDING": "always ((y<0.1) -> (ay < 10))",                                                        # 8
}

TEST_SPECS = [0, 1, 2, 3, 4, 5, 6, 7, 8]