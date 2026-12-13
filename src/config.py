from pathlib import Path

SEED = 42
TRAIN_SEEDS = (1, 2, 3)
MAX_STEPS = 1000
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENTS_DIR = PROJECT_ROOT / "agents"

# agent to falsify / replay / analyse: folder name inside agents/
AGENT = "ppo_s3"
AGENTS = [f"ppo_s{i}" for i in TRAIN_SEEDS]


PPO_PATH = AGENTS_DIR / AGENT / "model"
DQN_PATH = AGENTS_DIR / "dqn" / "model"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments" / AGENT
PLOTS_DIR = PROJECT_ROOT / "plots" / AGENT


SEEDS = (42,)
RUNS = 1
ITERATIONS = 100
OPTIMIZERS = ("dual_annealing", "uniform_random")

REPLAY_SEED = SEEDS[0]
REPLAY_OPTIMIZER = OPTIMIZERS[0]
REPLAY_SPECIFICATION = 2

SPECIFICATIONS = {
    # 0
    "LANDING_TIME": "always (t < 5) and eventually ((left_leg > 0.5) and (right_leg > 0.5))",
    # 1
    "LANDING_TIME2": "eventually[0:10] always ((abs(x) < 0.2) and (abs(y) < 0.2))",
    # 2
    "MAX_TILT": "always (abs(angle) < 0.52)",
    # 3
    "STABLE_TILT": "always ((abs(angle) > 0.2) -> eventually[0:2] (abs(angle) < 0.2))",
    # 4
    "LANDING_FLAT": "always ((y<0.2) -> (abs(angle) < 0.26))",
    # 5
    "VELOCITY_LAND": "always ((y < 0.2) -> (abs(vy) < 0.5))",
    # 6
    "LANDING_PLACE": "eventually always (((left_leg > 0.5) and (right_leg > 0.5)) -> (abs(x) < 0.2))",
    # 7
    "MAX_ACC": "eventually[0:1] always ((y>0.1) -> (abs(ax) < 5) and (abs(ay) < 15))",
    # 8
    "SOFT_LANDING": "always ((y<0.1) -> (ay < 10))",
}

TEST_SPECS = [0, 1, 2, 3, 4, 5, 6, 7, 8]