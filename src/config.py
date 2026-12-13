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


SEEDS = (42, 67, 2048, 402, 13, 28)
RUNS = 5
ITERATIONS = 250
OPTIMIZERS = ("dual_annealing", "uniform_random")

REPLAY_SEED = SEEDS[0]
REPLAY_OPTIMIZER = OPTIMIZERS[0]
REPLAY_SPECIFICATION = 2

SPECIFICATIONS = {
    "0_LANDING_TIME": "eventually[0:7] always ((left_leg > 0.5) and (right_leg > 0.5))",
    "1_LANDING_PLACE": "eventually[0:10] always (((left_leg > 0.5) and (right_leg > 0.5)) -> (abs(x) < 0.2))",
    "2_LANDING_FLAT": "always ((y<0.2) -> (abs(angle) < 0.26))",
    "3_SOFT_LANDING": "always ((y<0.1) -> (ay < 10))",
    "4_VELOCITY_LAND": "always ((y < 0.2) -> (abs(vy) < 0.5))",
    "5_STABLE_TILT": "always ((abs(angle) > 0.2) -> eventually[0:2] (abs(angle) < 0.2))",
    "6_MAX_TILT": "always (abs(angle) < 0.52)",
    "7_MAX_ACC": "eventually[0:1] always ((y>0.1) -> (abs(ax) < 5) and (abs(ay) < 15))",
}

TEST_SPECS = [0, 1, 2, 3, 4, 5, 6, 7]