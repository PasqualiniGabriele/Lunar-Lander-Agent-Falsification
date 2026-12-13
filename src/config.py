from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENTS_DIR = PROJECT_ROOT / "agents"

# =============================================================================
# SIMULATION
# =============================================================================
SEED = 42              # environment seed of every simulation (terrain, wind phase)
MAX_STEPS = 1000       # episode time limit (1000 steps = 20 s)

# =============================================================================
# AGENTS
# =============================================================================
# agent used by replay / analysis: folder name inside agents/
AGENT = "ppo_s1_ft1"

PPO_PATH = AGENTS_DIR / AGENT / "model"
DQN_PATH = AGENTS_DIR / "dqn" / "model"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments" / AGENT
PLOTS_DIR = PROJECT_ROOT / "plots" / AGENT

# =============================================================================
# TRAINING
# =============================================================================
TRAIN_SEEDS = (1, 2)             # all agents (training.py creates ppo_s<id>)

# =============================================================================
# FINE-TUNING (src/finetune.py) -> creates ppo_s<id>_ft1
# =============================================================================
FINETUNE_SEEDS = ("1_ft1",)            # ids of the agents to fine-tune
FINETUNE_AGENTS = [f"ppo_s{i}" for i in FINETUNE_SEEDS]
FINETUNE_TIMESTEPS = 500_000
P_ADVERSARIAL = 0.5              # share of episodes with falsifying conditions

# =============================================================================
# FALSIFICATION
# =============================================================================
FALSIFICATION_SEEDS = ("1_ft1",)       # ids of the agents to falsify
FALSIFY_AGENTS = [f"ppo_s{i}" for i in FALSIFICATION_SEEDS]
# to falsify fine-tuned agents too, e.g.: FALSIFY_AGENTS += ["ppo_s1_ft1"]

# SEEDS = (13, 28, 42, 67, 402, 2048)           # optimizer seeds (repetitions)
SEEDS = (402, 67)
RUNS = 2
ITERATIONS = 250
OPTIMIZERS = ("dual_annealing", "uniform_random")

# search space of the environmental parameters
SEARCH_RANGES = {
    "wind_power": (0.0, 10.0),
    "gravity": (-11.9, -5.0),
    "turbulence_power": (0.0, 2.0),
    "initial_fx": (-300.0, 300.0),
    "initial_fy": (-300.0, 300.0),
}

# =============================================================================
# STL SPECIFICATIONS
# =============================================================================
SPECIFICATIONS = {
    "0_LANDING_TIME": "eventually[0:7] always ((left_leg > 0.5) and (right_leg > 0.5))",
    "1_LANDING_PLACE": "eventually[0:10] always (((left_leg > 0.5) and (right_leg > 0.5)) -> (abs(x) < 0.2))",
    "2_LANDING_FLAT": "always ((y<0.2) -> (abs(angle) < 0.26))",
    "3_SOFT_LANDING": "always ((y<0.1) -> (ay < 10))",
    "4_VELOCITY_LAND": "always ((y < 0.2) -> (abs(vy) < 0.5))",
    "5_STABLE_TILT": "always ((abs(angle) > 0.2) -> eventually[0:2] (abs(angle) < 0.2))",
    "6_MAX_TILT": "always (abs(angle) < 0.52)",
    "7_MAX_ACC": "eventually[0:1] always ((y > 0.1) -> ((abs(ax) < 5) and (abs(ay) < 15)))",
}

TEST_SPECS = [0, 1, 2, 3, 4, 5, 6, 7]         # indices of the specifications to falsify

# =============================================================================
# REPLAY
# =============================================================================
REPLAY_SEED = SEEDS[0]
REPLAY_OPTIMIZER = OPTIMIZERS[0]
REPLAY_SPECIFICATION = 2

# replay of one specific simulation (both set) instead of the worst counterexample (None)
REPLAY_AGENT = AGENT
REPLAY_RUN = None
REPLAY_ITERATION = None