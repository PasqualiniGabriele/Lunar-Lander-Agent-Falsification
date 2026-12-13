from pathlib import Path

# =============================================================================
# AGENTS  (every script works on these: training, finetune, falsification,
#          analysis, evaluate)
# =============================================================================
# id 1 -> agents/ppo_s1   |   id "1_ft1" -> agents/ppo_s1_ft1
AGENT_IDS = (1, 2)
OVERWRITE = True                 # main.py: False = skip agents / results that already exist

# =============================================================================
# FALSIFICATION
# =============================================================================
# search space of the environmental parameters
SEARCH_RANGES = {
    "wind_power": (0.0, 10.0),
    "gravity": (-11.9, -5.0),
    "turbulence_power": (0.0, 2.0),
    "initial_fx": (-300.0, 300.0),
    "initial_fy": (-300.0, 300.0),
}
OPTIMIZERS = ("dual_annealing", "uniform_random")
OPTIMIZER_SEEDS = (13, 28, 42, 67, 402, 2048)    # repetitions; full set: (13, 28, 42, 67, 402, 2048)
RUNS = 1
ITERATIONS = 100

# =============================================================================
# STL SPECIFICATIONS
# =============================================================================
SPECIFICATIONS = {
    "0_LANDING_TIME": "eventually[0:9.7] always ((left_leg > 0.5) and (right_leg > 0.5) and (abs(vy) < 0.1))",
    "1_LANDING_PLACE": "always (((left_leg > 0.5) and (right_leg > 0.5)) -> (abs(x) < 0.2))",
    "2_LANDING_FLAT": "always ((y < 0.2) -> (abs(angle) < 0.39))",
    "3_LANDING_SOFT": "always ((y < 0.1) -> (ay < 8.5))",
    "4_LANDING_SLOW": "always ((y < 0.2) -> (abs(vy) < 0.51))",
    "5_STABLE_TILT": "always ((abs(angle) > 0.2) -> eventually[0:2] (abs(angle) < 0.2))",
    "6_MAX_TILT": "always (abs(angle) < 0.39)",
    "7_MAX_ACC": "eventually[0:1] always ((y > 0.1) -> ((abs(ax) < 1.12) and (abs(ay) < 1.70)))",
    "8_STAY_IN_AREA": "always (abs(x) < 0.9)",
}
TEST_SPECS = [0, 1, 2, 3, 4, 5, 6, 7, 8]   # indices of the specifications to falsify

# =============================================================================
# TRAINING / FINE-TUNING
# =============================================================================
FINETUNE_ROUNDS = 1               # main.py: ppo_s<id> -> _ft1 -> _ft2
TRAIN_TIMESTEPS = 1_000_000       # training.py: new agent ppo_s<id>, trained with seed <id>
FINETUNE_TIMESTEPS = 500_000      # finetune.py: creates ppo_s<id>_ft1
P_ADVERSARIAL = 0.5               # share of fine-tuning episodes with falsifying conditions
KDE_THRESHOLD = 30          # fewer random counterexamples than this -> KDE, otherwise Gaussian
KDE_BANDWIDTH = 0.05        # KDE noise, as a fraction of each search range

# =============================================================================
# SIMULATION
# =============================================================================
SEED = 42                         # environment seed of every simulation (terrain, wind phase)
MAX_STEPS = 1000                  # episode time limit (1000 steps = 20 s)

# =============================================================================
# PATHS (no need to touch)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENTS_DIR = PROJECT_ROOT / "agents"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
PLOTS_DIR = PROJECT_ROOT / "plots"
DQN_PATH = AGENTS_DIR / "dqn" / "model"


def ppo_name(agent_id) -> str:
    """Folder name of an agent from its id: 1 -> 'ppo_s1', '1_ft1' -> 'ppo_s1_ft1'."""
    return f"ppo_s{agent_id}"


AGENTS = [ppo_name(i) for i in AGENT_IDS]

# =============================================================================
# REPLAY  (python -m src.replay)
# =============================================================================
# the worst simulation of this falsification result...
REPLAY_AGENT_ID = 1
REPLAY_SEED = None                 # optimizer seed (None = worst over all seeds)
REPLAY_OPTIMIZER = "dual_annealing"
REPLAY_SPEC = 0                     # index in SPECIFICATIONS
REPLAY_ITERATION = None             # (run, iteration) to replay that simulation instead of the worst

# ...flown by this agent (None = the same agent), e.g. "1_ft1"
REPLAY_PILOT_ID = None