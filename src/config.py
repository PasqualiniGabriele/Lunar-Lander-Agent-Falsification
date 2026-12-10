from pathlib import Path

SEED = 676767

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENTS_DIR = PROJECT_ROOT / "agents"
DQN_PATH = AGENTS_DIR / "dqn_lunar"
PPO_PATH = AGENTS_DIR / "ppo_lunar"
MAX_STEPS = 1000
