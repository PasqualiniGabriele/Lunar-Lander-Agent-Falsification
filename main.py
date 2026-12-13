"""
Full pipeline, for every id in AGENT_IDS (config):

    train ppo_s<id> -> falsify -> fine-tune ppo_s<id>_ft1 -> falsify -> fine-tune _ft2 -> falsify ...

Fine-tuning uses the counterexamples of the parent, so each agent is falsified before
being fine-tuned. With OVERWRITE = False, agents and results that already exist are
skipped, so the pipeline can be stopped and restarted.

usage: python main.py
"""
from src.config import AGENT_IDS, AGENTS_DIR, EXPERIMENTS_DIR, FINETUNE_ROUNDS, OVERWRITE, ppo_name
from src.falsification import falsify_agent
from src.finetune import finetune_ppo, next_name
from src.training import train_ppo


def has_model(name: str) -> bool:
    return (AGENTS_DIR / name / "model.zip").exists()


def has_results(name: str) -> bool:
    return any((EXPERIMENTS_DIR / name).glob("*/*.csv"))


if __name__ == "__main__":
    for agent_id in AGENT_IDS:
        if not isinstance(agent_id, int):
            print(f"skipping {ppo_name(agent_id)}: the pipeline starts from base agents (integer ids)")
            continue

        name = ppo_name(agent_id)
        if OVERWRITE or not has_model(name):
            train_ppo(name=name, train_seed=agent_id)
        if OVERWRITE or not has_results(name):
            falsify_agent(name)

        for _ in range(FINETUNE_ROUNDS):
            child = next_name(name)
            if OVERWRITE or not has_model(child):
                finetune_ppo(parent=name, name=child)
            if OVERWRITE or not has_results(child):
                falsify_agent(child)
            name = child
