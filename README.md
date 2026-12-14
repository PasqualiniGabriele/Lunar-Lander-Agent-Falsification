![LunarLander Simulation](plots/gifs/ppo_s2_1_LANDING_PLACE_dual_annealing.gif)
# Lunar-Lander-Agent-Falsification

Project for the *Safe and Verified Artificial Intelligence* course: falsification of agents on Gymnasium's Lunar Lander with PSY-TaLiRo and STL specifications.

## Usage

All settings (agents, search ranges, specifications, optimizers, seeds, budget) are in `src/config.py`.

```bash
python main.py                # full pipeline: train -> falsify -> fine-tune -> falsify again
python -m src.training        # train the agents in AGENT_IDS
python -m src.falsification   # falsify the agents in AGENT_IDS
python -m src.finetune        # fine-tune the agents on their counterexamples
python -m src.analysis        # plots in plots/
python -m src.calibrate       # thresholds and checks in nominal conditions
python -m src.replay [--gif]  # replay a simulation (REPLAY section of the config), optionally as a GIF
```

`main.py` skips agents and results that already exist, unless `OVERWRITE = True`.

## Structure

```
Lunar-Lander-Agent-Falsification
├── main.py               # full pipeline
├── agents/               # trained models: ppo_s<seed>[_ft<k>]/model.zip + info.json
├── experiments/          # falsification results: <agent>/<optimizer>/<specification>.csv
├── plots/                # analysis plots and gifs/
└── src/
    ├── agent.py          # agent wrappers (PPO, random, DQN)
    ├── analysis.py       # plots of the results
    ├── calibrate.py      # specification thresholds from nominal episodes
    ├── compare.py        # comparison of agent versions
    ├── config.py         # all settings
    ├── environment.py    # configurable Lunar Lander + adversarial fine-tuning environment
    ├── falsification.py  # PSY-TaLiRo black box, falsification loop, CSV output
    ├── finetune.py       # fine-tuning on the counterexample distributions
    ├── replay.py         # replay of a falsification result
    ├── simulation.py     # one episode -> trace, outcome classification
    └── training.py       # PPO training (Stable-Baselines3)
```