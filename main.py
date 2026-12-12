from src.environment import LunarLanderEnvironment
from src.agent import RandomAgent, HumanAgent, DQNAgent, PPOAgent
from src.config import SEED

# Create environment
# PPO/Random/Human -> continuous=True ; DQN -> continuous=False
env = LunarLanderEnvironment(seed=SEED, continuous=True, max_steps=10000, render_mode="human")

# Create agent
agent = PPOAgent()  # percorso preso da src/config.py

# Reset environment
obs, info = env.reset()

print("Observation:", obs)
print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

# Simulation loop
while True:

    action = agent.operate(obs)

    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break

env.close()