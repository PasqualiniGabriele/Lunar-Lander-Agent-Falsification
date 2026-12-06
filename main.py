from src.environment import LunarLanderEnvironment
from src.agent import RandomAgent, HumanAgent, DQNAgent

# Create environment
# DQN lavora solo con azioni discrete -> continuous=False
# (RandomAgent/HumanAgent invece usano continuous=True)
env = LunarLanderEnvironment(seed=42, continuous=False, max_steps=10000)

# Create agent
agent = DQNAgent()  # percorso preso da src/config.py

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