from src.environment import LunarLanderEnvironment
from src.agent import RandomAgent


# Create environment
env = LunarLanderEnvironment(seed=42)

# Create agent
agent = RandomAgent(
    action_space=env.action_space,
    seed=42
)

# Reset environment
obs, info = env.reset()

print("Observation:", obs)
print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

# Simulation loop
while True:

    action = agent.predict(obs)

    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break

env.close()