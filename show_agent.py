import time

from CartPoleEnv import CartPoleEnv
from train import Agent
import train

def main():
    env = CartPoleEnv(render_mode="human")
    obs_size = env.observation_space.shape[0]
    n_actions = env.action_space.n

    agent = Agent(obs_size, n_actions)
    agent.epsilon = 0
    train.EPS_END = 0
    train.EPS_START = 0
    agent.load("cartpole_dqn.pth")

    state, _ = env.reset(seed=2)
    terminated = truncated = False
    total_reward = 0

    while not (terminated or truncated):
        env.render()
        action = agent.select_action(state)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
    env.render()
    print("Total reward:", total_reward)
    time.sleep(1)
    env.close()

if __name__ == "__main__":
    main()