from time import time

import gymnasium as gym
import numpy as np
import random
from collections import deque
import torch
from torch import nn, optim
from CartPoleEnv import CartPoleEnv

ENV_NAME = "CartPole-v1"
GAMMA = 0.999
LR = 1e-3
BATCH_SIZE = 64
MEMORY_SIZE = 10000
EPS_START = 1.0
EPS_END = 0.0001
EPS_DECAY = 0.9995
TARGET_UPDATE = 10
NEURONS = 128

# Sieć Q-funkcji
class DQN(nn.Module):
    def __init__(self, obs_size, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, NEURONS),
            nn.ReLU(),
            nn.Linear(NEURONS, NEURONS*4),
            nn.ReLU(),
            nn.Linear(NEURONS*4, NEURONS),
            nn.ReLU(),
            nn.Linear(NEURONS, n_actions)
        )
    def forward(self, x):
        return self.net(x)

# Agent
class Agent:
    def __init__(self, obs_size, n_actions):
        self.obs_size = obs_size
        self.n_actions = n_actions
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.epsilon = EPS_START

        self.policy_net = DQN(obs_size, n_actions)
        self.target_net = DQN(obs_size, n_actions)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.loss_fn = nn.MSELoss()

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        else:
            with torch.no_grad():
                q_vals = self.policy_net(torch.FloatTensor(state))
                return int(torch.argmax(q_vals).item())

    def store_transition(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample_memory(self):
        batch = random.sample(self.memory, BATCH_SIZE)
        state, action, reward, next_state, done = zip(*batch)
        return np.array(state), action, reward, np.array(next_state), done

    def learn(self):
        if len(self.memory) < BATCH_SIZE:
            return

        state, action, reward, next_state, done = self.sample_memory()
        state_tensor = torch.FloatTensor(state)
        next_state_tensor = torch.FloatTensor(next_state)
        action_tensor = torch.LongTensor(action)
        reward_tensor = torch.FloatTensor(reward)
        done_tensor = torch.BoolTensor(done)

        q_values = self.policy_net(state_tensor).gather(1, action_tensor.unsqueeze(-1)).squeeze(-1)
        next_q_values = self.target_net(next_state_tensor).max(1)[0]
        next_q_values[done_tensor] = 0.0
        expected_q = reward_tensor + GAMMA * next_q_values

        loss = self.loss_fn(q_values, expected_q.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Epsilon decay
        self.epsilon = max(EPS_END, self.epsilon * EPS_DECAY)

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def load(self, path):
        self.policy_net.load_state_dict(torch.load(path))
        self.policy_net.eval()

def train():
    env = CartPoleEnv()
    obs_size = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = Agent(obs_size, n_actions)
    rewards = []
    t = time()

    for episode in range(1, 301):
        state, _ = env.reset(seed=episode)
        total_reward = 0
        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store_transition(state, action, reward, next_state, done)
            agent.learn()
            state = next_state
            total_reward += reward
        rewards.append(total_reward)

        if episode % TARGET_UPDATE == 0:
            agent.update_target()
        if episode % 10 == 0:
            print(f"Epizod {episode} — avg nagroda: {(sum(rewards)/len(rewards)):.1f} — time: {(time() - t):.1f} — eps: {agent.epsilon:.4f}")
            rewards = []
            t = time()

    torch.save(agent.policy_net.state_dict(), "cartpole_dqn.pth")
    print("Zapisano model")
    env.close()

if __name__ == "__main__":
    train()
