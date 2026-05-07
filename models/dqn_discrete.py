import math, sys, random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

LR = 0.001
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995
BATCH_SIZE = 16
BUFFER_SIZE = 2000
TARGET_UPDATE = 10

class EquationEnv:
    def __init__(self):
        self.optimal_x = 0.5
        self.reset()

    def reset(self):
        # state is a 1-dim tensor of shape (1,) on device
        self.state = torch.tensor([np.random.uniform(-1, 1)], dtype=torch.float32, device=device)
        self.steps = 0
        return self.state.clone()

    def step(self, action):
        # accept action as float or tensor; convert to scalar float
        if isinstance(action, torch.Tensor):
            action_val = float(action.to(self.state.device).squeeze().item())
        else:
            action_val = float(action)
        # update state (keep it as a tensor shape (1,))
        self.state = self.state + torch.tensor([action_val], dtype=torch.float32, device=device)
        self.steps += 1

        error = torch.abs(2 * self.state - 1)  # tensor shape (1,)
        reward = -float(error.item())  # scalar reward (negative absolute error)

        done = bool((error.item() < 0.001) or (self.steps >= 50))

        return self.state.clone(), reward, done, {}

    def get_state(self):
        return self.state.clone()

class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.epsilon = EPSILON_START
        self.buffer = deque(maxlen=BUFFER_SIZE)
        # discrete action values (on device)
        self.actions = torch.linspace(-0.1, 0.1, action_dim, device=device)
        self.policy_net = self.build_network().to(device)
        self.target_net = self.build_network().to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.criterion = nn.MSELoss()

    def build_network(self):
        # small MLP: input dim = state_dim
        return nn.Sequential(
            nn.Linear(self.state_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, self.action_dim)
        )

    def act(self, state):
        # state expected as tensor shape (state_dim,) or (1,state_dim)
        if random.random() < self.epsilon:
            action_idx = random.randint(0, self.action_dim - 1)
            action_val = self.actions[action_idx].unsqueeze(0)  # (1,) tensor
            return action_idx, action_val
        else:
            with torch.no_grad():
                # ensure state shape is (1, state_dim)
                state_in = state.view(1, -1).to(device)
                q_values = self.policy_net(state_in)  # (1, action_dim)
                action_idx = int(q_values.argmax(dim=1).item())
                action_val = self.actions[action_idx].unsqueeze(0)
                return action_idx, action_val

    def remember(self, state, action_idx, reward, next_state, done):
        # store clones to avoid inplace/device issues
        self.buffer.append((state.clone().detach(), int(action_idx), float(reward), next_state.clone().detach(), bool(done)))

    def replay(self):
        if len(self.buffer) < BATCH_SIZE:
            return

        batch = random.sample(self.buffer, BATCH_SIZE)
        states, action_idxs, rewards, next_states, dones = zip(*batch)

        # stack states into (batch, state_dim)
        states = torch.stack(list(states)).to(device)            # (B, state_dim)
        next_states = torch.stack(list(next_states)).to(device)  # (B, state_dim)
        action_idxs = torch.tensor(action_idxs, dtype=torch.long, device=device)  # (B,)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device)      # (B,)
        dones = torch.tensor([float(d) for d in dones], dtype=torch.float32, device=device)  # (B,)

        # current Q for chosen actions
        current_q_all = self.policy_net(states)           # (B, action_dim)
        current_q = current_q_all.gather(1, action_idxs.unsqueeze(1)).squeeze(1)  # (B,)

        with torch.no_grad():
            next_q_all = self.target_net(next_states)     # (B, action_dim)
            next_q = next_q_all.max(1)[0]                # (B,)
            target_q = rewards + (1.0 - dones) * GAMMA * next_q

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # decay epsilon
        if self.epsilon > EPSILON_END:
            self.epsilon *= EPSILON_DECAY
            if self.epsilon < EPSILON_END:
                self.epsilon = EPSILON_END

    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

def train_rl_agent(
    episodes=600,
    print_every=50,
    lr=0.001,
    gamma=0.95,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay=0.995,
    batch_size=16,
    buffer_size=2000,
    target_update=10,
    action_dim=11,
):
    global LR, GAMMA, EPSILON_START, EPSILON_END, EPSILON_DECAY
    global BATCH_SIZE, BUFFER_SIZE, TARGET_UPDATE
    LR = lr
    GAMMA = gamma
    EPSILON_START = epsilon_start
    EPSILON_END = epsilon_end
    EPSILON_DECAY = epsilon_decay
    BATCH_SIZE = batch_size
    BUFFER_SIZE = buffer_size
    TARGET_UPDATE = target_update

    env = EquationEnv()
    agent = DQNAgent(state_dim=1, action_dim=action_dim)  # more granular actions

    rewards_history = []
    x_values_history = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            action_idx, action_val = agent.act(state)   # action_idx: int, action_val: tensor (1,)
            next_state, reward, done, _ = env.step(action_val)
            agent.remember(state, action_idx, reward, next_state, done)

            state = next_state
            total_reward += reward

            # training step (replay) after each transition
            agent.replay()

        if episode % TARGET_UPDATE == 0:
            agent.update_target_net()

        final_x = env.get_state().item()
        rewards_history.append(total_reward)
        x_values_history.append(final_x)

        if print_every and episode % print_every == 0:
            print(f'Episode {episode}: Total Reward = {total_reward:.4f}, Final x = {final_x:.6f}, Epsilon = {agent.epsilon:.3f}')

    final_solution = x_values_history[-1]
    print(f'Final solution: x ~= {final_solution:.6f}')
    return final_solution

if __name__ == "__main__":
    train_rl_agent()
