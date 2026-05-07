import math, random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LR = 0.01
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995
BATCH_SIZE = 32
BUFFER_SIZE = 5000
TARGET_UPDATE = 20

# ==== 环境 ====
class EquationEnv:
    def __init__(self):
        self.reset()

    def reset(self):
        # 随机生成 a, b
        self.a = random.uniform(0.5, 5.0) * random.choice([-1, 1])
        self.b = random.uniform(-5.0, 5.0)
        self.target_x = self.b / self.a

        self.state = torch.tensor([random.uniform(-2, 2)], dtype=torch.float32, device=device)
        self.steps = 0
        return self.state.clone()

    def step(self, action):
        if isinstance(action, torch.Tensor):
            action_val = float(action.item())
        else:
            action_val = float(action)
        self.state = self.state + torch.tensor([action_val], dtype=torch.float32, device=device)
        self.steps += 1

        error = abs(self.a * self.state.item() - self.b)
        reward = -error
        done = (error < 1e-3) or (self.steps >= 50)

        return self.state.clone(), reward, done, {}

    def get_state(self):
        return self.state.clone(), self.a, self.b, self.target_x

# ==== DQN Agent ====
class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.epsilon = EPSILON_START
        self.buffer = deque(maxlen=BUFFER_SIZE)
        self.actions = torch.linspace(-0.2, 0.2, action_dim, device=device)
        self.policy_net = self.build_network().to(device)
        self.target_net = self.build_network().to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.criterion = nn.MSELoss()

    def build_network(self):
        return nn.Sequential(
            nn.Linear(self.state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, self.action_dim)
        )

    def act(self, state):
        if random.random() < self.epsilon:
            action_idx = random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                q_values = self.policy_net(state.view(1, -1))
                action_idx = int(q_values.argmax(dim=1).item())
        action_val = self.actions[action_idx].unsqueeze(0)
        return action_idx, action_val

    def remember(self, state, action_idx, reward, next_state, done):
        self.buffer.append((state.clone().detach(), int(action_idx), float(reward), next_state.clone().detach(), bool(done)))

    def replay(self):
        if len(self.buffer) < BATCH_SIZE: return
        batch = random.sample(self.buffer, BATCH_SIZE)
        states, action_idxs, rewards, next_states, dones = zip(*batch)

        states = torch.stack(states).to(device)
        next_states = torch.stack(next_states).to(device)
        action_idxs = torch.tensor(action_idxs, dtype=torch.long, device=device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
        dones = torch.tensor(dones, dtype=torch.float32, device=device)

        current_q = self.policy_net(states).gather(1, action_idxs.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * GAMMA * next_q

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > EPSILON_END:
            self.epsilon *= EPSILON_DECAY

    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

# ==== 训练 ====
def train_rl_agent(
    episodes=800,
    print_every=50,
    lr=0.01,
    gamma=0.95,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay=0.995,
    batch_size=32,
    buffer_size=5000,
    target_update=20,
    action_dim=21,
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
    agent = DQNAgent(state_dim=1, action_dim=action_dim)

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0
        done = False
        while not done:
            action_idx, action_val = agent.act(state)
            next_state, reward, done, _ = env.step(action_val)
            agent.remember(state, action_idx, reward, next_state, done)
            state = next_state
            total_reward += reward
            agent.replay()

        if episode % TARGET_UPDATE == 0:
            agent.update_target_net()

        if print_every and episode % print_every == 0:
            _, a, b, target_x = env.get_state()
            print(f"Ep {episode}: reward={total_reward:.3f}, a={a:.2f}, b={b:.2f}, target_x={target_x:.3f}, current_x={state.item():.3f}, eps={agent.epsilon:.3f}")

    print("\nTraining complete. The model attempted to solve ax=b.")
    return state.item()

if __name__ == "__main__":
    train_rl_agent()
