import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PolicyPG(nn.Module):
    def __init__(self):
        super().__init__()
        self.mu = nn.Parameter(torch.tensor(0.0))

    def sample(self, batch_size=32, sigma=0.2):
        dist = Normal(self.mu, sigma)
        x = dist.rsample([batch_size])
        logp = dist.log_prob(x).sum(dim=0)
        return x, logp


def train_reinforce_stable(episodes=1000, lr=1e-2, batch_size=64, sigma=0.2, print_every=100):
    policy = PolicyPG().to(device)
    opt = optim.Adam(policy.parameters(), lr=lr)

    for ep in range(1, episodes + 1):
        x, logp = policy.sample(batch_size=batch_size, sigma=sigma)
        rewards = -((2 * x - 1) ** 2)
        baseline = rewards.mean().detach()
        adv = rewards - baseline
        loss = -(logp * adv).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if print_every and ep % print_every == 0:
            print(f"PG ep {ep}: mu={policy.mu.item():.6f}, reward_mean={rewards.mean().item():.6f}")
    print(f"REINFORCE: x ~= {policy.mu.item():.6f}")
    return policy.mu.item()


if __name__ == "__main__":
    train_reinforce_stable(episodes=800)
