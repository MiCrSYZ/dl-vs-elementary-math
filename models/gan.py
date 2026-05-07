import random

import torch
import torch.nn as nn
import torch.optim as optim


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Generator(nn.Module):
    def __init__(self, z_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, z):
        return self.net(z).squeeze(-1)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(-1)).squeeze(-1)


def real_sample(batch_size, solution=0.5):
    return torch.normal(mean=solution, std=0.01, size=(batch_size,)).to(device)


def train_gan(epochs=2000, print_every=400, batch_size=64, z_dim=4, lr=1e-3, solution=0.5):
    generator = Generator(z_dim).to(device)
    discriminator = Discriminator().to(device)
    opt_g = optim.Adam(generator.parameters(), lr=lr)
    opt_d = optim.Adam(discriminator.parameters(), lr=lr)
    bce = nn.BCELoss()

    for epoch in range(1, epochs + 1):
        discriminator.zero_grad()
        real_x = real_sample(batch_size, solution=solution)
        real_pred = discriminator(real_x)
        loss_real = bce(real_pred, torch.ones_like(real_pred))
        z = torch.randn(batch_size, z_dim).to(device)
        fake_x = generator(z).detach()
        fake_pred = discriminator(fake_x)
        loss_fake = bce(fake_pred, torch.zeros_like(fake_pred))
        loss_d = (loss_real + loss_fake) * 0.5
        loss_d.backward()
        opt_d.step()

        generator.zero_grad()
        z = torch.randn(batch_size, z_dim).to(device)
        fake_x = generator(z)
        pred = discriminator(fake_x)
        loss_g = bce(pred, torch.ones_like(pred))
        loss_g.backward()
        opt_g.step()

        if print_every and (epoch % print_every == 0 or epoch == 1 or epoch == epochs):
            with torch.no_grad():
                sample_z = torch.randn(256, z_dim).to(device)
                xs = generator(sample_z).cpu().numpy()
                mean_x = float(xs.mean())
            print(
                f"GAN Epoch {epoch:4d}: lossD={loss_d.item():.6f}, "
                f"lossG={loss_g.item():.6f}, mean_generated_x={mean_x:.6f}"
            )

    with torch.no_grad():
        z = torch.randn(1024, z_dim).to(device)
        xs = generator(z).cpu().numpy()
    gan_mean = float(xs.mean())
    print(f"GAN generated: x ~= {gan_mean:.6f}")
    return gan_mean


if __name__ == "__main__":
    train_gan(epochs=1200, print_every=200)
