import torch
import torch.nn as nn
import torch.optim as optim


class DeepPhilosophicalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1, bias=False)

    def forward(self, x):
        return self.linear(x)


def train_linear(epochs=50, lr=0.03, a=2.0, b=1.0, print_every=5):
    x_train = torch.tensor([[a]], dtype=torch.float32)
    y_train = torch.tensor([[b]], dtype=torch.float32)

    model = DeepPhilosophicalNet()
    loss_fn = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    losses = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(x_train)
        loss = loss_fn(output, y_train)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if print_every and (epoch + 1) % print_every == 0:
            print(f"Epoch {epoch + 1}: loss={loss.item():.8f}, w={model.linear.weight.item():.4f}")

    w = model.linear.weight.item()
    pred = model(torch.tensor([[a]], dtype=torch.float32)).item()
    print(f"\nModel parameter: w={w:.6f}")
    print(f"Prediction for input {a:g}: {pred:.6f} (expected {b:g})")
    print(f"Inferred x: x ~= {w:.6f} (true x={b / a:.6f})")
    return {"weight": w, "prediction": pred, "solution": b / a, "loss": losses[-1]}


if __name__ == "__main__":
    train_linear()
