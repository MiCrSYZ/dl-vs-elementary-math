"""Minimal example for ``--method custom``.

Example::

    python train.py --method custom --set methods.custom.entry_point=models.custom_example:solve

Add ``--set methods.custom.runner_id=my-team`` so leaderboard rows have a readable name.
"""

from __future__ import annotations


def solve(a: float = 2.0, b: float = 1.0, iterations: int = 5) -> dict[str, float]:
    """Newton-style fixed-point steps for ``ax - b = 0`` (converges in one step if exact)."""
    if a == 0:
        raise ValueError("Cannot solve ax=b with a=0.")
    x = 0.0
    for _ in range(iterations):
        x = x - (a * x - b) / a
    target = b / a
    return {"prediction": x, "solution": target, "loss": abs(x - target)}


if __name__ == "__main__":
    print(solve())
