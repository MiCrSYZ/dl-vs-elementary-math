def solve_linear_equation(a=2.0, b=1.0, print_every=0):
    if a == 0:
        raise ValueError("Cannot solve ax=b with a=0.")
    x = b / a
    if print_every is not None:
        print(f"Algebra baseline: {a:g}x={b:g} -> x={x:.12g}")
    return {"prediction": x, "solution": x, "loss": 0.0}


if __name__ == "__main__":
    solve_linear_equation()
