import re
from copy import deepcopy
from typing import Any


EQUATION_RE = re.compile(
    r"^\s*(?P<a>[+-]?(?:\d+(?:\.\d*)?|\.\d+)?)\s*\*?\s*x\s*=\s*(?P<b>[+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*$"
)


def parse_equation(equation: str) -> dict[str, float | str]:
    match = EQUATION_RE.match(equation)
    if not match:
        raise ValueError(f"Only linear equations like '2x=1' or '-3.5x=7' are supported, got: {equation}")

    raw_a = match.group("a")
    if raw_a in {"", "+"}:
        a = 1.0
    elif raw_a == "-":
        a = -1.0
    else:
        a = float(raw_a)
    if a == 0:
        raise ValueError("Cannot solve ax=b with a=0.")

    b = float(match.group("b"))
    return {
        "text": f"{a:g}x={b:g}",
        "a": a,
        "b": b,
        "solution": b / a,
    }


def _float_to_transformer_token(x: float, max_len: int = 5, max_decimals: int = 4) -> str:
    value = str(round(x, max_decimals))
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value.zfill(max_len)


def transformer_equation(a: float, b: float) -> str:
    return f"{_float_to_transformer_token(a)}x={_float_to_transformer_token(b)}"


def apply_equation(config: dict[str, Any], equation: str | None) -> dict[str, Any]:
    if not equation:
        return config

    result = deepcopy(config)
    parsed = parse_equation(equation)
    a = float(parsed["a"])
    b = float(parsed["b"])
    solution = float(parsed["solution"])
    result["equation"] = parsed
    methods = result.setdefault("methods", {})

    for method in ("algebra", "linear", "gan_point", "custom"):
        method_config = methods.setdefault(method, {})
        method_config["a"] = a
        method_config["b"] = b

    methods.setdefault("gan", {})["solution"] = solution
    methods.setdefault("transformer", {})["test_eq"] = transformer_equation(a, b)
    return result
