import random
import time
from typing import Any

import numpy as np

from utils.config import build_parser, load_cli_config
from utils.results import build_record, save_record


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ModuleNotFoundError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _method_config(config: dict[str, Any], method: str) -> dict[str, Any]:
    common = config.get("common", {})
    method_config = config.get("methods", {}).get(method, {})
    return {**common, **method_config}


def train(method: str, params: dict[str, Any], seed: int) -> tuple[Any, float]:
    start = time.perf_counter()
    if method == "linear":
        from models.linear import train_linear

        set_seed(seed)
        result = train_linear(**params)
    elif method == "algebra":
        from models.algebra import solve_linear_equation

        result = solve_linear_equation(**params)
    elif method == "reinforce":
        from models.rl import train_reinforce_stable

        set_seed(seed)
        result = train_reinforce_stable(**params)
    elif method == "gan":
        from models.gan import train_gan

        set_seed(seed)
        result = train_gan(**params)
    elif method == "gan_point":
        from models.gan_point import train_gan

        set_seed(seed)
        result = train_gan(**params)
    elif method == "dqn_discrete":
        from models.dqn_discrete import train_rl_agent

        set_seed(seed)
        result = train_rl_agent(**params)
    elif method == "dqn_general":
        from models.dqn_general import train_rl_agent

        set_seed(seed)
        result = train_rl_agent(**params)
    elif method == "transformer":
        from models.transformer import train_transformer_demo

        set_seed(seed)
        result = train_transformer_demo(**params)
    elif method == "custom":
        from utils.custom_entry import invoke_custom

        result = invoke_custom(params)
    else:
        raise ValueError(f"Unknown method: {method}")
    return result, time.perf_counter() - start


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_cli_config(args)
    method = config["method"]
    params = _method_config(config, method)
    seed = int(params.pop("seed", 42))
    result, runtime_sec = train(method, params, seed)
    print(f"\nResult[{method}]: {result}")
    print(f"Runtime[{method}]: {runtime_sec:.6f}s")
    if not args.no_save:
        record = build_record(method, config, params, result, runtime_sec, seed)
        path = save_record(record, args.output_dir)
        print(f"Saved run: {path}")


if __name__ == "__main__":
    main()
