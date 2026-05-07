import argparse
from copy import deepcopy
from typing import Any

from utils.config import apply_overrides, load_config
from utils.equations import apply_equation
from utils.results import build_record, save_record
from train import _method_config, train


DEFAULT_METHODS = ["algebra", "linear", "reinforce", "gan", "gan_point", "dqn_discrete", "dqn_general", "transformer"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run multiple methods and save one JSON result per method.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--output-dir", default="outputs/runs")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--equation", default=None, help="Custom linear equation in ax=b form, e.g. '3x=7'.")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser


def run_one(base_config: dict[str, Any], method: str, output_dir: str) -> dict[str, Any]:
    config = deepcopy(base_config)
    config["method"] = method
    params = _method_config(config, method)
    seed = int(params.pop("seed", 42))
    result, runtime_sec = train(method, params, seed)
    record = build_record(method, config, params, result, runtime_sec, seed)
    path = save_record(record, output_dir)
    print(
        f"{method:12s} prediction={record['prediction']} target={record['target']} "
        f"acc_error={record['acc_error']} runtime={runtime_sec:.6f}s saved={path}"
    )
    return record


def main() -> None:
    args = build_parser().parse_args()
    config = apply_overrides(load_config(args.config), args.set)
    config = apply_equation(config, args.equation)
    for method in args.methods:
        try:
            run_one(config, method, args.output_dir)
        except Exception as exc:
            if not args.continue_on_error:
                raise
            print(f"{method:12s} failed: {exc}")


if __name__ == "__main__":
    main()
