import argparse
from collections import defaultdict
from typing import Any

from utils.results import load_records


METRICS = {
    "params_count": ("params_count", True),
    "runtime_sec": ("runtime_sec", True),
    "acc": ("acc_error", True),
    "overkill": ("overkill_score", True),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank saved runs by params, runtime, accuracy error, and overkill.")
    parser.add_argument("--input", default="outputs/runs")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument(
        "--worst-per-method",
        action="store_true",
        help="Show only each method's most leaderboard-worthy run for each board.",
    )
    parser.add_argument(
        "--best-per-method",
        action="store_true",
        help="Deprecated alias for --worst-per-method.",
    )
    return parser


def worst_per_method(records: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    key, reverse = METRICS[metric]
    buckets = defaultdict(list)
    for record in records:
        buckets[record["method"]].append(record)
    missing_value = float("-inf") if reverse else float("inf")
    return [
        sorted(
            items,
            key=lambda item: item.get(key) if item.get(key) is not None else missing_value,
            reverse=reverse,
        )[0]
        for items in buckets.values()
    ]


def printable(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def print_board(title: str, records: list[dict[str, Any]], metric: str, top: int) -> None:
    key, reverse = METRICS[metric]
    ranked = sorted(
        records,
        key=lambda item: item.get(key) if item.get(key) is not None else float("inf"),
        reverse=reverse,
    )
    slice_r = ranked[:top]
    method_w = max(12, min(32, max((len(str(r.get("method", ""))) for r in slice_r), default=12) + 2))
    print(f"\n== {title} ==")
    print(
        f"{'rank':>4}  {'method':<{method_w}}  {key:<14}  {'prediction':<12}  {'target':<12}  "
        f"{'runtime_sec':<12}  {'params':<8}"
    )
    for idx, record in enumerate(slice_r, start=1):
        print(
            f"{idx:>4}  {str(record['method']):<{method_w}}  {printable(record.get(key)):<14}  "
            f"{printable(record.get('prediction')):<12}  {printable(record.get('target')):<12}  "
            f"{printable(record.get('runtime_sec')):<12}  {printable(record.get('params_count')):<8}"
        )


def main() -> None:
    args = build_parser().parse_args()
    records = load_records(args.input)
    if not records:
        print("No saved runs found.")
        return
    per_method = args.worst_per_method or args.best_per_method
    boards = [
        ("Reasoning leaderboard: most parameters", "params_count"),
        ("Coding leaderboard: slowest convergence", "runtime_sec"),
        ("Math leaderboard: largest absolute error", "acc"),
        ("Comedy leaderboard: most overkill", "overkill"),
    ]
    for title, metric in boards:
        board_records = worst_per_method(records, metric) if per_method else records
        print_board(title, board_records, metric, args.top)


if __name__ == "__main__":
    main()
