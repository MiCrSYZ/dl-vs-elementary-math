import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from utils.equations import apply_equation


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.json"


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered == "null":
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    result = deepcopy(config)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must look like key=value, got: {override}")
        path, raw_value = override.split("=", 1)
        cursor = result
        parts = path.split(".")
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = parse_value(raw_value)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train deliberately overpowered models for elementary equations.")
    parser.add_argument(
        "--method",
        choices=[
            "algebra",
            "linear",
            "reinforce",
            "gan",
            "gan_point",
            "dqn_discrete",
            "dqn_general",
            "transformer",
            "custom",
        ],
        default=None,
        help="Training method. Defaults to config['method'].",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to a JSON config file.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override config values, e.g. --set common.seed=7 --set methods.linear.epochs=20",
    )
    parser.add_argument(
        "--equation",
        default=None,
        help="Custom linear equation in ax=b form, e.g. '3x=7' or '-2.5x=1'.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/runs",
        help="Directory for saved JSON run records.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run training without writing an output JSON file.",
    )
    return parser


def load_cli_config(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    config = apply_overrides(config, args.set)
    config = apply_equation(config, args.equation)
    if args.method:
        config["method"] = args.method
    return config
