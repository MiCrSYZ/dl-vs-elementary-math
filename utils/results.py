import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "runs"

PARAM_COUNTS = {
    "algebra": 0,
    "linear": 1,
    "reinforce": 1,
    "gan": 209,
    "gan_point": 81,
    "dqn_discrete": 491,
    "dqn_general": 1157,
    "transformer": 49394,
}


def infer_prediction(result: Any) -> float | None:
    if isinstance(result, (int, float)):
        return float(result)
    if isinstance(result, dict):
        for key in ("prediction", "predicted_x", "weight", "solution"):
            value = result.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    if isinstance(result, str) and result.startswith("x="):
        try:
            return float(result.removeprefix("x="))
        except ValueError:
            return None
    return None


def infer_target(params: dict[str, Any], result: Any) -> float | None:
    if isinstance(result, dict) and isinstance(result.get("solution"), (int, float)):
        return float(result["solution"])
    if "a" in params and "b" in params and params["a"] != 0:
        return float(params["b"]) / float(params["a"])
    if "solution" in params:
        return float(params["solution"])
    return 0.5


def accuracy_error(prediction: float | None, target: float | None) -> float | None:
    if prediction is None or target is None:
        return None
    return abs(prediction - target)


def overkill_score(params_count: int, runtime_sec: float, acc_error: float | None) -> float:
    penalty = 1.0 if acc_error is None else 1.0 + acc_error
    return params_count * max(runtime_sec, 1e-12) * penalty


def build_record(
    method: str,
    config: dict[str, Any],
    params: dict[str, Any],
    result: Any,
    runtime_sec: float,
    seed: int,
) -> dict[str, Any]:
    prediction = infer_prediction(result)
    target = infer_target(params, result)
    acc_error = accuracy_error(prediction, target)

    if method == "custom":
        raw_pc = params.get("params_count")
        params_count = int(raw_pc) if raw_pc is not None else 0
        runner = params.get("runner_id")
        record_method = runner.strip() if isinstance(runner, str) and runner.strip() else "custom"
    else:
        params_count = PARAM_COUNTS.get(method, 0)
        record_method = method

    record: dict[str, Any] = {
        "method": record_method,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "params": params,
        "equation": config.get("equation"),
        "config": config,
        "result": result,
        "prediction": prediction,
        "target": target,
        "acc_error": acc_error,
        "runtime_sec": runtime_sec,
        "params_count": params_count,
        "overkill_score": overkill_score(params_count, runtime_sec, acc_error),
    }
    if method == "custom":
        record["driver_method"] = "custom"
    return record


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return str(value)


def save_record(record: dict[str, Any], output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = out_dir / f"{timestamp}-{record['method']}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, default=_json_default)
        f.write("\n")
    return path


def load_records(path: str | Path = DEFAULT_OUTPUT_DIR) -> list[dict[str, Any]]:
    root = Path(path)
    if not root.exists():
        return []
    files = sorted(root.rglob("*.json")) if root.is_dir() else [root]
    records = []
    for file in files:
        with file.open("r", encoding="utf-8") as f:
            records.append(json.load(f))
    return records
