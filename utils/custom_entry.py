"""Load user-provided training functions for ``--method custom``."""

from __future__ import annotations

import importlib
from typing import Any, Callable


def load_callable(spec: str) -> Callable[..., Any]:
    """Import ``callable`` from ``module`` given ``spec`` like ``pkg.module:function_name``."""
    if ":" not in spec:
        raise ValueError(
            "entry_point must look like 'some.module:function_name', "
            "e.g. 'models.custom_example:solve'"
        )
    module_path, _, qualname = spec.partition(":")
    module_path = module_path.strip()
    qualname = qualname.strip()
    if not module_path or not qualname:
        raise ValueError(f"Invalid entry_point: {spec!r}")

    module = importlib.import_module(module_path)
    fn = module
    for part in qualname.split("."):
        fn = getattr(fn, part)
    if not callable(fn):
        raise TypeError(f"entry_point {spec!r} is not callable")
    return fn


_KEYS_FOR_DRIVER_ONLY = frozenset({"entry_point", "params_count", "runner_id"})


def invoke_custom(params: dict[str, Any]) -> Any:
    """Call the user's function with config kwargs (driver-only keys are stripped)."""
    spec = params.get("entry_point")
    if not spec or not isinstance(spec, str):
        raise ValueError(
            "methods.custom.entry_point is required, e.g. "
            "'models.custom_example:solve' (set in config or --set methods.custom.entry_point=...)"
        )
    fn = load_callable(spec)
    kwargs = {k: v for k, v in params.items() if k not in _KEYS_FOR_DRIVER_ONLY}
    return fn(**kwargs)
