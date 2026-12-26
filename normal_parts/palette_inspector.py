"""Use the selected palette for counting and for every later component check."""

from .shared_composition import palette_mode
from .trace_inspector import LocalTraceInspector


def learn(train, val, seed, mode="hard"):
    if mode not in ("hard", "soft", "stable"):
        raise ValueError("Unknown validation objective")
    # Limit the override to this fit, including failures and nested calls.
    token = palette_mode.set(mode)
    try:
        return LocalTraceInspector.learn(train, val, seed)
    finally:
        palette_mode.reset(token)
