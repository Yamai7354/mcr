"""Change that happens because time passed, without the instance doing anything.

One long gap must equal several short ones of the same total length, so a rule may depend
only on elapsed time. Rounding or clipping at each step would break that. Design: docs/time.md.
"""

from datetime import timedelta


def fade(value: float, elapsed: timedelta, half_life: timedelta, rest: float = 0.0) -> float:
    """Move a value toward its resting level, covering half the distance every half-life."""
    if half_life <= timedelta(0):
        raise ValueError("A half-life must be positive.")
    if elapsed < timedelta(0):
        raise ValueError("Time cannot pass backward.")
    return rest + (value - rest) * 0.5 ** (elapsed / half_life)
