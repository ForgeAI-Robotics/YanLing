"""Learning-rate decisions for the experimental object-conditioned student."""

import math


def next_rate(lr, shift, ceiling, plateau=False):
    """Return a bounded actor rate for the measured residual shift in radians."""
    if (
        not all(math.isfinite(x) for x in (lr, shift, ceiling))
        or lr <= 0
        or shift < 0
        or ceiling < 1e-7
    ):
        raise ValueError("Invalid learning rate, shift or ceiling")
    if shift > 0.0003:
        factor = 0.50
    elif shift > 0.00016:
        factor = 0.80
    elif shift < 0.00004:
        factor = 1.25
    elif plateau and shift < 0.00009:
        factor = 1.10
    else:
        factor = 1.0
    return min(ceiling, max(1e-7, lr * factor))


def verdict(best, current):
    """Compare two corresponding development panels without pooling the seeds."""
    if len(best) != 2 or len(current) != 2:
        raise ValueError("Both paired panels required")
    for a, b in zip(best, current, strict=True):
        if (
            b["incomplete"] > a["incomplete"]
            or b["fault"] < a["fault"]
            or b["vetoed_trials"] > a["vetoed_trials"]
            or b["normal"] < a["normal"]
        ):
            return "rollback"
    if any(
        b["normal"] > a["normal"]
        or b["fault"] > a["fault"]
        or b["incomplete"] < a["incomplete"]
        or b["vetoed_trials"] < a["vetoed_trials"]
        for a, b in zip(best, current, strict=True)
    ):
        return "improved"
    return "flat"
