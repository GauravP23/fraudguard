"""Champion/challenger promotion gate."""

from __future__ import annotations

from typing import Any


def evaluate_promotion(
    champion_metrics: dict[str, Any],
    challenger_metrics: dict[str, Any],
    primary_metric: str = "pr_auc",
    min_delta: float = 0.0,
    floor_metrics: dict[str, float] | None = None,
    lower_is_better: bool = False,
) -> dict[str, Any]:
    """Decide whether a challenger should replace the champion.

    Promotes only if the challenger improves the primary metric by more than
    ``min_delta`` and satisfies every optional floor constraint
    (e.g. ``{"pr_auc": 0.5}``). Set ``lower_is_better=True`` for cost metrics.
    NaN metrics never promote.
    """
    champ = champion_metrics.get(primary_metric)
    chall = challenger_metrics.get(primary_metric)

    if champ is None or chall is None:
        return {
            "promote": False,
            "reason": f"missing primary metric '{primary_metric}'",
            "primary_metric": primary_metric,
            "champion": champ,
            "challenger": chall,
        }

    try:
        champ_f = float(champ)
        chall_f = float(chall)
    except (TypeError, ValueError):
        return {
            "promote": False,
            "reason": "non-numeric primary metric",
            "primary_metric": primary_metric,
            "champion": champ,
            "challenger": chall,
        }

    if not (champ_f == champ_f and chall_f == chall_f):  # NaN check
        return {
            "promote": False,
            "reason": "primary metric is NaN",
            "primary_metric": primary_metric,
            "champion": champ_f,
            "challenger": chall_f,
        }

    # improvement is positive when the challenger is better
    delta = (champ_f - chall_f) if lower_is_better else (chall_f - champ_f)
    if delta <= min_delta:
        return {
            "promote": False,
            "reason": (
                f"challenger {primary_metric} {chall_f:.4f} did not improve on "
                f"champion {champ_f:.4f} by more than min_delta {min_delta}"
            ),
            "primary_metric": primary_metric,
            "champion": champ_f,
            "challenger": chall_f,
            "delta": delta,
        }

    for name, floor in (floor_metrics or {}).items():
        value = challenger_metrics.get(name)
        if value is None or float(value) < floor:
            return {
                "promote": False,
                "reason": f"challenger failed floor {name}>={floor} (got {value})",
                "primary_metric": primary_metric,
                "champion": champ_f,
                "challenger": chall_f,
                "delta": delta,
            }

    direction = "reduced" if lower_is_better else "improved"
    return {
        "promote": True,
        "reason": f"challenger {direction} {primary_metric} by {delta:.4f}",
        "primary_metric": primary_metric,
        "champion": champ_f,
        "challenger": chall_f,
        "delta": delta,
    }
