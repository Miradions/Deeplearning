"""Summarize per-pose diagnostic JSONs from evaluate_final_test.py."""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path


def wilson(successes: int, n: int) -> list[float]:
    z = 1.96
    p = successes / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return [max(0.0, centre - half), min(1.0, centre + half)]


def exact_mcnemar(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2**n)


def read_policy(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["episodes"]


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: summarize_policy_diagnostic.py RESULT_DIR")
    root = Path(sys.argv[1])
    labels = [f"{arm}_s{seed}" for seed in range(3) for arm in ("bc", "decay", "persistent")]
    episodes = {label: read_policy(root / f"{label}.json") for label in labels}
    n_values = {len(rows) for rows in episodes.values()}
    if len(n_values) != 1:
        raise ValueError(f"Policy episode counts differ: {sorted(n_values)}")
    n = n_values.pop()
    metrics = {}
    for label, rows in episodes.items():
        completed = sum(bool(row["success"]) for row in rows)
        counts = {str(stage): sum(not row["success"] and row["max_stage"] == stage for row in rows)
                  for stage in range(5)}
        steps = [int(row["steps"]) for row in rows]
        metrics[label] = {
            "episodes": n,
            "successes": completed,
            "success_rate": completed / n,
            "success_wilson95": wilson(completed, n),
            "grasp_rate": sum(row["max_stage"] >= 1 for row in rows) / n,
            "lift_clear_rate": sum(row["max_stage"] >= 2 for row in rows) / n,
            "target_placement_rate": sum(row["max_stage"] >= 3 for row in rows) / n,
            "completed_stacking_rate": completed / n,
            "mean_episode_steps": statistics.mean(steps),
            "median_episode_steps": statistics.median(steps),
            "failure_stage_counts": counts,
        }

    paired = {}
    for seed in range(3):
        for left, right in (("bc", "decay"), ("bc", "persistent"), ("decay", "persistent")):
            a = episodes[f"{left}_s{seed}"]
            b = episodes[f"{right}_s{seed}"]
            only_a = sum(x["success"] and not y["success"] for x, y in zip(a, b))
            only_b = sum(y["success"] and not x["success"] for x, y in zip(a, b))
            paired[f"s{seed}_{left}_vs_{right}"] = {
                "success_difference_pp_right_minus_left":
                    100 * (sum(row["success"] for row in b) - sum(row["success"] for row in a)) / n,
                "only_left_success": only_a,
                "only_right_success": only_b,
                "exact_mcnemar_p": exact_mcnemar(only_a, only_b),
            }
    payload = {
        "diagnostic_only": True,
        "pose_set_status": "previously used in job 62920697; not an untouched test set",
        "episodes_per_policy": n,
        "stage_definitions": {
            "grasp": "max_stage >= 1",
            "lift_clear": "max_stage >= 2",
            "target_placement": "max_stage >= 3",
            "completed_stacking": "success == true (success stage 4)",
            "failure_stage_counts": {
                "0": "never grasped",
                "1": "grasped but did not lift clear",
                "2": "lifted clear but did not reach target placement",
                "3": "reached target placement but did not complete success/stability",
                "4": "success stage but success false (should be zero; verify if present)",
            },
        },
        "policies": metrics,
        "matched_seed_tests": paired,
    }
    out = root / "phase_metrics.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"PHASE_METRICS={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
