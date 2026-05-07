"""
LLM Judge/Explainer — Evaluation Metrics

Aggregate metrics for assessing judge quality and comparing
judge configurations without human labels (self-consistency)
or with human labels (agreement, calibration).

Metrics provided
----------------
• score_distribution   — mean, std, min/max, histogram of scores
• position_bias_test   — detect if judge systematically favours A or B
• self_consistency     — variance across repeated calls (same input)
• agreement_with_human — Pearson r, MAE, Cohen's κ
• criteria_coverage    — fraction of rubric criteria ever triggered
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


# ------------------------------------------------------------------
# Score distribution
# ------------------------------------------------------------------

def score_distribution(scores: List[float], bins: int = 10) -> dict:
    s = np.array(scores, dtype=float)
    hist, edges = np.histogram(s, bins=bins, range=(1, 10))
    return {
        "mean":    float(s.mean()),
        "std":     float(s.std()),
        "min":     float(s.min()),
        "max":     float(s.max()),
        "median":  float(np.median(s)),
        "histogram": hist.tolist(),
        "bin_edges": edges.tolist(),
        "n":       len(scores),
    }


def print_distribution(dist: dict) -> None:
    print(f"  n={dist['n']}  mean={dist['mean']:.2f}  "
          f"std={dist['std']:.2f}  "
          f"min={dist['min']:.1f}  max={dist['max']:.1f}  "
          f"median={dist['median']:.1f}")


# ------------------------------------------------------------------
# Position bias (pairwise judges)
# ------------------------------------------------------------------

def position_bias_test(
    results_ab: List[str],   # winners when A=good, B=bad
    results_ba: List[str],   # winners when A=bad,  B=good (positions swapped)
) -> dict:
    """
    Detect if the judge systematically favours whichever response
    appears in position A.

    Parameters
    ----------
    results_ab : list of "A"|"B"|"tie" from normal-order runs
    results_ba : list of "A"|"B"|"tie" from swapped runs
    """
    n = len(results_ab)
    assert n == len(results_ba)

    # In swapped order "A" win = original "B" win
    flip = {"A": "B", "B": "A", "tie": "tie"}

    agrees   = sum(1 for ab, ba in zip(results_ab, results_ba)
                   if ab == flip[ba])
    disagrees = n - agrees

    # Fraction of times the judge picked the first-position response
    first_pos_wins_ab = sum(1 for r in results_ab  if r == "A")
    first_pos_wins_ba = sum(1 for r in results_ba  if r == "A")
    first_pos_rate = (first_pos_wins_ab + first_pos_wins_ba) / (2 * n)

    return {
        "n_pairs":          n,
        "agreement_rate":   agrees / n,
        "disagreement_rate": disagrees / n,
        "first_position_win_rate": first_pos_rate,
        "bias_detected":    first_pos_rate > 0.6,   # heuristic threshold
    }


# ------------------------------------------------------------------
# Self-consistency (repeated calls, same input)
# ------------------------------------------------------------------

def self_consistency(
    repeated_scores: List[List[float]],   # outer: samples, inner: runs
) -> dict:
    """
    Parameters
    ----------
    repeated_scores : for each input sample, a list of scores from repeated calls
    """
    stds = [float(np.std(runs)) for runs in repeated_scores]
    return {
        "mean_std":              float(np.mean(stds)),
        "max_std":               float(np.max(stds)),
        "consistent_fraction":   float(np.mean(np.array(stds) < 1.0)),
        "n_samples":             len(repeated_scores),
        "n_runs_each":           len(repeated_scores[0]) if repeated_scores else 0,
    }


# ------------------------------------------------------------------
# Agreement with human scores
# ------------------------------------------------------------------

def agreement_with_human(
    llm_scores:   List[float],
    human_scores: List[float],
    n_bins: int = 3,
) -> dict:
    x = np.array(llm_scores,   dtype=float)
    y = np.array(human_scores, dtype=float)
    assert len(x) == len(y) >= 2

    pearson_r = float(np.corrcoef(x, y)[0, 1])
    mae       = float(np.mean(np.abs(x - y)))
    rmse      = float(np.sqrt(np.mean((x - y) ** 2)))

    # Cohen's κ
    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max()) + 1e-9
    edges   = np.linspace(lo, hi, n_bins + 1)
    x_bins  = np.digitize(x, edges[1:-1])
    y_bins  = np.digitize(y, edges[1:-1])
    p_o = float(np.mean(x_bins == y_bins))
    p_e = sum(
        (np.mean(x_bins == c)) * (np.mean(y_bins == c))
        for c in range(n_bins)
    )
    kappa = float((p_o - p_e) / (1.0 - p_e + 1e-12))

    return {
        "pearson_r":  pearson_r,
        "mae":        mae,
        "rmse":       rmse,
        "cohens_kappa": kappa,
        "n":          len(x),
        "interpretation": _interpret_kappa(kappa),
    }


def _interpret_kappa(k: float) -> str:
    if k < 0:      return "less than chance"
    if k < 0.20:   return "slight agreement"
    if k < 0.40:   return "fair agreement"
    if k < 0.60:   return "moderate agreement"
    if k < 0.80:   return "substantial agreement"
    return         "almost perfect agreement"


# ------------------------------------------------------------------
# Criteria coverage
# ------------------------------------------------------------------

def criteria_coverage(
    all_criteria: List[str],
    results: List[dict],     # list of CriteriaResult.raw_response dicts
) -> dict:
    """
    Measure how often each criterion is triggered (FAIL) across a batch.
    High failure rates reveal which criteria are hardest for models to meet.
    """
    fail_counts: Dict[str, int] = {c: 0 for c in all_criteria}
    total = len(results)

    for result in results:
        for cr in result.get("criteria_results", []):
            name = cr.get("criterion", "")
            if cr.get("result") == "FAIL" and name in fail_counts:
                fail_counts[name] += 1

    return {
        c: {"fail_count": v, "fail_rate": v / max(total, 1)}
        for c, v in fail_counts.items()
    }


# ------------------------------------------------------------------
# Smoke-test (no API calls)
# ------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    scores = rng.integers(4, 10, size=50).astype(float).tolist()
    dist = score_distribution(scores)
    print("Score distribution:")
    print_distribution(dist)

    human = rng.integers(4, 10, size=30).astype(float).tolist()
    llm   = [min(10, h + rng.normal(0.8, 0.6)) for h in human]
    agr = agreement_with_human(llm, human)
    print(f"\nAgreement with human: r={agr['pearson_r']:.3f}  "
          f"MAE={agr['mae']:.3f}  κ={agr['cohens_kappa']:.3f}  "
          f"({agr['interpretation']})")

    rep_scores = [rng.integers(5, 9, size=3).tolist() for _ in range(20)]
    cons = self_consistency(rep_scores)
    print(f"\nSelf-consistency: mean_std={cons['mean_std']:.3f}  "
          f"consistent={cons['consistent_fraction']:.0%}")
