"""
LLM Judge/Explainer — Score Calibrator

Aligns LLM judge scores to human reference scores using a linear
regression fit. After calibration, judge.score() values have the
same scale and bias as human annotations.

Also measures inter-rater agreement (Cohen's κ, Pearson r,
and mean absolute error) between LLM and human scores.

Use case: validating a new judge model, building trust with
          stakeholders, detecting judge drift after model updates.
"""

import numpy as np
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple


@dataclass
class CalibrationResult:
    slope:         float
    intercept:     float
    pearson_r:     float
    mae:           float           # mean absolute error before calibration
    mae_calibrated: float          # MAE after calibration
    cohens_kappa:  float           # agreement on discretised bins
    n_samples:     int

    def __str__(self) -> str:
        return (
            f"CalibrationResult  n={self.n_samples}  "
            f"slope={self.slope:.3f}  intercept={self.intercept:.3f}  "
            f"r={self.pearson_r:.3f}  MAE={self.mae:.3f}→{self.mae_calibrated:.3f}  "
            f"κ={self.cohens_kappa:.3f}"
        )


class JudgeCalibrator:
    """
    Fits a linear mapping from LLM scores to human scores.

        calibrated_score = slope · raw_score + intercept

    Parameters
    ----------
    n_bins : number of discrete bins for Cohen's κ computation
    """

    def __init__(self, n_bins: int = 3):
        self.n_bins = n_bins
        self._slope:     Optional[float] = None
        self._intercept: Optional[float] = None
        self._result:    Optional[CalibrationResult] = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        llm_scores:   List[float],
        human_scores: List[float],
    ) -> CalibrationResult:
        """
        Parameters
        ----------
        llm_scores   : raw LLM judge scores (e.g. 1–10)
        human_scores : corresponding human annotation scores (same scale)
        """
        x = np.array(llm_scores,   dtype=float)
        y = np.array(human_scores, dtype=float)
        assert len(x) == len(y) >= 2, "Need at least 2 aligned pairs."

        # linear regression via least squares
        A = np.vstack([x, np.ones(len(x))]).T
        self._slope, self._intercept = np.linalg.lstsq(A, y, rcond=None)[0]

        y_cal = self.calibrate(x.tolist())

        # metrics
        pearson_r     = float(np.corrcoef(x, y)[0, 1])
        mae           = float(np.mean(np.abs(x - y)))
        mae_calibrated = float(np.mean(np.abs(np.array(y_cal) - y)))

        # Cohen's κ on discretised bins
        edges = np.linspace(min(y.min(), x.min()),
                            max(y.max(), x.max()) + 1e-9, self.n_bins + 1)
        x_bins = np.digitize(x, edges[1:-1])
        y_bins = np.digitize(y, edges[1:-1])
        cohens_kappa = self._cohens_kappa(x_bins, y_bins, self.n_bins)

        self._result = CalibrationResult(
            slope=float(self._slope),
            intercept=float(self._intercept),
            pearson_r=pearson_r,
            mae=mae,
            mae_calibrated=mae_calibrated,
            cohens_kappa=cohens_kappa,
            n_samples=len(x),
        )
        return self._result

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------

    def calibrate(self, scores: List[float]) -> List[float]:
        """Apply the fitted linear transform to a list of raw scores."""
        if self._slope is None:
            raise RuntimeError("Call fit() before calibrate().")
        return [
            float(self._slope * s + self._intercept)
            for s in scores
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cohens_kappa(rater1: np.ndarray, rater2: np.ndarray, k: int) -> float:
        """Compute Cohen's κ for two integer-rated arrays with k categories."""
        n = len(rater1)
        # observed agreement
        p_o = float(np.sum(rater1 == rater2)) / n
        # expected agreement under independence
        p_e = sum(
            (np.sum(rater1 == c) / n) * (np.sum(rater2 == c) / n)
            for c in range(k)
        )
        if p_e >= 1.0:
            return 1.0
        return float((p_o - p_e) / (1.0 - p_e))

    def report(self) -> str:
        if self._result is None:
            return "Not yet fitted."
        return str(self._result)


# ------------------------------------------------------------------
# Consistency checker (no human labels needed)
# ------------------------------------------------------------------

class ConsistencyChecker:
    """
    Measures how consistent a judge is with itself by re-running the
    same inputs multiple times and measuring score variance.

    Parameters
    ----------
    judge_fn : callable(task, response) → numeric score
    n_runs   : how many times to repeat each sample
    """

    def __init__(self, judge_fn: Callable, n_runs: int = 3):
        self.judge_fn = judge_fn
        self.n_runs   = n_runs

    def check(
        self,
        samples: List[Tuple[str, str]],
    ) -> dict:
        """
        Parameters
        ----------
        samples : list of (task, response) pairs

        Returns
        -------
        dict with mean_std, max_std, consistent_fraction (std < 1.0)
        """
        stds = []
        for task, response in samples:
            scores = [self.judge_fn(task, response) for _ in range(self.n_runs)]
            stds.append(float(np.std(scores)))

        stds = np.array(stds)
        return {
            "mean_std":             float(stds.mean()),
            "max_std":              float(stds.max()),
            "consistent_fraction":  float((stds < 1.0).mean()),
            "n_samples":            len(samples),
            "n_runs_each":          self.n_runs,
        }


# ------------------------------------------------------------------
# Smoke-test (no API calls needed)
# ------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    # Simulate LLM scores that are slightly biased high vs human
    human = rng.integers(3, 10, size=40).astype(float)
    llm   = np.clip(human + rng.normal(1.2, 0.8, size=40), 1, 10)

    cal = JudgeCalibrator(n_bins=3)
    result = cal.fit(llm.tolist(), human.tolist())
    print(result)
    print(f"\nExample calibration:")
    raw = [5.0, 7.0, 9.0]
    cal_scores = cal.calibrate(raw)
    for r, c in zip(raw, cal_scores):
        print(f"  raw={r:.1f}  →  calibrated={c:.2f}")
