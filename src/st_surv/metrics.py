import numpy as np


def cindex(time: np.ndarray, risk: np.ndarray, event: np.ndarray) -> float:
    """Harrell's C-index: among the comparable pairs (the earlier time is an event), fraction where the earlier has the higher risk."""
    time, risk, event = np.asarray(time), np.asarray(risk), np.asarray(event)
    earlier = (time[:, None] < time[None, :]) & (event[:, None] == 1)
    concordant = (risk[:, None] > risk[None, :]) & earlier
    tied = (risk[:, None] == risk[None, :]) & earlier
    return float((concordant.sum() + 0.5 * tied.sum()) / earlier.sum())


def bootstrap_cindex(time: np.ndarray, risk: np.ndarray, event: np.ndarray, n_boot: int, seed: int = 0) -> tuple[float, float]:
    """Mean and std (bootstrap standard error) of the C-index over n_boot resamples of the patients."""
    time, risk, event = np.asarray(time), np.asarray(risk), np.asarray(event)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        rows = rng.integers(0, len(time), len(time))
        if event[rows].sum() == 0:
            continue
        scores.append(cindex(time[rows], risk[rows], event[rows]))
    return float(np.mean(scores)), float(np.std(scores))
