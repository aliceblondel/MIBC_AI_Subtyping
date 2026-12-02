import numpy as np
import torch


def fit_bins(time: np.ndarray, event: np.ndarray, n_bins: int, eps: float) -> np.ndarray:
    """Quantile edges of the uncensored times (train fold only); edges[0]/[-1] widened by eps."""
    uncensored = np.asarray(time)[np.asarray(event) == 1]
    edges = np.quantile(uncensored, np.linspace(0, 1, n_bins + 1))
    edges[0] = np.min(time) - eps
    edges[-1] = np.max(time) + eps
    return edges


def to_bin(time: np.ndarray, edges: np.ndarray) -> np.ndarray:
    bins = np.digitize(time, edges[1:-1], right=False)
    return np.clip(bins, 0, len(edges) - 2)


def nll_loss(
    hazards: torch.Tensor,
    surv: torch.Tensor,
    bin_idx: torch.Tensor,
    censored: torch.Tensor,
    alpha: float,
    eps: float,
) -> torch.Tensor:
    bin_idx = bin_idx.view(-1, 1)
    censored = censored.view(-1, 1).float()
    surv_pad = torch.cat([torch.ones_like(censored), surv], dim=1)
    log_surv_at = torch.log(torch.gather(surv_pad, 1, bin_idx).clamp(min=eps))
    log_haz_at = torch.log(torch.gather(hazards, 1, bin_idx).clamp(min=eps))
    log_surv_next = torch.log(torch.gather(surv_pad, 1, bin_idx + 1).clamp(min=eps))
    uncensored_term = -(1 - censored) * (log_surv_at + log_haz_at)
    censored_term = -censored * log_surv_next
    loss = (1 - alpha) * (censored_term + uncensored_term) + alpha * uncensored_term
    return loss.mean()
