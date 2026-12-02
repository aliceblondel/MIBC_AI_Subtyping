import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def bootstrap_auc(folder, n_boot, seed=0, proba_suffix="proba"):
    """Weighted OvR ROC-AUC on n_boot resamples of folder/test_results.csv; returns (mean, std)."""
    res = pd.read_csv(folder / "test_results.csv")
    proba_cols = sorted(c for c in res.columns if c.endswith(f"_{proba_suffix}"))
    classes = [c[: -len(f"_{proba_suffix}")] for c in proba_cols]
    y = res["target"].values
    proba = res[proba_cols].values
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < len(classes):
            continue
        aucs.append(roc_auc_score(y[idx], proba[idx], average="weighted", multi_class="ovr", labels=classes))
    return np.mean(aucs), np.std(aucs)


def bootstrap_class_aucs(folder, n_boot, seed=0, proba_suffix="proba"):
    """One-vs-rest ROC-AUC per class on n_boot resamples of folder/test_results.csv; returns {class: (mean, std)}."""
    res = pd.read_csv(folder / "test_results.csv")
    proba_cols = sorted(c for c in res.columns if c.endswith(f"_{proba_suffix}"))
    classes = [c[: -len(f"_{proba_suffix}")] for c in proba_cols]
    y = res["target"].values
    proba = res[proba_cols].values
    rng = np.random.default_rng(seed)
    aucs = {c: [] for c in classes}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for j, c in enumerate(classes):
            pos = y[idx] == c
            if pos.any() and not pos.all():
                aucs[c].append(roc_auc_score(pos, proba[idx, j]))
    return {c: (np.mean(v), np.std(v)) for c, v in aucs.items()}
