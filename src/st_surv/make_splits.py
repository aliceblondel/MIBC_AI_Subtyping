import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
from argparse import ArgumentParser, Namespace
from sklearn.model_selection import StratifiedKFold

from src.config import get_survival_splits_args


def event_category(df: pd.DataFrame, time_col: str, event_col: str) -> pd.Series:
    """censored, or the tertile of the event times the patient's event falls in: early / mid / late."""
    event = df[event_col].astype(int)
    tertiles = np.quantile(df.loc[event == 1, time_col], [1 / 3, 2 / 3])
    tertile = 1 + (df[time_col] > tertiles[0]).astype(int) + (df[time_col] > tertiles[1]).astype(int)
    names = {0: "censored", 1: "early", 2: "mid", 3: "late"}
    return pd.Series(np.where(event == 0, 0, tertile), index=df.index).map(names)


def imbalance(features: np.ndarray, test_sets: list[np.ndarray]) -> float:
    """Sum over folds and features of (observed - expected)^2 / expected (expected from the overall frequency)."""
    frequency = features.mean(axis=0)
    total = 0.0
    for test in test_sets:
        expected = len(test) * frequency
        total += (((features[test].sum(axis=0) - expected) ** 2) / np.maximum(expected, 1e-9)).sum()
    return total


def balanced_folds(df: pd.DataFrame, args: Namespace) -> pd.Series:
    """Patient-level folds: StratifiedKFold on the events (1 / 0 of every endpoint) over n_tries seeds.

    Keeps the seed that best balances the subtype, the event times (tertiles) and the censoring across the folds.
    """
    endpoints = list(zip(args.time_cols, args.event_cols))
    features = [pd.get_dummies(df[args.subtype_col])]
    features += [pd.get_dummies(event_category(df, time_col, event_col)) for time_col, event_col in endpoints]
    features = pd.concat(features, axis=1).astype(float).to_numpy()
    strata = np.zeros(len(df), dtype=int)
    for _, event_col in endpoints:
        strata = strata * 2 + df[event_col].astype(int).to_numpy()

    scores, best_score, best_tests = [], np.inf, None
    for seed in range(args.n_tries):
        folds = StratifiedKFold(args.n_splits, shuffle=True, random_state=seed)
        tests = [test for _, test in folds.split(np.zeros(len(df)), strata)]
        scores.append(imbalance(features, tests))
        if scores[-1] < best_score:
            best_score, best_tests, best_seed = scores[-1], tests, seed
    logger.info(f"imbalance: best {best_score:.1f} (seed {best_seed}), median over seeds {np.median(scores):.1f}")

    fold = pd.Series(-1, index=df.index, name=args.split_column)
    for k, test in enumerate(best_tests):
        fold.iloc[test] = k
    summary = pd.DataFrame({"n": fold.value_counts().sort_index()})
    for time_col, event_col in endpoints:
        events = df[event_col].astype(int) == 1
        summary[f"{event_col} events"] = df[event_col].groupby(fold).sum()
        summary[f"{time_col} median event time"] = df.loc[events, time_col].groupby(fold[events]).median()
    logger.info("per fold:\n" + summary.round(2).to_string())
    logger.info("subtypes per fold:\n" + pd.crosstab(fold, df[args.subtype_col]).to_string())
    return fold


if __name__ == "__main__":
    parser = ArgumentParser(description="Patient-level survival folds balanced on subtype, event time and censoring")
    parser.add_argument('--config_path', type=str, required=True, help='Path to splits YAML config file')
    args = get_survival_splits_args(config_path=parser.parse_args().config_path)

    columns = [*args.time_cols, *args.event_cols, args.subtype_col]
    df = pd.read_csv(args.csv_path).dropna(subset=columns).set_index("patient_id")
    df[args.split_column] = balanced_folds(df, args)
    Path(args.save_path).parent.mkdir(exist_ok=True, parents=True)
    df.reset_index().to_csv(args.save_path, index=False)
    logger.info(f"Saved {args.save_path}")
