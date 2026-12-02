import pandas as pd
import scanpy as sc
from pathlib import Path
from loguru import logger
from argparse import ArgumentParser
from sklearn.model_selection import StratifiedGroupKFold

from src.config import get_splits_args


def patient_folds(adata, n_splits: int, seed: int, split_column: str) -> pd.DataFrame:
    """Patient-level CV folds balanced on the subtype of the samples (zones): a patient is never split across folds."""
    samples = adata.obs[["patient_id", "target"]].reset_index(drop=True)
    folds = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    samples[split_column] = -1
    for fold, (_, test_idx) in enumerate(folds.split(samples, samples["target"], groups=samples["patient_id"])):
        samples.loc[test_idx, split_column] = fold
    logger.info(f"{samples['patient_id'].nunique()} patients, {len(samples)} samples; samples per fold and subtype:")
    logger.info("\n" + str(pd.crosstab(samples["target"], samples[split_column])))
    return samples.drop_duplicates("patient_id")[["patient_id", split_column]]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--config_path', type=str, required=True, help='Path to splits YAML config file')
    args = get_splits_args(config_path=parser.parse_args().config_path)

    save_path = Path(args.save_path)
    save_path.mkdir(exist_ok=True, parents=True)
    patients = patient_folds(sc.read_h5ad(args.adata_path), args.n_splits, args.seed, args.split_column)
    patients.to_csv(save_path / "patients.csv", index=False)
    logger.info(f"Saved {save_path / 'patients.csv'}")

    if args.zones_csv is not None:
        zones = pd.read_csv(args.zones_csv).drop(columns=args.split_column, errors="ignore")
        zones = zones.merge(patients[["patient_id", args.split_column]], on="patient_id", how="inner")
        zones.to_csv(save_path / "zones.csv", index=False)
        logger.info(f"Saved {save_path / 'zones.csv'} ({len(zones)} zones with a fold)")
