import json
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from pathlib import Path
from argparse import ArgumentParser, Namespace
from tqdm import tqdm

from src.config import get_stsurv_args, get_train_args
from src.gexpred.cv import fit_split
from src.gexpred.evaluation.save_maps_cv import subtyping_model_args
from src.gexpred.make_splits import patient_folds
from src.model.mibc_model import MIBCModel

INNER_COLUMN = "inner_fold"


def outer_patients(args: Namespace, fold: int) -> tuple[list[str], list[str]]:
    """(train patients, held-out patients) of an outer fold (the folds of the survival csv)."""
    df = pd.read_csv(args.csv_path)
    return (
        df.loc[df[args.split_column] != fold, "patient_id"].tolist(),
        df.loc[df[args.split_column] == fold, "patient_id"].tolist(),
    )


def train_inner(args: Namespace, fold: int, inner_fold: int) -> None:
    """Stage 1: one MIBC-Subtyping model, trained on the outer-train patients minus the patients of `inner_fold`.

    Inner folds are patient-level and balanced on the subtypes (make_splits). Saves nested_folder/f<fold>/i<inner_fold>/.
    """
    train_args = get_train_args(config_path=args.train_config)
    adata = sc.read_h5ad(train_args.adata_path)
    train_patients, _ = outer_patients(args, fold)
    inner = patient_folds(adata[adata.obs["patient_id"].isin(train_patients)], args.n_inner, args.seed, INNER_COLUMN)
    root = Path(args.nested_folder) / f"f{fold}"
    savepath = root / f"i{inner_fold}"
    savepath.mkdir(exist_ok=True, parents=True)
    inner.to_csv(root / "inner_folds.csv", index=False)

    train_args.split_column, train_args.savepath = INNER_COLUMN, str(savepath)
    best_model_path, *_ = fit_split(train_args, inner, adata, inner_fold, savepath)
    with open(savepath / "best_model_paths.json", "w") as f:
        json.dump([best_model_path], f)


def save_slide_genes(args: Namespace, model: MIBCModel, slide_id: str, out_dir: Path) -> None:
    """Per-tile genes of a slide (zero outside the MIBC tiles of the CV maps) in the format of save_maps."""
    table = pd.read_csv(Path(args.maps_folder) / f"{slide_id}_predictions.csv")
    tiles = np.load(Path(args.slide_emb_folder) / "tiles" / f"{slide_id}.npy")
    gene_exp, _, _ = model.tile_molecular_subtypes(torch.from_numpy(tiles).float().unsqueeze(0).to(model.device))
    gene_exp = np.array(gene_exp)
    is_mibc = table["proba_MIBC"] >= table[["proba_NMIBC", "proba_NT"]].max(axis=1)
    gene_exp[~is_mibc.to_numpy()] = 0

    positions = table[["tile_id", "x", "y"]]
    positions.to_csv(out_dir / f"{slide_id}_predictions.csv", index=False)
    obs = positions.copy()
    obs.index = obs.index.astype(str)
    var = pd.DataFrame({"hgnc_symbol": model.hgnc_symbols}, index=model.ensembl_gene_ids)
    sc.AnnData(X=gene_exp, obs=obs, var=var).write(out_dir / f"{slide_id}_predicted_expression.h5ad")


def save_nested_maps(args: Namespace, fold: int) -> None:
    """Stage 2: maps of every slide for outer fold `fold`, in nested_folder/f<fold>/predictions/.

    Outer-train patients: predicted by the inner model that did not see them. Held-out patients: by the mean of the inner models.
    """
    train_args = get_train_args(config_path=args.train_config)
    adata = sc.read_h5ad(train_args.adata_path)
    slide_df = pd.read_csv(args.slide_csv)
    feature_depth = np.load(Path(args.slide_emb_folder) / "tiles" / f"{slide_df[args.slide_id_col].iloc[0]}.npy", mmap_mode="r").shape[1]
    model_args = subtyping_model_args(train_args, adata, feature_depth)

    root = Path(args.nested_folder) / f"f{fold}"
    out_dir = root / "predictions"
    out_dir.mkdir(exist_ok=True, parents=True)
    inner = pd.read_csv(root / "inner_folds.csv")
    ckpts = [json.load(open(root / f"i{i}" / "best_model_paths.json"))[0] for i in range(args.n_inner)]
    _, test_patients = outer_patients(args, fold)

    groups = [(inner.loc[inner[INNER_COLUMN] == i, "patient_id"], [ckpts[i]]) for i in range(args.n_inner)]
    groups.append((pd.Series(test_patients), ckpts))
    for patients, group_ckpts in groups:
        model = MIBCModel(subtyping=(group_ckpts, model_args), label_names=train_args.label_names)   # MIBC-Detect models unused here
        for slide_id in tqdm(slide_df.loc[slide_df[args.patient_id_col].isin(patients), args.slide_id_col]):
            save_slide_genes(args, model, slide_id, out_dir)


if __name__ == "__main__":
    parser = ArgumentParser(description="Nested CV, stage 1: train the inner models; stage 2: save the maps; then run cv.py with nested_folder")
    parser.add_argument('--config_path', type=str, required=True, help='Path to ST-Surv YAML config file')
    parser.add_argument('--stage', type=str, required=True, choices=["train", "maps"])
    parser.add_argument('--fold', type=int, default=None, help='Outer fold (default: all)')
    parser.add_argument('--inner_fold', type=int, default=None, help='train: inner fold (default: all)')
    cli = parser.parse_args()
    args = get_stsurv_args(config_path=cli.config_path)

    n_outer = pd.read_csv(args.csv_path)[args.split_column].nunique()
    for fold in [cli.fold] if cli.fold is not None else range(n_outer):
        if cli.stage == "maps":
            save_nested_maps(args, fold)
            continue
        for inner_fold in [cli.inner_fold] if cli.inner_fold is not None else range(args.n_inner):
            train_inner(args, fold, inner_fold)
