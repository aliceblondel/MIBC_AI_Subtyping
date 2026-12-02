import numpy as np
import pandas as pd
import torch
import yaml
from pathlib import Path
from argparse import ArgumentParser, Namespace
from lightning import Trainer
from loguru import logger
from torch.utils.data import DataLoader

from src.config import get_stsurv_args, save_args
from src.st_surv.data import BagDataset, load_patients
from src.st_surv.loss import fit_bins, to_bin
from src.st_surv.metrics import bootstrap_cindex, cindex
from src.st_surv.model import GridCNN, STSurv


def train_fold(args: Namespace, df: pd.DataFrame, slides_by_patient: dict, patient_means: pd.DataFrame, fold: int, seed: int) -> pd.DataFrame:
    """Trains one GridCNN on the patients outside `fold`, saves savepath/f<fold>_s<seed>.pt, returns the risk of the held-out patients."""
    torch.manual_seed(1000 * seed + fold)
    train_df = df[df[args.split_column] != fold]
    test_df = df[df[args.split_column] == fold]
    logger.info(f"f{fold} s{seed}: train {len(train_df)} test {len(test_df)}")

    # Time bins fitted on the train fold only
    time, event = train_df[args.time_col].to_numpy(), train_df[args.event_col].to_numpy().astype(int)
    edges = fit_bins(time, event, args.n_bins, args.bin_eps)
    bins, censored = to_bin(time, edges), 1 - event

    # z-score statistics of the train fold
    train_means = patient_means.loc[train_df["patient_id"]].to_numpy()
    norm_std = train_means.std(axis=0, ddof=1)
    norm_std[norm_std == 0] = 1.0

    model = GridCNN(
        d_genes=train_means.shape[1], d_norm_proj=args.d_norm_proj, norm_clip=args.norm_clip,
        channels=args.channels, hidden=args.hidden, n_bins=args.n_bins, dropout=args.dropout,
    )
    model.norm_mean.copy_(torch.from_numpy(train_means.mean(axis=0)))
    model.norm_std.copy_(torch.from_numpy(norm_std))
    pl_model = STSurv(model, args.lr, args.weight_decay, args.loss_alpha, args.loss_eps)

    train_set = BagDataset(train_df["patient_id"].tolist(), slides_by_patient, bins, censored)
    train_loader = DataLoader(train_set, batch_size=None, shuffle=True)
    trainer = Trainer(
        max_epochs=args.max_epochs, accumulate_grad_batches=args.group, logger=False,
        enable_checkpointing=False, accelerator="auto", devices=1,
    )
    trainer.fit(pl_model, train_loader)
    torch.save(model.state_dict(), Path(args.savepath) / f"f{fold}_s{seed}.pt")

    device = next(model.parameters()).device
    model.eval()
    test_set = BagDataset(test_df["patient_id"].tolist(), slides_by_patient)
    with torch.no_grad():
        risks = [model.risk([(g.to(device), x.to(device), y.to(device)) for g, x, y in slides]) for slides in test_set]
    return pd.DataFrame({"patient_id": test_df["patient_id"].values, "risk": risks, "fold": fold, "seed": seed})


def aggregate(args: Namespace, df: pd.DataFrame, oof: pd.DataFrame, d_genes: int) -> None:
    """C-index of the held-out risks (per seed and of the seed-averaged risk), with its bootstrap, and config.yaml of the trained
    models, with the frozen cut = median of the seed-averaged held-out risks (High / Low risk groups of predict_risk).

    cindex uses the rank of the risk within its fold (the fold models have their own risk scale), cindex_pooled the raw risk."""
    outcomes = df.set_index("patient_id")[[args.time_col, args.event_col]]
    oof["rank"] = oof.groupby(["seed", "fold"])["risk"].rank(pct=True)
    groups = {seed: seed_oof.set_index("patient_id") for seed, seed_oof in oof.groupby("seed")}
    groups["mean_risk"] = oof.groupby("patient_id")[["risk", "rank"]].mean()

    rows = []
    for name, group in groups.items():
        data = outcomes.loc[group.index]
        time, event = data[args.time_col].to_numpy(), data[args.event_col].to_numpy()
        row = {"seed": name, "cindex": cindex(time, group["rank"].to_numpy(), event),
               "cindex_pooled": cindex(time, group["risk"].to_numpy(), event)}
        if args.n_bootstrap > 0:
            row["cindex_boot_mean"], row["cindex_boot_std"] = bootstrap_cindex(time, group["rank"].to_numpy(), event, args.n_bootstrap)
        rows.append(row)
    cindex_df = pd.DataFrame(rows)
    cindex_df.to_csv(Path(args.savepath) / "cv_cindex.csv", index=False)
    logger.info("C-index:\n" + cindex_df.round(3).to_string(index=False))
    mean_risk = groups["mean_risk"]["risk"]

    config = dict(
        d_genes=d_genes,
        d_norm_proj=args.d_norm_proj, norm_clip=args.norm_clip, channels=args.channels, hidden=args.hidden,
        n_bins=args.n_bins, dropout=args.dropout, risk_cut=float(mean_risk.median()),
    )
    with open(Path(args.savepath) / "config.yaml", "w") as f:
        yaml.safe_dump(config, f)


def load_inputs(args: Namespace, maps_folder: str) -> tuple[dict, pd.DataFrame]:
    """All the patients of the survival csv in memory, and the mean predicted genes of each (statistics of the z-score)."""
    slides_by_patient = load_patients(maps_folder, pd.read_csv(args.slide_csv), args.patient_id_col, args.slide_id_col)
    means = {patient: torch.cat([genes.float() for genes, _, _ in slides]).mean(dim=0).numpy() for patient, slides in slides_by_patient.items()}
    return slides_by_patient, pd.DataFrame(means).T


def cross_validation(args: Namespace) -> None:
    """n_seeds GridCNN per fold, each trained on the other folds: savepath/f<fold>_s<seed>.pt, held-out risks, C-index, config.yaml."""
    savepath = Path(args.savepath)
    savepath.mkdir(exist_ok=True, parents=True)
    save_args(args, savepath / "train_config.yaml")

    df = pd.read_csv(args.csv_path).dropna(subset=[args.time_col, args.event_col])
    if args.nested_folder is None:
        slides_by_patient, patient_means = load_inputs(args, args.maps_folder)
        df = df[df["patient_id"].isin(slides_by_patient)]

    oof = []
    for fold in sorted(df[args.split_column].unique()):
        if args.nested_folder is not None:   # the nested maps depend on the outer fold
            slides_by_patient, patient_means = load_inputs(args, Path(args.nested_folder) / f"f{fold}" / "predictions")
        for seed in range(args.n_seeds):
            oof.append(train_fold(args, df, slides_by_patient, patient_means, int(fold), seed))
    oof = pd.concat(oof)
    oof.to_csv(savepath / "oof_risk.csv", index=False)
    aggregate(args, df, oof, patient_means.shape[1])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--config_path', type=str, required=True, help='Path to ST-Surv YAML config file')
    cross_validation(get_stsurv_args(config_path=parser.parse_args().config_path))
