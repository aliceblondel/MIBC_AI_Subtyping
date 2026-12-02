import numpy as np
import pandas as pd
import scanpy as sc
import torch
import yaml
from pathlib import Path
from tqdm import tqdm
from loguru import logger
from argparse import ArgumentParser, Namespace

from src.model.mibc_model import get_device
from src.model.stsurv import STSurv, download_stsurv
from src.config import get_risk_args, save_args

GRID_TOL = 1e-6


def slide_grid(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(gx, gy) tile-grid indices of a slide's tiles; asserts the tiles lie on one regular grid."""
    xs = np.unique(table["x"])
    ys = np.unique(table["y"])
    step = min(np.diff(xs).min(), np.diff(ys).min())
    gx = (table["x"] - xs.min()) / step
    gy = (table["y"] - ys.min()) / step
    assert np.abs(gx - gx.round()).max() < GRID_TOL and np.abs(gy - gy.round()).max() < GRID_TOL, "tiles not on a grid"
    assert not table.duplicated(["x", "y"]).any(), "two tiles at the same position"
    return gx.round().astype(np.int16).to_numpy(), gy.round().astype(np.int16).to_numpy()


def load_slide(
        pred_dir: Path, 
        slide_id: str, 
        device: str
    )-> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Predicted genes (float16, as at training) and grid coordinates of a slide's tiles, from save_maps outputs."""
    table = pd.read_csv(pred_dir / f"{slide_id}_predictions.csv").sort_values("tile_id")
    adata = sc.read_h5ad(pred_dir / f"{slide_id}_predicted_expression.h5ad")
    order = np.argsort(adata.obs["tile_id"].to_numpy().astype(int))
    genes = torch.from_numpy(np.asarray(adata.X)[order].astype(np.float16))
    gx, gy = slide_grid(table)
    return genes.to(device), torch.from_numpy(gx).to(device), torch.from_numpy(gy).to(device)


def load_models(device: str) -> tuple[dict[str, STSurv], float]:
    """The STSurv models (name f<fold>_s<seed>) and the frozen VESPER risk cut."""
    model_paths, config_path = download_stsurv()
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    models = {}
    for path in model_paths:
        model = STSurv(
            d_genes=cfg["d_genes"], d_norm_proj=cfg["d_norm_proj"], norm_clip=cfg["norm_clip"],
            channels=cfg["channels"], hidden=cfg["hidden"], n_bins=cfg["n_bins"], dropout=cfg["dropout"],
        )
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[Path(path).stem] = model.eval().to(device)
    return models, float(cfg["risk_cut"])


def predict_risk(args_risk: Namespace) -> None:
    """Patient risk from the per-tile predicted gene maps.

    Writes `save_path/risk/groups.csv` (patient_id, risk, risk2_frozen =
    High / Low at the frozen VESPER cut) and `models_risk.csv` (risk of each model).
    """
    save_path = Path(args_risk.save_path)
    pred_dir = save_path / "maps" / "predictions"
    out_dir = save_path / "risk"
    out_dir.mkdir(exist_ok=True, parents=True)

    slide_df = pd.read_csv(args_risk.slide_csv).sort_values(args_risk.slide_id_col)
    device = get_device()
    models, risk_cut = load_models(device)
    logger.info(f"Loaded {len(models)} STSurv models, frozen cut = {risk_cut:.4f}")

    rows = {}
    patient_slides = slide_df.groupby(args_risk.patient_id_col)[args_risk.slide_id_col]
    for patient_id, slide_ids in tqdm(patient_slides, total=patient_slides.ngroups):
        slides = [load_slide(pred_dir, slide_id, device) for slide_id in slide_ids]
        with torch.no_grad():
            rows[patient_id] = {name: model.risk(slides) for name, model in models.items()}

    models_risk = pd.DataFrame(rows).T.rename_axis("patient_id")
    models_risk.to_csv(out_dir / "models_risk.csv")
    groups = pd.DataFrame({"patient_id": models_risk.index, "risk": models_risk.mean(axis=1).to_numpy()})
    groups["risk2_frozen"] = np.where(groups["risk"] > risk_cut, "High", "Low")
    groups.to_csv(out_dir / "groups.csv", index=False)
    logger.info(f"Saved risk of {len(groups)} patients to {out_dir}")


if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument('--config_path', type=str, required=True, help='Path to risk YAML config file')
    args_risk = get_risk_args(config_path=parser.parse_args().config_path)
    Path(args_risk.save_path).mkdir(exist_ok=True, parents=True)
    save_args(args_risk, Path(args_risk.save_path) / "risk_config.yaml")
    predict_risk(args_risk)
