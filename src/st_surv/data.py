import numpy as np
import pandas as pd
import scanpy as sc
import torch
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset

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


def load_slide_maps(pred_dir: Path, slide_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predicted genes (float16, as at training) and grid coordinates of a slide's tiles, from save_maps outputs."""
    table = pd.read_csv(pred_dir / f"{slide_id}_predictions.csv").sort_values("tile_id")
    adata = sc.read_h5ad(pred_dir / f"{slide_id}_predicted_expression.h5ad")
    order = np.argsort(adata.obs["tile_id"].to_numpy().astype(int))
    genes = np.asarray(adata.X)[order].astype(np.float16)
    gx, gy = slide_grid(table)
    return genes, gx, gy


def load_patients(maps_folder: str | Path, slide_df: pd.DataFrame, patient_id_col: str, slide_id_col: str) -> dict[str, list]:
    """All the patients in memory: patient_id -> its slides (sorted by slide id) as a list of (genes, gx, gy) tensors."""
    slides_by_patient = {}
    patient_slides = slide_df.sort_values(slide_id_col).groupby(patient_id_col)[slide_id_col]
    for patient_id, slide_ids in tqdm(patient_slides, total=patient_slides.ngroups, desc="Loading maps"):
        slides = []
        for slide_id in slide_ids:
            genes, gx, gy = load_slide_maps(Path(maps_folder), slide_id)
            slides.append((torch.from_numpy(genes), torch.from_numpy(gx), torch.from_numpy(gy)))
        slides_by_patient[patient_id] = slides
    return slides_by_patient


class BagDataset(Dataset):
    """One patient per item: its slides, a list of (genes, gx, gy). With labels, also the survival time bin and the censoring flag (1 = censored)."""

    def __init__(self, patients: list[str], slides_by_patient: dict[str, list], bins=None, censored=None):
        self.patients = list(patients)
        self.slides_by_patient = slides_by_patient
        self.bins, self.censored = bins, censored

    def __len__(self) -> int:
        return len(self.patients)

    def __getitem__(self, i: int) -> tuple:
        slides = self.slides_by_patient[self.patients[i]]
        if self.bins is None:
            return slides
        return slides, int(self.bins[i]), int(self.censored[i])
