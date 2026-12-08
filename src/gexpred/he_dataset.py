import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import scipy.sparse as sp
from scipy.ndimage import binary_fill_holes, convolve

import torch.nn as nn
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors


class HEDataset(Dataset):
    def __init__(self,
            df: pd.DataFrame,
            emb_folder: str | Path,
            patient_id_col: str = "patient_id",
            slide_id_col: str = "slide_id",
            aggregate_by_patient: bool = True,
            sigma: float = 0,
            border_radius: int = 0,
            include_info: bool = False,
            tile_size: int = None,
        ):
        """Dataset wrapping pre-computed H&E tile embeddings.

        Args:
            df: Metadata DataFrame containing at least patient_id_col and slide_id_col columns.
            emb_folder: Root folder with 'tiles/' and 'xy/' sub-directories of .npy files.
            patient_id_col: Column name for patient identifiers.
            slide_id_col: Column name for slide identifiers.
            aggregate_by_patient: If True, concatenate all slides for a patient into one item.
            sigma: Gaussian smoothing of tile embeddings, in tile units (0 = off).
            border_radius: Erode the tissue contour by this many tiles (0 = off).
            include_info: If True, load slide width/height metadata into the info dict.
            tile_size: Tile size (pixels); defaults to the slide's tile_size_mag0 (needs include_info).
        """
        assert patient_id_col in df.columns, f"patient_id_col '{patient_id_col}' not found in df"
        assert slide_id_col in df.columns, f"slide_id_col '{slide_id_col}' not found in df"

        self.df = df
        self.patient_id_col = patient_id_col
        self.slide_id_col = slide_id_col
        self.aggregate_by_patient = aggregate_by_patient
        self.emb_folder = Path(emb_folder)
        self.info, self.ids = self._build_he_emb(include_info=include_info)

        self.sigma = sigma
        self.border_radius = border_radius
        self.tile_size = tile_size

    def _build_he_emb(self, include_info: bool = False) -> tuple[dict, list]:
        """Index available embeddings and build the patient→slides mapping.

        Returns:
            Tuple of (info dict keyed by id, ordered list of ids).
        """
        info = {}
        self._patient_slides = {}

        if self.aggregate_by_patient:
            all_patient_ids = self.df[self.patient_id_col].unique()
            ids = []
            for patient_id in tqdm(all_patient_ids):
                patient_df = self.df[self.df[self.patient_id_col] == patient_id]
                slide_ids = []
                for slide_id in patient_df[self.slide_id_col].values:
                    if not (self.emb_folder / "tiles" / f"{slide_id}.npy").exists():
                        raise FileNotFoundError(f"Missing embedding file for slide {slide_id}")
                    slide_ids.append(slide_id)
                if slide_ids:
                    self._patient_slides[patient_id] = slide_ids
                    info[patient_id] = {}
                    ids.append(patient_id)
        else:
            ids = []
            for slide_id in tqdm(self.df[self.slide_id_col].values):
                if not (self.emb_folder / "tiles" / f"{slide_id}.npy").exists():
                    raise FileNotFoundError(f"Missing embedding file for slide {slide_id}")
                self._patient_slides[slide_id] = [slide_id]
                info[slide_id] = {}
                if include_info:
                    slide_df = self.df[self.df[self.slide_id_col] == slide_id]
                    info[slide_id]["width"] = slide_df["width"].values[0]
                    info[slide_id]["height"] = slide_df["height"].values[0]
                    info[slide_id]["tile_size_mag0"] = slide_df["tile_size_mag0"].values[0]
                ids.append(slide_id)

        return info, ids

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple:

        id = self.ids[idx]
        slide_ids = self._patient_slides[id]

        slides_emb = [np.load(self.emb_folder / "tiles" / f"{sid}.npy") for sid in slide_ids]
        slides_xy  = [np.load(self.emb_folder / "xy"    / f"{sid}.npy") for sid in slide_ids]
        he_emb_np = np.concatenate(slides_emb, axis=0)
        xy_np     = np.concatenate(slides_xy,  axis=0)

        xy = torch.from_numpy(xy_np).float()
        he_emb = torch.from_numpy(he_emb_np).float()
        info = self.info[id]

        if self.sigma > 0 or self.border_radius > 0:
            tile_size = info["tile_size_mag0"] if self.tile_size is None else self.tile_size
            tile_xy = xy_np / tile_size
            if self.border_radius > 0:
                mask = interior_tile_mask(tile_xy, radius=self.border_radius)
                xy, he_emb, tile_xy = xy[mask], he_emb[mask], tile_xy[mask]
            if self.sigma > 0:
                he_emb = LocalizedEmbeddingLayer(sigma=self.sigma)(he_emb, tile_xy)

        return he_emb, xy, id, info
    

class LocalizedEmbeddingLayer(nn.Module):
    """Gaussian smoothing of embeddings over spatial neighbours: H_localized = W @ H.

    Coordinates are in tile units (xy / tile_size); sigma is in tile units too.
    """
    def __init__(self, sigma: float = 0.5, n_sigma: float = 3):
        """
        Args:
            sigma: standard deviation of the Gaussian kernel, in tile units.
            n_sigma: neighbour search radius, as a multiple of sigma.
        """
        super().__init__()
        self.sigma = sigma
        self.n_sigma = n_sigma

    def create_weight_matrix(self, xy: np.ndarray) -> torch.Tensor:
        """Sparse row-normalised Gaussian weight matrix W for coordinates xy (N, 2) in tile units."""
        N = xy.shape[0]
        radius = np.ceil(self.n_sigma * self.sigma)

        nbrs = NearestNeighbors(radius=radius, algorithm='auto').fit(xy)
        distances, indices = nbrs.radius_neighbors(xy)

        row_list, col_list, data_list = [], [], []
        for i, (inds, dists) in enumerate(zip(indices, distances)):
            if len(inds) == 0:
                continue
            w = np.exp(- (dists ** 2) / (2 * self.sigma ** 2))
            w /= w.sum()
            row_list.extend([i] * len(inds))
            col_list.extend(inds)
            data_list.extend(w)

        W_scipy = sp.coo_matrix((data_list, (row_list, col_list)), shape=(N, N))
        indices_torch = torch.from_numpy(np.vstack([W_scipy.row, W_scipy.col])).long()
        values_torch = torch.tensor(W_scipy.data, dtype=torch.float32)
        W = torch.sparse_coo_tensor(indices_torch, values_torch, (N, N))

        if torch.cuda.is_available():
            W = W.cuda()
        return W

    def forward(self, H: torch.Tensor, xy: np.ndarray) -> torch.Tensor:
        """H: (N, d) embeddings; xy: (N, 2) coordinates in tile units. Returns (N, d)."""
        W = self.create_weight_matrix(xy)
        if W.device != H.device:
            W = W.to(H.device)
        return torch.sparse.mm(W, H)


def interior_tile_mask(xy: np.ndarray, radius: int = 1) -> np.ndarray:
    """Erode the outer contour of each tissue fragment by `radius` tiles (holes filled first).

    xy: (N, 2) tile coordinates in tile units. Returns a boolean mask of the kept tiles.
    """
    xy = np.asarray(xy)
    x_idx = np.round(xy[:, 0] - xy[:, 0].min()).astype(int)
    y_idx = np.round(xy[:, 1] - xy[:, 1].min()).astype(int)

    occupancy = np.zeros((x_idx.max() + 1, y_idx.max() + 1), dtype=int)
    occupancy[x_idx, y_idx] = 1
    solid = binary_fill_holes(occupancy).astype(int)

    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    kernel = (xx ** 2 + yy ** 2 <= radius ** 2).astype(int)
    neighbor_count = convolve(solid, kernel, mode="constant", cval=0)

    interior = neighbor_count == kernel.sum()
    return interior[x_idx, y_idx]
