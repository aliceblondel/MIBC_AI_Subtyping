import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder

from src.gexpred.he_dataset import LocalizedEmbeddingLayer

class HETileDataset(Dataset):
    def __init__(
            self, 
            df, 
            emb_folder: str | Path, 
            id_col: str = "slide_id", 
            target_col: str = "target", 
            encode_label=True,
            max_tiles = None,
            localized = 0,
            tile_size = None,
        ):
        
        self.df = df
        self.id_col = id_col
        self.target_col = target_col
        self.encode_label = encode_label
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.df["target"]) 

        self.emb_folder = Path(emb_folder)
        self.max_tiles = max_tiles
        self.default_tile_size = tile_size
        self.localized = localized
        if localized > 0:
            print(f"Using localized embeddings (sigma={localized} tuiles)")
            self.localized_layer = LocalizedEmbeddingLayer(sigma=localized)
        self.he_embs, self.labels, self.ids = self._build_he_emb()

    def _build_he_emb(self,):
        he_embs, labels, ids = [], [], []
        for id, id_df in self.df.groupby(self.id_col):
            try:
                label = id_df["target"].values[0]
                emb = np.load(self.emb_folder / "tiles" / f"{id}.npy")
                if self.localized > 0:
                    emb = self._localize(id, id_df, emb)
                if self.max_tiles is not None and emb.shape[0] > self.max_tiles:
                    if label=="MIBC" or label=="Tumor":
                        indices = np.random.choice(emb.shape[0], self.max_tiles, replace=False)
                        emb = emb[indices]
                he_embs.append(emb)
                labels.extend([label]*len(emb))
                ids.extend([id]*len(emb))
            except Exception as e:
                print(f"/!\ problem id {id}: {e}")

        he_embs = np.concatenate(he_embs, axis=0)
        labels = np.array(labels)
        ids = np.array(ids)

        return he_embs, labels, ids
    
    def _get_tile_size(self, id, id_df):
        """Pas de la grille en pixels niveau 0 (pas la taille de tuile lue)."""
        if self.default_tile_size is not None:
            return self.default_tile_size
        ts_col = next((c for c in ("tile_size_mag0", "tile_size") if c in id_df.columns), None)
        if ts_col is None:
            raise ValueError(f"tile_size introuvable pour {id}: ajoute une colonne tile_size_mag0 ou passe --tile_size")
        return int(id_df[ts_col].values[0])

    def _localize(self, id, id_df, emb):
        xy = np.load(self.emb_folder / "xy" / f"{id}.npy")
        tile_xy = xy / self._get_tile_size(id, id_df)
        emb = self.localized_layer(torch.from_numpy(emb).float(), tile_xy)
        return emb.cpu().numpy()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        
        id = self.ids[idx]
        label = self.labels[idx]
        he_emb = torch.from_numpy(self.he_embs[idx]).float()

        if self.target_col is not None:
            if self.encode_label:
                label = self.label_encoder.transform([label])
                label = torch.tensor(label, dtype=torch.long).squeeze() 
        return he_emb, label, id
            