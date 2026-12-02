import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder

from src.gexpred.he_dataset import LocalizedEmbeddingLayer

class BulkDataset(Dataset):
    def __init__(
            self, 
            adata, 
            emb_folder: str | Path, 
            training=False, 
            nb_tiles=200,
            encode_label=True, 
            localized=0, 
            tile_size=None,
        ):

        self.adata = adata
        self.training = training
        self.nb_tiles = nb_tiles
        self.tile_size = tile_size

        # LabelEncoder
        self.encode_label = encode_label
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.adata.obs["target"])  

        # Input embeddings
        self.emb_folder = Path(emb_folder)
        self.he_emb_dict, self.xy_dict, id_without_emb = self._build_he_emb()

        # Output embeddings
        self.adata = self.adata[~self.adata.obs.index.isin(id_without_emb)]
        
        exp_emb = self.adata.X
        exp_emb = exp_emb.toarray() if hasattr(exp_emb, "toarray") else exp_emb
        self.exp_emb = torch.from_numpy(exp_emb).float()
        
        self.localized = localized
        if localized > 0:
            print("Using localized embeddings")
            self.localized_layer = LocalizedEmbeddingLayer(sigma=localized)

    def _build_he_emb(self,):
        he_emb_dict, xy_dict = {}, {}
        id_without_emb = []
        for id in tqdm(self.adata.obs.index):
            try:
                he_emb_dict[id] = np.load(self.emb_folder / "tiles" / f"{id}.npy")
                xy_dict[id] = np.load(self.emb_folder / "xy" / f"{id}.npy")
            except Exception as e:
                print(f"/!\ problem id {id}: {e}")
                id_without_emb.append(id)
        return he_emb_dict, xy_dict, id_without_emb

    def _select_tiles(self, emb):
        if self.training:
            total_tiles = emb.shape[0]
            indices = torch.randint(0, total_tiles, (self.nb_tiles,))
            emb = emb[indices, :]
        return emb
    
    def __len__(self):
        return len(self.adata)

    def __getitem__(self, idx):
        
        slide_id = self.adata.obs.index[idx]

        xy = torch.from_numpy(self.xy_dict[slide_id]).float()
        he_emb = torch.from_numpy(self.he_emb_dict[slide_id]).float()
        if self.localized:
            he_emb = self.localized_layer(he_emb, xy / self.tile_size)
        he_emb = self._select_tiles(he_emb)
        
        exp_emb = self.exp_emb[idx]
        
        label = self.adata.obs["target"].iloc[idx]
        if self.encode_label:
            label = self.label_encoder.transform([label])
            label = torch.tensor(label, dtype=torch.long).squeeze() 

        if self.training:
            return he_emb, exp_emb, label
        
        return he_emb, xy, exp_emb, label, slide_id
