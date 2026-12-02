import torch
import lightning as L
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from huggingface_hub import hf_hub_download

from src.constants import N_STSURV_FOLDS, N_STSURV_SEEDS, REPO_ID
from src.st_surv.loss import nll_loss



class LinearBlock(nn.Module):
    """Linear -> ReLU -> Dropout."""

    def __init__(self, d_in: int, d_out: int, dropout: float) -> None:
        super().__init__()
        self.linear = nn.Linear(d_in, d_out)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.relu(self.linear(x)))


class MaskedConvBlock(nn.Module):
    """3x3 conv -> GroupNorm -> ReLU, zeroed outside the occupancy mask; stride 2 also max-pools the mask."""

    def __init__(self, d_in: int, d_out: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(d_in, d_out, kernel_size=3, stride=stride, padding=1)
        self.norm = nn.GroupNorm(8, d_out)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(h)
        if self.stride > 1:
            mask = F.max_pool2d(mask, 3, stride=self.stride, padding=1)
        h = F.relu(self.norm(h))
        return h * mask, mask


class GridCNN(nn.Module):
    """Grid CNN on the predicted gene maps (ST-Surv); output = discrete-time hazard logits.

    Genes are z-scored with the train fold's mean/std (buffers saved in the checkpoint) and clipped.
    """

    def __init__(
        self, d_genes: int, d_norm_proj: int, norm_clip: float,
        channels: list[int], hidden: int, n_bins: int, dropout: float,
    ) -> None:
        super().__init__()
        self.norm_clip = norm_clip
        self.d_in = d_norm_proj
        self.register_buffer("norm_mean", torch.zeros(d_genes))
        self.register_buffer("norm_std", torch.ones(d_genes))
        self.norm_encoder = LinearBlock(d_genes, d_norm_proj, dropout)

        blocks = []
        d_block_in = d_norm_proj + 1
        for i, d_block_out in enumerate(channels):
            blocks.append(MaskedConvBlock(d_block_in, d_block_out, 1 if i == 0 else 2))
            d_block_in = d_block_out
        self.blocks = nn.ModuleList(blocks)
        self.rho = LinearBlock(2 * channels[-1], hidden, dropout)
        self.classifier = nn.Linear(hidden, n_bins)

    def forward(self, slides: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        """slides: one (genes (N, G), gx (N,), gy (N,)) per slide of the patient. Returns (1, n_bins) logits."""
        vectors = [self.slide_vector(genes, gx, gy) for genes, gx, gy in slides]
        pooled = torch.cat(vectors).mean(dim=0, keepdim=True)
        return self.classifier(self.rho(pooled))

    def slide_vector(self, genes: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
        """(1, 2 * channels[-1]) slide descriptor: masked mean and max of the last feature map."""
        normed = (genes.float() - self.norm_mean) / self.norm_std
        normed = normed.clamp(-self.norm_clip, self.norm_clip)
        feats = self.norm_encoder(normed)

        gx, gy = gx.long(), gy.long()
        grid = feats.new_zeros(1, self.d_in + 1, int(gx.max()) + 1, int(gy.max()) + 1)
        grid[0, :self.d_in, gx, gy] = feats.t()
        grid[0, self.d_in, gx, gy] = 1.0
        h, mask = grid, grid[:, self.d_in:]
        for block in self.blocks:
            h, mask = block(h, mask)
        mean = h.sum(dim=(2, 3)) / mask.sum(dim=(2, 3))
        peak = h.masked_fill(mask == 0, float("-inf")).amax(dim=(2, 3))
        return torch.cat([mean, peak], dim=1)

    def risk(self, slides: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> float:
        """Patient risk = -(expected survival over the time bins); higher = worse."""
        hazards = torch.sigmoid(self(slides))
        return float(-torch.cumprod(1 - hazards, dim=1).sum())


class STSurv(L.LightningModule):
    """Discrete-time survival training of a GridCNN, one patient per batch (accumulate_grad_batches = patients per step)."""

    def __init__(self, model: GridCNN, lr: float, weight_decay: float, loss_alpha: float, loss_eps: float) -> None:
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.loss_alpha = loss_alpha
        self.loss_eps = loss_eps

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        slides, bin_idx, censored = batch
        hazards = torch.sigmoid(self.model(slides))
        surv = torch.cumprod(1 - hazards, dim=1)
        bin_idx = torch.as_tensor(bin_idx, device=self.device).view(1)
        censored = torch.as_tensor(censored, device=self.device).view(1)
        loss = nll_loss(hazards, surv, bin_idx, censored, self.loss_alpha, self.loss_eps)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=1)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)


def stsurv_files(folder: str | None = None) -> tuple[list[str], str]:
    """Checkpoints (f<fold>_s<seed>.pt) and config.yaml of locally trained models if `folder` is given, else of the Hub."""
    if folder is not None:
        return sorted(str(path) for path in Path(folder).glob("f*_s*.pt")), str(Path(folder) / "config.yaml")
    model_paths = [
        hf_hub_download(repo_id=REPO_ID, filename=f"STSurv_checkpoints/f{fold}_s{seed}.pt")
        for fold in range(N_STSURV_FOLDS) for seed in range(N_STSURV_SEEDS)
    ]
    config_path = hf_hub_download(repo_id=REPO_ID, filename="STSurv_checkpoints/config.yaml")
    return model_paths, config_path
