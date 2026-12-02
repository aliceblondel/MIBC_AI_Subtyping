import torch
import numpy as np
import lightning as L
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, balanced_accuracy_score, roc_auc_score
)

from src.gexpred.mil import LinearBatchNorm


class TileClassifier(L.LightningModule):
    """
    Tile-level classifier for MIBC / NMIBC / Non-Tumor prediction.
    """
    def __init__(
            self,
            feature_depth: int,
            num_classes: int,
            dropout: float = 0.1,
            classifier_hidden_dims: list[int] = [128],
            lr: float = 1e-4,
            weight_decay: float = 1e-3,
            class_weights: torch.Tensor | None = None,
        ):
        super(TileClassifier, self).__init__()

        self.dropout = dropout
        self.feature_depth = feature_depth
        self.classifier_hidden_dims = classifier_hidden_dims
        self.num_classes = num_classes
        self.classifier = self._build_classifier()

        self.lr = lr
        self.weight_decay = weight_decay
        self.class_weights = class_weights

    def _build_classifier(self) -> nn.ModuleDict:
        classifier = []
        prev_dim = int(self.feature_depth)
        for hidden_dim in self.classifier_hidden_dims:
            classifier.append(
                LinearBatchNorm(prev_dim, hidden_dim, self.dropout, True))
            prev_dim = hidden_dim
        classifier.append(nn.Linear(self.classifier_hidden_dims[-1], self.num_classes))
        return nn.ModuleDict({"mlp": nn.Sequential(*classifier)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier["mlp"](x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        inputs, labels, _ = batch
        logits = self.forward(inputs)
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(labels.device)
        loss = F.cross_entropy(logits, labels, weight=self.class_weights)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        inputs, labels, _ = batch
        logits = self.forward(inputs)
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(labels.device)
        loss = F.cross_entropy(logits, labels, weight=self.class_weights)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def test_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        inputs, labels, ids = batch
        logits = self.forward(inputs)
        proba = F.softmax(logits, dim=1)

        self.test_ids.extend(ids)
        self.test_probas.append(np.array(proba.cpu()))
        self.test_preds.extend(np.array(logits.cpu().argmax(dim=1)))
        self.test_labels.extend(np.array(labels.cpu()))

        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(labels.device)
        loss = F.cross_entropy(logits, labels, weight=self.class_weights)
        self.log("test_loss", loss, prog_bar=True)

        return loss

    def on_test_epoch_start(self) -> None:
        self.test_labels = []
        self.test_preds = []
        self.test_probas = []
        self.test_ids = []

    def on_test_epoch_end(self) -> None:

        preds = np.array(self.test_preds)
        labels = np.array(self.test_labels)
        y_proba = np.concatenate(self.test_probas, axis=0)

        self.test_outputs = {
            "ids": self.test_ids,
            "label": labels,
            "pred": preds,
            "proba": y_proba,
        }
        acc = accuracy_score(labels, preds)
        ba = balanced_accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="weighted")
        precision = precision_score(labels, preds, average="weighted", zero_division=0)
        recall = recall_score(labels, preds, average="weighted", zero_division=0)
        roc_auc = roc_auc_score(labels, y_proba, average="weighted", multi_class="ovr")
        self.metrics = {
            "final_test_accuracy": acc,
            "final_test_ba": ba,
            "final_test_f1": f1,
            "final_test_precision": precision,
            "final_test_recall": recall,
            "final_test_roc_auc": roc_auc,
        }
        self.log_dict(self.metrics, prog_bar=True)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        return optimizer
