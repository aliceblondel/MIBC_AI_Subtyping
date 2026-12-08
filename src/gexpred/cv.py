import json
import anndata
import pandas as pd
import scanpy as sc
import numpy as np
from pathlib import Path
from argparse import ArgumentParser
from torch.utils.data import DataLoader
from torch.utils.data import random_split

from src.gexpred.mil import BulkMIL
from src.gexpred.model import LitModel
from src.gexpred.train import train, eval
from src.gexpred.bulk_dataset import BulkDataset
from src.gexpred.metrics import gene_expression_metrics, classification_metrics
from src.config import get_train_args, save_args

# pandas >= 3.0 string columns: anndata refuses to write them unless we opt in.
anndata.settings.allow_write_nullable_strings = True


def fit_split(args, df, adata, test, savepath):
    """Trains `args.n_reps` models on the patients outside split `test` and keeps the best on the validation loss.
    Returns (best_model_path, model, testset, test_loader) with the held-out patients of split `test`."""
    num_classes = len(args.label_names)
    encode_label = args.classif_loss_factor > 0

    test_patients = list(set(df[df[args.split_column]==test].patient_id))
    train_patients = list(set(df.patient_id) - set(test_patients))
    print("train_patients = ", len(train_patients), ", test_patients : ", len(test_patients))

    # Train-test Split
    train_adata = adata[adata.obs.patient_id.isin(train_patients)]
    test_adata = adata[adata.obs.patient_id.isin(test_patients)]
    trainset = BulkDataset(train_adata, emb_folder=args.emb_folder,
        training=True, encode_label=encode_label)
    testset = BulkDataset(test_adata, emb_folder=args.emb_folder,
        training=False, encode_label=encode_label)
    he_emb, exp_emb, _ = trainset[0]
    print("trainset = ", len(trainset), ", testset : ", len(testset))

    # Validation Set
    train_size = int((1-args.val_perc)* len(trainset))
    val_size = len(trainset) - train_size
    train_subset, val_subset = random_split(trainset, [train_size, val_size])
    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(val_subset,   batch_size=args.batch_size, shuffle=False, num_workers=8, pin_memory=True)
    test_loader = DataLoader(testset,     batch_size=1,               shuffle=False, num_workers=8, pin_memory=True)

    # Training
    best_model_info = []
    for i in range(args.n_reps):
        print(f"Training model {i+1}/{args.n_reps}...")
        filename = f"best_model_run_{i}"

        model = BulkMIL(
            feature_depth = he_emb.shape[1],
            num_genes = exp_emb.shape[0],
            num_classes = num_classes,
            # Predictors
            predictor_hidden_dims = args.predictor_hidden_dims,
            classifier_hidden_dims = args.classifier_hidden_dims,
            dropout = args.dropout,
            num_heads = args.num_heads,
            atn_dim = args.atn_dim,
            classif_on_gene_exp = args.classif_on_gene_exp,
            # Aggregator
            pooling_fct = args.pooling_fct,
            instance_based = args.instance_based,
            # Encoder
            encoder_type = args.encoder_type,
            nb_tiles = args.nb_tiles,
            encoder_num_heads=args.encoder_num_heads,
            encoder_num_layers=args.encoder_num_layers,
            encoder_ff_dim=args.encoder_ff_dim,
            encoder_dropout=args.encoder_dropout,
        )
        pl_model = LitModel(
            model,
            ensembl_gene_ids = adata.var_names,
            label_names = args.label_names,
            lr = args.lr,
            weight_decay = args.weight_decay,
            gene_exp_loss_factor = args.gene_exp_loss_factor,
            classif_loss_factor = args.classif_loss_factor,
        )

        best_model_path, best_val_loss = train(
            pl_model, train_loader, val_loader,
            savepath = savepath / f"test_{test}",
            filename = filename,
            patience = args.patience,
            epochs = args.epochs,
        )
        best_model_info.append((best_model_path, best_val_loss))

    best_model_info.sort(key=lambda x: x[1])
    best_model_path = best_model_info[0][0]
    print(f"✅ Best model selected: {best_model_path}")
    return best_model_path, model, testset, test_loader


def train_split(args, df, adata, test, savepath):
    """fit_split, then evaluation of the best model on split `test`. Returns (best_model_path, evaluation outputs)."""
    best_model_path, model, testset, test_loader = fit_split(args, df, adata, test, savepath)
    best_pl_model = LitModel.load_from_checkpoint(
        best_model_path, model=model, ensembl_gene_ids=adata.var_names,
        weights_only=False,
    )
    proba = None
    if best_pl_model.classif_loss_factor>0:
        ids, labels, preds, proba, target_exp, pred_exp, metrics = eval(
        best_pl_model, test_loader, savepath = savepath / f"test_{test}_eval")
    else:
        ids, labels, preds, target_exp, pred_exp, metrics = eval(
            best_pl_model, test_loader, savepath = savepath / f"test_{test}_eval")
    outputs = dict(
        ids=ids, labels=labels, preds=preds, proba=proba, target_exp=target_exp, pred_exp=pred_exp, metrics=metrics,
        label_encoder=testset.label_encoder, classif=best_pl_model.classif_loss_factor>0,
    )
    return best_model_path, outputs


def cross_validation(args):

    savepath = Path(args.savepath)
    savepath.mkdir(exist_ok=True, parents=True)
    save_args(args, savepath / "config.yaml")

    df = pd.read_csv(args.csv_path)
    adata = sc.read_h5ad(args.adata_path)
    n_splits = int(df[args.split_column].nunique())
    print(f"Number of splits: {n_splits}")
    encode_label = args.classif_loss_factor > 0

    best_model_paths = []
    all_ids, all_labels, all_preds, all_target_exp, all_pred_exp, all_probas, all_folds = [], [], [], [], [], [], []
    for test in range(n_splits):
        best_model_path, outputs = train_split(args, df, adata, test, savepath)
        best_model_paths.append(best_model_path)
        all_ids.extend(outputs["ids"])
        all_labels.extend(outputs["labels"])
        all_preds.extend(outputs["preds"])
        all_target_exp.append(outputs["target_exp"])
        all_pred_exp.append(outputs["pred_exp"])
        all_folds.extend([test] * len(outputs["ids"]))
        if outputs["proba"] is not None:
            all_probas.append(outputs["proba"])


    # ___________ Save results ___________
    with open(savepath / "best_model_paths.json", "w") as f:
        json.dump(best_model_paths, f)

    all_target_exp = np.concatenate(all_target_exp, axis=0)
    all_pred_exp = np.concatenate(all_pred_exp, axis=0)
    if outputs["classif"]:
        all_probas = np.concatenate(all_probas, axis=0)

    adata_pred = sc.AnnData(
        X=all_pred_exp,
        obs=pd.DataFrame({"fold": all_folds}, index=all_ids),
        var=adata.var,
        obsm={'target_exp': all_target_exp},
    )
    adata_pred.write(savepath / "predicted_expression.h5ad")

    gene_names = adata.var.get("hgnc_symbol", adata.var_names)
    corr_df = gene_expression_metrics(
        all_target_exp, all_pred_exp, gene_names, adata.var_names, alpha_corr=args.alpha_corr,
    )
    corr_df.to_csv(savepath / "gene_corr.csv", index=False)

    if args.compute_classif_metrics:
        if encode_label:
            all_labels = outputs["label_encoder"].inverse_transform(all_labels)
            all_preds = outputs["label_encoder"].inverse_transform(all_preds)
        df_results = pd.DataFrame({
            "target" : all_labels,
            "pred": all_preds,
            "fold": all_folds,
        }, index=all_ids)
        if outputs["classif"]:
            for i, label in enumerate(sorted(args.label_names)):
                df_results[f'{label}_proba'] = all_probas[:, i]
        df_results.to_csv(savepath / "test_results.csv")
        classification_metrics(df_results, savepath, args.label_names)

        adata_pred.obs = df_results
        adata_pred.obs["correct_prediction"] = adata_pred.obs["pred"] == adata_pred.obs["target"]
        adata_pred.write(savepath / "predicted_expression.h5ad")


if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument('--config_path', type=str, required=True, help='Path to training YAML config file')
    cross_validation(get_train_args(config_path=parser.parse_args().config_path))
