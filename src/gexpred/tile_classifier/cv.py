import json
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from argparse import ArgumentParser
from collections import Counter
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from sklearn.utils.class_weight import compute_class_weight

from src.gexpred.tile_classifier.he_tile_dataset import HETileDataset
from src.gexpred.he_dataset import HEDataset
from src.gexpred.tile_classifier.tile_classifier import TileClassifier

from src.gexpred.train import train, eval
from src.gexpred.metrics import classification_metrics
from src.config import get_train_args, save_args


def get_class_weights(dataloader):
    all_labels = []
    for batch in dataloader:
        inputs, labels, _ = batch
        all_labels.extend(labels.numpy())
    all_labels = np.array(all_labels)
    print(f"Computing class weights : {Counter(all_labels)}")
    class_weights = compute_class_weight('balanced', classes=np.unique(all_labels), y=all_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float)
    print(f"Class weights: {class_weights}")
    return class_weights


def predict_zones(pl_model, loader):
    """Zone-level prediction: argmax of the mean tile probabilities of each zone."""
    device = next(pl_model.parameters()).device
    pl_model.eval()
    ids, preds = [], []
    with torch.no_grad():
        for he_emb, _, zone_id, _ in loader:
            proba = pl_model.predict(he_emb[0].to(device)).mean(dim=0)
            ids.append(zone_id[0])
            preds.append(int(proba.argmax()))
    return ids, preds


def cross_validation(args):

    savepath = Path(args.savepath)
    savepath.mkdir(exist_ok=True, parents=True)
    save_args(args, savepath / "config.yaml")

    df = pd.read_csv(args.csv_path)
    n_splits = int(df[args.split_column].nunique())
    print(f"Number of splits: {n_splits}")
    num_classes = len(args.label_names)

    best_model_paths = []
    all_ids, all_labels, all_preds = [], [], []
    all_zone_ids, all_zone_preds = [], []
    for test in range(n_splits):

        # Train-test Split
        train_df = df[df[args.split_column]!=test]
        test_df = df[df[args.split_column]==test]
        print("train_zones = ", len(train_df), ", test_zones : ", len(test_df))

        trainset = HETileDataset(train_df, emb_folder=args.emb_folder, id_col= "zone_id",
            target_col="target", encode_label=True, max_tiles=args.max_tiles,
            localized=args.localized, tile_size=args.tile_size)
        testset = HETileDataset(test_df, emb_folder=args.emb_folder, id_col= "zone_id",
            target_col="target", encode_label=True,
            localized=args.localized, tile_size=args.tile_size)
        zone_testset = HEDataset(
            test_df, 
            emb_folder=args.emb_folder, 
            patient_id_col="zone_id", 
            slide_id_col="zone_id",
            aggregate_by_patient=False, 
            sigma=args.localized, 
            tile_size=args.tile_size
        )
        he_emb, _, _ = trainset[0]
        print("trainset = ", len(trainset), ", testset : ", len(testset))

        # Validation Set
        train_size = int((1-args.val_perc)* len(trainset))
        val_size = len(trainset) - train_size
        train_subset, val_subset = random_split(trainset, [train_size, val_size])
        train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(testset, batch_size=1, shuffle=False)
        zone_test_loader = DataLoader(zone_testset, batch_size=1, shuffle=False)

        # Get Class weights
        if args.reweight_classes:
            class_weights = get_class_weights(train_loader)
        else:
            class_weights = None

        # Training
        best_model_info = []
        for i in range(args.n_reps):
            print(f"Training model {i+1}/{args.n_reps}...")
            filename = f"best_model_run_{i}"

            pl_model = TileClassifier(
                feature_depth = he_emb.shape[0],
                num_classes = num_classes,
                dropout = args.dropout,
                classifier_hidden_dims = args.classifier_hidden_dims,
                lr = args.lr,
                weight_decay = args.weight_decay,
                class_weights = class_weights,
            )

            best_model_path, best_val_loss = train(
                pl_model, train_loader, val_loader,
                savepath = savepath / f"test_{test}",
                filename = filename,
                patience = args.patience,
                epochs = args.epochs,
            )
            best_model_info.append((best_model_path, best_val_loss))

        ### Evaluation

        # Get model
        best_model_info.sort(key=lambda x: x[1])
        best_model_path = best_model_info[0][0]
        best_model_paths.append(best_model_path)
        print(f"✅ Best model selected: {best_model_path}")
        best_pl_model = TileClassifier.load_from_checkpoint(
            best_model_path, weights_only=False, feature_depth=he_emb.shape[0], num_classes=num_classes,
            classifier_hidden_dims = args.classifier_hidden_dims, class_weights = class_weights,
        )

        # Eval on tiles
        ids, labels, preds, proba, metrics = eval(
            best_pl_model, test_loader, savepath = savepath / f"test_{test}_eval")
        all_ids.extend(ids)
        all_labels.extend(labels)
        all_preds.extend(preds)

        # Eval on zones
        zone_ids, zone_preds = predict_zones(best_pl_model, zone_test_loader)
        all_zone_ids.extend(zone_ids)
        all_zone_preds.extend(zone_preds)


    # ___________ Save results ___________
    with open(savepath / "best_model_paths.json", "w") as f:
        json.dump(best_model_paths, f)

    # On tiles
    df_results = pd.DataFrame({
        "target" : testset.label_encoder.inverse_transform(all_labels),
        "pred": testset.label_encoder.inverse_transform(all_preds),
    }, index=all_ids)
    df_results.to_csv(savepath / "test_results.csv")
    classification_metrics(df_results, savepath, args.label_names)

    # On zones
    zone_save_path = savepath / "zone"
    zone_save_path.mkdir(exist_ok=True)
    df_zone_results = pd.DataFrame({
        "target" : df.set_index("zone_id").loc[all_zone_ids, "target"].values,
        "pred": testset.label_encoder.inverse_transform(all_zone_preds),
    }, index=all_zone_ids)
    df_zone_results.to_csv(zone_save_path / "test_zone_results.csv")
    classification_metrics(df_zone_results, zone_save_path, args.label_names)


if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument('--config_path', type=str, required=True, help='Path to training YAML config file')
    cross_validation(get_train_args(config_path=parser.parse_args().config_path))
