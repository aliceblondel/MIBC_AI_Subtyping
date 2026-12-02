import json
import scanpy as sc
import pandas as pd
from argparse import ArgumentParser, Namespace
from pathlib import Path
from loguru import logger

from src.config import get_maps_args, get_train_args, save_args
from src.model.mibc_model import MIBCModel
from src.save_maps import make_loaders, run_maps_for_dataset


def load_fold_models(model_folder: str, fold: int) -> tuple[str, Namespace]:
    """Checkpoint of the model trained without `fold` and the training args of its folder."""
    with open(Path(model_folder) / "best_model_paths.json") as f:
        best_model_paths = json.load(f)
    return best_model_paths[fold], get_train_args(config_path=Path(model_folder) / "config.yaml")


def subtyping_model_args(train_args: Namespace, adata, feature_depth: int) -> Namespace:
    """Architecture args of MIBC-Subtyping models trained with train_args on the bulk `adata`."""
    return Namespace(**{
        **vars(train_args),
        "feature_depth": feature_depth,
        "num_genes": adata.n_vars,
        "num_classes": len(train_args.label_names),
        "ensembl_gene_ids": list(adata.var_names),
        "hgnc_symbols": list(adata.var.get("hgnc_symbol", adata.var_names)),
    })


def save_fold_maps(args_maps: Namespace, fold: int) -> None:
    """Maps of the slides of `fold`, predicted by the models that did not see them."""
    savemaps_path = Path(args_maps.save_path) / "maps"
    savepred_path = savemaps_path / "predictions"
    savepred_path.mkdir(exist_ok=True, parents=True)
    savefigure_path = savemaps_path / "figures"
    savefigure_path.mkdir(exist_ok=True, parents=True)

    subtyping_path, train_args = load_fold_models(args_maps.model_folder, fold)
    detect_path, detect_args = load_fold_models(args_maps.mibc_model_folder, fold)

    slide_df = pd.read_csv(args_maps.slide_csv)
    fold_df = slide_df[slide_df[train_args.split_column] == fold]
    dataloader, figure_loader = make_loaders(fold_df, args_maps)
    feature_depth = dataloader.dataset[0][0].shape[-1]

    adata = sc.read_h5ad(train_args.adata_path)
    subtyping_args = subtyping_model_args(train_args, adata, feature_depth)
    mibc_args = Namespace(
        feature_depth=feature_depth, num_classes=len(detect_args.label_names),
        classifier_hidden_dims=detect_args.classifier_hidden_dims,
    )
    model = MIBCModel(
        use_learnt_classifier=args_maps.use_learnt_classifier,
        subtyping=([subtyping_path], subtyping_args), detect=([detect_path], mibc_args),
        label_names=train_args.label_names,
    )
    run_maps_for_dataset(model, dataloader, figure_loader, args_maps, savepred_path, savefigure_path)


def save_cv_maps(args_maps: Namespace) -> None:
    """Out-of-fold maps of the training cohort: each slide is predicted by the models of its own fold only."""
    save_path = Path(args_maps.save_path)
    save_path.mkdir(exist_ok=True, parents=True)
    save_args(args_maps, save_path / "maps_config.yaml")

    _, train_args = load_fold_models(args_maps.model_folder, 0)
    slide_df = pd.read_csv(args_maps.slide_csv)
    folds = sorted(slide_df[train_args.split_column].unique())
    logger.info(f"Number of folds: {len(folds)}")
    for fold in folds:
        save_fold_maps(args_maps, int(fold))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--config_path', type=str, required=True, help='Path to maps YAML config file')
    save_cv_maps(get_maps_args(config_path=parser.parse_args().config_path))
