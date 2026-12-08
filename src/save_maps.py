import anndata
import cv2
import numpy as np
import pandas as pd
import scanpy as sc
import torch

anndata.settings.allow_write_nullable_strings = True
from tqdm import tqdm
from pathlib import Path
from loguru import logger
from argparse import Namespace
from torch.utils.data import DataLoader

from src.model import MIBCModel
from src.gexpred.he_dataset import HEDataset
from src.config import get_maps_args, save_args
from src.utils.spatialization import display_heatmap, display_map


def resolve_gene_indices(display_gene_exp: list[str] | None, model: MIBCModel) -> list[int] | None:
    """
    Resolve which gene indices to display from the display_gene_exp config value.

    Accepted values (from YAML):
      - None                    → no individual gene maps
      - ['none'] / ['0']        → no individual gene maps
      - ['all'] / ['1']         → all genes
      - ['TP53', 'FGFR3', ...]  → specific genes (HGNC symbols or Ensembl IDs)

    Genes are validated against model.hgnc_symbols and model.ensembl_gene_ids.
    Unrecognised genes are skipped with a warning.
    Returns a list of integer indices, or None if nothing to display.
    """
    if display_gene_exp is None:
        return None
    if len(display_gene_exp) == 1 and display_gene_exp[0].lower() in ('0', 'none', 'false'):
        return None
    ensembl_ids = list(model.ensembl_gene_ids)
    hgnc_syms = list(model.hgnc_symbols)
    if len(display_gene_exp) == 1 and display_gene_exp[0].lower() in ('all', '1', 'true'):
        return list(range(len(ensembl_ids)))
    indices = []
    for gene in display_gene_exp:
        if gene in ensembl_ids:
            indices.append(ensembl_ids.index(gene))
        elif gene in hgnc_syms:
            indices.append(hgnc_syms.index(gene))
        else:
            logger.warning(f"Gene '{gene}' not found in model genes (HGNC or Ensembl), skipping.")
    return indices if indices else None


def build_tile_df(
    xy: np.ndarray, pred: pd.Series, y_proba: np.ndarray | None,
    mibc_probas: np.ndarray, label_names: list[str],
) -> pd.DataFrame:
    """Per-tile table: tile_id, x, y, pred, proba_<subtype>..., proba_MIBC/NMIBC/NT."""
    df = pd.DataFrame({"tile_id": range(len(xy)), "x": xy[:, 0], "y": xy[:, 1], "pred": pred.values})
    if y_proba is not None:
        for i, label in enumerate(sorted(label_names)):
            df[f"proba_{label}"] = y_proba.numpy()[:, i]
    mibc_probas = mibc_probas.detach().cpu().numpy()
    for i, name in enumerate(["MIBC", "NMIBC", "NT"]):
        df[f"proba_{name}"] = mibc_probas[:, i]
    return df


def make_dataset(slide_df: pd.DataFrame, args_maps: Namespace, sigma: float, border_radius: int) -> HEDataset:
    """Slide-level dataset of the tile embeddings, optionally smoothed (sigma) and border-eroded."""
    return HEDataset(
        slide_df,
        patient_id_col=args_maps.patient_id_col,
        slide_id_col=args_maps.slide_id_col,
        aggregate_by_patient=False,
        emb_folder=args_maps.slide_emb_folder,
        sigma=sigma,
        border_radius=border_radius,
        include_info=True,
    )


def make_loaders(slide_df: pd.DataFrame, args_maps: Namespace) -> tuple[DataLoader, DataLoader | None]:
    """Loader of the raw embeddings (predictions) and, if figure_sigma / figure_border_radius are set, the smoothed."""
    dataset = make_dataset(slide_df, args_maps, sigma=0, border_radius=0)
    logger.info(f"Dataset loaded: {len(dataset)} slides")
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    if args_maps.figure_sigma == 0 and args_maps.figure_border_radius == 0:
        return dataloader, None
    figure_dataset = make_dataset(slide_df, args_maps, args_maps.figure_sigma, args_maps.figure_border_radius)
    logger.info(f"Figures: sigma={args_maps.figure_sigma}, border_radius={args_maps.figure_border_radius}")
    return dataloader, DataLoader(figure_dataset, batch_size=1, shuffle=False)


def predict_slide(model: MIBCModel, he_emb: torch.Tensor, xy: np.ndarray) -> tuple[np.ndarray, pd.Series, pd.DataFrame]:
    """Per-tile prediction of a slide: (gene_exp, pred labels, per-tile table)."""
    gene_exp, classif_pred, y_proba, mibc_probas = model.tile_predict(he_emb)
    df_results = build_tile_df(xy, classif_pred, y_proba, mibc_probas, model.label_names)
    return gene_exp.numpy(), classif_pred, df_results


def run_maps_for_dataset(
    model: MIBCModel, dataloader: DataLoader, figure_loader: DataLoader | None,
    args_maps: Namespace, savepred_path: Path, savefigure_path: Path,
) -> None:
    """Per-slide predictions (raw embeddings) and figures (figure_loader embeddings if given, else raw)."""
    gene_indices = resolve_gene_indices(args_maps.display_gene_exp, model)
    figure_iter = iter(figure_loader) if figure_loader is not None else None
    for he_emb, xy, slide_id, info in tqdm(dataloader):

        slide_id = slide_id[0]
        he_emb, xy = he_emb.to(model.device), xy[0].cpu().numpy()

        # Get thumbnail
        thumbnail_path = Path(args_maps.slide_emb_folder) / "thumbnails" / f"{slide_id}.png"
        thumbnail = cv2.imread(str(thumbnail_path))
        thumbnail = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB)

        gene_exp, classif_pred, df_results = predict_slide(model, he_emb, xy)

        # Save Predictions (raw)
        df_results.to_csv(savepred_path / f"{slide_id}_predictions.csv", index=False)
        adata_pred = sc.AnnData(
            X=gene_exp,
            obs=pd.DataFrame(index=pd.RangeIndex(gene_exp.shape[0]).astype(str)),
            var=pd.DataFrame(
                {"hgnc_symbol": model.hgnc_symbols},
                index=model.ensembl_gene_ids,
            ),
        )
        adata_pred.obs = df_results.set_axis(df_results.index.astype(str))
        saveadata_path = savepred_path / f"{slide_id}_predicted_expression.h5ad"
        adata_pred.write(saveadata_path)
        logger.info(f"Predicted expression saved to {saveadata_path}")

        # Predictions used by the figures (smoothed / eroded, or the raw ones)
        df_figure = df_results
        if figure_iter is not None:
            fig_he_emb, fig_xy, fig_slide_id, _ = next(figure_iter)
            assert fig_slide_id[0] == slide_id
            fig_he_emb, fig_xy = fig_he_emb.to(model.device), fig_xy[0].cpu().numpy()
            gene_exp, classif_pred, df_figure = predict_slide(model, fig_he_emb, fig_xy)
            xy = fig_xy

        # Save Maps
        tile_size = info["tile_size_mag0"]
        display_heatmap(
            thumbnail, info, xy, gene_exp.sum(axis=1),
            gene_name="ALL", tile_size=tile_size,
            path=savefigure_path / f"{slide_id}_gene_expression.png"
        )
        if gene_indices is not None:
            slidefigure_path = savefigure_path / f"{slide_id}_gene_expression"
            slidefigure_path.mkdir(exist_ok=True)
            for gene_idx in gene_indices:
                gene_name = adata_pred.var.iloc[gene_idx]["hgnc_symbol"]
                display_heatmap(
                    thumbnail, info, xy, gene_exp[:, gene_idx],
                    gene_name=gene_name, tile_size=tile_size,
                    path=slidefigure_path / f"{gene_name}.png"
                )

        # Classification map
        display_map(
            thumbnail, info, xy, list(classif_pred), tile_size=tile_size,
            path=savefigure_path / f"{slide_id}_classification.png"
        )

        # MIBC-Detect map: MIBC / NMIBC / Non-Tumor tiles
        mibc_labels = np.array(["MIBC", "NMIBC", "Non-Tumor"])[
            df_figure[["proba_MIBC", "proba_NMIBC", "proba_NT"]].to_numpy().argmax(1)
        ]
        display_map(
            thumbnail, info, xy, list(mibc_labels), tile_size=tile_size,
            path=savefigure_path / f"{slide_id}_mibc.png"
        )


def save_maps(args_maps: Namespace) -> None:
    """Generate and save tile-level classification and gene-expression maps for each slide.

    For each slide in the CSV, runs per-tile inference with MIBCModel (Hub ensemble), saves:
    - `<slide_id>_predictions.csv` (tile_id, x, y, pred, subtype and MIBC/NMIBC/NT probas)
      and `<slide_id>_predicted_expression.h5ad` (same table in obs) per slide, always on the raw embeddings,
    - a summed gene-expression heatmap overlaid on the WSI thumbnail,
    - individual gene heatmaps (if display_gene_exp is set),
    - a classification colour map overlaid on the WSI thumbnail.
    The figures use embeddings smoothed (figure_sigma) and border-eroded (figure_border_radius) if set.

    Args:
        args_maps: Parsed namespace from get_maps_args().
    """
    # Save paths
    savemaps_path = Path(args_maps.save_path) / "maps"
    savepred_path = savemaps_path / "predictions"
    savepred_path.mkdir(exist_ok=True, parents=True)
    savefigure_path = savemaps_path / "figures"
    savefigure_path.mkdir(exist_ok=True, parents=True)

    # Get Data: raw embeddings for the predictions, smoothed / eroded ones (optional) for the figures
    slide_df = pd.read_csv(args_maps.slide_csv)
    dataloader, figure_loader = make_loaders(slide_df, args_maps)

    model = MIBCModel(use_learnt_classifier=args_maps.use_learnt_classifier)

    logger.info("Running inference...")
    run_maps_for_dataset(model, dataloader, figure_loader, args_maps, savepred_path, savefigure_path)


if __name__ == "__main__":

    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument('--config_path', type=str, required=True,
                        help='Path to maps YAML config file')
    config_path = parser.parse_args().config_path

    args_maps = get_maps_args(config_path=config_path)
    Path(args_maps.save_path).mkdir(exist_ok=True, parents=True)
    save_args(args_maps, Path(args_maps.save_path) / "maps_config.yaml")
    save_maps(args_maps)
