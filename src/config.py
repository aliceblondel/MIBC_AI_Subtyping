import argparse
import yaml
from argparse import Namespace

def load_yaml_config(config_path: str) -> list[str]:
    """Load a YAML file and convert it into arguments for argparse."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    if 'DATA_FOLDER' in config:
        DATA_FOLDER = config.get("DATA_FOLDER", ".")
        for key, value in config.items():
            if isinstance(value, str):
                config[key] = value.replace("__DATA_FOLDER__", DATA_FOLDER)
        del config['DATA_FOLDER']


    # Convert the arguments into a list for argparse
    arg_list = []
    for key, value in config.items():
        if value is None:  # null in the YAML: keep the argparse default
            continue
        if isinstance(value, list):  # For multi-value arguments
            arg_list.append(f"--{key}")
            arg_list.extend(map(str, value))
        else:
            arg_list.append(f"--{key}")
            arg_list.append(str(value))

    return arg_list

def save_args(args: Namespace, save_path: str) -> None:
    """Serialize a Namespace to a YAML file."""
    with open(save_path, "w") as f:
        yaml.dump(vars(args), f, default_flow_style=False)


def get_model_args(config_path: str | None = None) -> Namespace:
    """Load only the model architecture parameters from a YAML file."""
    parser = argparse.ArgumentParser(add_help=False)

    # Dimensions
    parser.add_argument("--feature_depth", type=int, default=1536)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--num_genes", type=int, default=848)
    parser.add_argument("--ensembl_gene_ids", type=str, nargs='+', default=None)
    parser.add_argument("--hgnc_symbols", type=str, nargs='+', default=None)

    # Predictor
    parser.add_argument("--predictor_hidden_dims", type=int, nargs='+', default=[512, 512])
    parser.add_argument("--classifier_hidden_dims", type=int, nargs='+', default=[256])
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--num_heads", type=int, default=1)
    parser.add_argument("--atn_dim", type=int, default=256)
    parser.add_argument("--classif_on_gene_exp", type=int, default=0)

    # Aggregator
    parser.add_argument("--pooling_fct", type=str, default="mean")
    parser.add_argument("--instance_based", type=int, default=0)

    # Encoder
    parser.add_argument("--encoder_type", type=str, default="identity")
    parser.add_argument("--nb_tiles", type=int, default=200)
    parser.add_argument("--encoder_num_heads", type=int, default=4)
    parser.add_argument("--encoder_num_layers", type=int, default=1)
    parser.add_argument("--encoder_ff_dim", type=int, default=2048)
    parser.add_argument("--encoder_dropout", type=float, default=0.3)

    arg_list = load_yaml_config(config_path) if config_path else []
    return parser.parse_known_args(arg_list)[0]

def get_mibc_model_args(config_path: str | None = None) -> Namespace:
    """Load only the model architecture parameters from a YAML file."""
    parser = argparse.ArgumentParser(add_help=False)

    # Dimensions
    parser.add_argument("--feature_depth", type=int, default=1536)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--classifier_hidden_dims", type=int, nargs='+', default=[256])

    arg_list = load_yaml_config(config_path) if config_path else []
    return parser.parse_known_args(arg_list)[0]

def get_predict_args(arg_list: list[str] | None = None, config_path: str | None = None) -> Namespace:
    """Parse arguments for the prediction pipeline (slide-level inference)."""
    parser = argparse.ArgumentParser(description="Arguments for slide-level evaluation")

    parser.add_argument("--patient_id_col", type=str, required=True)
    parser.add_argument("--slide_id_col", type=str, required=True)
    parser.add_argument("--aggregate_by_patient", type=int, required=True)
    parser.add_argument("--csv_path", type=str, required=True)
    parser.add_argument("--emb_folder", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--compute_metrics", type=int, default=0)
    parser.add_argument("--adata_gt_path", type=str, default=None)
    parser.add_argument("--use_mibc_detect", type=int, default=1)
    parser.add_argument("--use_learnt_classifier", type=int, default=1)
    parser.add_argument("--use_tiles", type=int, default=0)
    parser.add_argument("--n_bootstrap", type=int, default=0)

    if config_path:
        arg_list = load_yaml_config(config_path)

    return parser.parse_args(arg_list)


def get_encode_args(arg_list: list[str] | None = None, config_path: str | None = None) -> Namespace:
    """Parse arguments for the tile encoding pipeline (H-Optimus-1)."""
    parser = argparse.ArgumentParser(description='Encode WSI tiles with H-optimus-1')

    parser.add_argument('--encode_by', type=str, default='slide_id')
    parser.add_argument('--slide_id_col', type=str, default='slide_id')
    parser.add_argument('--patient_id_col', type=str, default='patient_id')
    parser.add_argument('--csv_path', type=str, required=True)
    parser.add_argument('--emb_folder', type=str, required=True)
    parser.add_argument('--slide_folder', type=str, required=True)
    parser.add_argument('--annotation_folder', type=str, default=None)
    parser.add_argument('--segmentation_folder', type=str, default=None)
    parser.add_argument('--final_tile_size', type=int, default=224)
    parser.add_argument('--magnification_tile', type=float, default=20)
    parser.add_argument('--save_images', type=int, default=0)
    parser.add_argument('--mask_tolerance', type=float, default=0.9)
    parser.add_argument('--hes2he', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=128)

    if config_path:
        arg_list = load_yaml_config(config_path)

    return parser.parse_args(arg_list)


def get_maps_args(arg_list: list[str] | None = None, config_path: str | None = None) -> Namespace:
    """Handle arguments coming either from a list (arg_list) or from a YAML file (config_path)."""
    parser = argparse.ArgumentParser(description="Arguments for generating maps")

    # Paths
    parser.add_argument("--slide_csv", type=str, required=True)
    parser.add_argument("--slide_emb_folder", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    # Columns
    parser.add_argument("--patient_id_col", type=str, required=True)
    parser.add_argument("--slide_id_col", type=str, required=True)
    # Flags
    parser.add_argument("--use_learnt_classifier", type=int, default=1)
    parser.add_argument("--display_gene_exp", type=str, nargs='+', default=None)
    parser.add_argument("--figure_sigma", type=float, default=0)
    parser.add_argument("--figure_border_radius", type=int, default=0)
    parser.add_argument("--model_folder", type=str, default=None)        # save_cv_maps: MIBC-Subtyping training folder
    parser.add_argument("--mibc_model_folder", type=str, default=None)   # save_cv_maps: MIBC-Detect training folder


    # Load arguments from a YAML file if specified
    if config_path:
        arg_list = load_yaml_config(config_path)

    return parser.parse_args(arg_list)



def get_risk_args(arg_list: list[str] | None = None, config_path: str | None = None) -> Namespace:
    """Arguments for the ST-Surv risk prediction (from a list or a YAML file)."""
    parser = argparse.ArgumentParser(description="Arguments for ST-Surv risk prediction")

    parser.add_argument("--slide_csv", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--patient_id_col", type=str, required=True)
    parser.add_argument("--slide_id_col", type=str, required=True)
    parser.add_argument("--model_folder", type=str, default=None)   # locally trained ST-Surv models (default: Hub)

    if config_path:
        arg_list = load_yaml_config(config_path)

    return parser.parse_args(arg_list)


def get_train_args(arg_list: list[str] | None = None, config_path: str | None = None) -> Namespace:
    """Arguments of the training scripts (cv.py for MIBC-Subtyping, tile_classifier/cv.py for MIBC-Detect)."""
    parser = argparse.ArgumentParser(description="Arguments for training")

    # Paths
    parser.add_argument("--csv_path", type=str, required=True)
    parser.add_argument("--emb_folder", type=str, required=True)
    parser.add_argument("--savepath", type=str, required=True)
    parser.add_argument("--label_names", type=str, nargs='+', required=True)
    parser.add_argument("--split_column", type=str, default="test_10_folds")
    parser.add_argument("--adata_path", type=str, default=None)   # cv.py: bulk expression

    # Training
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--gene_exp_loss_factor", type=float, default=0.2)   # cv.py
    parser.add_argument("--classif_loss_factor", type=float, default=1)      # cv.py
    parser.add_argument("--reweight_classes", type=float, default=1)         # tile_classifier/cv.py
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--n_reps", type=int, default=3)
    parser.add_argument("--val_perc", type=float, default=0.2)

    # Dataset
    parser.add_argument("--max_tiles", type=int, default=None)    # tile_classifier/cv.py
    parser.add_argument("--localized", type=float, default=0)     # tile_classifier/cv.py
    parser.add_argument("--tile_size", type=int, default=None)    # tile_classifier/cv.py

    # Model - Predictor
    parser.add_argument("--predictor_hidden_dims", type=int, nargs='+', default=[512, 512])
    parser.add_argument("--classifier_hidden_dims", type=int, nargs='+', default=[256])
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--num_heads", type=int, default=1)
    parser.add_argument("--atn_dim", type=int, default=256)
    parser.add_argument("--classif_on_gene_exp", type=int, default=0)

    # Model - Aggregator
    parser.add_argument("--pooling_fct", type=str, default="mean")
    parser.add_argument("--instance_based", type=int, default=0)

    # Model - Encoder
    parser.add_argument("--encoder_type", type=str, default="identity")
    parser.add_argument("--nb_tiles", type=int, default=200)
    parser.add_argument("--encoder_num_heads", type=int, default=4)
    parser.add_argument("--encoder_num_layers", type=int, default=1)
    parser.add_argument("--encoder_ff_dim", type=int, default=2048)
    parser.add_argument("--encoder_dropout", type=float, default=0.3)

    # Metrics
    parser.add_argument("--alpha_corr", type=float, default=0.05)
    parser.add_argument("--compute_classif_metrics", type=int, default=1)

    if config_path:
        arg_list = load_yaml_config(config_path)

    return parser.parse_args(arg_list)


def get_splits_args(arg_list: list[str] | None = None, config_path: str | None = None) -> Namespace:
    """Arguments of make_splits.py (patient-level CV folds)."""
    parser = argparse.ArgumentParser(description="Arguments for the CV splits")

    parser.add_argument("--adata_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--zones_csv", type=str, default=None)
    parser.add_argument("--n_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split_column", type=str, default="test_10_folds")

    if config_path:
        arg_list = load_yaml_config(config_path)

    return parser.parse_args(arg_list)


def get_stsurv_args(arg_list: list[str] | None = None, config_path: str | None = None) -> Namespace:
    """Arguments of the ST-Surv scripts (cv.py, nested_cv.py)."""
    parser = argparse.ArgumentParser(description="Arguments for ST-Surv")

    # Inputs: maps of save_maps / save_cv_maps, read into memory
    parser.add_argument("--slide_csv", type=str, required=True)
    parser.add_argument("--maps_folder", type=str, required=True)   # folder of <slide>_predictions.csv / .h5ad
    parser.add_argument("--patient_id_col", type=str, default="patient_id")
    parser.add_argument("--slide_id_col", type=str, default="slide_id")
    parser.add_argument("--csv_path", type=str, default=None)       # cv: patient_id, split_column, time_col, event_col
    parser.add_argument("--savepath", type=str, default=None)
    parser.add_argument("--nested_folder", type=str, default=None)  # nested CV: maps of nested_cv.py (cv.py then reads them instead of maps_folder)
    parser.add_argument("--train_config", type=str, default=None)   # nested_cv: GexPred training config (configs/training/subtyping.yaml)
    parser.add_argument("--slide_emb_folder", type=str, default=None)  # nested_cv: embeddings of the slides (tiles/<slide>.npy)
    parser.add_argument("--n_inner", type=int, default=5)           # nested_cv: GexPred inner folds
    parser.add_argument("--seed", type=int, default=0)              # nested_cv: seed of the inner folds
    parser.add_argument("--split_column", type=str, default="fold")
    parser.add_argument("--time_col", type=str, default="time")
    parser.add_argument("--event_col", type=str, default="event")   # 1 = event, 0 = censored

    # Model
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--channels", type=int, nargs='+', default=[32, 64, 64, 64])
    parser.add_argument("--d_norm_proj", type=int, default=16)
    parser.add_argument("--norm_clip", type=float, default=6.0)

    # Training
    parser.add_argument("--n_seeds", type=int, default=3)
    parser.add_argument("--n_bootstrap", type=int, default=1000)    # resamples of the patients for the C-index (0 = none)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--max_epochs", type=int, default=30)
    parser.add_argument("--group", type=int, default=16)             # patients per optimiser step
    parser.add_argument("--n_bins", type=int, default=6)
    parser.add_argument("--bin_eps", type=float, default=1e-6)
    parser.add_argument("--loss_alpha", type=float, default=0.0)
    parser.add_argument("--loss_eps", type=float, default=1e-7)

    if config_path:
        arg_list = load_yaml_config(config_path)

    return parser.parse_args(arg_list)


def get_survival_splits_args(arg_list: list[str] | None = None, config_path: str | None = None) -> Namespace:
    """Arguments of st_surv/make_splits.py (survival folds balanced on subtype, event time and censoring)."""
    parser = argparse.ArgumentParser(description="Arguments for the survival CV splits")

    parser.add_argument("--csv_path", type=str, required=True)      # patient_id, time_cols, event_cols, subtype_col
    parser.add_argument("--save_path", type=str, required=True)     # same csv + split_column: csv_path of the ST-Surv configs
    parser.add_argument("--time_cols", type=str, nargs='+', default=["time"])    # one or several endpoints (e.g. PFS_TIME OS_TIME)
    parser.add_argument("--event_cols", type=str, nargs='+', default=["event"])  # their events: 1 = event, 0 = censored
    parser.add_argument("--subtype_col", type=str, default="subtype")
    parser.add_argument("--split_column", type=str, default="fold")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--n_tries", type=int, default=20000)       # seeds of StratifiedKFold tried, the most balanced is kept

    if config_path:
        arg_list = load_yaml_config(config_path)

    return parser.parse_args(arg_list)
