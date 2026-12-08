REPO_ID = "aliceblondel/mibc-ai-subtyping"
N_MIBC_FOLDS = 10
N_STSURV_FOLDS = 5
N_STSURV_SEEDS = 3
LABELS = ["Ba.Sq", "LumU", "Stroma.rich", "LumP", "LumNS"]
DISPLAY_NAMES = {"Ba.Sq": "Ba/Sq", "Stroma.rich": "Stroma-rich"}   # labels as written in the paper
COLORS = {
    'Ba.Sq': '#fe4a49', 
    'BaSq': '#fe4a49', 
    'LumU': '#009fb7', 
    'Stroma.rich': '#f9c80e', 
    'Stroma-rich': '#f9c80e', 
    'LumP': '#06d6a0', 
    'LumNS': '#32837d', 
    "NE.like": "purple",
    "NE-like": "purple",
    'Mixed_Ba.Sq': '#8B4513', 
    'Mixed': '#CD853F',
    'MIBC': '#e6007e',
    'Non-Tumor': "#606060",
    'NMIBC': '#909090',
}
RISK_COLORS = {"Low": "#00305d", "High": "#81144e"}   # ST-Surv risk groups
