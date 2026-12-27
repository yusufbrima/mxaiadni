import os
from pathlib import Path


NUMERIC_PREDICTORS = [
    # --- Demographics ---
    "AGE",  # age at visit (OASIS3_demographics / age at visit)
    "PTEDUCAT",  # years of education (OASIS3_demographics: EDUC)
    # --- Baseline global cognition ---
    "MMSE_bl",  # Mini-Mental State Exam total, nearest visit <=365d
    # (OASIS3_UDSb4_cdr.csv: MMSE)
    # --- Genetics ---
    "APOE4",  # APOE e4 allele count, 0/1/2 (OASIS3_demographics: APOE)
    # --- Baseline executive function / processing speed ---
    "DIGITSCOR_bl",  # Digit Symbol Substitution, nearest visit <=365d
    # (OASIS3_UDSc1: digsym)
    "TRABSCOR_bl",  # Trail Making Test B, nearest visit <=365d
    # (OASIS3_UDSc1: tmb)
]

CATEGORICAL_PREDICTORS = [
    "Sex",  # OASIS3_demographics: GENDER, mapped 1->Male, 2->Female
    # PTETHCAT, PTRACCAT, PTMARRY dropped: PTMARRY unavailable in OASIS3;
    # ethnicity/race left out of the modeling set for now (still computed
    # upstream in the harmonization script if needed later)
]

TARGET = "Group"  # CN / MCI / AD, derived from OASIS3_UDSd1_diagnoses.csv
# via map_oasis_diagnosis(); equivalent to ADNI's DX_bl

SCRIPT_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = str(SCRIPT_DIR.parent)
BASE_DIR = os.environ.get("ADNI_DATA_DIR", str(Path.home() / "Data" / "ADNI_Data"))
DATA_DIR = Path(BASE_DIR).expanduser()
RESULTS_DIR = SCRIPT_DIR / "results"
FIGURS_DIR = SCRIPT_DIR / "figures"
METADATA_DIR = SCRIPT_DIR / "metadata"
RAW_NIFTI_DIR = Path(os.environ.get("ADNI_RAW_DIR", Path.home() / "Data" / "ADNI")).expanduser()

EXPERIMENTS = {
    0: None,  # Multiclass (default)
    1: ["CN", "AD"],
    2: ["CN", "MCI"],
    3: ["MCI", "AD"],
}

DATA_SPLITS = [0.8, 0.1, 0.1]
