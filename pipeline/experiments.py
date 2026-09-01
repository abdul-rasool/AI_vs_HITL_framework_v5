import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

PROJ_ROOT = Path(__file__).resolve().parent.parent


def _output_dir() -> Path:
    path = Path(os.environ.get("RESULTS_DIR", "results")).expanduser()
    return path if path.is_absolute() else PROJ_ROOT / path


RESULTS_DIR = _output_dir()

if str(PROJ_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / "src"))

import matplotlib
import numpy as np
import pandas as pd
try:
    import torch
except ImportError:  # manifest and metadata tools do not require PyTorch
    torch = None
from sklearn.model_selection import KFold

from config import Config

matplotlib.use("Agg")
SEED = 42
N_SPLITS = 5
THRESHOLDS = [f"0.{i}" for i in range(1, 10)]
COMBINED_HUMANIZED_THRESHOLD = "0.9"

CV_PROTOCOL = (
    "5-fold CV (KFold shuffle=True, random_state=42), "
    "LSTM 50 epochs, batch 16, StandardScaler per fold"
)


@dataclass
class Experiment:
    key: str
    paper_item: str
    description: str
    feature_dir: Callable[[Config], Path]
    out_dir: Callable[[Config], Path]
    legend: bool


EXPERIMENTS: List[Experiment] = [
    Experiment(
        key="ai_facial",
        paper_item="Figure 5a",
        description="AI-only FEFE",
        feature_dir=lambda c: c.AI_FACIAL_FEATURES_DIR,
        out_dir=lambda c: c.RESULTS_DIR / "ai_exps" / "facial_ai_exps",
        legend=False,
    ),
    Experiment(
        key="humanized_facial_09",
        paper_item="Figure 5b",
        description="HITL FEFE at threshold 0.9",
        feature_dir=lambda c: c.HUMANIZED_FACIAL_FEATURES_DIR / "thresholds" / "0.9",
        out_dir=lambda c: c.RESULTS_DIR / "humanized_exps" / "humanized_facial_exps_0.9",
        legend=True,
    ),
    Experiment(
        key="ai_gaze",
        paper_item="Figure 6a",
        description="AI-only EG",
        feature_dir=lambda c: c.AI_GAZE_FEATURES_DIR,
        out_dir=lambda c: c.RESULTS_DIR / "ai_exps" / "gaze_ai_exps",
        legend=False,
    ),
    Experiment(
        key="humanized_gaze",
        paper_item="Figure 6b",
        description="HITL EG",
        feature_dir=lambda c: c.HUMANIZED_GAZE_FEATURES_DIR,
        out_dir=lambda c: c.RESULTS_DIR / "humanized_exps" / "humanized_gaze_exps",
        legend=True,
    ),
    Experiment(
        key="ai_combined",
        paper_item="Figure 7a",
        description="AI-only FEFE + EG",
        feature_dir=lambda c: c.COMBINED_FACIAL_GAZE_AI_DIR,
        out_dir=lambda c: c.RESULTS_DIR / "ai_exps" / "ai_combined_exps",
        legend=False,
    ),
    Experiment(
        key="humanized_combined",
        paper_item="Figure 7b",
        description="HITL FEFE (0.9) + EG",
        feature_dir=lambda c: c.COMBINED_FACIAL_GAZE_HUMANIZED_DIR,
        out_dir=lambda c: c.RESULTS_DIR / "humanized_exps" / "humanized_combined_exps",
        legend=True,
    ),
    Experiment(
        key="pure_human_facial",
        paper_item="Figure S6a",
        description="Pure human FEFE",
        feature_dir=lambda c: c.PURE_HUMAN_ANNOTATION_FACIAL_FEATURES_DIR,
        out_dir=lambda c: c.RESULTS_DIR / "pure_human_exps" / "pure_human_facial_exps",
        legend=False,
    ),
    Experiment(
        key="pure_human_combined",
        paper_item="Figure S6b",
        description="Pure human FEFE + EG",
        feature_dir=lambda c: c.COMBINED_FACIAL_GAZE_PURE_HUMAN_DIR,
        out_dir=lambda c: c.RESULTS_DIR / "pure_human_exps" / "pure_human_combined_exps",
        legend=True,
    ),
]

EXPERIMENTS_BY_KEY = {e.key: e for e in EXPERIMENTS}

THRESHOLD_SWEEP_DIR = RESULTS_DIR / "threshold_exps" / "thresholds_exps"
MULTIMODAL_FIGURES_DIR = RESULTS_DIR / "multimodal_figures"
PAPER_COMPOSITES_DIR = RESULTS_DIR / "paper_composites"
TABLES_DIR = RESULTS_DIR / "tables"
KFOLD_SUMMARY_PATH = RESULTS_DIR / "kfold_rerun_summary.json"
MANIFEST_PATH = RESULTS_DIR / "results_manifest.csv"


# -------------------


def get_config() -> Config:
    return Config(PROJ_ROOT=PROJ_ROOT, RESULTS_DIR=RESULTS_DIR)


def set_seeds() -> None:
    if torch is not None:
        torch.set_num_threads(1)
        torch.manual_seed(SEED)
    np.random.seed(SEED)


def get_labels_df(config: Config) -> pd.DataFrame:
    labels_df = pd.read_csv(config.LABELS_DATA_PATH)
    labels_df["video_id"] = labels_df["video_id"].apply(lambda x: "clip_" + x)
    return labels_df


def ordered_sample_ids(folder_path: Path, labels_df: pd.DataFrame) -> List[str]:
    filenames = sorted(os.listdir(folder_path))
    match = re.search(r"\d+(_.*)", filenames[1])
    suffix = match.group(1)

    known = set(labels_df["video_id"].values)
    ids = []
    for filename in filenames:
        if filename.endswith(suffix):
            video_id = filename.replace(suffix, ".mp4")
            if video_id in known:
                ids.append(video_id)
    return ids


def save_fold_membership(save_dir: Path, sample_ids: List[str], labels: np.ndarray) -> None:
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for fold, (train_index, val_index) in enumerate(kf.split(np.zeros(len(sample_ids))), start=1):
        folds.append(
            {
                "fold": fold,
                "train_ids": [sample_ids[i] for i in train_index],
                "test_ids": [sample_ids[i] for i in val_index],
                "test_label_counts": {
                    "0": int((labels[val_index] == 0).sum()),
                    "1": int((labels[val_index] == 1).sum()),
                },
            }
        )

    payload = {
        "seed": SEED,
        "n_splits": N_SPLITS,
        "shuffle": True,
        "n_samples": len(sample_ids),
        "sample_order": sample_ids,
        "folds": folds,
    }
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "folds.json", "w") as f:
        json.dump(payload, f, indent=2)


def rel(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJ_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def banner(text: str):
    print("\n" + "=" * 90)
    print(text)
    print("=" * 90)
