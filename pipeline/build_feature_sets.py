import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments import COMBINED_HUMANIZED_THRESHOLD, PROJ_ROOT, banner, get_config, rel

from features.ai_humanizer_facial import process_annotation as humanize_facial
from features.ai_humanizer_gaze import process_annotation as humanize_gaze
from features.human_facial import process_annotation as pure_human_facial
from features.merge import merge_features


def build_humanized_facial(config):
    banner("Humanized FEFE features for confidence thresholds 0.1 - 0.9")
    thresholds_root = config.HUMANIZED_FACIAL_FEATURES_DIR / "thresholds"
    human_ratios = {}

    for i in range(1, 10):
        threshold = i / 10
        out_dir = thresholds_root / f"{threshold}"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"threshold {threshold} -> {rel(out_dir)}")
        human_ratios[f"{threshold}"] = humanize_facial(
            config.EMOTIONAL_HUMAN_ANNOTATION_DIR,
            config.AI_FACIAL_FEATURES_DIR,
            out_dir,
            threshold=threshold,
        )

    ratios_path = thresholds_root / "human_ratios.json"
    with open(ratios_path, "w") as f:
        json.dump(human_ratios, f, indent=4)
    print(f"\nwrote {rel(ratios_path)}")
    for threshold, ratio in human_ratios.items():
        print(f"  Th {threshold}: {ratio['overall_human_ratio']:.1f}% human-annotated frames")


def build_humanized_gaze(config):
    banner("Humanized EG features")
    config.HUMANIZED_GAZE_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    humanize_gaze(
        config.GAZE_HUMAN_ANNOTATION_DIR,
        config.AI_GAZE_FEATURES_DIR,
        config.HUMANIZED_GAZE_FEATURES_DIR,
    )
    print(f"wrote {rel(config.HUMANIZED_GAZE_FEATURES_DIR)}")


def build_pure_human_facial(config):
    banner("Pure human FEFE features")
    config.PURE_HUMAN_ANNOTATION_FACIAL_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    pure_human_facial(
        config.EMOTIONAL_HUMAN_ANNOTATION_DIR,
        config.AI_FACIAL_FEATURES_DIR,
        config.PURE_HUMAN_ANNOTATION_FACIAL_FEATURES_DIR,
    )
    print(f"wrote {rel(config.PURE_HUMAN_ANNOTATION_FACIAL_FEATURES_DIR)}")


def build_combined(config):
    banner("Combined FEFE + EG features")

    merges = [
        (
            "AI",
            config.AI_FACIAL_FEATURES_DIR,
            config.AI_GAZE_FEATURES_DIR,
            config.COMBINED_FACIAL_GAZE_AI_DIR,
            "ai_combined",
        ),
        (
            f"HITL (FEFE threshold {COMBINED_HUMANIZED_THRESHOLD})",
            config.HUMANIZED_FACIAL_FEATURES_DIR / "thresholds" / COMBINED_HUMANIZED_THRESHOLD,
            config.HUMANIZED_GAZE_FEATURES_DIR,
            config.COMBINED_FACIAL_GAZE_HUMANIZED_DIR,
            f"humanized_combined_{COMBINED_HUMANIZED_THRESHOLD.replace('.', '')}",
        ),
        (
            "Pure human",
            config.PURE_HUMAN_ANNOTATION_FACIAL_FEATURES_DIR,
            config.PURE_HUMAN_ANNOTATION_GAZE_FEATURES_DIR,
            config.COMBINED_FACIAL_GAZE_PURE_HUMAN_DIR,
            "pure_humane_combined",
        ),
    ]

    for label, facial_dir, gaze_dir, out_dir, extension in merges:
        print(f"\n{label}: {rel(facial_dir)} + {rel(gaze_dir)}")
        out_dir.mkdir(parents=True, exist_ok=True)
        merge_features(facial_dir, gaze_dir, out_dir, extenstion=extension)
        print(f"wrote {rel(out_dir)}")


if __name__ == "__main__":
    config = get_config()

    missing = [
        d
        for d in (config.AI_FACIAL_FEATURES_DIR, config.AI_GAZE_FEATURES_DIR)
        if not d.exists() or not any(d.iterdir())
    ]
    if missing:
        raise SystemExit(
            "missing AI features: "
            + ", ".join(rel(d) for d in missing)
            + "\nrun pipeline/extract_ai_features.py first (needs data/frames)"
        )

    build_humanized_facial(config)
    build_humanized_gaze(config)
    build_pure_human_facial(config)
    build_combined(config)

    banner("Feature build complete")
    print(f"All feature sets are under {rel(config.FEATURES_DIR)}")
