import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments import banner, get_config, rel


def build_ai_facial(config):
    banner("AI FEFE features (FER over sampled frames)")
    from features.ai_facial import FerEmotionalFeatures

    if not config.FRAMES_DIR.exists() or not any(config.FRAMES_DIR.iterdir()):
        raise SystemExit(
            f"no frames found in {rel(config.FRAMES_DIR)}; "
            "extract them from the source videos with src/data_prep.py first"
        )

    config.AI_FACIAL_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    FerEmotionalFeatures(
        videos_path=config.RAW_GW_DATA_DIR,
        frames_dir=config.FRAMES_DIR,
        feature_dir=config.AI_FACIAL_FEATURES_DIR,
    ).process()
    print(f"wrote {rel(config.AI_FACIAL_FEATURES_DIR)}")


def build_ai_gaze(config):
    banner("AI EG features (MediaPipe FaceMesh over sampled frames)")
    from features.ai_gaze import Gaze

    videos = sorted(config.RAW_GW_DATA_DIR.glob("*.mp4")) if config.RAW_GW_DATA_DIR.exists() else []
    if not videos:
        raise SystemExit(
            f"no source videos in {rel(config.RAW_GW_DATA_DIR)}; "
            "Gaze.MPGazeFeatures enumerates clips from the video folder, so this stage "
            "needs the GuessWhat recordings, which are not redistributable"
        )

    config.AI_GAZE_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    Gaze.MPGazeFeatures(
        config.RAW_GW_DATA_DIR,
        config.FRAMES_DIR,
        config.AI_GAZE_FEATURES_DIR,
    )
    print(f"wrote {rel(config.AI_GAZE_FEATURES_DIR)}")


if __name__ == "__main__":
    config = get_config()
    build_ai_facial(config)
    build_ai_gaze(config)

    banner("AI feature extraction complete")
