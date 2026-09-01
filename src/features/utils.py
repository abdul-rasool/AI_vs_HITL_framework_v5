import os
import re
import csv
import pandas as pd
from pathlib import Path
import matplotlib.pylab as plt
from PIL import Image


def numeric_frame_key(filename: str) -> tuple[int, str]:
    """Return a stable numeric key for sampled frame filenames.

    Frame names such as ``frame_10.jpg`` must follow ``frame_2.jpg``.  A
    numeric suffix is preferred; the complete name is used as a deterministic
    tie breaker for files that do not contain one.
    """
    filename = str(filename)
    matches = re.findall(r"\d+", Path(filename).stem)
    return (int(matches[-1]) if matches else 10**12, filename.lower())


def sorted_frame_files(frame_dir) -> list[str]:
    """List image files in numeric frame order without changing the source."""
    frame_dir = Path(frame_dir)
    return sorted(
        [p.name for p in frame_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
        key=numeric_frame_key,
    )


def write_frame_manifest(frames_dir, output_path, fps: float | None = None) -> int:
    """Write an auditable video/frame manifest for an authorized rerun.

    This helper records only frame identifiers and source timing; it does not
    copy or expose image data.  ``source_frame_index`` is zero-based.
    """
    frames_dir, output_path = Path(frames_dir), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for video_dir in sorted((p for p in frames_dir.iterdir() if p.is_dir()), key=numeric_frame_key):
        for frame_id, filename in enumerate(sorted_frame_files(video_dir)):
            source_index = numeric_frame_key(filename)[0]
            rows.append({
                "video_id": video_dir.name,
                "frame_id": frame_id,
                "frame_filename": filename,
                "source_frame_index": source_index,
                "timestamp_seconds": (source_index / fps) if fps else "",
            })
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_id", "frame_id", "frame_filename", "source_frame_index", "timestamp_seconds"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _sort_features_folder(features_folder,):
    return sorted(
        os.listdir(features_folder),
        key=lambda x: int(re.search(r"^[^_]+_[^_]+_([0-9]+)", x).group(1)),
    )


def _rename_columns_and_overwrite(human_annot_dir: Path, output_dir=None):
    """
    human_annot_dir (Path) : e.g; Config.EMOTIONAL_HUMAN_ANNOTATION_DIR
    Renames columns in human_df for 'feature_' columns.
    Saves in an output dir or overwrite the files defined in Config
    """
    for annot_file in os.listdir(human_annot_dir):
        human_df = pd.read_csv(human_annot_dir / annot_file)
        feature_columns = human_df.filter(like="feature_").columns
        cols = [f"feature_{i}" for i in range(1, len(feature_columns) + 1)]
        human_df = human_df.rename(columns=dict(zip(feature_columns, cols)))

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            human_df.to_csv(os.path.join(output_dir, annot_file), index=False)
        else:
            human_df.to_csv(human_annot_dir / annot_file, index=False)


def _rename_columns(human_df):
    """Renames columns in human_df for 'feature_' columns."""
    feature_columns = human_df.filter(like="feature_").columns
    cols = [f"feature_{i}" for i in range(1, len(feature_columns) + 1)]
    human_df = human_df.rename(columns=dict(zip(feature_columns, cols)))
    return human_df


def _sort_facial_files(directory):
    """Sort files in the facial features directory"""
    files = os.listdir(directory)

    def _extract_number(file_name):
        regex = r"clip_GuessWhat_(\d+)_facial_expressions.csv"
        match = re.search(regex, file_name)
        if match:
            return int(match.group(1))
        return float("inf")

    sorted_files = sorted(files, key=_extract_number)
    return sorted_files


def get_human_facial_features(annot_file, video_num, frame_id):
    """Get annotations for an explicit zero-based frame ID.

    The legacy exports are flattened by video and frame, so the offset is
    derived from the manifest's frame ID rather than an incidental DataFrame
    row position.  Callers should validate the manifest before joining.
    """

    features_per_frame = (
        8  # though we are ignoring the "no_face_shown_or_only_partially_shown" column
    )
    human_df = pd.read_csv(annot_file)
    human_df = _rename_columns(human_df)
    human_df = human_df.filter(like="feature_")

    #              ~ video num   * columns   * num frames
    if frame_id < 0 or frame_id >= 10:
        raise IndexError(f"frame_id must be in [0, 9], got {frame_id}")
    start_feature = (video_num * features_per_frame * 10) + (frame_id * features_per_frame)
    end_feature = start_feature + features_per_frame

    feature_columns = human_df.columns[start_feature:end_feature]
    frame_df = human_df[feature_columns]

    return frame_df


def _sort_gaze_files(directory):
    """Sort files in the facial features directory"""
    files = os.listdir(directory)

    def _extract_number(file_name):
        regex = r"clip_GuessWhat_(\d+)_gaze_features.csv"
        match = re.search(regex, file_name)
        if match:
            return int(match.group(1))
        return float("inf")

    sorted_files = sorted(files, key=_extract_number)
    return sorted_files


def get_human_gaze_features(annot_file, video_num, frame_id):
    """Get gaze annotations for an explicit zero-based frame ID."""

    features_per_frame = 1
    human_df = pd.read_csv(annot_file)
    human_df = human_df.filter(like="feature_")

    if frame_id < 0 or frame_id >= 10:
        raise IndexError(f"frame_id must be in [0, 9], got {frame_id}")
    start_feature = (video_num * features_per_frame * 10) + (frame_id * features_per_frame)
    end_feature = start_feature + features_per_frame

    feature_columns = human_df.columns[start_feature:end_feature]
    frame_df = human_df[feature_columns]

    return frame_df


def visualize_video_frames(features_folder, frames_dir, video_index=0):
    sorted_files = sorted(
        os.listdir(features_folder),
        key=lambda x: int(re.search(r"^[^_]+_[^_]+_([0-9]+)", x).group(1)),
    )

    if video_index >= len(sorted_files):
        print(
            f"Index {video_index} is out of range. There are only {len(sorted_files)} videos available"
        )
        return

    file = sorted_files[video_index]
    frame_name = re.match(r"^[^_]+_[^_]+_[^_]+", file).group()
    frame_path = os.path.join(frames_dir, frame_name)
    frame_files = sorted(os.listdir(frame_path))
    df = pd.read_csv(os.path.join(features_folder, file))

    fig, ax = plt.subplots(10, 2, figsize=(15, 30))

    for i, row in df.iterrows():
        ax[i, 0].axis("off")
        ax[i, 0].text(
            0.1, 0.5, str(row), fontsize=12, ha="left", va="center", wrap=True
        )
        image_path = os.path.join(frame_path, frame_files[i])
        img = Image.open(image_path)
        ax[i, 1].imshow(img)
        ax[i, 1].axis("off")

    plt.subplots_adjust(hspace=0.5)
    plt.suptitle(frame_name, fontsize=20, y=1.02, x=0.5)
    plt.tight_layout()
    plt.show()


def _get_string(input_string):
    match = re.search(r"\d+(_.*)", input_string)
    return match.group(1) if match else None
