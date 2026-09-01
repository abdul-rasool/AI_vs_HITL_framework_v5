import pandas as pd
import re
import os
from .utils import _sort_gaze_files, get_human_gaze_features
from tqdm import tqdm


def get_human_labels_gaze(df):
    """Return a list of human annotations for the frame (1, 2, or 3 users)."""
    categorical_labels = ["no_eye_contact", "eye_contact"]
    annotations = []

    for _, row in df.iterrows():
        row_annotations = row.dropna().values

        if row_annotations:
            for annotation in row_annotations:
                if annotation in categorical_labels:
                    annotations.append(annotation)

    return annotations


def get_ai_features_gaze(video_num, gaze_dir, debug=False):
    """Get the AI features for the correct video number."""
    features_files = _sort_gaze_files(gaze_dir)

    if video_num < len(features_files):
        selected_file = features_files[video_num]
        file_path = gaze_dir / selected_file
        if debug:
            print("=" * 70)
            print(f"Processing file: {file_path.name}")
        return pd.read_csv(file_path), file_path.name
    else:
        raise IndexError(
            f"Error: Video index {video_num} out of bounds. "
            f"Currently, only {len(features_files)} videos are supported, with valid indices from 0 to {len(features_files)-1}."
        )


def replace_annotation_gaze(ai_df, video_num, annot_file, file_name, debug=False):
    """Replace AI annotations with human annotations based on majority vote."""
    human_annotation_count = 0
    ai_annotation_count = 0
    human_dfs = pd.DataFrame()

    for idx, row in ai_df.iterrows():

        human_df = get_human_gaze_features(annot_file, video_num % 10, frame_id=idx)
        human_annotations = get_human_labels_gaze(human_df)
        ai_value = row["Eye Contact"]
        if debug:
            print("{0}".format("-" * 70))
            print(
                f"Processing \033[1;34mVideo-{video_num}-Frame-{idx}\033[0m (file {file_name})"
            )
            print(f"\n{ai_df.head(10).to_string(index=False)}")

        if human_annotations:
            eye_contact_count = human_annotations.count("eye_contact")
            no_eye_contact_count = human_annotations.count("no_eye_contact")

            majority_annotation = (
                "eye_contact"
                if eye_contact_count > no_eye_contact_count
                else "no_eye_contact"
            )

            if majority_annotation == "eye_contact" and ai_value == 0:
                ai_df.loc[idx, "Eye Contact"] = 1
                human_annotation_count += 1
                human_dfs = pd.concat([human_dfs, human_df], axis=1)

            elif majority_annotation == "no_eye_contact" and ai_value == 1:
                ai_df.loc[idx, "Eye Contact"] = 0
                human_annotation_count += 1
                human_dfs = pd.concat([human_dfs, human_df], axis=1)

            if debug:
                if ai_value == ai_df.loc[idx, "Eye Contact"]:
                    print(f"\n\033[1;31mNo replacement needed\033[0m")
                else:
                    print(
                        f"\nReplacing \033[1;31m{ai_value}\033[0m with \033[1;32m{ai_df.loc[idx, 'Eye Contact']}\033[0m"
                    )
                print(f"\nReference Human Gaze Annotations: (file: {annot_file})")
                print(f"\n{human_df.head(10).to_string(index=False)}")

        ai_annotation_count += 1

    human_ratio = (
        (human_annotation_count / ai_annotation_count) * 100
        if ai_annotation_count > 0
        else 100
    )
    if debug:
        print(f"\nFinished processing \033[1;34mvideo {video_num}\033[0m")
        print(f"\033[1;32mHuman annotation ratio: {human_ratio:.2f}%\033[0m")
        # print(f" \033[1;34mHuman annotation ratio\033[0m: {human_ratio}%")
    return ai_df, human_ratio, human_dfs


def process_annotation(
    human_annot_dir,
    ai_gaze_dir,
    humanized_gaze_dir,
    debug=False,
):

    total_human_annotations = 0
    total_frames = 0

    annot_files = sorted(os.listdir(human_annot_dir))
    features_files = _sort_gaze_files(ai_gaze_dir)

    for idx in tqdm(
        range(10), desc=f"Processing annotation files", total=len(annot_files)
    ):

        annot_file = os.path.join(human_annot_dir, annot_files[idx])

        for local_video_num, selected_file in enumerate(
            features_files[idx * 10 : (idx + 1) * 10]
        ):

            video_num = idx * 10 + local_video_num
            ai_df, file_name = get_ai_features_gaze(video_num, ai_gaze_dir, debug=debug)

            updated_ai_df, human_ratio, _ = replace_annotation_gaze(
                ai_df, video_num, annot_file, file_name, debug=debug
            )
            updated_ai_df.to_csv(
                os.path.join(
                    humanized_gaze_dir,
                    f"{file_name.replace('_gaze_features.csv', '_gaze_humanized_features.csv')}",
                ),
                index=False,
            )

            total_human_annotations += human_ratio * len(ai_df) / 100
            total_frames += len(ai_df)

    # Calculate overall human annotation ratio across all videos
    overall_human_ratio = (total_human_annotations / total_frames) * 100
    print("=" * 100)
    print(
        f"\033[1;32mOverall Human Annotation Ratio across {len(features_files)} videos: {overall_human_ratio}%\033[0m"
    )
    print("=" * 100)
