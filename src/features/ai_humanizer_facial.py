import pandas as pd
from .utils import _sort_facial_files, get_human_facial_features
from tqdm import tqdm
import os

AI_COLUMNS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def get_human_labels(df):
    """Get the human emotion label for a given set of features."""

    # emotion_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    annotations = df.values.flatten()
    annotations = [
        a
        for a in annotations
        if pd.notna(a) and a != "no_face_shown_or_only_partially_shown"
    ]

    if not annotations:
        return False

    annotations = ["happy" if a == "joy" else a for a in annotations]
    annotations = ["sad" if a == "sadness" else a for a in annotations]
    annotations = ["angry" if a == "anger" else a for a in annotations]

    emotion_counts = pd.Series(annotations).value_counts()

    if len(emotion_counts) == 1:
        return emotion_counts.idxmax()

    if len(emotion_counts) == len(annotations):
        return annotations[0]

    if len(emotion_counts) > 1:
        return emotion_counts.idxmax()

    return None


def get_ai_features_facial(video_num, facial_dir, debug=False):
    """Get the AI features for the correct video number."""
    features_files = _sort_facial_files(facial_dir)

    if video_num < len(features_files):
        selected_file = features_files[video_num]
        file_path = facial_dir / selected_file

        if debug:
            print("=" * 100)
            print(f"Processing file: {file_path.name}")
            print("=" * 100)

        return pd.read_csv(file_path), file_path.name
    else:
        raise IndexError(
            f"Error: Video index {video_num} out of bounds. "
            f"Currently, only {len(features_files)} videos are supported, with valid indices from 0 to {len(features_files)-1}."
        )


def replace_annotation_facial(
    ai_df, video_num, annot_file, threshold, file_name, debug=False
):
    """Replace AI annotations with human annotations if below threshold."""
    human_annotation_count = 0
    ai_annotation_count = 0
    human_dfs = pd.DataFrame()

    for idx, row in ai_df.iterrows():

        frame_row = pd.to_numeric(row, errors="coerce").fillna(0.0)
        ai_value = float(frame_row.max())
        # pandas.idxmax() chooses the first column for an all-zero vector,
        # creating an arbitrary "angry" winner.  Future reruns treat this as
        # unresolved until a valid human label is available.
        ai_column = None if ai_value <= 0 else frame_row.idxmax()

        if debug:
            print("{0}".format("-" * 200))
            print(
                f"Processing \033[1;34mVideo-{video_num}-Frame-{idx}\033[0m (file: {file_name})"
            )

        if ai_value >= threshold and ai_column is not None:
            ai_annotation_count += 1
            ai_df.loc[idx, :] = 0
            ai_df.loc[idx, ai_column] = ai_value

            if debug:
                print(f"\n{ai_df.head(10).to_string(index=False)}")
                print(
                    f"\n\033[1;31mNo replacement needed\033[0m Label \033[1;32m{ai_column}\033[0m is greater or equal to threshold: {ai_value} >= {threshold}"
                )

        elif ai_value < threshold or ai_column is None:
            human_df = get_human_facial_features(
                annot_file=annot_file, video_num=video_num % 10, frame_id=idx
            )
            human_annotation = get_human_labels(human_df)
            if human_annotation:
                if ai_column is not None and human_annotation == ai_column:
                    if debug:
                        print(f"\n{ai_df.head(10).to_string(index=False)}")
                        print(
                            f"\033[1;31mNo replacement needed\033[0m. Same annotation for label \033[1;32m{ai_column}\033[0m."
                        )
                        print(
                            f"\nReference Human Facial Annotations: (file: {annot_file})"
                        )
                        print(human_df.head().to_string(index=False))
                elif ai_column is None or human_annotation != ai_column:
                    if debug:
                        print(f"\n{ai_df.head(10).to_string(index=False)}")
                        print(
                            f"\nReplacing \033[1;31m{ai_column if ai_value > 0 else ''}\033[0m with \033[1;32m{human_annotation}\033[0m"
                        )
                        print(
                            f"\nReference Human Facial Annotations: (file: {annot_file})"
                        )
                        print(human_df.head().to_string(index=False))

                    human_annotation_count += 1
                    ai_df.loc[idx, :] = 0
                    ai_df.loc[idx, human_annotation] = 1
            else:
                if debug:
                    print(f"\n\033[1;31mNo human annotation found\033[0m")
                    if ai_value >= 0:
                        print(
                            f"Keeping \033[1;31m{ai_column}\033[0m with \033[1;32m{ai_value}\033[0m score."
                        )
                    print(f"\nReference Human Facial Annotations: (file: {annot_file})")
                    print(human_df.head().to_string(index=False))

                if not human_df.empty:
                    human_dfs = pd.concat([human_dfs, human_df], axis=1)

    # Count only frames whose final human label differs from the dominant AI label.
    # Do not force a video to 100% when no AI score reaches the threshold: that
    # fallback inflated the reported intervention rate without changing features.
    human_ratio = (
        (human_annotation_count / len(ai_df)) * 100 if len(ai_df) else 0.0
    )
    if debug:
        print(f"\nFinished processing \033[1;34mvideo {video_num}\033[0m")
        print(f"Human annotation ratio: \033[1;32m{human_ratio:.2f}%\033[0m")

    return ai_df, human_ratio, human_dfs


def process_annotation(
    human_annot_dir,
    ai_facial_dir,
    humanized_facial_dir,
    threshold,
    debug=False,
):

    total_human_annotations = 0
    total_frames = 0

    annot_files = sorted(os.listdir(human_annot_dir))
    features_files = _sort_facial_files(ai_facial_dir)

    for idx in tqdm(
        range(10), desc=f"Processing annotation files", total=len(annot_files)
    ):
        annot_file = os.path.join(human_annot_dir, annot_files[idx])
        for local_video_num, selected_file in enumerate(
            features_files[idx * 10 : (idx + 1) * 10]
        ):
            video_num = idx * 10 + local_video_num
            ai_df, file_name = get_ai_features_facial(
                video_num, ai_facial_dir, debug=debug
            )
            updated_ai_df, human_ratio, _ = replace_annotation_facial(
                ai_df, video_num, annot_file, threshold, file_name, debug=debug
            )
            updated_ai_df.to_csv(
                os.path.join(
                    humanized_facial_dir,
                    f"{file_name.replace('_facial_expressions.csv', '_facial_humanized_expressions.csv')}",
                ),
                index=False,
            )

            total_human_annotations += human_ratio * len(ai_df) / 100
            total_frames += len(ai_df)

    # Calculate overall human annotation ratio across all videos
    overall_human_ratio = (total_human_annotations / total_frames) * 100
    if debug:
        print("=" * 100)
        print(
            f"\033[1;32mOverall Human Annotation Ratio across 100 videos: {overall_human_ratio}%\033[0m"
        )
        print("=" * 100)

    res = {
        "total_human_annotations": total_human_annotations,
        "total_frames": total_frames,
        "overall_human_ratio": overall_human_ratio
    }

    return res
