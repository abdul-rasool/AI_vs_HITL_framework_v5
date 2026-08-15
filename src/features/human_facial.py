import os
import re
import pandas as pd
from .utils import _rename_columns, get_human_facial_features, _sort_facial_files
from tqdm import tqdm


def get_pure_human_labels(df):
    """
    processes user annotations and returns the final emotion labels based on a counting system.
    each user will have their weight for each emotion.
    """
    annotations = df.values.flatten()
    annotations = [a for a in annotations if pd.notna(a)]

    if not annotations:
        return []

    # Update emotion names as per standard
    annotations = ["happy" if a == "joy" else a for a in annotations]
    annotations = ["sad" if a == "sadness" else a for a in annotations]
    annotations = ["angry" if a == "anger" else a for a in annotations]

    return annotations


def insert_to_template(annotations):

    columns = [
        "angry",
        "disgust",
        "fear",
        "happy",
        "sad",
        "surprise",
        "neutral",
        "no_face_shown_or_only_partially_shown",
    ]
    template_df = pd.DataFrame(index=range(10), columns=columns)

    # Loop through each frame and process the annotations
    for frame in range(10):
        frame_emotions = {emotion: 0 for emotion in columns}

        frame_annotations = annotations[frame] if frame < len(annotations) else []

        if not frame_annotations:
            continue

        total_annotations = len(frame_annotations)
        weight_per_annotation = 1 / total_annotations

        # Assign weights for each emotion
        for emotion in frame_annotations:
            if emotion in frame_emotions:
                frame_emotions[emotion] += weight_per_annotation

        for emotion, weight in frame_emotions.items():
            template_df.at[frame, emotion] = weight

    return template_df


def process_video_annotations(annot_file, video_num, output_dir, files, debug):
    """Process annotations for one video and save the feature CSV for each frame."""
    annotations = []
    filename = files[video_num].replace(
        "_facial_expressions.csv", "_facial_human_annotated.csv"
    )

    if debug:
        print("=" * 100)
        print(f"Processing file", os.path.join(output_dir, filename))
        print("=" * 100)

    for frame in range(10):  # 10 frames per video
        frame_df = get_human_facial_features(annot_file, video_num, frame)
        if debug:
            print(
                f"Annotation for \033[1;34mVideo-{video_num}-Frame-{frame}\033[0m: \033[1;32m{', '.join(map(str, frame_df.values[~frame_df.isnull()].flatten()))}\033[0m"
            )
            print(f"{frame_df.head().to_string(index=False)}\n")

        frame_annotations = get_pure_human_labels(frame_df)
        annotations.append(frame_annotations)

    template_df = insert_to_template(annotations)
    if debug:
        print(
            f"\nInserted values to template Video-{video_num}-Frame-{frame}", filename
        )
        print(f"{template_df.head().to_string(index=False)}\n")

    output_file = os.path.join(output_dir, filename)
    template_df.to_csv(output_file, index=False)


def process_all_videos(annot_file, output_dir, files, debug):
    """Process all videos and generate CSVs for each."""
    for video_num in range(len(files)):
        process_video_annotations(annot_file, video_num, output_dir, files, debug)


def process_annotation(
    human_annot_dir,
    ai_facial_dir,
    pure_human_facial_dir,
    debug=False,
):
    annot_files = sorted(os.listdir(human_annot_dir))

    # only to take the names, and save the CSV using it
    features_files = _sort_facial_files(ai_facial_dir)

    for idx in tqdm(
        range(len(annot_files)),
        desc=f"Processing annotation files",
        total=len(annot_files),
    ):

        files = features_files[idx * 10 : (idx + 1) * 10]
        annot_file = os.path.join(human_annot_dir, annot_files[idx])
        process_all_videos(annot_file, pure_human_facial_dir, files, debug=debug)
