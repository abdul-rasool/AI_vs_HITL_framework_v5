import os
import re
from tqdm import tqdm
import pandas as pd
from .utils import _sort_features_folder


def merge_features(features_folder_1, features_folder_2, output_dir, extenstion: str = "_facial_gaze_ai"):

    sorted_1 = _sort_features_folder(features_folder_1)
    sorted_2 = _sort_features_folder(features_folder_2)

    mismatches = []

    for i in tqdm(range(len(sorted_1)), desc=f"Merging files..", total=len(sorted_1)):
        file_1 = sorted_1[i]
        file_2 = sorted_2[i]

        base_name_file_1 = re.search(r'^(clip_[^_]+_\d+)', file_1)
        base_name_file_2 = re.search(r'^(clip_[^_]+_\d+)', file_2)
        
        video_name_1 = base_name_file_1.group(1)
        video_name_2 = base_name_file_2.group(1)

        if video_name_1 == video_name_2:
            file_1_path = os.path.join(features_folder_1, file_1)
            file_2_path = os.path.join(features_folder_2, file_2)

            df_1 = pd.read_csv(file_1_path)
            df_2 = pd.read_csv(file_2_path)

            merged_df = pd.concat([df_1, df_2], axis=1)

            output_file = os.path.join(output_dir, f"{video_name_1}_{extenstion}.csv")

            merged_df.to_csv(output_file, index=False)
        else:
            mismatches.append((file_1, file_2))
            raise ValueError(f'Files dont match {file_1} is not equal to {file_2}\nMismatches{mismatches}')


def merge_gaze_and_facial_features(humanized_gaze_features_dir, humanized_facial_features_dir, merged_annotations_dir):
    """
    This function processes and merges gaze and facial emotion features, then saves them in a specified folder.
    It uses `merge_features` as a wrapper to merge the respective gaze and facial features.
    
    Args:
    - humanized_gaze_features_dir (str): Path to the folder containing the humanized gaze features.
    - humanized_facial_features_dir (str): Path to folder with the humanized facial features.
    - merged_annotations_dir (str): Path to the folder where merged annotation files will be saved.
    """
    
    merge_features(humanized_gaze_features_dir, humanized_facial_features_dir, merged_annotations_dir, extenstion="_facial_gaze_human")
