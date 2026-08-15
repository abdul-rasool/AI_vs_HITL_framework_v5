import os
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset
from features.utils import _get_string

class AutismDataset(Dataset):
    def __init__(self, features, labels):

        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels.reshape(-1, 1))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]



def get_labels_df(data_to_get: str, base_path: str, labels_df: pd.DataFrame):

    video_files = {
        "Training": {"Autism": [], "Neurotypical": []},
        "Testing": {"Autism": [], "Neurotypical": []},
    }

    for split in ["Training", "Testing"]:
        for category in ["Autism", "Neurotypical"]:
            dir_path = os.path.join(base_path, split, category)

            if os.path.exists(dir_path):
                video_files[split][category] = [
                    f for f in os.listdir(dir_path) if f.endswith(".mp4")
                ]

    if data_to_get == "Training":
        aut_vids = video_files["Training"]["Autism"]
        non_aut_vids = video_files["Training"]["Neurotypical"]
    elif data_to_get == "Testing":
        aut_vids = video_files["Testing"]["Autism"]
        non_aut_vids = video_files["Testing"]["Neurotypical"]

    matched_vids = aut_vids + non_aut_vids
    df = labels_df[labels_df["video_id"].isin(matched_vids)]

    return df


def _feature_filename(unimodal: str) -> str:
    """Returns the appropriate filename suffix based on the unimodal string."""
    unimodal_map = {
        "Facial": "_facial_expressions.csv",
        "Gaze": "_gaze_features.csv",
        "Gaze_Humanized": "_gaze_humanized_features.csv",
        "Facial_Humanized": "_facial_humanized_expressions.csv",
        "Facial_Human_Annotated": "_facial_human_annotated.csv",
        "Facial_Gaze_AI": "_facial_gaze_ai.csv",
        "Facial_Gaze_Human": "_facial_gaze_human.csv",
        "Combined_Human": "_pure_human_annotation.csv",
    }

    if unimodal not in unimodal_map:
        raise ValueError(
            f"Please choose a unimodal to validate. Options are {', '.join(unimodal_map.keys())}"
        )

    return unimodal_map[unimodal]


def load_and_preprocess_data(folder_path, labels_df, unimodal: str = None, additional_features=False):
    if unimodal is not None:
        _string = _feature_filename(unimodal)
    else:
        _string = _get_string(sorted(os.listdir(folder_path))[1])

    all_features = []
    all_labels = []

    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith(_string):
            video_name = filename.replace(_string, ".mp4")
            if video_name in labels_df["video_id"].values:
                features_df = pd.read_csv(os.path.join(folder_path, filename))
                label = labels_df[labels_df["video_id"] == video_name]["ASD"].values[0]

                if additional_features:
                    age = labels_df[labels_df["video_id"] == video_name]["age"].values[0]
                    gender = labels_df[labels_df["video_id"] == video_name]["gender"].values[0]
                    gender_numeric = 1 if gender == "Male" else 0
                    age_gender_vector = np.array([age, gender_numeric])
                    norm = np.linalg.norm(age_gender_vector)
                    age_gender_normalized = age_gender_vector / norm if norm > 0 else age_gender_vector
                    age_gender = np.tile(age_gender_normalized, (features_df.shape[0], 1))
                    features = np.hstack((features_df.values, age_gender))
                else:
                    features = features_df.values

                all_features.append(features)
                all_labels.append(label)

    features_array = np.array(all_features)
    labels_array = np.array(all_labels)
    return features_array, labels_array