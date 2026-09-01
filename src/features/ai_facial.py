import cv2
from fer import FER
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import json
import ast
try:
    from .utils import numeric_frame_key, sorted_frame_files, write_frame_manifest
except ImportError:  # direct script execution
    from utils import numeric_frame_key, sorted_frame_files, write_frame_manifest


class FrameProcessor:
    def __init__(
        self,
        videos_path,
        frames_dir,
    ):
        self.videos_path = videos_path
        self.frames_dir = frames_dir

    @staticmethod
    def save_data(df, video_name, feature_dir, feature_details):
        emotion_columns = [
            "angry",
            "disgust",
            "fear",
            "happy",
            "sad",
            "surprise",
            "neutral",
        ]
        emotion_data = df[emotion_columns]
        emotion_csv_path = os.path.join(
            feature_dir, f"{video_name}_facial_expressions.csv"
        )
        emotion_data.to_csv(emotion_csv_path, index=False)

        fer_data = df.drop(columns=emotion_columns)
        json_data = fer_data.to_dict(orient="records")
        json_path = os.path.join(
            feature_details, f"{video_name}_facial_expressions.json"
        )

        os.makedirs(os.path.dirname(json_path), exist_ok=True)

        with open(json_path, "w") as json_file:
            json.dump(json_data, json_file, indent=4)

    @staticmethod
    def visualize_frames(file_path):
        if file_path.endswith("json"):
            json_path = file_path
        elif file_path.endswith("csv"):
            filename = os.path.basename(file_path)
            json_path = os.path.join(
                os.path.dirname(file_path),
                "..",
                f"{os.path.basename(os.path.dirname(file_path))}_details",
                filename.replace(".csv", ".json"),
            )

        with open(json_path, "r") as f:
            json_data = json.load(f)

        df = pd.DataFrame(json_data)

        def _parse_(x):
            if isinstance(x, (list, np.ndarray)):
                return x if len(x) == 4 else None
            if isinstance(x, str):
                try:
                    return ast.literal_eval(x)
                except (ValueError, SyntaxError):
                    return None
            return None

        df["face_axis"] = df["face_axis"].apply(_parse_)

        fig, axes = plt.subplots(4, 3, figsize=(20, 20))
        axes = axes.flatten()

        c = 0

        for idx, row in df.iterrows():
            if row["face_axis"] and pd.notna(row["frame_path"]):
                x, y, w, h = row["face_axis"]
                img = cv2.imread(row["frame_path"])

                if img is not None:
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(
                        img,
                        row["top_emotion"],
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,
                        (0, 255, 0),
                        2,
                    )

                    cv2.putText(
                        img,
                        f"{row['top_score']:.2f}",
                        (x + 200, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,
                        (0, 0, 255),
                        2,
                    )

                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                    axes[c].imshow(img_rgb)
                    axes[c].axis("off")
                    axes[c].set_title(row["frame_name"])

                    c += 1

        for i in range(c, len(axes)):
            axes[i].axis("off")

        plt.tight_layout()
        plt.show()


class _FER:
    def __init__(self, video_path):
        self.video_path = video_path
        self.detector = FER()

    def predict_emotions(self):
        data = []

        for frame in sorted_frame_files(self.video_path):
            if frame.lower().endswith((".jpg", ".jpeg", ".png")):
                frame_path = os.path.join(self.video_path, frame)
                emotion_scores = self.detector.detect_emotions(frame_path)

                if emotion_scores:
                    emotion_data = emotion_scores[0]["emotions"]
                    face_axis = emotion_scores[0]["box"]
                    if isinstance(face_axis, np.ndarray):
                        face_axis = face_axis.tolist()

                    top_emotion, top_score = self.detector.top_emotion(frame_path)

                    row_data = {
                        "frame_name": frame,
                        "frame_path": frame_path,
                        "face_axis": face_axis,
                        "top_emotion": top_emotion,
                        "top_score": top_score,
                    }

                    row_data.update(emotion_data)
                    data.append(row_data)
                else:
                    row_data = {
                        "frame_name": frame,
                        "frame_path": frame_path,
                        "face_axis": None,
                        "top_emotion": None,
                        "top_score": None,
                    }

                    emotion_data = {
                        "angry": 0,
                        "disgust": 0,
                        "fear": 0,
                        "happy": 0,
                        "sad": 0,
                        "surprise": 0,
                        "neutral": 0,
                    }

                    row_data.update(emotion_data)
                    data.append(row_data)

        df = pd.DataFrame(data)
        return df


class FerEmotionalFeatures:
    def __init__(self, videos_path, frames_dir, feature_dir):
        self.videos_path = videos_path
        self.frames_dir = frames_dir
        self.feature_dir = feature_dir
        self.feature_details = f"{os.path.splitext(self.feature_dir)[0]}_details"

    def process(self):
        video_dirs = sorted(
            [name for name in os.listdir(self.frames_dir)
             if os.path.isdir(os.path.join(self.frames_dir, name))],
            key=numeric_frame_key,
        )
        # This manifest is metadata only and makes future extraction joins
        # auditable without copying participant images into the repository.
        write_frame_manifest(
            self.frames_dir,
            os.path.join(self.feature_details, "frame_manifest_v2.csv"),
        )
        for video_name in tqdm(
            video_dirs,
            desc="Processing video frames",
            total=len(video_dirs),
        ):
            video_name_path = os.path.join(self.frames_dir, video_name)
            if os.path.isdir(video_name_path):
                predictor = _FER(video_name_path)
                df = predictor.predict_emotions()
                FrameProcessor.save_data(
                    df, video_name, self.feature_dir, self.feature_details
                )

        print(
            f"Saved {len(video_dirs)} csv features\nPath: {self.feature_dir}"
        )
        print("=" * 100)


if __name__ == "__main__":
    from config import Config

    paths = Config()

    videos_path = paths.RAW_GW_DATA_DIR
    frames_dir = paths.FRAMES_DIR
    feature_dir = paths.AI_FACIAL_FEATURES_DIR

    processor = FerEmotionalFeatures(
        videos_path=videos_path,
        frames_dir=frames_dir,
        feature_dir=feature_dir,
    )

    processor.process()
