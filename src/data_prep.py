import os
import shutil
import requests
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import cv2
import os

def download_frames(out_path):

    os.makedirs(out_path, exist_ok=True)
    src = "https://api.github.com/repos/abdul-rasool/GW_data_1000Frames/contents/"

    res = requests.get(src)
    if res.status_code == 200:
        f = res.json()
        v = {}

        for i in f:
            n = i["name"].split("_")
            fn = n[1].replace(".jpg", "")
            p = os.path.join(out_path, f"clip_GuessWhat_{n[0]}")
            os.makedirs(p, exist_ok=True)
            if n[0] not in v:
                v[n[0]] = []
            v[n[0]].append(
                (i["download_url"], f"clip_GuessWhat_{n[0]}_frame_{fn}.jpg", p)
            )

        for k, l in tqdm(v.items(), desc="Downloading frames", total=len(v)):
            for u, fn, p in l:
                r = requests.get(u)
                if r.status_code == 200:
                    with open(os.path.join(p, fn), "wb") as f:
                        f.write(r.content)


class FrameExtracter:
    def __init__(self, videos_path, output_dir, num_frames, num_videos=None):
        self.videos_path = videos_path
        self.output_dir = output_dir
        self.num_frames = num_frames
        self.num_videos = num_videos

        self.save_frames()

    def _extract_frame(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = frame_count // self.num_frames

        for i in range(self.num_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
            ret, frame = cap.read()
            if ret:
                video_name = os.path.splitext(os.path.basename(video_path))[0]
                video_folder = os.path.join(self.output_dir, video_name)
                if not os.path.exists(video_folder):
                    os.makedirs(video_folder)

                filename = os.path.join(video_folder, f"{video_name}_frame_{i+1}.jpg")
                cv2.imwrite(filename, frame)
                frames.append(frame)
        cap.release()
        return frames

    def save_frames(self):
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        video_files = [f for f in os.listdir(self.videos_path) if f.endswith(".mp4")]
        video_files.sort()

        video_files = video_files[: self.num_videos] if self.num_videos else video_files

        for video_file in tqdm(
            video_files, desc="Extracting frames", total=len(video_files)
        ):
            video_path = os.path.join(self.videos_path, video_file)
            self._extract_frame(video_path)

        print("=" * 100)
        print(
            f"Saved {self.num_frames} frames for a total of {len(video_files)} videos"
        )


class SplitVideos:
    def __init__(
        self,
        labels_df,
        videos_path,
        output_base_path,
    ):
        SplitVideos.process_and_split_data(labels_df, videos_path, output_base_path)

    @staticmethod
    def process_and_split_data(
        labels_df, videos_path, output_base_path, train_ratio=0.8, test_ratio=0.2
    ):
        # Split the data based on autism and neurotypical categories
        autism_data = labels_df[labels_df["ASD"] == 1]
        neurotypical_data = labels_df[labels_df["ASD"] == 0]

        # Split unique individuals (80% train, 20% test)
        autism_train, autism_test = train_test_split(
            autism_data, train_size=train_ratio, random_state=42
        )
        neurotypical_train, neurotypical_test = train_test_split(
            neurotypical_data, train_size=train_ratio, random_state=42
        )

        # Create output directories (excluding unwanted subfolders)
        dirs = [
            os.path.join(output_base_path, "Training", "Autism"),
            os.path.join(output_base_path, "Training", "Neurotypical"),
            os.path.join(output_base_path, "Testing", "Autism"),
            os.path.join(output_base_path, "Testing", "Neurotypical"),
        ]
        for directory in dirs:
            os.makedirs(directory, exist_ok=True)

        # Move video files for each split (Training and Testing)
        SplitVideos._copy_files(
            neurotypical_train,
            "Training",
            "Neurotypical",
            videos_path,
            output_base_path,
        )
        SplitVideos._copy_files(
            autism_train, "Training", "Autism", videos_path, output_base_path
        )
        SplitVideos._copy_files(
            neurotypical_test, "Testing", "Neurotypical", videos_path, output_base_path
        )
        SplitVideos._copy_files(
            autism_test, "Testing", "Autism", videos_path, output_base_path
        )

        # Check for samples in Training subfolders that are also in Testing subfolders
        training_autism_files = SplitVideos._get_files(
            os.path.join(output_base_path, "Training", "Autism")
        )
        training_neurotypical_files = SplitVideos._get_files(
            os.path.join(output_base_path, "Training", "Neurotypical")
        )
        testing_autism_files = SplitVideos._get_files(
            os.path.join(output_base_path, "Testing", "Autism")
        )
        testing_neurotypical_files = SplitVideos._get_files(
            os.path.join(output_base_path, "Testing", "Neurotypical")
        )

        # Perform checks
        SplitVideos._debug_sets(training_autism_files, testing_autism_files, "Autism")
        SplitVideos._debug_sets(
            training_neurotypical_files, testing_neurotypical_files, "Neurotypical"
        )
        SplitVideos._debug_neurotypical_vs_autism(
            training_neurotypical_files,
            training_autism_files,
            testing_neurotypical_files,
            testing_autism_files,
        )

    @staticmethod
    def _copy_files(df, split_type, category, videos_path, output_base_path):

        for _, row in tqdm(
            df.iterrows(),
            desc=f"Coping {len(df)} {category} files for {split_type}..",
            total=len(df),
        ):
            video_name = row["video_id"]  # Ensure this matches the column in the CSV
            video_path = os.path.join(videos_path, video_name)

            # Define the destination directory
            dest_dir = os.path.join(output_base_path, split_type, category)

            # Ensure destination directory exists
            os.makedirs(dest_dir, exist_ok=True)

            # Define destination path
            dest_path = os.path.join(dest_dir, video_name)

            # Move the video file
            if os.path.exists(video_path):
                shutil.copy(video_path, dest_path)
                # print(f"Copied {video_name} to {dest_path}")
            else:
                print(
                    f"Video {video_name} does not exist in the source path: {video_path}"
                )

    @staticmethod
    def _get_files(folder_path):
        return set(os.listdir(folder_path))

    @staticmethod
    def _debug_sets(training_files, testing_files, set_name):
        common_files = training_files & testing_files
        if common_files:
            print(
                f"Samples from {set_name} in training are also in testing: {common_files}"
            )
        else:
            print(f"No samples from {set_name} in training are also in testing.")

    @staticmethod
    def _debug_neurotypical_vs_autism(
        training_neurotypical, training_autism, testing_neurotypical, testing_autism
    ):
        common_train_nt_autism = training_neurotypical & training_autism
        common_test_nt_autism = testing_neurotypical & testing_autism
        if common_train_nt_autism:
            print(
                f"Training: Neurotypical and Autism have the same samples: {common_train_nt_autism}"
            )
        else:
            print(f"Training: No common samples in Neurotypical and Autism.")

        if common_test_nt_autism:
            print(
                f"Testing: Neurotypical and Autism have the same samples: {common_test_nt_autism}"
            )
        else:
            print(f"Testing: No common samples in Neurotypical and Autism.")


if __name__ == "__main__":

    from config import Config
    import pandas as pd

    config = Config()

    download_frames(config.FRAMES_DIR)

    videos_path = config.RAW_GW_DATA_DIR
    output_base_path = config.INTERIM_DATA_DIR
    labels_df = pd.read_csv(config.LABELS_DATA_PATH)
    # temporary process to modify the 'video_id' column in the labels
    labels_df["video_id"] = labels_df["video_id"].apply(lambda x: "clip_" + x)

    SplitVideos.process_and_split_data(labels_df, videos_path, output_base_path)

    FrameExtracter(videos_path, config.FRAMES_DIR, num_frames=10, num_videos=5)
