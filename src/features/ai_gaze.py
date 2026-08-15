import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import cv2
import mediapipe as mp
from PIL import Image


class Gaze:

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5)
    LEFT_EYE_LANDMARKS = [33, 133]
    RIGHT_EYE_LANDMARKS = [362, 263]

    @staticmethod
    def detect_eye_contact(image, gaze_threshold=8):
        results = Gaze.face_mesh.process(image)
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                left_eye = np.array([(face_landmarks.landmark[idx].x, face_landmarks.landmark[idx].y) for idx in Gaze.LEFT_EYE_LANDMARKS])
                right_eye = np.array([(face_landmarks.landmark[idx].x, face_landmarks.landmark[idx].y) for idx in Gaze.RIGHT_EYE_LANDMARKS])
                left_vector = left_eye[1] - left_eye[0]
                right_vector = right_eye[1] - right_eye[0]
                left_angle = np.degrees(np.arctan2(left_vector[1], left_vector[0]))
                right_angle = np.degrees(np.arctan2(right_vector[1], right_vector[0]))
                avg_gaze_angle = abs((left_angle + right_angle) / 2)
                return 0 if avg_gaze_angle < gaze_threshold else 1
        return 1

    @staticmethod
    def vis_gaze_features(file_name, frames_dir, gaze_feature_dir):
        frame_name = file_name.replace('_gaze_features.csv', '')
        frame_path = os.path.join(frames_dir, frame_name)
        frame_files = sorted(os.listdir(frame_path))
        df = pd.read_csv(os.path.join(gaze_feature_dir, file_name))
        
        fig, ax = plt.subplots(10, 2, figsize=(15, 30))
        
        for i, row in df.iterrows():
            ax[i, 0].axis('off')
            ax[i, 0].text(0.1, 0.5, str(row), fontsize=12, ha='left', va='center', wrap=True)
            img = Image.open(os.path.join(frame_path, frame_files[i]))
            ax[i, 1].imshow(img)
            ax[i, 1].axis('off')
        
        plt.subplots_adjust(hspace=0.5)
        plt.suptitle(frame_name, fontsize=20, y=1.02, x= 0.5) 
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def MPGazeFeatures(video_folder, frames_folder, output_folder):
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        video_files = [f for f in sorted(os.listdir(video_folder), key=lambda x: int(x.split('_')[-1].split('.')[0])) if f.endswith('.mp4')]

        for video_file in tqdm(video_files, desc=f"Processing video files", total=len(video_files)):        
            try:
                frames_path = os.path.join(frames_folder, video_file.replace(".mp4", ""))
                sorted_frames = sorted(os.listdir(frames_path), key=lambda x: int(x.split('_')[-1].split('.')[0]))

                gaze_data = []
                for frame_filename in sorted_frames:
                    frame_path = os.path.join(frames_path, frame_filename)
                    frame = cv2.imread(frame_path)
                    
                    if frame is None:
                        print(f"Error loading frame {frame_path}")
                        continue
                    
                    eye_contact = Gaze.detect_eye_contact(frame)
                    gaze_data.append([eye_contact])

                df = pd.DataFrame(gaze_data, columns=["Eye Contact"])
                output_filename = f'{os.path.splitext(video_file)[0]}_gaze_features.csv'
                df.to_csv(os.path.join(output_folder, output_filename), index=False)

            except Exception as e:
                print(f"Error processing video {video_file}: {e}")
                continue 

# ====================== OTHERS ======================

# LEFT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
# RIGHT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# def detect_eye_contact(image, gaze_threshold=8):
#     results = face_mesh.process(image)
#     if results.multi_face_landmarks:
#         for face_landmarks in results.multi_face_landmarks:

#             mesh_coords = [(landmark.x, landmark.y) for landmark in face_landmarks.landmark]
#             left_eye_visible = all(mesh_coords[i] for i in LEFT_EYE_LANDMARKS)
#             right_eye_visible = all(mesh_coords[i] for i in RIGHT_EYE_LANDMARKS)
            
#             if left_eye_visible and right_eye_visible:
#                 left_eye = np.array([(face_landmarks.landmark[idx].x, face_landmarks.landmark[idx].y) for idx in LEFT_EYE_LANDMARKS[:2]])
#                 right_eye = np.array([(face_landmarks.landmark[idx].x, face_landmarks.landmark[idx].y) for idx in RIGHT_EYE_LANDMARKS[:2]])
#                 left_vector = left_eye[1] - left_eye[0]
#                 right_vector = right_eye[1] - right_eye[0]
#                 left_angle = np.degrees(np.arctan2(left_vector[1], left_vector[0]))
#                 right_angle = np.degrees(np.arctan2(right_vector[1], right_vector[0]))
#                 avg_gaze_angle = abs((left_angle + right_angle) / 2)

#                 if avg_gaze_angle < gaze_threshold:
#                     return 1
#                 else:
#                     return 0
#             else:
#                 return 0
#     return 0
