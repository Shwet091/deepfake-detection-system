import cv2
import os
import random
from tqdm import tqdm
from mtcnn import MTCNN
import pandas as pd
import numpy as np

# ==============================
# CONFIGURATION
# ==============================
real_videos_dir = r"D:\Deepfake_Project\DFD_Datasets\DFD_original sequences"
fake_videos_dir = r"D:\Deepfake_Project\DFD_Datasets\DFD_manipulated_sequences\DFD_manipulated_sequences"
output_dir = r"D:\Deepfake_Project\DFD_Datasets\DFD_faces_299_HQ"

frames_per_video = 10
img_size = (299, 299)
split_ratio = (0.7, 0.2, 0.1)
random.seed(42)

# ==============================
# CREATE OUTPUT FOLDERS
# ==============================
for split in ['train', 'val', 'test']:
    for label in ['real', 'fake']:
        os.makedirs(os.path.join(output_dir, split, label), exist_ok=True)

# ==============================
# HELPER FUNCTIONS
# ==============================
detector = MTCNN()
csv_records = []

def extract_faces_from_video(video_path, save_dir, label, split):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        return

    frame_indices = [int(i * total_frames / (frames_per_video + 1)) for i in range(1, frames_per_video + 1)]
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    successful = 0

    for i, frame_idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        results = detector.detect_faces(frame)
        if results:
            # Select the largest detected face
            results = sorted(results, key=lambda r: r['box'][2] * r['box'][3], reverse=True)
            x, y, w, h = results[0]['box']
            x, y = max(0, x), max(0, y)
            face = frame[y:y+h, x:x+w]

            if face.size == 0:
                continue

            # Convert color BGR → RGB for consistent color space
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

            # Resize using high-quality cubic interpolation
            face = cv2.resize(face, img_size, interpolation=cv2.INTER_CUBIC)

            filename = f"{video_name}_frame{i+1}.jpg"
            path = os.path.join(save_dir, label, filename)

            # Save with max JPEG quality
            cv2.imwrite(path, cv2.cvtColor(face, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 100])
            successful += 1

            csv_records.append({
                "video_name": video_name,
                "frame_number": i + 1,
                "split": split,
                "label": label,
                "image_path": path
            })

    cap.release()
    print(f"✅ {video_name}: {successful}/{frames_per_video} faces extracted successfully.")


def split_dataset(video_list):
    random.shuffle(video_list)
    n = len(video_list)
    n_train = int(n * split_ratio[0])
    n_val = int(n * split_ratio[1])
    return video_list[:n_train], video_list[n_train:n_train+n_val], video_list[n_train+n_val:]

# ==============================
# MAIN EXTRACTION
# ==============================
print("\n🔹 Extracting 10 high-quality faces per video for Xception (299×299)...")

real_videos = [os.path.join(real_videos_dir, v) for v in os.listdir(real_videos_dir) if v.endswith(".mp4")]
fake_videos = [os.path.join(fake_videos_dir, v) for v in os.listdir(fake_videos_dir) if v.endswith(".mp4")]
fake_videos = random.sample(fake_videos, len(real_videos))  # balance classes

real_train, real_val, real_test = split_dataset(real_videos)
fake_train, fake_val, fake_test = split_dataset(fake_videos)

splits = {
    'train': {'real': real_train, 'fake': fake_train},
    'val': {'real': real_val, 'fake': fake_val},
    'test': {'real': real_test, 'fake': fake_test}
}

for split, data in splits.items():
    for label, videos in data.items():
        save_dir = os.path.join(output_dir, split)
        for vid in tqdm(videos, desc=f"Processing {split}/{label}"):
            extract_faces_from_video(vid, save_dir, label, split)

# ==============================
# CREATE CSV FILE
# ==============================
df = pd.DataFrame(csv_records)
csv_path = os.path.join(output_dir, "xception_face_data_HQ.csv")
df.to_csv(csv_path, index=False)
print(f"\n✅ CSV file saved: {csv_path}")
print(f"✅ HQ face images saved in: {output_dir}")
