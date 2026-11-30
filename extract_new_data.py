"""
extract_new_data.py
===================
Trích xuất landmark từ toàn bộ video trong new_data/ → data/dataset_vsl/
Mỗi mẫu: shape (30, 252) = 126D position + 126D velocity, bước trượt S=5.

Chạy:
    py -3.11 extract_new_data.py
"""
import os
import sys

# Thêm src/ vào path để import video_to_dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "data"))

from video_to_dataset import extract_landmarks_from_video, ensure_model

NEW_DATA_DIR = os.path.join(BASE_DIR, "new_data")
DATASET_DIR  = os.path.join(BASE_DIR, "data", "dataset_vsl")

# Ánh xạ tên file → nhãn (uppercase)
videos = [
    (f, os.path.splitext(f)[0].upper())
    for f in sorted(os.listdir(NEW_DATA_DIR))
    if f.endswith(".mp4")
]

print(f"Tìm thấy {len(videos)} video trong new_data/\n")

ensure_model()

total_new = 0
for filename, label in videos:
    video_path = os.path.join(NEW_DATA_DIR, filename)

    # Đếm mẫu hiện có trước khi trích xuất
    label_dir   = os.path.join(DATASET_DIR, label)
    before      = len([f for f in os.listdir(label_dir) if f.endswith(".npy")]) if os.path.isdir(label_dir) else 0

    print(f"[{label}]  video: {filename}")
    extract_landmarks_from_video(video_path, DATASET_DIR, label_name=label)

    after  = len([f for f in os.listdir(label_dir) if f.endswith(".npy")]) if os.path.isdir(label_dir) else 0
    added  = after - before
    total_new += added
    print(f"  → +{added} mẫu mới  (tổng: {after})\n")

print(f"=== HOÀN THÀNH: tổng cộng +{total_new} mẫu mới trích xuất ===")
print(f"Chạy tiếp: py -3.11 src/training/train_model.py")
