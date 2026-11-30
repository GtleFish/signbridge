import cv2
import mediapipe as mp
import numpy as np
import os
import urllib.request

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ==========================================
# 0. TẢI MODEL NẾU CHƯA CÓ
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, "assets", "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        print("Đang tải model hand_landmarker.task (~26MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Tải xong model.")

# ==========================================
# 1. KHỞI TẠO HAND LANDMARKER (API MỚI)
# ==========================================
def create_landmarker():
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def compute_position_velocity(raw_buffer):
    """
    Tính đặc trưng Position + Velocity cho một cửa sổ frames.

    Input : list of N frames, mỗi frame là list 126 floats (2 tay x 21 x 3)
    Output: np.array shape (N, 252)
              - 126 features đầu : vị trí  (position)
              - 126 features sau : vận tốc (velocity = pos_t - pos_{t-1})
                frame đầu tiên velocity = 0 (padding)
    """
    pos = np.array(raw_buffer, dtype=np.float32)   # (N, 126)
    vel = np.zeros_like(pos)                        # (N, 126)
    vel[1:] = pos[1:] - pos[:-1]                   # velocity từ frame 1 trở đi
    return np.concatenate([pos, vel], axis=1)       # (N, 252)


def extract_landmarks_from_video(video_path, output_dir, label_name, window_size=30):
    """
    Đọc video, trích xuất chuỗi 30 frames landmark (position + velocity) và lưu .npy.
    Mỗi mẫu shape: (30, 252).  Bước trượt S=5 để data augmentation.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở video {video_path}")
        return

    save_path = os.path.join(output_dir, label_name)
    os.makedirs(save_path, exist_ok=True)

    landmarker = create_landmarker()
    raw_buffer  = []   # lưu position thô (126,) mỗi frame
    sample_count = 0
    frame_index  = 0

    print(f"Đang xử lý video: {video_path} cho từ VSL: '{label_name}'...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        if timestamp_ms == 0:
            timestamp_ms = frame_index * 33
        frame_index += 1

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            # Position: 2 tay x 21 x 3 = 126, padding 0 nếu thiếu tay
            pos = []
            for i in range(2):
                if i < len(result.hand_landmarks):
                    for lm in result.hand_landmarks[i]:
                        pos.extend([lm.x, lm.y, lm.z])
                else:
                    pos.extend([0.0] * 63)

            raw_buffer.append(pos)

            # Đủ window_size -> tính position+velocity rồi lưu
            if len(raw_buffer) == window_size:
                sample = compute_position_velocity(raw_buffer)   # (30, 252)
                sample_count += 1
                npy_filename = os.path.join(save_path, f"{label_name}_{sample_count}.npy")
                np.save(npy_filename, sample)
                raw_buffer = raw_buffer[5:]   # bước trượt S=5

    landmarker.close()
    cap.release()
    print(f"-> Hoàn thành! Đã tạo {sample_count} mẫu (30, 252) cho từ '{label_name}'.")


# ==========================================
# CHẠY THỬ NGHIỆM TRÍCH XUẤT
# ==========================================
if __name__ == "__main__":
    ensure_model()

    DATASET_DIR = os.path.join(BASE_DIR, "data", "dataset_vsl")

    # Dùng raw string (r"...") để tránh lỗi escape sequence trong đường dẫn Windows
    extract_landmarks_from_video(r"E:\TranKhanhDuy\doan\cam_on.mp4", DATASET_DIR, label_name="CAM_ON")
    extract_landmarks_from_video(r"E:\TranKhanhDuy\doan\bao_nhieu_tien.mp4", DATASET_DIR, label_name="BAO_NHIEU_TIEN")
    extract_landmarks_from_video(r"E:\TranKhanhDuy\doan\background.mp4", DATASET_DIR, label_name="BACKGROUND")
