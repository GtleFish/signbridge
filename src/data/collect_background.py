"""
collect_background.py
=====================
Thu thập dữ liệu lớp BACKGROUND (tay rảnh / không thực hiện cử chỉ).

Hỗ trợ 2 chế độ:
  1. Webcam  : Tự động quay và lưu mẫu khi phát hiện tay đứng yên.
  2. Video   : Đọc file video rảnh tay, bóc tách landmark rồi lưu .npy.

Mỗi mẫu lưu ra là np.array shape (30, 252):
  - 252D = 126D position (wrist-relative) + 126D velocity (delta)
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import urllib.request
import time

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ─────────────────────────────────────────
# CẤU HÌNH
# ─────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH   = os.path.join(BASE_DIR, "assets", "hand_landmarker.task")
MODEL_URL    = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DATASET_DIR  = os.path.join(BASE_DIR, "data", "dataset_vsl", "BACKGROUND")
WINDOW_SIZE  = 30   # số frames mỗi mẫu
SLIDE_STEP   = 5    # bước trượt để data augmentation
TARGET_SAMPLES = 60 # số mẫu muốn thu thập (chế độ webcam)

os.makedirs(DATASET_DIR, exist_ok=True)


# ─────────────────────────────────────────
# TIỆN ÍCH
# ─────────────────────────────────────────
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Đang tải hand_landmarker.task (~26MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Tải xong.")


def create_landmarker(mode: str):
    """Tạo HandLandmarker theo mode VIDEO hoặc IMAGE."""
    running_mode = (mp_vision.RunningMode.VIDEO
                    if mode == "video"
                    else mp_vision.RunningMode.IMAGE)
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=running_mode,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def wrist_relative(landmarks_flat: list) -> list:
    """
    Chuẩn hóa tọa độ về gốc cổ tay (Landmark 0) của mỗi tay.
    Input : list 126 floats  [tay0_lm0_x, tay0_lm0_y, tay0_lm0_z,
                               tay0_lm1_x, ..., tay1_lm20_z]
    Output: list 126 floats (tọa độ tương đối)
    """
    out = []
    for hand_start in [0, 63]:          # tay 0 bắt đầu ở index 0, tay 1 ở 63
        wx = landmarks_flat[hand_start + 0]
        wy = landmarks_flat[hand_start + 1]
        wz = landmarks_flat[hand_start + 2]
        for i in range(21):
            idx = hand_start + i * 3
            out.extend([
                landmarks_flat[idx]     - wx,
                landmarks_flat[idx + 1] - wy,
                landmarks_flat[idx + 2] - wz,
            ])
    return out


def compute_position_velocity(raw_buffer: list) -> np.ndarray:
    """
    Input : list of N frames, mỗi frame là list 126 floats (wrist-relative)
    Output: np.array (N, 252)  = [position | velocity]
    """
    pos = np.array(raw_buffer, dtype=np.float32)   # (N, 126)
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    return np.concatenate([pos, vel], axis=1)       # (N, 252)


def extract_pos(result) -> list | None:
    """Trích xuất position 126D (wrist-relative) từ kết quả MediaPipe."""
    if not result.hand_landmarks:
        return None
    raw = []
    for i in range(2):
        if i < len(result.hand_landmarks):
            for lm in result.hand_landmarks[i]:
                raw.extend([lm.x, lm.y, lm.z])
        else:
            raw.extend([0.0] * 63)
    return wrist_relative(raw)


def save_sample(raw_buffer: list, sample_count: int) -> int:
    """Tính 252D rồi lưu file .npy, trả về sample_count mới."""
    sample = compute_position_velocity(raw_buffer)
    sample_count += 1
    path = os.path.join(DATASET_DIR, f"BACKGROUND_{sample_count}.npy")
    np.save(path, sample)
    return sample_count


# ─────────────────────────────────────────
# CHẾ ĐỘ 1 – WEBCAM
# ─────────────────────────────────────────
def collect_from_webcam():
    """
    Quay webcam, thu thập mẫu BACKGROUND.
    Nhấn SPACE để bắt đầu/dừng thu thập, 'q'/ESC để thoát.
    """
    landmarker   = create_landmarker("video")
    cap          = cv2.VideoCapture(0)
    raw_buffer   = []
    sample_count = len([f for f in os.listdir(DATASET_DIR) if f.endswith(".npy")])
    frame_index  = 0
    collecting   = False

    print(f"[WEBCAM] Mẫu hiện có: {sample_count}. Mục tiêu: {TARGET_SAMPLES}")
    print("Nhấn SPACE để bật/tắt thu thập | 'q' / ESC để thoát")

    while sample_count < TARGET_SAMPLES:
        ret, frame = cap.read()
        if not ret:
            break

        frame     = cv2.flip(frame, 1)
        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        if timestamp_ms == 0:
            timestamp_ms = frame_index * 33
        frame_index += 1

        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        pos    = extract_pos(result)

        if collecting and pos is not None:
            raw_buffer.append(pos)
            if len(raw_buffer) == WINDOW_SIZE:
                sample_count = save_sample(raw_buffer, sample_count)
                print(f"  Đã lưu mẫu {sample_count}/{TARGET_SAMPLES}")
                raw_buffer = raw_buffer[SLIDE_STEP:]

        # Hiển thị trạng thái
        status_color = (0, 255, 0) if collecting else (0, 0, 200)
        status_text  = "THU THAP" if collecting else "TAM DUNG"
        cv2.rectangle(frame, (0, 0), (640, 50), (0, 0, 0), -1)
        cv2.putText(frame, f"[{status_text}] Mau: {sample_count}/{TARGET_SAMPLES}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
        cv2.imshow("Thu thap BACKGROUND", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            collecting = not collecting
            raw_buffer = []
        elif key in (ord('q'), 27):
            break

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nHoàn thành! Tổng mẫu BACKGROUND: {sample_count}")


# ─────────────────────────────────────────
# CHẾ ĐỘ 2 – VIDEO
# ─────────────────────────────────────────
def collect_from_video(video_path: str):
    """Đọc video rảnh tay, bóc tách landmark, lưu mẫu BACKGROUND."""
    landmarker   = create_landmarker("video")
    cap          = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Lỗi: Không mở được {video_path}")
        return

    raw_buffer   = []
    sample_count = len([f for f in os.listdir(DATASET_DIR) if f.endswith(".npy")])
    frame_index  = 0

    print(f"Đang xử lý video: {video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        if timestamp_ms == 0:
            timestamp_ms = frame_index * 33
        frame_index += 1

        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        pos    = extract_pos(result)

        if pos is not None:
            raw_buffer.append(pos)
            if len(raw_buffer) == WINDOW_SIZE:
                sample_count = save_sample(raw_buffer, sample_count)
                raw_buffer   = raw_buffer[SLIDE_STEP:]

    landmarker.close()
    cap.release()
    print(f"-> Hoàn thành! Đã tạo {sample_count} mẫu BACKGROUND.")


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────
if __name__ == "__main__":
    ensure_model()

    # ── Chọn chế độ ──────────────────────
    # Chế độ 1: Thu từ webcam (mặc định)
    collect_from_webcam()

    # Chế độ 2: Thu từ video (bỏ comment dòng dưới nếu muốn dùng)
    # collect_from_video(r"E:\TranKhanhDuy\doan\background.mp4")
