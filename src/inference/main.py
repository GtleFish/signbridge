"""
main.py — Nhận diện từ webcam
Pipeline nhận diện VSL thời gian thực qua Webcam.

Luồng xử lý mỗi frame:
  1. MediaPipe HandLandmarker → tọa độ 2 tay (126D thô)
  2. Wrist-relative Normalization → tọa độ tương đối gốc cổ tay
  3. Sliding Window (W=30) → cửa sổ 30 frames
  4. Tính Position + Velocity (252D)
  5. LSTM Model → xác suất các nhãn
  6. Confidence Threshold (≥ 0.85) + Majority Voting → nhãn cuối
  7. Hiển thị kết quả lên màn hình OpenCV
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import urllib.request
import os
from collections import deque, Counter

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────
# 0. ĐƯỜNG DẪN FILE
# ─────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAND_MODEL_PATH = os.path.join(BASE_DIR, "assets", "hand_landmarker.task")
HAND_MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
VSL_MODEL_PATH  = os.path.join(BASE_DIR, "models", "release", "vsl_model.keras")
ACTIONS_PATH    = os.path.join(BASE_DIR, "models", "release", "actions.npy")


def download_hand_model():
    if not os.path.exists(HAND_MODEL_PATH):
        print("Đang tải model hand_landmarker.task (~26MB)...")
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
        print("Tải xong.")


# ─────────────────────────────────────────
# 1. TIỀN XỬ LÝ: WRIST-RELATIVE + VELOCITY
# ─────────────────────────────────────────
def wrist_relative(landmarks_flat: list) -> list:
    """
    Chuẩn hóa tọa độ 2 tay về gốc cổ tay (Landmark 0) của mỗi tay.

    Input : list 126 floats [tay0_lm0_x/y/z, ..., tay1_lm20_x/y/z]
    Output: list 126 floats (tọa độ tương đối, bất biến với vị trí trên màn hình)
    """
    out = []
    for hand_start in [0, 63]:          # tay 0: index 0–62, tay 1: index 63–125
        wx = landmarks_flat[hand_start]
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
    Tính đặc trưng Position + Velocity cho cửa sổ N frames.

    Input : list N frames, mỗi frame là list 126 floats (wrist-relative)
    Output: np.array (N, 252)
              col 0–125  : position wrist-relative
              col 126–251: velocity (pos_t – pos_{t-1}), frame 0 = 0
    """
    pos = np.array(raw_buffer, dtype=np.float32)   # (N, 126)
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    return np.concatenate([pos, vel], axis=1)       # (N, 252)


# ─────────────────────────────────────────
# 2. STREAM PROCESSOR
# ─────────────────────────────────────────
class SignBridgeStreamProcessor:
    """
    Nhận từng frame landmark, duy trì sliding window W=30,
    suy luận model LSTM và lọc qua majority voting.
    """

    def __init__(self, vsl_model, actions,
                 window_size=30, voting_size=7, threshold=0.70):
        self.W         = window_size
        self.B         = voting_size
        self.threshold = threshold        # ngưỡng confidence tối thiểu
        self.model     = vsl_model
        self.actions   = actions

        self.frame_buffer      = []       # lưu position wrist-relative (126D)
        self.voting_queue      = deque(maxlen=self.B)
        self.last_emitted_sign = ""       # nhãn cuối được phát ra

    def predict(self, raw_buffer: list):
        """Tính 252D rồi suy luận model, trả về (nhãn, confidence)."""
        features = compute_position_velocity(raw_buffer)   # (30, 252)
        X        = features[np.newaxis, ...]               # (1, 30, 252)
        probs    = self.model.predict(X, verbose=0)[0]
        idx      = int(np.argmax(probs))
        return self.actions[idx], float(probs[idx])

    def process_frame(self, pos_126: list):
        """
        Nhận vector position 126D (wrist-relative) của 1 frame.
        Trả về: (nhãn hiển thị, confidence, latency_ms)
        """
        t0 = time.time()

        # 1. Cập nhật sliding window
        self.frame_buffer.append(pos_126)
        if len(self.frame_buffer) > self.W:
            self.frame_buffer.pop(0)

        # Chưa đủ 30 frames → trả về nhãn cũ
        if len(self.frame_buffer) < self.W:
            return self.last_emitted_sign, 0.0, (time.time() - t0) * 1000

        # 2. Suy luận
        pred_class, confidence = self.predict(self.frame_buffer)

        # 3. Lọc theo ngưỡng confidence
        #    BACKGROUND luôn được đưa vào queue để át các nhãn giả
        if confidence >= self.threshold and pred_class != "BACKGROUND":
            self.voting_queue.append(pred_class)
        else:
            self.voting_queue.append("BACKGROUND")

        # 4. Majority voting – xét ngay khi queue có ít nhất 1 phần tử
        if len(self.voting_queue) > 0:
            vote_counts = Counter(self.voting_queue)
            most_common, count = vote_counts.most_common(1)[0]
            if most_common != "BACKGROUND" and count >= max(1, len(self.voting_queue) // 2 + 1):
                self.last_emitted_sign = most_common
            elif most_common == "BACKGROUND" and count == len(self.voting_queue):
                self.last_emitted_sign = ""   # reset chỉ khi toàn queue là BACKGROUND

        return self.last_emitted_sign, confidence, (time.time() - t0) * 1000


# ─────────────────────────────────────────
# 3. VẼ LANDMARKS (OpenCV)
# ─────────────────────────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

def draw_landmarks(frame, detection_result):
    h, w = frame.shape[:2]
    for hand_lms in detection_result.hand_landmarks:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
        for s, e in HAND_CONNECTIONS:
            cv2.line(frame, pts[s], pts[e], (0, 200, 255), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (255, 255, 255), -1)
            cv2.circle(frame, pt, 4, (0, 150, 255), 1)


# ─────────────────────────────────────────
# 4. CHƯƠNG TRÌNH CHÍNH
# ─────────────────────────────────────────
def main():
    download_hand_model()

    # Kiểm tra model và nhãn tồn tại
    for path, name in [(VSL_MODEL_PATH, "vsl_model.keras"),
                       (ACTIONS_PATH,   "actions.npy")]:
        if not os.path.exists(path):
            print(f"Lỗi: Không tìm thấy '{name}'. Hãy chạy train_model.py trước!")
            return

    # Nạp model VSL
    print("Đang nạp model VSL...")
    vsl_model = load_model(VSL_MODEL_PATH)
    actions   = np.load(ACTIONS_PATH, allow_pickle=True)
    print(f"Nhãn: {list(actions)}")

    processor = SignBridgeStreamProcessor(
        vsl_model=vsl_model,
        actions=actions,
        window_size=vsl_model.input_shape[1],
        voting_size=3,          # giảm từ 7 → 3: chỉ cần 3 dự đoán liên tiếp
        threshold=0.70,         # chỉ nhận diện khi confidence ≥ 70%
    )

    # Khởi tạo Hand Landmarker
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    # Mở Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Lỗi: Không thể truy cập Webcam!")
        return

    prev_time   = 0.0
    frame_index = 0

    print("\n=== SIGNBRIDGE POC – VSL REAL-TIME ===")
    print("Nhấn 'q' hoặc ESC để thoát.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame    = cv2.flip(frame, 1)
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Timestamp tăng dần (bắt buộc cho VIDEO mode)
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        if timestamp_ms == 0:
            timestamp_ms = frame_index * 33
        frame_index += 1

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        detected_label = ""
        confidence     = 0.0
        latency_ms     = 0.0

        if result.hand_landmarks:
            draw_landmarks(frame, result)

            # Trích xuất position 126D (2 tay, padding 0 nếu thiếu tay)
            raw_pos = []
            for i in range(2):
                if i < len(result.hand_landmarks):
                    for lm in result.hand_landmarks[i]:
                        raw_pos.extend([lm.x, lm.y, lm.z])
                else:
                    raw_pos.extend([0.0] * 63)

            # Wrist centering chưa áp dụng (khớp với dataset hiện tại)
            pos_126 = raw_pos

            detected_label, confidence, latency_ms = processor.process_frame(pos_126)

        # ── Tính FPS ──────────────────────────
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if prev_time > 0 else 0.0
        prev_time = curr_time

        # ── HUD (heads-up display) ─────────────
        cv2.rectangle(frame, (0, 0), (500, 145), (0, 0, 0), -1)

        # Nhãn VSL (chỉ hiển thị khi không phải BACKGROUND và có nhãn)
        sign_text  = detected_label if detected_label else "---"
        sign_color = (0, 255, 0) if detected_label else (120, 120, 120)
        cv2.putText(frame, f"VSL: {sign_text}", (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, sign_color, 2)

        # Thanh confidence
        if confidence > 0:
            bar_w = int(confidence * 200)
            bar_color = (0, 220, 0) if confidence >= 0.85 else (0, 165, 255)
            cv2.rectangle(frame, (15, 60), (215, 80), (50, 50, 50), -1)
            cv2.rectangle(frame, (15, 60), (15 + bar_w, 80), bar_color, -1)
            cv2.putText(frame, f"{confidence*100:.1f}%", (220, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, bar_color, 1)

        # FPS và latency
        fps_color = (0, 255, 0) if fps >= 15 else (0, 0, 255)
        cv2.putText(frame, f"FPS: {int(fps)}", (15, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
        cv2.putText(frame, f"Latency: {latency_ms:.1f} ms", (15, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        cv2.imshow("SignBridge PoC – VSL Real-time", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
