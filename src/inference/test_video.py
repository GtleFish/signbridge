"""
test_video.py
=============
Chạy luồng nhận diện VSL giống hệt main.py nhưng đọc từ file video
thay vì webcam.

Cách dùng:
    py -3.11 src/inference/test_video.py <đường_dẫn_video>

Ví dụ:
    py -3.11 src/inference/test_video.py E:\\TranKhanhDuy\\doan\\bao_nhieu_tien.mp4
    py -3.11 src/inference/test_video.py test_camon.mp4

Phím tắt khi đang chạy:
    SPACE  – tạm dừng / tiếp tục
    q/ESC  – thoát
    ← →    – tua lùi / tua tới 5 giây  (chỉ hỗ trợ nếu codec cho phép)
"""

import sys
import cv2
import mediapipe as mp
import numpy as np
import time
import os

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from tensorflow.keras.models import load_model
from collections import deque, Counter

# ─────────────────────────────────────────
# 0. ĐƯỜNG DẪN MODEL
# ─────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAND_MODEL_PATH = os.path.join(BASE_DIR, "assets", "hand_landmarker.task")
VSL_MODEL_PATH  = os.path.join(BASE_DIR, "models", "release", "vsl_model.keras")
ACTIONS_PATH    = os.path.join(BASE_DIR, "models", "release", "actions.npy")


# ─────────────────────────────────────────
# 1. TIỀN XỬ LÝ (copy từ main.py)
# ─────────────────────────────────────────
def wrist_relative(landmarks_flat: list) -> list:
    """Chuẩn hóa tọa độ 2 tay về gốc cổ tay (Landmark 0)."""
    out = []
    for hand_start in [0, 63]:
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
    """Position + Velocity → (N, 252)."""
    pos = np.array(raw_buffer, dtype=np.float32)
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    return np.concatenate([pos, vel], axis=1)


# ─────────────────────────────────────────
# 2. STREAM PROCESSOR (copy từ main.py)
# ─────────────────────────────────────────
class SignBridgeStreamProcessor:
    def __init__(self, vsl_model, actions,
                 window_size=30, voting_size=7, threshold=0.85):
        self.W         = window_size
        self.B         = voting_size
        self.threshold = threshold
        self.model     = vsl_model
        self.actions   = actions
        self.frame_buffer      = []
        self.voting_queue      = deque(maxlen=self.B)
        self.last_emitted_sign = ""

    def predict(self, raw_buffer):
        features = compute_position_velocity(raw_buffer)
        X        = features[np.newaxis, ...]
        probs    = self.model.predict(X, verbose=0)[0]
        idx      = int(np.argmax(probs))
        return self.actions[idx], float(probs[idx])

    def process_frame(self, pos_126: list):
        t0 = time.time()
        self.frame_buffer.append(pos_126)
        if len(self.frame_buffer) > self.W:
            self.frame_buffer.pop(0)

        if len(self.frame_buffer) < self.W:
            return self.last_emitted_sign, 0.0, (time.time() - t0) * 1000

        pred_class, confidence = self.predict(self.frame_buffer)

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
                self.last_emitted_sign = ""

        return self.last_emitted_sign, confidence, (time.time() - t0) * 1000


# ─────────────────────────────────────────
# 3. VẼ LANDMARKS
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
# 4. MAIN
# ─────────────────────────────────────────
def run(video_path: str):
    # Kiểm tra file video
    if not os.path.exists(video_path):
        print(f"Lỗi: Không tìm thấy video '{video_path}'")
        sys.exit(1)

    # Kiểm tra model
    for path, name in [(HAND_MODEL_PATH, "hand_landmarker.task"),
                       (VSL_MODEL_PATH,  "vsl_model.keras"),
                       (ACTIONS_PATH,    "actions.npy")]:
        if not os.path.exists(path):
            print(f"Lỗi: Không tìm thấy '{name}'. Hãy chạy train_model.py trước!")
            sys.exit(1)

    # Nạp model
    print("Đang nạp model VSL...")
    vsl_model = load_model(VSL_MODEL_PATH)
    actions   = np.load(ACTIONS_PATH, allow_pickle=True)
    print(f"Nhãn: {list(actions)}")

    processor = SignBridgeStreamProcessor(
        vsl_model=vsl_model, actions=actions,
        window_size=vsl_model.input_shape[1], voting_size=3, threshold=0.70,
    )

    # HandLandmarker – VIDEO mode (timestamp bắt buộc tăng dần)
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    # Delay giữa các frame để phát đúng tốc độ gốc (tối thiểu 1ms)
    frame_delay  = max(1, int(1000 / video_fps))

    frame_index = 0
    prev_time   = 0.0
    paused      = False

    print(f"\nVideo: {os.path.basename(video_path)}")
    print(f"Độ dài: {total_frames} frames @ {video_fps:.1f} fps")
    print("SPACE=tạm dừng | q/ESC=thoát\n")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                # Hết video – tua lại đầu
                print("Hết video, tua lại từ đầu...")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                processor.frame_buffer.clear()
                processor.voting_queue.clear()
                processor.last_emitted_sign = ""
                frame_index = 0
                continue

        # ── Xử lý frame ──────────────────────
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Dùng timestamp từ video (chính xác hơn frame_index * 33)
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        if timestamp_ms == 0:
            timestamp_ms = frame_index * int(1000 / video_fps)
        frame_index += 1

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        detected_label = ""
        confidence     = 0.0
        latency_ms     = 0.0

        if result.hand_landmarks:
            draw_landmarks(frame, result)

            raw_pos = []
            for i in range(2):
                if i < len(result.hand_landmarks):
                    for lm in result.hand_landmarks[i]:
                        raw_pos.extend([lm.x, lm.y, lm.z])
                else:
                    raw_pos.extend([0.0] * 63)

            pos_126 = raw_pos   # dataset train không dùng wrist centering
            detected_label, confidence, latency_ms = processor.process_frame(pos_126)

        # ── Tính FPS hiển thị ─────────────────
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if prev_time > 0 else 0.0
        prev_time = curr_time

        # Thanh tiến trình video
        current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        progress      = current_frame / max(total_frames, 1)
        bar_w         = frame.shape[1] - 20
        cv2.rectangle(frame, (10, frame.shape[0] - 18),
                      (10 + bar_w, frame.shape[0] - 8), (60, 60, 60), -1)
        cv2.rectangle(frame, (10, frame.shape[0] - 18),
                      (10 + int(bar_w * progress), frame.shape[0] - 8),
                      (0, 200, 100), -1)
        elapsed_s = current_frame / video_fps
        total_s   = total_frames  / video_fps
        cv2.putText(frame,
                    f"{int(elapsed_s//60):02d}:{int(elapsed_s%60):02d} / "
                    f"{int(total_s//60):02d}:{int(total_s%60):02d}",
                    (10, frame.shape[0] - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        # ── HUD ──────────────────────────────
        cv2.rectangle(frame, (0, 0), (500, 145), (0, 0, 0), -1)

        sign_text  = detected_label if detected_label else "---"
        sign_color = (0, 255, 0) if detected_label else (120, 120, 120)
        cv2.putText(frame, f"VSL: {sign_text}", (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, sign_color, 2)

        if confidence > 0:
            bar_conf  = int(confidence * 200)
            bar_color = (0, 220, 0) if confidence >= 0.85 else (0, 165, 255)
            cv2.rectangle(frame, (15, 60), (215, 80), (50, 50, 50), -1)
            cv2.rectangle(frame, (15, 60), (15 + bar_conf, 80), bar_color, -1)
            cv2.putText(frame, f"{confidence*100:.1f}%", (220, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, bar_color, 1)

        fps_color = (0, 255, 0) if fps >= 15 else (0, 0, 255)
        cv2.putText(frame, f"FPS: {int(fps)}", (15, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
        cv2.putText(frame, f"Latency: {latency_ms:.1f} ms", (15, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        if paused:
            cv2.putText(frame, "|| PAUSE", (frame.shape[1] - 150, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

        cv2.imshow(f"SignBridge – {os.path.basename(video_path)}", frame)

        key = cv2.waitKey(frame_delay) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord(' '):
            paused = not paused

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Cách dùng: py -3.11 src/inference/test_video.py <đường_dẫn_video>")
        print("Ví dụ   : py -3.11 src/inference/test_video.py test_camon.mp4")
        sys.exit(1)

    run(sys.argv[1])
