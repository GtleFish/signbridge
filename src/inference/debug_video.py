"""
debug_video.py
==============
Chạy pipeline nhận diện trên video và in chi tiết từng bước để tìm nguyên nhân
không nhận diện được.

Cách dùng:
    py -3.11 src/inference/debug_video.py <đường_dẫn_video>
"""

import sys, os, cv2, time
import mediapipe as mp
import numpy as np
from collections import deque, Counter
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from tensorflow.keras.models import load_model

BASE_DIR        = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAND_MODEL_PATH = os.path.join(BASE_DIR, "assets", "hand_landmarker.task")
VSL_MODEL_PATH  = os.path.join(BASE_DIR, "models", "release", "vsl_model.keras")
ACTIONS_PATH    = os.path.join(BASE_DIR, "models", "release", "actions.npy")

# ── Tiền xử lý ────────────────────────────────────────────────────────────────
def wrist_relative(flat):
    out = []
    for h in [0, 63]:
        wx, wy, wz = flat[h], flat[h+1], flat[h+2]
        for i in range(21):
            idx = h + i*3
            out.extend([flat[idx]-wx, flat[idx+1]-wy, flat[idx+2]-wz])
    return out

def pos_vel(buf):
    pos = np.array(buf, dtype=np.float32)
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    return np.concatenate([pos, vel], axis=1)

# ── Kiểm tra file ─────────────────────────────────────────────────────────────
video_path = sys.argv[1] if len(sys.argv) > 1 else r"E:\TranKhanhDuy\doan\bao_nhieu_tien.mp4"
for p, n in [(HAND_MODEL_PATH,"hand_landmarker.task"),
             (VSL_MODEL_PATH,"vsl_model.keras"),
             (ACTIONS_PATH,"actions.npy"),
             (video_path, "video")]:
    if not os.path.exists(p):
        print(f"[LỖI] Không tìm thấy: {n} ({p})")
        sys.exit(1)

# ── Nạp model ─────────────────────────────────────────────────────────────────
print("Nạp model...")
model   = load_model(VSL_MODEL_PATH)
actions = np.load(ACTIONS_PATH, allow_pickle=True)
print(f"Nhãn: {list(actions)}")
print(f"Input shape model: {model.input_shape}")

# ── Nạp dataset mẫu để so sánh ────────────────────────────────────────────────
print("\n── Kiểm tra 1 mẫu từ dataset ──")
dataset_dir = os.path.join(BASE_DIR, "data", "dataset_vsl")
for action in actions:
    folder = os.path.join(dataset_dir, str(action))
    if not os.path.isdir(folder): continue
    files = [f for f in os.listdir(folder) if f.endswith(".npy")]
    if not files: continue
    sample = np.load(os.path.join(folder, files[0]))
    X      = sample[np.newaxis, ...]
    probs  = model.predict(X, verbose=0)[0]
    pred   = actions[np.argmax(probs)]
    conf   = float(np.max(probs))
    print(f"  {action}/{files[0]}  shape={sample.shape}  → pred={pred}  conf={conf:.3f}")
    print(f"    probs: { {a: f'{p:.3f}' for a,p in zip(actions,probs)} }")

# ── Chạy video ────────────────────────────────────────────────────────────────
print(f"\n── Chạy video: {video_path} ──")
options = mp_vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = mp_vision.HandLandmarker.create_from_options(options)

cap         = cv2.VideoCapture(video_path)
video_fps   = cap.get(cv2.CAP_PROP_FPS) or 30
frame_index = 0
raw_buffer  = []
WINDOW      = model.input_shape[1]

hand_detected = 0
total_frames  = 0
conf_list     = []

while True:
    ret, frame = cap.read()
    if not ret: break
    total_frames += 1

    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts_ms    = int(cap.get(cv2.CAP_PROP_POS_MSEC))
    if ts_ms == 0: ts_ms = frame_index * int(1000/video_fps)
    frame_index += 1

    result = landmarker.detect_for_video(mp_image, ts_ms)

    if result.hand_landmarks:
        hand_detected += 1
        raw_pos = []
        for i in range(2):
            if i < len(result.hand_landmarks):
                for lm in result.hand_landmarks[i]: raw_pos.extend([lm.x, lm.y, lm.z])
            else:
                raw_pos.extend([0.0]*63)

        pos = raw_pos  # khong dung wrist centering, khop voi dataset
        raw_buffer.append(pos)
        if len(raw_buffer) > WINDOW: raw_buffer.pop(0)

        if len(raw_buffer) == WINDOW:
            feat  = pos_vel(raw_buffer)
            probs = model.predict(feat[np.newaxis,...], verbose=0)[0]
            idx   = int(np.argmax(probs))
            conf  = float(probs[idx])
            pred  = actions[idx]
            conf_list.append(conf)

            # In chi tiết mỗi 30 frame
            if frame_index % 30 == 0:
                print(f"  frame {frame_index:4d} | hands={len(result.hand_landmarks)}"
                      f" | pred={pred:<20s} conf={conf:.3f}"
                      f" | probs={ {a: f'{p:.3f}' for a,p in zip(actions,probs)} }")

landmarker.close()
cap.release()

# ── Tóm tắt ───────────────────────────────────────────────────────────────────
print(f"\n── TÓM TẮT ──")
print(f"  Tổng frames    : {total_frames}")
print(f"  Frames có tay  : {hand_detected} ({hand_detected/max(total_frames,1)*100:.1f}%)")
if conf_list:
    print(f"  Confidence TB  : {np.mean(conf_list):.3f}")
    print(f"  Confidence max : {np.max(conf_list):.3f}")
    print(f"  Conf >= 0.85   : {sum(c>=0.85 for c in conf_list)} / {len(conf_list)} frames")
    print(f"  Conf >= 0.70   : {sum(c>=0.70 for c in conf_list)} / {len(conf_list)} frames")
else:
    print("  Không có frame nào đủ 30 frames buffer!")
