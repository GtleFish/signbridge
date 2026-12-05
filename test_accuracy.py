"""
test_accuracy.py
================
Đánh giá độ chính xác model VSL trên 1 file video.

Pipeline giống hệt main.py / test_video.py:
  - MediaPipe HandLandmarker (VIDEO mode)
  - Sliding window W=30, Position+Velocity 252D
  - LSTM predict, threshold=0.70, majority voting B=3

Chạy:
    py -3.11 test_accuracy.py <video_path> [expected_label]

Ví dụ:
    py -3.11 test_accuracy.py bao_nhieu_tien.mp4 BAO_NHIEU_TIEN
"""
import sys, os, cv2, time
import numpy as np
from collections import deque, Counter

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_PATH = os.path.join(BASE_DIR, "assets", "hand_landmarker.task")
MODEL_DIR       = os.environ.get("SIGNBRIDGE_MODEL_DIR") or os.path.join(BASE_DIR, "models", "release")
VSL_MODEL_PATH  = os.path.join(MODEL_DIR, "vsl_model.keras")
ACTIONS_PATH    = os.path.join(MODEL_DIR, "actions.npy")

# ── Args ─────────────────────────────────────────────────────────────────────
if len(sys.argv) < 2:
    sys.exit("Usage: py -3.11 test_accuracy.py <video_path> [expected_label]")
video_path     = sys.argv[1]
expected_label = sys.argv[2].upper() if len(sys.argv) > 2 else None

# ── Kiểm tra file ─────────────────────────────────────────────────────────────
for p, n in [(HAND_MODEL_PATH, "hand_landmarker.task"),
             (VSL_MODEL_PATH,  "vsl_model.keras"),
             (ACTIONS_PATH,    "actions.npy"),
             (video_path,      "video")]:
    if not os.path.exists(p):
        print(f"[LỖI] Không tìm thấy: {n}  ({p})")
        sys.exit(1)

# ── Nạp model ─────────────────────────────────────────────────────────────────
print("Đang nạp model VSL...")
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from tensorflow.keras.models import load_model

model   = load_model(VSL_MODEL_PATH, compile=False)
actions = np.load(ACTIONS_PATH, allow_pickle=False)
actions = np.array([str(a) for a in actions])  # chuẩn hoá sang str
print(f"Nhãn ({len(actions)}): {list(actions)}")
print(f"Input shape: {model.input_shape}\n")

# ── Tiền xử lý ────────────────────────────────────────────────────────────────
def pos_vel(buf):
    pos = np.array(buf, dtype=np.float32)
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    return np.concatenate([pos, vel], axis=1)   # (N, 252)

# ── HandLandmarker ─────────────────────────────────────────────────────────────
options = mp_vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = mp_vision.HandLandmarker.create_from_options(options)

# ── Sliding window + voting ────────────────────────────────────────────────────
WINDOW    = model.input_shape[1]
THRESHOLD = 0.70
VOTE_SIZE = 3

raw_buffer   = []
voting_queue = deque(maxlen=VOTE_SIZE)
last_sign    = ""

# ── Thống kê ─────────────────────────────────────────────────────────────────
cap         = cv2.VideoCapture(video_path)
video_fps   = cap.get(cv2.CAP_PROP_FPS) or 30
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_index  = 0

hand_frames   = 0       # số frame có tay
pred_frames   = 0       # số frame đã predict (buffer đủ 30)
conf_all      = []      # confidence mỗi lần predict
pred_counts   = Counter()   # đếm từng nhãn xuất hiện
sign_changes  = []      # (frame, sign, conf) mỗi lần nhãn thay đổi

print(f"Video: {os.path.basename(video_path)}")
print(f"Tổng frames: {total_frames}  |  FPS: {video_fps:.1f}\n")
print(f"{'Frame':>6}  {'Tay':>5}  {'Pred':>20}  {'Conf':>6}  {'Vote sign':>20}")
print("-" * 68)

t0 = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts_ms    = int(cap.get(cv2.CAP_PROP_POS_MSEC))
    if ts_ms == 0:
        ts_ms = frame_index * int(1000 / video_fps)
    frame_index += 1

    result = landmarker.detect_for_video(mp_image, ts_ms)

    if not result.hand_landmarks:
        continue

    hand_frames += 1

    # Trích xuất position 126D (2 tay, padding 0 nếu thiếu)
    raw = []
    for i in range(2):
        if i < len(result.hand_landmarks):
            for lm in result.hand_landmarks[i]:
                raw.extend([lm.x, lm.y, lm.z])
        else:
            raw.extend([0.0] * 63)

    raw_buffer.append(raw)
    if len(raw_buffer) > WINDOW:
        raw_buffer.pop(0)
    if len(raw_buffer) < WINDOW:
        continue

    # Predict
    feat  = pos_vel(raw_buffer)
    probs = model.predict(feat[np.newaxis, ...], verbose=0)[0]
    idx   = int(np.argmax(probs))
    conf  = float(probs[idx])
    pred  = actions[idx]
    pred_frames += 1
    conf_all.append(conf)
    pred_counts[pred] += 1

    # Majority voting
    if conf >= THRESHOLD and pred != "BACKGROUND":
        voting_queue.append(pred)
    else:
        voting_queue.append("BACKGROUND")

    vote_sign = ""
    if voting_queue:
        most_common, count = Counter(voting_queue).most_common(1)[0]
        if most_common != "BACKGROUND" and count >= max(1, len(voting_queue) // 2 + 1):
            vote_sign = most_common
        elif most_common == "BACKGROUND" and count == len(voting_queue):
            vote_sign = ""
        else:
            vote_sign = last_sign

    if vote_sign != last_sign:
        sign_changes.append((frame_index, vote_sign, conf))
        last_sign = vote_sign

    # In mỗi 30 frame
    if frame_index % 30 == 0:
        print(f"{frame_index:>6}  {len(result.hand_landmarks):>5}  "
              f"{pred:>20}  {conf:>5.1%}  {vote_sign or '---':>20}")

landmarker.close()
cap.release()
elapsed = time.time() - t0

# ── TÓM TẮT ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 68)
print("  KẾT QUẢ ĐÁNH GIÁ")
print("=" * 68)
print(f"  Video            : {os.path.basename(video_path)}")
print(f"  Thời gian xử lý  : {elapsed:.1f}s")
print(f"  Tổng frames      : {total_frames}")
print(f"  Frames có tay    : {hand_frames}  ({hand_frames/max(total_frames,1)*100:.1f}%)")
print(f"  Frames predict   : {pred_frames}")

if conf_all:
    print(f"\n  Confidence trung bình  : {np.mean(conf_all):.3f}  ({np.mean(conf_all)*100:.1f}%)")
    print(f"  Confidence cao nhất    : {np.max(conf_all):.3f}  ({np.max(conf_all)*100:.1f}%)")
    print(f"  Confidence thấp nhất   : {np.min(conf_all):.3f}  ({np.min(conf_all)*100:.1f}%)")
    print(f"  Frames conf ≥ 0.70     : {sum(c>=0.70 for c in conf_all)} / {pred_frames}  "
          f"({sum(c>=0.70 for c in conf_all)/max(pred_frames,1)*100:.1f}%)")
    print(f"  Frames conf ≥ 0.85     : {sum(c>=0.85 for c in conf_all)} / {pred_frames}  "
          f"({sum(c>=0.85 for c in conf_all)/max(pred_frames,1)*100:.1f}%)")

print(f"\n  Phân bố nhãn dự đoán (top 5):")
for label, count in pred_counts.most_common(5):
    pct = count / max(pred_frames, 1) * 100
    bar = "█" * int(pct / 2)
    print(f"    {label:<22} {count:>4} frames  ({pct:5.1f}%)  {bar}")

print(f"\n  Thay đổi nhãn (majority voting):")
if sign_changes:
    for fr, sign, conf in sign_changes:
        marker = ""
        if expected_label:
            marker = "  ✓" if sign == expected_label else ("  ✗" if sign else "")
        print(f"    Frame {fr:>4}: '{sign or '(trống)'}' (conf={conf:.2f}){marker}")
else:
    print("    Không có nhãn nào vượt ngưỡng.")

if expected_label:
    total_correct = pred_counts.get(expected_label, 0)
    pct_correct   = total_correct / max(pred_frames, 1) * 100
    top_pred      = pred_counts.most_common(1)[0][0] if pred_counts else "—"
    print(f"\n  Nhãn kỳ vọng  : {expected_label}")
    print(f"  Frame dự đúng : {total_correct} / {pred_frames}  ({pct_correct:.1f}%)")
    print(f"  Nhãn xuất hiện nhiều nhất: {top_pred}")
    print(f"  Đánh giá: {'✓ ĐẠT' if top_pred == expected_label else '✗ KHÔNG ĐẠT (top-1 sai)'}")

print("=" * 68)
