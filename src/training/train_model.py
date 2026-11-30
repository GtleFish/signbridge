"""
train_model.py
==============
Đọc toàn bộ dataset (CAM_ON, BAO_NHIEU_TIEN, BACKGROUND),
huấn luyện mô hình LSTM và lưu ra vsl_model.keras + actions.npy.

Yêu cầu dataset shape: (30, 252) mỗi file .npy
  - 252D = 126D position wrist-relative + 126D velocity
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# ─────────────────────────────────────────
# 1. ĐỌC DATASET
# ─────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "data", "dataset_vsl")

# Tự động phát hiện tất cả nhãn có trong dataset_vsl/
# Lọc bỏ nhãn có ít hơn MIN_SAMPLES mẫu (không đủ để stratify train/test split)
MIN_SAMPLES = 3

all_dirs = sorted([
    f for f in os.listdir(DATA_PATH)
    if os.path.isdir(os.path.join(DATA_PATH, f))
])

# Đếm mẫu hợp lệ trước khi quyết định giữ/bỏ nhãn
valid_counts = {}
for d in all_dirs:
    npy_files = [f for f in os.listdir(os.path.join(DATA_PATH, d)) if f.endswith(".npy")]
    valid_counts[d] = len(npy_files)

skipped = [d for d, c in valid_counts.items() if c < MIN_SAMPLES]
if skipped:
    print(f"[BỎ QUA nhãn ít mẫu < {MIN_SAMPLES}]: {skipped}")

actions = np.array([d for d in all_dirs if valid_counts[d] >= MIN_SAMPLES])
label_map = {label: idx for idx, label in enumerate(actions)}

print(f"Các nhãn dùng để train ({len(actions)}): {list(actions)}")

sequences, labels = [], []

for action in actions:
    action_dir = os.path.join(DATA_PATH, action)
    files      = [f for f in os.listdir(action_dir) if f.endswith(".npy")]
    print(f"  {action}: {len(files)} mẫu")
    for npy_file in files:
        sample = np.load(os.path.join(action_dir, npy_file))
        # Kiểm tra shape đúng (30, 252)
        if sample.shape != (30, 252):
            print(f"    [BỎ QUA] {npy_file} có shape {sample.shape} không hợp lệ")
            continue
        sequences.append(sample)
        labels.append(label_map[action])

X = np.array(sequences, dtype=np.float32)   # (N, 30, 252)
y = to_categorical(labels, num_classes=len(actions)).astype(np.float32)

print(f"\nTổng mẫu: {len(X)}")
print(f"Shape X: {X.shape}, shape y: {y.shape}")

# ─────────────────────────────────────────
# 2. CHIA TRAIN / TEST
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ─────────────────────────────────────────
# 3. XÂY DỰNG MÔ HÌNH LSTM
# ─────────────────────────────────────────
# Input: (30 frames, 252 features)
#   = position wrist-relative (126D) + velocity / delta (126D)
model = Sequential([
    Input(shape=(30, 252)),

    # Lớp LSTM 1 – học đặc trưng thời gian cấp thấp
    LSTM(128, return_sequences=True, activation="tanh",
         recurrent_dropout=0.1),
    Dropout(0.3),

    # Lớp LSTM 2 – tổng hợp toàn chuỗi
    LSTM(64, return_sequences=False, activation="tanh",
         recurrent_dropout=0.1),
    Dropout(0.3),

    # Lớp Dense phân loại
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(len(actions), activation="softmax"),
], name="VSL_LSTM")

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["categorical_accuracy"],
)
model.summary()

# ─────────────────────────────────────────
# 4. CALLBACKS
# ─────────────────────────────────────────
callbacks = [
    # Dừng sớm nếu val_loss không cải thiện sau 15 epoch
    EarlyStopping(
        monitor="val_loss", patience=15,
        restore_best_weights=True, verbose=1
    ),
    # Giảm learning rate khi val_loss bị plateau
    ReduceLROnPlateau(
        monitor="val_loss", factor=0.5,
        patience=7, min_lr=1e-6, verbose=1
    ),
]

# ─────────────────────────────────────────
# 5. HUẤN LUYỆN
# ─────────────────────────────────────────
print("\nĐang huấn luyện mô hình VSL...")
history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=16,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
)

# In kết quả cuối
final_acc     = history.history["categorical_accuracy"][-1]
final_val_acc = history.history["val_categorical_accuracy"][-1]
print(f"\nKết quả cuối: train_acc={final_acc:.4f} | val_acc={final_val_acc:.4f}")

# ─────────────────────────────────────────
# 6. LƯU MODEL VÀ NHÃN
# ─────────────────────────────────────────
model_path   = os.path.join(BASE_DIR, "models", "vsl_model.keras")
actions_path = os.path.join(BASE_DIR, "models", "actions.npy")

model.save(model_path)
np.save(actions_path, actions)

print(f"\n-> ĐÃ TRAIN XONG!")
print(f"   Model  : {model_path}")
print(f"   Nhãn   : {actions_path}  {list(actions)}")
