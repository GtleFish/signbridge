"""Local webcam, hand landmarks and LSTM inference."""
import logging
import os
import time
import threading
from collections import Counter, deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

if __package__:
    from .demo_recording import DemoClip
else:
    from demo_recording import DemoClip

# ── Đường dẫn (project root = 3 lần dirname so với file này) ──
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAND_MODEL_PATH = os.path.join(BASE_DIR, "assets", "hand_landmarker.task")
VSL_MODEL_PATH  = os.path.join(BASE_DIR, "models", "release", "vsl_model.keras")
ACTIONS_PATH    = os.path.join(BASE_DIR, "models", "release", "actions.npy")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

MIN_CONFIDENCE = 0.80
LANDMARK_FPS = 30
MAX_TRACKING_GAP = 0.1
MAX_TRACKING_SIDE = 704
MIN_DECISION_WINDOWS = 3


def _create_landmarker():
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def _hand_positions(result):
    if not result.hand_landmarks:
        return None
    positions = [value for hand in result.hand_landmarks[:2]
                 for point in hand for value in (point.x, point.y, point.z)]
    positions.extend([0.0] * (126 - len(positions)))
    return positions


def _compute_pos_vel(raw_buffer):
    """Position (126D) + Velocity (126D) → (N, 252)."""
    pos = np.array(raw_buffer, dtype=np.float32)
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    return np.concatenate([pos, vel], axis=1)


class _LandmarkSampler:
    """Put uninterrupted webcam landmarks on the model's 30 Hz timeline."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_time = None
        self.last_positions = None
        self.next_time = None

    def push(self, timestamp, positions):
        current = np.asarray(positions, dtype=np.float32)
        if self.last_time is None or timestamp - self.last_time > MAX_TRACKING_GAP:
            self.last_time = timestamp
            self.last_positions = current
            self.next_time = timestamp + 1 / LANDMARK_FPS
            return True, [current]
        if timestamp <= self.last_time:
            return False, []

        previous = self.last_positions
        previous_hands = previous.reshape(2, 63)
        current_hands = current.reshape(2, 63)
        both = np.any(previous_hands, axis=1) & np.any(current_hands, axis=1)
        samples = []
        while self.next_time <= timestamp + 1e-8:
            fraction = min(1.0, (self.next_time - self.last_time) / (timestamp - self.last_time))
            nearest = previous_hands if fraction < 0.5 else current_hands
            interpolated = previous_hands + fraction * (current_hands - previous_hands)
            samples.append(np.where(both[:, None], interpolated, nearest).reshape(126))
            self.next_time += 1 / LANDMARK_FPS
        self.last_time = timestamp
        self.last_positions = current
        return False, samples


class _StreamProcessor:
    """Classify ordered landmark windows. Only the inference worker owns votes."""

    def __init__(self, predict, actions, voting_size=3):
        self.predict = predict
        self.actions = actions
        self.votes = deque(maxlen=voting_size)

    def reset(self):
        self.votes.clear()

    def process(self, window):
        probabilities = self.predict_window(window)
        idx = int(np.argmax(probabilities))
        label = str(self.actions[idx])
        confidence = float(probabilities[idx])
        vote = label if confidence >= MIN_CONFIDENCE and label != "BACKGROUND" else ""
        self.votes.append((vote, confidence))
        if len(self.votes) == self.votes.maxlen:
            winner, count = Counter(label for label, _ in self.votes).most_common(1)[0]
            if winner and count > len(self.votes) // 2:
                score = min(score for label, score in self.votes if label == winner)
                return winner, score
        return "", confidence

    def predict_window(self, window):
        features = _compute_pos_vel(window)
        return np.asarray(self.predict(features[np.newaxis, ...]))[0]

    def released(self):
        return len(self.votes) == self.votes.maxlen and all(not label for label, _ in self.votes)


class _GestureEvidence:
    """Accumulate predictions for one explicitly delimited gesture."""

    def __init__(self):
        self.total = None
        self.count = 0
        self.strong_votes = Counter()
        self.strong_scores = Counter()

    def add(self, probabilities):
        if not np.isfinite(probabilities).all():
            return
        if self.total is None:
            self.total = np.zeros_like(probabilities, dtype=np.float64)
        self.total += probabilities
        self.count += 1
        winner = int(np.argmax(probabilities))
        if probabilities[winner] >= MIN_CONFIDENCE:
            self.strong_votes[winner] += 1
            self.strong_scores[winner] += float(probabilities[winner])

    def decide(self, actions):
        if self.count < MIN_DECISION_WINDOWS:
            return None
        average = self.total / self.count
        winner = int(np.argmax(average))
        label = str(actions[winner])
        votes = self.strong_votes[winner]
        if label == "BACKGROUND" or votes < 2 or votes <= self.count / 2:
            return None
        # Conversation accepts confidences at the per-window threshold or above.
        return label, self.strong_scores[winner] / votes


class VSLEngine:
    """Track each read frame, then independently encode video and classify signs."""

    def __init__(self, on_state=None, on_sign=None, camera_index=0,
                 window_size=None, voting_size=3, supported_labels=None, model_dir=None,
                 unmirror_camera=False):
        self.on_state = on_state or (lambda **kwargs: None)
        self.on_sign = on_sign or (lambda label, confidence: None)
        self.camera_index = camera_index
        self._unmirror_camera = unmirror_camera
        self._voting_size = voting_size
        self._supported_labels = supported_labels
        self._model_path = os.path.join(model_dir, "vsl_model.keras") if model_dir else VSL_MODEL_PATH
        self._actions_path = os.path.join(model_dir, "actions.npy") if model_dir else ACTIONS_PATH

        self._condition = threading.Condition()
        self._lifecycle = threading.Lock()
        self._stop_event = threading.Event()
        self._threads = []
        self._started_at = None
        self._recent = {stage: deque() for stage in ("tracking", "video", "inference")}
        self._skipped_windows = 0
        self._skipped_video = 0
        self._last_inference_ms = None
        self._last_gesture = None

        self._requested_window_size = window_size
        self._landmarks = deque(maxlen=window_size or 30)
        self._sampler = _LandmarkSampler()
        self._camera_reported_fps = None
        self._hand_frames = 0
        self._longest_hand_run = 0
        self._epoch = 0
        self._pending_window = None
        self._inflight = False
        self._camera_ready = False
        self._owner = None
        self._finishing = False
        self._evidence = None
        self._demo_clip = None
        self._pending_video = None
        self._frame_id = 0
        self._jpeg = self._placeholder_frame("Camera dang khoi dong...")
        self._last_state_emit = 0.0
        self._state = {"status": "Đang khởi tạo...", "confidence": 0.0, "hand_detected": False}

        self.processor = None
        self.landmarker = None

    def _load(self):
        # VSL model (LSTM)
        model, actions = None, None
        if os.path.exists(self._model_path) and os.path.exists(self._actions_path):
            try:
                from tensorflow.keras.models import load_model
                model = load_model(self._model_path, compile=False)
                actions = np.load(self._actions_path, allow_pickle=False)
                unknown = set(map(str, actions)) - set(self._supported_labels or actions) - {"BACKGROUND"}
                if unknown or model.output_shape[-1] != len(actions):
                    raise ValueError(f"Nhãn model không khớp cấu hình: {sorted(unknown)}")
                steps = model.input_shape[1]
                if (steps not in (16, 30) or model.input_shape[2:] != (252,)
                        or self._requested_window_size not in (None, steps)):
                    raise ValueError(f"Model input shape does not match landmarks: {model.input_shape}")
                self._landmarks = deque(maxlen=steps)
                print(f"[engine] Loaded {len(actions)} VSL labels ({steps} samples).")
            except Exception as e:
                model = None
                print(f"[engine] VSL model could not be loaded: {e!a}")
        else:
            print("[engine] VSL model is missing. Mock VSL is available.")
        self.processor = (
            _StreamProcessor(self._prepare_predictor(model), actions, self._voting_size)
            if model is not None else None
        )

        # Hand Landmarker
        if os.path.exists(HAND_MODEL_PATH):
            try:
                self.landmarker = _create_landmarker()
                print("[engine] HandLandmarker ready.")
            except Exception as e:
                print(f"[engine] HandLandmarker could not be initialized: {e!a}")
        else:
            print("[engine] Missing assets/hand_landmarker.task.")

    @staticmethod
    def _prepare_predictor(model):
        import tensorflow as tf

        def predict(batch):
            return model(batch, training=False)

        try:
            shape = (1, *model.input_shape[1:])
            graph = tf.function(predict, input_signature=[tf.TensorSpec(shape, tf.float32)], autograph=False)
            graph(tf.zeros(shape, tf.float32))
            return graph
        except Exception:
            logging.exception("Could not warm up the VSL graph. Falling back to eager inference.")
            return predict

    def _draw(self, frame, result):
        h, w = frame.shape[:2]
        for hand_lms in result.hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
            for s, e in HAND_CONNECTIONS:
                cv2.line(frame, pts[s], pts[e], (0, 200, 255), 2)
            for pt in pts:
                cv2.circle(frame, pt, 4, (255, 255, 255), -1)
                cv2.circle(frame, pt, 4, (0, 150, 255), 1)

    def _placeholder_frame(self, text):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (31, 31, 31)
        cv2.putText(img, "SignBridge", (180, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (244, 226, 30), 2)
        cv2.putText(img, text, (110, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1)
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes() if ok else None

    def _emit_state(self):
        # The capture worker alone publishes status; inference updates the snapshot.
        now = time.monotonic()
        if now - self._last_state_emit >= 0.1:
            self._last_state_emit = now
            self.on_state(**self.get_state())

    def _set_state(self, status, confidence=0.0, hand_detected=False):
        self._state = {"status": status, "confidence": confidence, "hand_detected": hand_detected}

    def _reset_tracking(self, status):
        self._hand_frames = 0
        self._landmarks.clear()
        self._sampler.reset()
        self._set_state(status)

    def _clear_gesture(self):
        self._epoch += 1
        self._owner = None
        self._evidence = None
        self._demo_clip = None
        self._longest_hand_run = 0
        self._finishing = False
        self._pending_window = None
        self._reset_tracking("Bấm Bắt đầu để ra dấu.")
        self._condition.notify_all()

    def begin_gesture(self, owner, *, record=False, expected_label=None):
        with self._condition:
            if self.processor is None or not self._camera_ready or self._stop_event.is_set():
                return {"ok": False, "status": "Camera hoặc mô hình chưa sẵn sàng."}
            if self._owner is not None:
                return {"ok": self._owner == owner and not self._finishing,
                        "status": "Đang có lượt nhận diện."}
            self._clear_gesture()
            self._owner = owner
            self._evidence = _GestureEvidence()
            if record:
                self._demo_clip = DemoClip(expected_label, unmirrored=self._unmirror_camera)
            self._set_state("Đang nhận diện. Bấm Xong ký hiệu khi hoàn tất.")
            return {"ok": True, "status": self._state["status"]}

    def cancel_gesture(self, owner):
        with self._condition:
            if self._owner == owner:
                self._clear_gesture()

    def finish_gesture(self, owner):
        with self._condition:
            if self._owner != owner or self._finishing:
                return {"ok": False, "status": "Không có lượt ký hiệu đang mở."}
            self._finishing = True
            epoch = self._epoch
            drained = self._condition.wait_for(
                lambda: self._epoch != epoch or self._stop_event.is_set()
                or (self._pending_window is None and not self._inflight),
                timeout=1.0,
            )
            if self._epoch != epoch or self._stop_event.is_set():
                return {"ok": False, "status": "Lượt ký hiệu đã bị hủy."}
            result = self._evidence.decide(self.processor.actions) if drained and self.processor else None
            evidence = self._evidence
            candidate = None
            if self.processor is not None and evidence.count:
                average = evidence.total / evidence.count
                winner = int(np.argmax(average))
                candidate = {
                    "label": str(self.processor.actions[winner]),
                    "average_confidence": round(float(average[winner]), 3),
                    "strong_votes": evidence.strong_votes[winner],
                }
            self._last_gesture = {
                "label": result[0] if result else None,
                "inference_drained": drained,
                "longest_hand_run": self._longest_hand_run,
                "model_window_samples": self._landmarks.maxlen,
                "evaluated_windows": evidence.count,
                "required_windows": MIN_DECISION_WINDOWS,
                "candidate": candidate,
            }
            demo_clip, live = self._demo_clip, self._last_gesture
            self._clear_gesture()
            status = "Hãy xác nhận ký hiệu vừa nhận diện." if result else "Chưa nhận diện rõ. Vui lòng thực hiện lại."
            self._set_state(status)
        if result:
            self.on_sign(*result)
        response = {"ok": True, "accepted": result is not None, "status": status}
        if result:
            response["prediction"] = {"label": result[0], "confidence": result[1]}
        if demo_clip is not None:
            try:
                response["demo_clip"] = demo_clip.save(live)
            except (OSError, cv2.error):
                logging.exception("Could not save the webcam demo clip")
                response["demo_clip"] = None
        return response

    def _submit_frame(self, frame, positions, captured_at, tracking_rgb=None):
        with self._condition:
            self._record("tracking")
            if self._pending_video is not None:
                self._skipped_video += 1
            self._pending_video = frame

            if self._owner is None or self._finishing:
                self._condition.notify_all()
                return

            if self._demo_clip is not None and tracking_rgb is not None:
                self._demo_clip.add(tracking_rgb, captured_at)

            if positions is None:
                self._reset_tracking("Hãy đưa tay vào khung hình" if self.landmarker else "Nhận diện chưa sẵn sàng")
            elif self.processor is None:
                self._set_state("Mô hình nhận diện chưa sẵn sàng", hand_detected=True)
            else:
                if not self._hand_frames:
                    self._set_state("Đang nhận diện...", hand_detected=True)
                self._hand_frames += 1
                new_segment, samples = self._sampler.push(captured_at, positions)
                if new_segment:
                    self._landmarks.clear()
                    self._hand_frames = 1
                self._longest_hand_run = max(self._longest_hand_run, self._hand_frames)
                self._landmarks.extend(samples)
                if samples and len(self._landmarks) == self._landmarks.maxlen:
                    if self._pending_window is not None:
                        self._skipped_windows += 1
                    # Each snapshot still contains consecutive frames even if an older window is replaced.
                    self._pending_window = (self._epoch, tuple(self._landmarks))
            self._condition.notify_all()

    def _capture_loop(self):
        camera = None
        last_ms = -1
        try:
            camera = cv2.VideoCapture(self.camera_index)
            if not camera.isOpened():
                placeholder = self._placeholder_frame("Khong co webcam")
                with self._condition:
                    self._reset_tracking("Không có webcam — có thể dùng Mock VSL")
                    self._publish_jpeg(placeholder)
                self._emit_state()
                return

            camera.set(cv2.CAP_PROP_FPS, LANDMARK_FPS)
            reported_fps = camera.get(cv2.CAP_PROP_FPS)
            with self._condition:
                self._camera_reported_fps = reported_fps if reported_fps > 0 else None
                self._camera_ready = True
            while not self._stop_event.is_set():
                ok, frame = camera.read()
                captured_at = time.monotonic()
                if not ok:
                    with self._condition:
                        self._reset_tracking("Camera chưa gửi hình ảnh")
                    self._emit_state()
                    self._stop_event.wait(0.05)
                    continue

                if self._unmirror_camera:
                    frame = cv2.flip(frame, 1)

                positions = rgb = None
                if self.landmarker:
                    height, width = frame.shape[:2]
                    scale = min(1.0, MAX_TRACKING_SIDE / max(height, width))
                    tracking_frame = frame
                    if scale < 1.0:
                        tracking_frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(tracking_frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    last_ms = max(last_ms + 1, int(captured_at * 1000))
                    result = self.landmarker.detect_for_video(image, last_ms)
                    positions = _hand_positions(result)
                    if positions is not None:
                        self._draw(frame, result)

                self._submit_frame(frame, positions, captured_at, rgb)
                self._emit_state()
        except Exception:
            logging.exception("VSL camera or tracking failed")
            with self._condition:
                self._reset_tracking("Camera hoặc nhận diện chưa sẵn sàng")
            self.on_state(**self.get_state())
        finally:
            with self._condition:
                self._camera_ready = False
            if camera is not None:
                camera.release()
            if self.landmarker is not None:
                self.landmarker.close()
                self.landmarker = None

    def _encode_loop(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stop_event.is_set() or self._pending_video is not None)
                if self._stop_event.is_set():
                    return
                frame, self._pending_video = self._pending_video, None

            ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                jpeg = buffer.tobytes()
                with self._condition:
                    self._record("video")
                    self._publish_jpeg(jpeg)

    def _publish_jpeg(self, jpeg):
        if jpeg is not None:
            self._jpeg = jpeg
            self._frame_id += 1
            self._condition.notify_all()

    def _inference_loop(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stop_event.is_set() or self._pending_window is not None)
                if self._stop_event.is_set():
                    return
                epoch, window = self._pending_window
                self._pending_window = None
                self._inflight = True

            start = time.perf_counter()
            try:
                probabilities = self.processor.predict_window(window)
            except Exception:
                logging.exception("VSL inference failed")
                with self._condition:
                    if epoch == self._epoch:
                        self._set_state("Mô hình nhận diện chưa sẵn sàng", hand_detected=True)
                    self.processor = None
                    self._pending_window = None
                    self._inflight = False
                    self._condition.notify_all()
                return

            with self._condition:
                self._record("inference")
                self._last_inference_ms = (time.perf_counter() - start) * 1000
                if epoch == self._epoch and not self._stop_event.is_set():
                    self._evidence.add(probabilities)
                self._inflight = False
                self._condition.notify_all()

    def start(self):
        with self._lifecycle:
            if any(worker.is_alive() for worker in self._threads):
                if self._stop_event.is_set():
                    raise RuntimeError("Previous webcam workers have not finished")
                return
            self._load()
            placeholder = self._placeholder_frame("Camera dang khoi dong...")
            with self._condition:
                self._stop_event.clear()
                self._clear_gesture()
                self._inflight = False
                self._publish_jpeg(placeholder)
                self._pending_video = None
                self._started_at = time.monotonic()
                for samples in self._recent.values():
                    samples.clear()
                self._skipped_windows = self._skipped_video = 0
                self._last_inference_ms = None
                self._last_gesture = None
                self._last_state_emit = 0.0
            self._threads = [
                threading.Thread(target=target, daemon=True, name=name)
                for name, target in (
                    ("vsl-inference", self._inference_loop),
                    ("vsl-video", self._encode_loop),
                    ("vsl-camera", self._capture_loop),
                )
            ]
            for worker in self._threads:
                worker.start()

    def stop(self):
        with self._lifecycle:
            with self._condition:
                self._stop_event.set()
                self._condition.notify_all()
            deadline = time.monotonic() + 2.0
            for worker in self._threads:
                worker.join(timeout=max(0, deadline - time.monotonic()))

    def get_frame(self):
        with self._condition:
            return self._jpeg

    def wait_for_frame(self, after, timeout=1.0):
        with self._condition:
            changed = self._condition.wait_for(lambda: self._frame_id != after, timeout)
            return (self._frame_id, self._jpeg) if changed else (after, None)

    def get_state(self):
        with self._condition:
            return self._state.copy()

    def _record(self, stage):
        now = time.monotonic()
        samples = self._recent[stage]
        while samples and samples[0] <= now - 2.0:
            samples.popleft()
        samples.append(now)

    def get_performance(self):
        with self._condition:
            now = time.monotonic()
            elapsed = min(2.0, max(0.001, now - self._started_at)) if self._started_at else 2.0
            rates = {stage: round(sum(t > now - 2.0 for t in samples) / elapsed, 1)
                     for stage, samples in self._recent.items()}
            return {
                "tracking_fps": rates["tracking"],
                "camera_reported_fps": self._camera_reported_fps,
                "model_landmark_fps": LANDMARK_FPS,
                "video_fps": rates["video"],
                "inferences_per_second": rates["inference"],
                "last_inference_ms": round(self._last_inference_ms, 1) if self._last_inference_ms is not None else None,
                "replaced_inference_windows": self._skipped_windows,
                "replaced_video_frames": self._skipped_video,
                "last_gesture": self._last_gesture,
            }
