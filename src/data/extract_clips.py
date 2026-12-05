"""Extract landmark segments from independent SignBridge video clips."""
import argparse
import os
os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import threading
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from src.data.labels import EXCLUDED_LABELS

root = Path(__file__).resolve().parents[2]
data = root / "new_data"
cv2.setNumThreads(1)
# Serialize creation of MediaPipe runners; each clip starts a fresh tracking state.
creation = threading.Lock()

def extract(item):
    clip, label, digest, out = item
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_no = 0
    last_ms = -1
    segments, segment = [], []
    try:
        if not cap.isOpened():
            raise ValueError("cannot open video")
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(root / "assets/hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        with creation:
            landmarker = vision.HandLandmarker.create_from_options(options)
        with landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                scale = min(1.0, 704 / max(frame.shape[:2]))
                if scale < 1.0:
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp = max(last_ms + 1, round(frame_no * 1000 / fps))
                last_ms = timestamp
                frame_no += 1
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
                if result.hand_landmarks:
                    row = np.zeros(126, np.float32)
                    for i, hand in enumerate(result.hand_landmarks[:2]):
                        row[i*63:(i+1)*63] = [v for p in hand for v in (p.x,p.y,p.z)]
                    if np.isfinite(row).all():
                        segment.append(row)
                        continue
                if segment:
                    segments.append(np.asarray(segment))
                    segment = []
            if segment:
                segments.append(np.asarray(segment))
    except Exception as exc:
        return {"clip": clip.relative_to(root).as_posix(), "label": label, "sha256": digest, "error": str(exc)}
    finally:
        cap.release()
    useful = [a for a in segments if len(a) >= 30]
    if useful:
        np.savez_compressed(out / "landmarks" / f"{digest}.npz", *useful)
    return {"clip": clip.relative_to(root).as_posix(), "label": label, "sha256": digest,
            "frames": frame_no, "fps": fps, "width": width, "height": height,
            "hand_frames":sum(map(len,segments)), "longest":max(map(len,segments),default=0),
            "windows":sum(1+(len(a)-30)//5 for a in useful)}

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("models/training"), help="Directory for extracted landmarks and clip manifest")
    parser.add_argument("cache", type=Path, nargs="?", help="Optional prior extraction directory")
    args = parser.parse_args(argv)
    out, prior = args.output, args.cache
    if prior and out.resolve() == prior.resolve():
        parser.error("Output and prior extraction must be different directories.")
    from src.data.video_to_dataset import ensure_model

    ensure_model()
    clips = sorted(p for p in data.rglob("*") if p.is_file() and p.suffix.lower() in {".mp4", ".mov"})
    (out / "landmarks").mkdir(parents=True, exist_ok=True)
    seen = {}
    for path in clips:
        label = path.stem.upper() if path.parent == data else path.parent.name.upper()
        if label in EXCLUDED_LABELS:
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        seen.setdefault(digest, []).append((path,label,digest))
    items = []
    for digest, duplicates in seen.items():
        if len(duplicates) > 1:
            print("DUPLICATE", [(str(p.relative_to(root)), label) for p,label,_ in duplicates], flush=True)
        if len({label for _,label,_ in duplicates}) == 1:
            items.append(duplicates[0])
    print(f"Extracting {len(items)} unique clips from {len(clips)} files", flush=True)
    cache = {}
    if prior:
        for line in (prior / "extraction.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("windows"):
                cache[row["sha256"]] = row

    def cached(item):
        path, label, digest = item
        if digest in cache:
            source = prior / "landmarks" / f"{digest}.npz"
            if source.is_file():
                shutil.copyfile(source, out / "landmarks" / source.name)
                return dict(cache[digest], clip=path.relative_to(root).as_posix(), label=label)
        return extract((*item, out))
    manifest = out / "extraction.jsonl"
    pending = manifest.with_suffix(".tmp")
    with ThreadPoolExecutor(max_workers=6) as pool, pending.open("w", encoding="utf-8") as report:
        for index, row in enumerate(pool.map(cached, items), 1):
            report.write(json.dumps(row) + "\n")
            report.flush()
            if index % 20 == 0 or index == len(items) or row.get("error"):
                print(f"{index}/{len(items)} {row}", flush=True)
    pending.replace(manifest)


if __name__ == "__main__":
    main()
