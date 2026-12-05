"""Replay recorded SignBridge demo clips and score them against their manual labels."""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from src.web.demo_recording import PROJECT, RECORDINGS
from src.web.vsl_engine import (
    _GestureEvidence, _LandmarkSampler, _compute_pos_vel, _create_landmarker, _hand_positions,
)


def extract_windows(video, timestamps, window_size, *, unmirror=False):
    if not timestamps or timestamps[0] != 0 or not np.isfinite(timestamps).all():
        raise ValueError("Invalid frame timestamps")
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("Frame timestamps must increase")

    capture = cv2.VideoCapture(str(video))
    sampler = _LandmarkSampler()
    buffer = deque(maxlen=window_size)
    windows = []
    last_ms = -1
    try:
        if not capture.isOpened():
            raise OSError("Cannot read gesture.mp4")
        with _create_landmarker() as landmarker:
            for timestamp in timestamps:
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("Fewer video frames than metadata timestamps")
                if unmirror:
                    frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                last_ms = max(last_ms + 1, int(timestamp * 1000))
                positions = _hand_positions(landmarker.detect_for_video(image, last_ms))
                if positions is None:
                    buffer.clear()
                    sampler.reset()
                    continue
                new_segment, samples = sampler.push(timestamp, positions)
                if new_segment:
                    buffer.clear()
                buffer.extend(samples)
                if samples and len(buffer) == buffer.maxlen:
                    windows.append(_compute_pos_vel(buffer))
            if capture.read()[0]:
                raise ValueError("More video frames than metadata timestamps")
    finally:
        capture.release()
    return windows


def replay(video, timestamps, model, actions, *, unmirror=False):
    windows = extract_windows(video, timestamps, model.input_shape[1], unmirror=unmirror)
    evidence = _GestureEvidence()
    if windows:
        for prediction in model(np.asarray(windows), training=False).numpy():
            evidence.add(prediction)
    decision = evidence.decide(actions)
    return {"label": decision[0] if decision else None, "evaluated_windows": evidence.count}


def outcome(expected, predicted):
    if predicted is None:
        return "retry"
    return "correct" if predicted == expected else "wrong"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, default=RECORDINGS)
    parser.add_argument("--model-dir", type=Path, default=Path(
        os.environ.get("SIGNBRIDGE_MODEL_DIR") or PROJECT / "models" / "release"
    ))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--unmirror", action="store_true", help="Unmirror legacy clips during replay")
    args = parser.parse_args()
    manifests = sorted(args.clips.glob("*/clip.json"))
    if not manifests:
        parser.error(f"No recorded demo clips found in {args.clips}")

    from tensorflow.keras.models import load_model

    model = load_model(args.model_dir / "vsl_model.keras", compile=False)
    actions = np.load(args.model_dir / "actions.npy", allow_pickle=False).tolist()
    if model.input_shape not in ((None, 16, 252), (None, 30, 252)) or model.output_shape[-1] != len(actions):
        parser.error("Model shape does not match the SignBridge landmark format or action list")

    totals = {source: Counter(correct=0, wrong=0, retry=0) for source in ("live", "replay")}
    clips = []
    for manifest in manifests:
        row = {"id": manifest.parent.name}
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            expected = data["expected_label"]
            row.update(expected_label=expected, live=data["live"])
            if data["truncated"]:
                row["skipped"] = "recording limit reached"
            elif expected is not None and expected not in actions:
                row["skipped"] = "expected label absent from selected model"
            else:
                row["replay"] = replay(
                    manifest.with_name("gesture.mp4"), data["timestamps_seconds"],
                    model, actions, unmirror=args.unmirror and not data.get('camera_unmirrored', False),
                )
                if expected is not None:
                    for source, counts in totals.items():
                        result = outcome(expected, row[source]["label"])
                        row[source]["outcome"] = result
                        counts[result] += 1
        except (OSError, RuntimeError, TypeError, ValueError, KeyError, cv2.error) as exc:
            row["skipped"] = str(exc)
        clips.append(row)
        status = row.get("skipped")
        if status is None:
            status = row["replay"].get("outcome") or f"unlabeled: {row['replay']['label'] or 'retry'}"
        print(row["id"], row.get("expected_label"), status, flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    output = args.output or args.clips / f"evaluation_{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "replay_model_dir": str(args.model_dir.resolve()),
        "replay_unmirrored": args.unmirror,
        "scored": sum(totals["replay"].values()),
        "unlabeled": sum("replay" in row and row["expected_label"] is None for row in clips),
        "skipped": sum("skipped" in row for row in clips),
        "totals": totals,
        "clips": clips,
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(totals), output)
    return 0 if report["scored"] or report["unlabeled"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
