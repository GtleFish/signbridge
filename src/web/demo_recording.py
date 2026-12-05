"""Save one webcam gesture for offline demo evaluation."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2

PROJECT = Path(__file__).resolve().parents[2]
RECORDINGS = PROJECT / "data" / "demo_recordings"
MAX_SECONDS = 8
MAX_BYTES = 192 * 1024 * 1024


class DemoClip:
    """Buffer original tracking images during a gesture, then encode outside capture."""

    def __init__(self, label, *, unmirrored=False):
        self.label = label
        self.unmirrored = unmirrored
        self.frames = []
        self.size = 0
        self.truncated = False

    def add(self, rgb, timestamp):
        if self.truncated:
            return
        if self.frames and (
            rgb.shape != self.frames[0][0].shape
            or timestamp - self.frames[0][1] >= MAX_SECONDS
            or self.size + rgb.nbytes > MAX_BYTES
        ):
            self.truncated = True
            return
        self.frames.append((rgb, timestamp))
        self.size += rgb.nbytes

    def save(self, live):
        if not self.frames:
            return None
        now = datetime.now(timezone.utc)
        clip_id = f"{now:%Y%m%dT%H%M%S}_{uuid4().hex[:12]}"
        frame, first_time = self.frames[0]
        height, width = frame.shape[:2]
        timestamps = [round(timestamp - first_time, 6) for _, timestamp in self.frames]
        duration = timestamps[-1]
        fps = (len(timestamps) - 1) / duration if duration > 0 else 30
        RECORDINGS.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=RECORDINGS) as temp:
            pending = Path(temp) / clip_id
            pending.mkdir()
            video = pending / "gesture.mp4"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
            try:
                if not writer.isOpened():
                    raise OSError("Could not open the MP4 writer")
                for image, _ in self.frames:
                    writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            capture = cv2.VideoCapture(str(video))
            try:
                if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(timestamps):
                    raise OSError("Written MP4 could not be verified")
            finally:
                capture.release()
            metadata = {
                "created_at": now.isoformat(),
                "expected_label": self.label,
                "camera_unmirrored": self.unmirrored,
                "timestamps_seconds": timestamps,
                "truncated": self.truncated,
                "live": live,
            }
            (pending / "clip.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            pending.rename(RECORDINGS / clip_id)
        return {"id": clip_id, "truncated": self.truncated}
