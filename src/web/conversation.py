"""Ordered state for one F&B counter, shared across both screens."""
from threading import RLock, Timer
from uuid import uuid4


class Conversation:
    def __init__(self, publish, vocabulary, presets, idle_seconds=1.0):
        self._publish = publish
        self._vocabulary = vocabulary
        self._presets = {entry["id"]: entry["text"] for entry in presets}
        self._idle_seconds = idle_seconds
        self._lock = RLock()
        self._timer = None
        self._revision = 0
        self._turn = None
        self._reply = None

    def snapshot(self):
        with self._lock:
            return {
                "revision": self._revision,
                "turn": dict(self._turn, signs=[sign.copy() for sign in self._turn["signs"]]) if self._turn else None,
                "reply": self._reply.copy() if self._reply else None,
            }

    def sign(self, label, confidence, source):
        if label not in self._vocabulary or not 0.80 <= confidence <= 1:
            return False
        with self._lock:
            if not self._turn or self._turn["committed"] or self._turn["source"] != source:
                self._turn = {"id": uuid4().hex, "signs": [], "committed": False, "source": source}
            signs = self._turn["signs"]
            sign = {"id": uuid4().hex, "label": label, "confidence": round(confidence, 3)}
            signs.append(sign)
            if self._timer:
                self._timer.cancel()
            self._timer = Timer(self._idle_seconds, self._commit, args=(self._turn["id"], sign["id"]))
            self._timer.daemon = True
            self._changed()
            self._timer.start()
        return True

    def _commit(self, turn_id, sign_id):
        with self._lock:
            turn = self._turn
            if not turn or turn["id"] != turn_id or turn["signs"][-1]["id"] != sign_id:
                return
            turn["committed"] = True
            self._timer = None
            self._changed()

    def reply(self, mode, value, turn_id, revision):
        with self._lock:
            if mode == "preset":
                text = self._presets.get(value)
            elif mode == "manual":
                if (turn_id is not None or revision is not None) and not self.committed_labels(turn_id, revision):
                    return False
                text = value.strip()
            else:
                return False
            if not text or len(text) > 500:
                return False
            self._reply = {"id": uuid4().hex, "text": text}
            self._changed()
        return True

    def committed_labels(self, turn_id, revision):
        with self._lock:
            turn = self._turn
            if not turn or not turn["committed"] or turn["id"] != turn_id or revision != self._revision:
                return None
            return [sign["label"] for sign in turn["signs"]]

    def _changed(self):
        self._revision += 1
        self._publish(self.snapshot())
