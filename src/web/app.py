"""Flask and Socket.IO entry point for a single SignBridge counter."""
import json
import os
from concurrent.futures import TimeoutError
from pathlib import Path
from time import monotonic
from urllib.error import URLError

from flask import Flask, Response, jsonify, render_template, request
from flask_socketio import SocketIO, emit, join_room, rooms

if __package__:
    from . import gemini_service
    from .conversation import Conversation
    from .vsl_engine import VSLEngine
else:
    import gemini_service
    from conversation import Conversation
    from vsl_engine import VSLEngine

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
MODEL_DIR = Path(os.environ.get("SIGNBRIDGE_MODEL_DIR") or (PROJECT / "models" / "release")).resolve()
VOCABULARY_PATH = MODEL_DIR / "vocabulary.json"
if MODEL_DIR == PROJECT / "models" and not VOCABULARY_PATH.exists():
    VOCABULARY_PATH = ROOT / "config" / "vocabulary.json"
VOCABULARY = json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))
PRESETS = json.loads((ROOT / "config" / "presets.json").read_text(encoding="utf-8"))
app = Flask(__name__)
socketio = SocketIO(app, async_mode="threading")
conversation = Conversation(lambda snapshot: socketio.emit("conversation", snapshot), VOCABULARY, PRESETS)


def on_state(status, confidence, hand_detected):
    socketio.emit("recognition", {
        "status": status, "confidence": confidence, "hand_detected": hand_detected,
    })


engine = VSLEngine(
    on_state=on_state,
    on_sign=lambda label, confidence: conversation.sign(label, confidence, "camera"),
    supported_labels=VOCABULARY,
    model_dir=MODEL_DIR,
)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/customer")
def customer():
    return render_template("customer.html", vocabulary=VOCABULARY)


@app.get("/staff")
def staff():
    return render_template("staff.html", vocabulary=VOCABULARY, presets=PRESETS)


@app.get("/video_feed")
def video_feed():
    def frames():
        frame_id = -1
        frame = None
        while True:
            frame_id, updated = engine.wait_for_frame(frame_id, timeout=3.0)
            if updated is not None:
                frame = updated
            # Keep idle connections writable so WSGI can detect closed clients.
            if frame is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"

    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/performance")
def performance():
    return jsonify(engine.get_performance())


def api_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        return (ROOT.parent.parent / "apikey").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


@app.post("/api/gemini")
def enhance_turn():
    deadline = monotonic() + gemini_service.TIMEOUT
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="invalid_request"), 400
    turn_id, revision = body.get("turnId"), body.get("revision")
    if not isinstance(turn_id, str) or type(revision) is not int:
        return jsonify(error="invalid_request"), 400
    labels = conversation.committed_labels(turn_id, revision)
    if not labels:
        return jsonify(error="stale_turn"), 409
    key = api_key()
    if not key:
        return jsonify(error="gemini_unavailable"), 503

    slots = [{"slot": VOCABULARY[label]["slot"], "text": VOCABULARY[label]["text"]} for label in labels]
    try:
        output = gemini_service.enhance(key, {"turnId": turn_id, "signs": slots}, deadline)
    except TimeoutError:
        return jsonify(error="timeout"), 504
    except (URLError, OSError, KeyError, TypeError, IndexError, ValueError):
        return jsonify(error="gemini_unavailable"), 502
    if monotonic() >= deadline:
        return jsonify(error="timeout"), 504
    if not conversation.committed_labels(turn_id, revision):
        return jsonify(error="stale_turn"), 409
    return jsonify(turnId=turn_id, revision=revision, **output)


@socketio.on("connect")
def on_connect(auth):
    role = auth.get("role") if isinstance(auth, dict) else None
    if role not in ("customer", "staff"):
        return False
    join_room(role)
    emit("conversation", conversation.snapshot())
    emit("recognition", engine.get_state())


@socketio.on("staff_reply")
def on_staff_reply(data):
    if "staff" not in rooms() or not isinstance(data, dict):
        return {"ok": False}
    mode, value = data.get("mode"), data.get("value")
    if not isinstance(value, str):
        return {"ok": False}
    sent = conversation.reply(mode, value, data.get("turnId"), data.get("revision"))
    return {"ok": sent}


@socketio.on("begin_gesture")
def on_begin_gesture(_data=None):
    if "customer" not in rooms():
        return {"ok": False}
    return engine.begin_gesture(request.sid)


@socketio.on("finish_gesture")
def on_finish_gesture(_data=None):
    if "customer" not in rooms():
        return {"ok": False}
    return engine.finish_gesture(request.sid)


@socketio.on("disconnect")
def on_disconnect(_reason=None):
    engine.cancel_gesture(request.sid)


@socketio.on("mock_sign")
def on_mock_sign(data):
    if "staff" not in rooms() or not isinstance(data, dict) or not isinstance(data.get("label"), str):
        return {"ok": False}
    return {"ok": conversation.sign(data["label"], 0.99, "mock")}


def main():
    host = os.environ.get("SIGNBRIDGE_HOST", "127.0.0.1")
    try:
        engine.start()
        socketio.run(app, host=host, port=5000, allow_unsafe_werkzeug=True)
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
