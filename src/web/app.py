"""Flask and Socket.IO entry point for a single SignBridge counter."""
import json
import os
from concurrent.futures import TimeoutError
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError, URLError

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
DEMO_RECORDING = os.environ.get("SIGNBRIDGE_DEMO_RECORDING") == "1"
PRESETS = json.loads((ROOT / "config" / "presets.json").read_text(encoding="utf-8"))
app = Flask(__name__)
socketio = SocketIO(app, async_mode="threading")
def customer_snapshot(snapshot):
    turn = snapshot["turn"]
    if turn is None:
        return snapshot
    return {**snapshot, "turn": {
        key: value for key, value in turn.items() if key not in ("enhancement", "enhancement_status")
    }}


def publish_conversation(snapshot):
    socketio.emit("conversation", snapshot, to="staff")
    socketio.emit("conversation", customer_snapshot(snapshot), to="customer")


conversation = Conversation(publish_conversation, VOCABULARY, PRESETS)


def on_state(status, confidence, hand_detected):
    socketio.emit("recognition", {
        "status": status, "confidence": confidence, "hand_detected": hand_detected,
    })


engine = VSLEngine(
    on_state=on_state,
    supported_labels=VOCABULARY,
    model_dir=MODEL_DIR,
    unmirror_camera=os.environ.get(
        "SIGNBRIDGE_UNMIRROR_CAMERA", "1" if MODEL_DIR == PROJECT / "models/release" else "0"
    ) == "1",
)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/customer")
def customer():
    return render_template("customer.html", vocabulary=VOCABULARY, demo_recording=DEMO_RECORDING)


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
        return (ROOT.parent.parent / "apikey").read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ""


def enhance_turn(key, turn_id, labels):
    deadline = monotonic() + gemini_service.TIMEOUT
    slots = [{"slot": VOCABULARY[label]["slot"], "text": VOCABULARY[label]["text"]} for label in labels]
    failure = "unavailable"
    output = None
    try:
        output = gemini_service.enhance(key, {"turnId": turn_id, "signs": slots}, deadline)
    except TimeoutError:
        failure = "timeout"
        app.logger.warning("Gemini request exceeded the %.1fs deadline", gemini_service.TIMEOUT)
    except HTTPError as exc:
        failure = f"http_{exc.code}"
        app.logger.warning("Gemini returned HTTP %s", exc.code)
    except URLError as exc:
        failure = "timeout" if isinstance(exc.reason, TimeoutError) else "connection_error"
        app.logger.warning("Gemini connection failed (%s)", type(exc.reason).__name__)
    except OSError as exc:
        failure = "connection_error"
        app.logger.warning("Gemini connection failed (%s)", type(exc).__name__)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        failure = "invalid_response"
        app.logger.warning("Gemini response could not be read (%s)", type(exc).__name__)
    if output is not None and monotonic() >= deadline:
        output, failure = None, "timeout"
    conversation.complete_enhancement(turn_id, output, failure=failure)


@socketio.on("connect")
def on_connect(auth):
    role = auth.get("role") if isinstance(auth, dict) else None
    if role not in ("customer", "staff"):
        return False
    join_room(role)
    snapshot = conversation.snapshot()
    emit("conversation", customer_snapshot(snapshot) if role == "customer" else snapshot)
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
def on_begin_gesture(data=None):
    if "customer" not in rooms():
        return {"ok": False}
    if conversation.customer_draft(request.sid, "read")["draft"]["candidate"]:
        return {"ok": False, "status": "Hãy xác nhận hoặc thực hiện lại ký hiệu trước."}
    expected = data.get("expectedLabel") if isinstance(data, dict) else None
    if expected is not None and (not DEMO_RECORDING or not isinstance(expected, str) or expected not in VOCABULARY):
        return {"ok": False, "status": "Nhãn ghi clip demo không hợp lệ."}
    return engine.begin_gesture(request.sid, record=DEMO_RECORDING, expected_label=expected)


@socketio.on("finish_gesture")
def on_finish_gesture(_data=None):
    if "customer" not in rooms():
        return {"ok": False}
    result = engine.finish_gesture(request.sid)
    if result.get("ok"):
        draft = conversation.customer_draft(request.sid, "read", proposal=result.pop("prediction", None))
        result["draft"] = draft["draft"]
    return result


@socketio.on("edit_request")
def edit_request(data):
    if "customer" not in rooms() or not isinstance(data, dict):
        return {"ok": False}
    action, sign_id = data.get("action"), data.get("signId")
    if action not in ("confirm", "retry", "remove") or not isinstance(sign_id, str):
        return {"ok": False}
    return conversation.customer_draft(request.sid, action, sign_id)


@socketio.on("submit_request")
def submit_request(data):
    if "customer" not in rooms() or not isinstance(data, dict):
        return {"ok": False}
    sign_ids = data.get("signIds")
    if not isinstance(sign_ids, list) or not all(isinstance(sign_id, str) for sign_id in sign_ids):
        return {"ok": False}
    return {"ok": conversation.submit_customer(request.sid, sign_ids) is not None}


@socketio.on("suggest_reply")
def suggest_reply(data):
    if "staff" not in rooms() or not isinstance(data, dict) or not isinstance(data.get("turnId"), str):
        return {"ok": False}
    turn_id = data["turnId"]
    key = api_key()
    labels = conversation.begin_enhancement(turn_id, bool(key))
    if labels is None:
        return {"ok": False}
    if labels:
        try:
            socketio.start_background_task(enhance_turn, key, turn_id, labels)
        except RuntimeError:
            conversation.complete_enhancement(turn_id, None)
    return {"ok": True}


@socketio.on("disconnect")
def on_disconnect(_reason=None):
    engine.cancel_gesture(request.sid)
    conversation.customer_draft(request.sid, "clear")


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
