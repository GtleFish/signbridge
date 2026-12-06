"""Flask and Socket.IO entry point for SignBridge."""
import json
import os
import re
from concurrent.futures import TimeoutError
from hashlib import sha256
from hmac import compare_digest
from io import BytesIO
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock, Thread
from time import monotonic
from urllib.error import HTTPError, URLError

from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_file, send_from_directory, url_for
from flask_socketio import SocketIO, emit, join_room
from werkzeug.serving import make_server
from werkzeug.wrappers import Request

if __package__:
    from . import gemini_service
    from .browser_assets import BROWSER_ASSETS, export_browser_model
    from .conversation import Conversation
else:
    import gemini_service
    from browser_assets import BROWSER_ASSETS, export_browser_model
    from conversation import Conversation

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
MODEL_DIR = Path(os.environ.get("SIGNBRIDGE_MODEL_DIR") or (PROJECT / "models" / "release")).resolve()
VOCABULARY_PATH = MODEL_DIR / "vocabulary.json"
if MODEL_DIR == PROJECT / "models" and not VOCABULARY_PATH.exists():
    VOCABULARY_PATH = ROOT / "config" / "vocabulary.json"
VOCABULARY = json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))
DEMO_RECORDING = os.environ.get("SIGNBRIDGE_DEMO_RECORDING") == "1"
SERVER_CAMERA = os.environ.get("SIGNBRIDGE_SERVER_CAMERA", "1") == "1"
PRESETS = json.loads((ROOT / "config" / "presets.json").read_text(encoding="utf-8"))
app = Flask(__name__)
socketio = SocketIO(app, async_mode="threading")
DEFAULT_ROOM = "default"
ROOM_IDLE_SECONDS = 3600
MAX_ROOMS = 100
rooms_lock = Lock()
connections = {}


def customer_snapshot(snapshot):
    turn = snapshot["turn"]
    if turn is None:
        return snapshot
    return {**snapshot, "turn": {
        key: value for key, value in turn.items() if key not in ("enhancement", "enhancement_status")
    }}


def new_conversation(room_id):
    def publish(snapshot):
        socketio.emit("conversation", snapshot, to=f"{room_id}:staff")
        socketio.emit("conversation", customer_snapshot(snapshot), to=f"{room_id}:customer")

    return Conversation(publish, VOCABULARY, PRESETS)


conversations = {DEFAULT_ROOM: new_conversation(DEFAULT_ROOM)}
idle_rooms = {}


def page_room():
    room_id = request.args.get("room", DEFAULT_ROOM)
    with rooms_lock:
        if room_id not in conversations:
            abort(404, description="Phiên giao tiếp đã hết hạn hoặc đường dẫn không hợp lệ.")
    return None if room_id == DEFAULT_ROOM else room_id


def current_conversation(role):
    with rooms_lock:
        connection = connections.get(request.sid)
        if connection and connection[1] == role:
            return conversations[connection[0]]
    return None


def on_state(status, confidence, hand_detected):
    socketio.emit("recognition", {
        "status": status, "confidence": confidence, "hand_detected": hand_detected,
    })


def create_engine():
    if __package__:
        from .vsl_engine import VSLEngine
    else:
        from vsl_engine import VSLEngine
    return VSLEngine(
        on_state=on_state,
        supported_labels=VOCABULARY,
        model_dir=MODEL_DIR,
        unmirror_camera=os.environ.get(
            "SIGNBRIDGE_UNMIRROR_CAMERA", "1" if MODEL_DIR == PROJECT / "models/release" else "0"
        ) == "1",
    )


engine = create_engine() if SERVER_CAMERA else None


@app.get("/")
def index():
    return render_template("index.html", room=page_room())


@app.post("/rooms")
def create_room():
    room_id = allocate_room()
    if room_id is None:
        abort(503, description="Đã đạt giới hạn phiên giao tiếp. Hãy thử lại sau.")
    return redirect(url_for("index", room=room_id), code=303)


def allocate_room(existing=None):
    with rooms_lock:
        now = monotonic()
        expired = [room_id for room_id, idle_since in idle_rooms.items()
                   if now - idle_since >= ROOM_IDLE_SECONDS]
        for room_id in expired:
            del idle_rooms[room_id]
            del conversations[room_id]
        if existing and existing != DEFAULT_ROOM and existing in conversations:
            if existing in idle_rooms:
                idle_rooms[existing] = now
            return existing
        if len(conversations) >= MAX_ROOMS:
            return None
        room_id = token_urlsafe(18)
        conversations[room_id] = new_conversation(room_id)
        idle_rooms[room_id] = now
    return room_id


@app.get("/customer")
def customer():
    browser_camera = not SERVER_CAMERA or request.environ.get("signbridge.invited", False)
    return render_template("customer.html", room=page_room(), vocabulary=VOCABULARY,
                           demo_recording=DEMO_RECORDING and not browser_camera,
                           browser_camera=browser_camera)


@app.get("/staff")
def staff():
    return render_template("staff.html", room=page_room(), vocabulary=VOCABULARY, presets=PRESETS)


@app.get("/browser/vision/<path:asset>")
def browser_vision(asset):
    directory = BROWSER_ASSETS / "vision"
    if asset in ("wasm/vision_wasm_internal.wasm", "wasm/vision_wasm_nosimd_internal.wasm"):
        if request.accept_encodings["gzip"] and (directory / f"{asset}.gz").is_file():
            response = send_from_directory(directory, f"{asset}.gz", mimetype="application/wasm", max_age=3600)
            response.headers["Content-Encoding"] = "gzip"
        else:
            response = send_from_directory(directory, asset, mimetype="application/wasm", max_age=3600)
        response.vary.add("Accept-Encoding")
        return response
    return send_from_directory(directory, asset, max_age=3600)


@app.get("/browser/hand_landmarker.task")
def browser_hand_model():
    return send_from_directory(PROJECT / "assets", "hand_landmarker.task", max_age=3600)


@app.get("/browser/vsl")
def browser_vsl_model():
    try:
        weights = export_browser_model(MODEL_DIR)
    except (OSError, KeyError, ValueError):
        app.logger.exception("Could not export the browser VSL model")
        abort(503)
    return send_file(BytesIO(weights), mimetype="application/octet-stream")


@app.get("/video_feed")
def video_feed():
    if not SERVER_CAMERA:
        abort(404)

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
    return jsonify(engine.get_performance() if engine else {"server_camera": False})


def api_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        return (ROOT.parent.parent / "apikey").read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ""


def enhance_turn(conversation, key, turn_id, labels):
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
        failure = gemini_service.http_failure(exc)
        app.logger.warning("Gemini returned HTTP %s (%s)", exc.code, failure)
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
    room_id = auth.get("room", DEFAULT_ROOM)
    if not isinstance(room_id, str) or (request.environ.get("signbridge.invited") and room_id == DEFAULT_ROOM):
        return False
    with rooms_lock:
        conversation = conversations.get(room_id)
        if conversation is None:
            return False
        connections[request.sid] = (room_id, role)
        idle_rooms.pop(room_id, None)
    join_room(f"{room_id}:{role}")
    snapshot = conversation.snapshot()
    emit("conversation", customer_snapshot(snapshot) if role == "customer" else snapshot)
    if engine is not None:
        emit("recognition", engine.get_state())


@socketio.on("staff_reply")
def on_staff_reply(data):
    conversation = current_conversation("staff")
    if conversation is None or not isinstance(data, dict):
        return {"ok": False}
    mode, value = data.get("mode"), data.get("value")
    if not isinstance(value, str):
        return {"ok": False}
    sent = conversation.reply(mode, value, data.get("turnId"), data.get("revision"))
    return {"ok": sent}


@socketio.on("begin_gesture")
def on_begin_gesture(data=None):
    conversation = current_conversation("customer")
    if conversation is None:
        return {"ok": False}
    if conversation.customer_draft(request.sid, "read")["draft"]["candidate"]:
        return {"ok": False, "status": "Hãy xác nhận hoặc thực hiện lại ký hiệu trước."}
    expected = data.get("expectedLabel") if isinstance(data, dict) else None
    if expected is not None and (not DEMO_RECORDING or not isinstance(expected, str) or expected not in VOCABULARY):
        return {"ok": False, "status": "Nhãn ghi clip demo không hợp lệ."}
    if not SERVER_CAMERA or request.environ.get("signbridge.invited"):
        return {"ok": False, "status": "Hãy sử dụng webcam trên thiết bị của bạn."}
    return engine.begin_gesture(request.sid, record=DEMO_RECORDING, expected_label=expected)


@socketio.on("browser_prediction")
def on_browser_prediction(prediction):
    conversation = current_conversation("customer")
    if conversation is None or not isinstance(prediction, dict):
        return {"ok": False}
    label = prediction.get("label")
    confidence = prediction.get("confidence")
    if not isinstance(label, str) or label not in VOCABULARY:
        return {"ok": False}
    if type(confidence) not in (int, float) or not 0.8 <= confidence <= 1:
        return {"ok": False}
    draft = conversation.customer_draft(request.sid, "read", proposal={"label": label, "confidence": confidence})
    return {"ok": True, "draft": draft["draft"], "status": "Hãy xác nhận ký hiệu vừa nhận diện."}


@socketio.on("finish_gesture")
def on_finish_gesture(_data=None):
    conversation = current_conversation("customer")
    if conversation is None or engine is None or request.environ.get("signbridge.invited"):
        return {"ok": False}
    result = engine.finish_gesture(request.sid)
    if result.get("ok"):
        draft = conversation.customer_draft(request.sid, "read", proposal=result.pop("prediction", None))
        result["draft"] = draft["draft"]
    return result


@socketio.on("edit_request")
def edit_request(data):
    conversation = current_conversation("customer")
    if conversation is None or not isinstance(data, dict):
        return {"ok": False}
    action, sign_id = data.get("action"), data.get("signId")
    if action not in ("confirm", "retry", "remove") or not isinstance(sign_id, str):
        return {"ok": False}
    return conversation.customer_draft(request.sid, action, sign_id)


@socketio.on("submit_request")
def submit_request(data):
    conversation = current_conversation("customer")
    if conversation is None or not isinstance(data, dict):
        return {"ok": False}
    sign_ids = data.get("signIds")
    if not isinstance(sign_ids, list) or not all(isinstance(sign_id, str) for sign_id in sign_ids):
        return {"ok": False}
    measurement_id = data.get("measurementId")
    if measurement_id is not None and (
        not isinstance(measurement_id, str) or not re.fullmatch(r"[0-9a-f-]{36}", measurement_id)
    ):
        return {"ok": False}
    return {"ok": conversation.submit_customer(request.sid, sign_ids, measurement_id) is not None}


@socketio.on("staff_received")
def staff_received(data):
    conversation = current_conversation("staff")
    if conversation is None or not isinstance(data, dict):
        return {"ok": False}
    turn = conversation.snapshot()["turn"]
    if not turn or not turn.get("measurementId") or turn["id"] != data.get("turnId"):
        return {"ok": False}
    with rooms_lock:
        connection = connections.get(request.sid)
    if not connection:
        return {"ok": False}
    socketio.emit("staff_received", turn["measurementId"], to=f"{connection[0]}:customer")
    return {"ok": True}


@socketio.on("suggest_reply")
def suggest_reply(data):
    conversation = current_conversation("staff")
    if conversation is None or not isinstance(data, dict) or not isinstance(data.get("turnId"), str):
        return {"ok": False}
    turn_id = data["turnId"]
    key = api_key()
    labels = conversation.begin_enhancement(turn_id, bool(key))
    if labels is None:
        return {"ok": False}
    if labels:
        try:
            socketio.start_background_task(enhance_turn, conversation, key, turn_id, labels)
        except RuntimeError:
            conversation.complete_enhancement(turn_id, None)
    return {"ok": True}


@socketio.on("disconnect")
def on_disconnect(_reason=None):
    conversation = current_conversation("customer")
    if conversation is not None:
        if engine is not None:
            engine.cancel_gesture(request.sid)
        conversation.customer_draft(request.sid, "clear")
    with rooms_lock:
        connection = connections.pop(request.sid, None)
        if connection:
            room_id, _ = connection
            if room_id != DEFAULT_ROOM and not any(room == room_id for room, _ in connections.values()):
                idle_rooms[room_id] = monotonic()


@socketio.on("mock_sign")
def on_mock_sign(data):
    conversation = current_conversation("staff")
    if conversation is None or not isinstance(data, dict) or not isinstance(data.get("label"), str):
        return {"ok": False}
    return {"ok": conversation.sign(data["label"], 0.99, "mock")}


def invitation_gateway(application, invite):
    cookie_name = "__Host-signbridge-invite"
    room_cookie = "__Host-signbridge-room"
    cookie_value = sha256(invite.encode()).hexdigest()

    @Request.application
    def gateway(req):
        if req.path == "/healthz" and req.method in ("GET", "HEAD"):
            return Response("ok\n", mimetype="text/plain")

        if req.path == "/join" and req.method == "GET":
            return Response(
                """<!doctype html><html lang="vi"><meta charset="utf-8">
                <title>Tham gia SignBridge</title>
                <p id="status">Đang mở SignBridge…</p>
                <script>
                  const invite = decodeURIComponent(location.hash.slice(1));
                  history.replaceState(null, "", location.pathname);
                  fetch("/join", {method: "POST", body: invite})
                    .then(response => {
                      if (!response.ok) throw Error();
                      location.replace("/");
                    })
                    .catch(() => document.querySelector("#status").textContent =
                      "Đường dẫn mời không hợp lệ. Hãy mở lại link được gửi.");
                </script></html>""",
                mimetype="text/html",
                headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
            )
        if req.path == "/join" and req.method == "POST":
            if req.content_length != len(invite) or not compare_digest(req.get_data(), invite.encode()):
                return Response(status=403)
            response = Response(status=204, headers={"Cache-Control": "no-store"})
            response.set_cookie(cookie_name, cookie_value, secure=True, httponly=True,
                                samesite="Strict", max_age=8 * 3600)
            return response
        supplied = req.cookies.get(cookie_name, "").encode()
        if not compare_digest(supplied, cookie_value.encode()):
            return Response("Cần đường dẫn mời SignBridge.", status=403)
        if req.method in ("GET", "HEAD") and req.path in ("/", "/customer", "/staff"):
            if req.args.get("room", DEFAULT_ROOM) in ("", DEFAULT_ROOM):
                room_id = allocate_room(req.cookies.get(room_cookie))
                if room_id is None:
                    return Response("Đã đạt giới hạn phiên giao tiếp. Hãy thử lại sau.", status=503)
                response = redirect(f"{req.path}?room={room_id}", code=303)
                response.headers["Cache-Control"] = "no-store"
                response.set_cookie(room_cookie, room_id, secure=True, httponly=True,
                                    samesite="Strict", max_age=8 * 3600)
                return response
        if req.path == "/video_feed":
            return Response(status=403)
        req.environ["signbridge.invited"] = True
        return Response.from_app(application, req.environ)

    return gateway


def main():
    host = os.environ.get("SIGNBRIDGE_HOST", "127.0.0.1")
    invite = os.environ.get("SIGNBRIDGE_PUBLIC_INVITE")
    gateway_server = (
        make_server("127.0.0.1", 5002, invitation_gateway(app, invite), threaded=True)
        if invite else None
    )
    gateway_thread = None
    try:
        if SERVER_CAMERA:
            engine.start()
        if gateway_server:
            gateway_thread = Thread(target=gateway_server.serve_forever, daemon=True)
            gateway_thread.start()
        socketio.run(app, host=host, port=5000, allow_unsafe_werkzeug=True)
    finally:
        if gateway_thread:
            gateway_server.shutdown()
        if gateway_server:
            gateway_server.server_close()
        if SERVER_CAMERA:
            engine.stop()


if __name__ == "__main__":
    main()
