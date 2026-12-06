import { connectCounter } from "../core/socketClient.js";
import { createGestureClassifier, loadBrowserRecognition } from "../core/browserRecognition.js";

const vocabulary = JSON.parse(document.querySelector("#vocabulary").textContent);
const recognition = document.querySelector("#recognition");
const connectionStatus = document.querySelector("#connection");
const steps = [...document.querySelectorAll(".gesture-steps li")];
const intentText = document.querySelector("#intentText");
const labels = document.querySelector("#signLabels");
const reply = document.querySelector("#staffReply");
const gestureAction = document.querySelector("#gestureAction");
const demoLabel = document.querySelector("#demoLabel");
const demoStatus = document.querySelector("#demoStatus");
const candidate = document.querySelector("#candidate");
const candidateText = document.querySelector("#candidateText");
const confirmSign = document.querySelector("#confirmSign");
const retrySign = document.querySelector("#retrySign");
const submitRequest = document.querySelector("#submitRequest");
const requestStatus = document.querySelector("#requestStatus");
const localCamera = document.querySelector("#localCamera");
const handOverlay = document.querySelector("#handOverlay");
const handContext = handOverlay.getContext("2d");
const serverCamera = document.querySelector("#serverCamera");
const useLocalCamera = document.querySelector("#useLocalCamera");
const correctedCamera = document.createElement("canvas");
const correctedContext = correctedCamera.getContext("2d");
const browserCamera = () => !serverCamera || useLocalCamera.checked;
const measurePanel = document.querySelector("#measurementPanel");
const measureEnabled = document.querySelector("#measureEnabled");
const measureExpected = document.querySelector("#measureExpected");
const measureScenario = document.querySelector("#measureScenario");
const measureStatus = document.querySelector("#measureStatus");
const measureExport = document.querySelector("#measureExport");
const measurements = [];
const requestsInFlight = new Map();
let currentMeasurement;
const signText = sign => vocabulary[sign.label]?.text ?? sign.label;
let requestDraft = { candidate: null, signs: [] };
let revision = -1;
let online = false;
let recording = false;
let pending = false;
let connection = 0;
let gestureFeedback = false;
let cameraTimer;
let videoFrameRequest;
let lastVideoTime;
let browserResources;
let classifier;

function addMeasurement(result, elapsed, finishedAt) {
  const current = currentMeasurement;
  currentMeasurement = null;
  if (!current) return;
  const candidate = result?.draft?.candidate;
  const predicted = candidate?.label ?? "";
  const outcome = !result?.ok ? "error" : !predicted ? "retry"
    : !current.expected ? "ungraded" : predicted === current.expected ? "correct" : "wrong";
  const row = {
    ...current,
    predicted,
    outcome,
    fps: elapsed > 0 ? (current.frames / elapsed * 1000).toFixed(2) : "",
    finishMs: Math.round(performance.now() - finishedAt),
    signId: candidate?.id,
    requestId: "",
    staffAckMs: "",
  };
  measurements.push(row);
  measureExport.disabled = false;
  measureStatus.textContent = `Đã ghi ${measurements.length} lượt trong tab này.`;
}

measureExport.addEventListener("click", () => {
  const headers = ["utc", "scenario", "expected_label", "predicted_label", "outcome",
    "processed_frames", "processing_fps", "finish_to_ui_ms", "request_id", "submit_to_staff_ack_ms"];
  const rows = measurements.map(row => [row.utc, row.scenario, row.expected, row.predicted, row.outcome,
    row.frames, row.fps, row.finishMs, row.requestId, row.staffAckMs]);
  const csv = "\uFEFF" + [headers, ...rows].map(row => row.join(",")).join("\r\n") + "\r\n";
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "signbridge-performance.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

async function prepareBrowserRecognition(onProgress) {
  const controller = new AbortController();
  let timeout;
  const deadline = new Promise((_, reject) => {
    timeout = setTimeout(() => {
      const error = new DOMException("Tải bộ nhận diện quá lâu.", "TimeoutError");
      controller.abort(error);
      reject(error);
    }, 60000);
  });
  try {
    return await Promise.race([loadBrowserRecognition(onProgress, controller.signal), deadline]);
  } finally {
    clearTimeout(timeout);
  }
}

async function openLocalCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    return "Webcam trình duyệt cần đường dẫn HTTPS hoặc localhost.";
  }
  try {
    if (!localCamera.srcObject?.getVideoTracks().some(track => track.readyState === "live")) {
      localCamera.srcObject = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        audio: false,
      });
    }
    localCamera.hidden = false;
    if (serverCamera) serverCamera.hidden = true;
    await localCamera.play();
    return null;
  } catch (error) {
    releaseCamera();
    const details = {
      NotAllowedError: "Hãy cấp quyền camera cho trang này trong trình duyệt và thử lại.",
      NotFoundError: "Thiết bị chưa có webcam khả dụng. Hãy kết nối hoặc bật webcam.",
      NotReadableError: "Webcam có thể đang được ứng dụng khác sử dụng. Hãy đóng ứng dụng hoặc tab đang mở camera rồi thử lại.",
      AbortError: "Webcam bị gián đoạn khi khởi động. Hãy thử lại.",
    };
    return details[error.name] ?? "Không mở được webcam trên thiết bị này.";
  }
}

function drawHands(hands, connections) {
  const { width, height } = handOverlay;
  handContext.clearRect(0, 0, width, height);
  handContext.strokeStyle = "#48f2cf";
  handContext.fillStyle = "#fff";
  handContext.lineWidth = 2;
  for (const hand of hands) {
    handContext.beginPath();
    for (const { start, end } of connections) {
      handContext.moveTo(hand[start].x * width, hand[start].y * height);
      handContext.lineTo(hand[end].x * width, hand[end].y * height);
    }
    handContext.stroke();
    for (const { x, y } of hand) {
      handContext.beginPath();
      handContext.arc(x * width, y * height, 2.5, 0, Math.PI * 2);
      handContext.fill();
    }
  }
}

function startCameraFrames({ model, landmarker, connections }) {
  classifier = createGestureClassifier(model);
  handOverlay.width = localCamera.videoWidth;
  handOverlay.height = localCamera.videoHeight;
  handOverlay.hidden = false;
  lastVideoTime = -Infinity;
  correctedCamera.width = localCamera.videoWidth;
  correctedCamera.height = localCamera.videoHeight;
  correctedContext.setTransform(-1, 0, 0, 1, correctedCamera.width, 0);

  function capture(mediaTime) {
    const ms = Math.round(mediaTime * 1000);
    if (ms <= lastVideoTime || ms - lastVideoTime < 25) return;
    lastVideoTime = ms;
    try {
      correctedContext.drawImage(localCamera, 0, 0);
      const hands = landmarker.detectForVideo(correctedCamera, performance.now()).landmarks;
      if (currentMeasurement) currentMeasurement.frames++;
      classifier.track(hands, mediaTime);
      drawHands(hands, connections);
      showStatus(recognition, hands.length ? "Đang nhận diện trên thiết bị này…" : "Hãy đưa tay vào khung hình.",
        hands.length ? "working" : "warning");
    } catch (error) {
      console.error("Browser recognition failed", error);
      releaseCamera();
      recording = false;
      updateGestureAction();
      showStatus(recognition, "Nhận diện trên trình duyệt bị gián đoạn. Hãy thử lại.", "warning");
    }
  }

  if (localCamera.requestVideoFrameCallback) {
    const onFrame = (_now, metadata) => {
      capture(metadata.mediaTime);
      if (classifier) videoFrameRequest = localCamera.requestVideoFrameCallback(onFrame);
    };
    videoFrameRequest = localCamera.requestVideoFrameCallback(onFrame);
  } else {
    cameraTimer = setInterval(() => {
      if (localCamera.readyState >= 2) capture(localCamera.currentTime);
    }, 25);
  }
}

function stopCameraFrames() {
  clearInterval(cameraTimer);
  cameraTimer = undefined;
  if (videoFrameRequest !== undefined) localCamera.cancelVideoFrameCallback(videoFrameRequest);
  videoFrameRequest = undefined;
  handOverlay.hidden = true;
}

function releaseCamera() {
  stopCameraFrames();
  classifier = null;
  currentMeasurement = null;
  localCamera.srcObject?.getTracks().forEach(track => track.stop());
  localCamera.srcObject = null;
  localCamera.hidden = true;
  if (serverCamera) serverCamera.hidden = false;
}

useLocalCamera?.addEventListener("change", () => {
  if (!browserCamera()) releaseCamera();
});
globalThis.addEventListener("pagehide", releaseCamera);

function showStatus(element, message, state) {
  if (element.textContent !== message) element.textContent = message;
  element.dataset.state = state;
}

function updateGestureAction() {
  const locked = !online || pending;
  measurePanel.hidden = !browserCamera() || !navigator.mediaDevices?.getUserMedia;
  measureEnabled.disabled = measureExpected.disabled = measureScenario.disabled = pending || recording;
  if (useLocalCamera) useLocalCamera.disabled = locked || recording;
  gestureAction.hidden = Boolean(requestDraft.candidate);
  gestureAction.disabled = locked;
  candidate.hidden = !requestDraft.candidate;
  confirmSign.disabled = retrySign.disabled = locked;
  if (requestDraft.candidate) candidateText.textContent = signText(requestDraft.candidate);
  submitRequest.disabled = locked || recording || Boolean(requestDraft.candidate) || !requestDraft.signs.length;
  for (const button of labels.querySelectorAll("button")) button.disabled = locked || recording;
  if (demoLabel) demoLabel.disabled = !online || recording || pending || browserCamera();
  gestureAction.textContent = recording ? "Xong ký hiệu" : "Bắt đầu ký hiệu";
  const currentStep = requestDraft.candidate ? 2 : recording ? 1 : 0;
  steps.forEach((step, index) => {
    if (index === currentStep) step.setAttribute("aria-current", "step");
    else step.removeAttribute("aria-current");
  });
}

function render(snapshot) {
  if (snapshot.revision <= revision) return;
  revision = snapshot.revision;
  if (snapshot.reply && reply.dataset.id !== snapshot.reply.id) {
    reply.dataset.id = snapshot.reply.id;
    reply.textContent = snapshot.reply.text;
  } else if (!snapshot.reply) {
    delete reply.dataset.id;
    reply.textContent = "Đang chờ nhân viên phản hồi.";
  }
}

function renderDraft(next) {
  requestDraft = next;
  intentText.textContent = next.signs.length
    ? `${next.signs.length} ký hiệu đã xác nhận.` : "Chưa có ký hiệu đã xác nhận.";
  labels.replaceChildren(...next.signs.map(sign => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary remove-sign";
    button.textContent = "×";
    button.setAttribute("aria-label", `Xóa ${signText(sign)}`);
    button.addEventListener("click", () => editDraft("remove", sign));
    item.append(signText(sign), button);
    return item;
  }));
  updateGestureAction();
}

async function requestAction(send, apply, errorTarget = requestStatus) {
  if (!online || pending) return;
  const currentConnection = connection;
  pending = true;
  updateGestureAction();
  try {
    const result = await send();
    if (connection === currentConnection) apply(result);
  } catch {
    if (connection === currentConnection) showStatus(errorTarget, "Chưa nhận được phản hồi từ quầy.", "warning");
  } finally {
    if (connection === currentConnection) {
      pending = false;
      updateGestureAction();
    }
  }
}

function editDraft(action, sign) {
  if (recording || !sign) return;
  return requestAction(() => counter.editRequest(action, sign.id), result => {
    if (!result?.ok) {
      showStatus(requestStatus, "Chưa cập nhật được yêu cầu. Vui lòng thử lại.", "warning");
      return;
    }
    requestStatus.textContent = "";
    renderDraft(result.draft);
    if (action === "retry") showStatus(recognition, "Cần làm lại. Bấm Bắt đầu ký hiệu.", "warning");
    if (action === "confirm") showStatus(recognition, "Đã thêm ký hiệu. Bạn có thể ra dấu tiếp.", "ready");
  });
}

const counter = connectCounter("customer", {
  onSnapshot: render,
  onStaffReceived: id => {
    const pendingRequest = requestsInFlight.get(id);
    if (!pendingRequest) return;
    const elapsed = Math.round(performance.now() - pendingRequest.started);
    for (const row of pendingRequest.rows) row.staffAckMs = elapsed;
    requestsInFlight.delete(id);
  },
  onRecognition: state => {
    if (browserCamera()) return;
    if (recording || !gestureFeedback) {
      const ready = state.status === "Bấm Bắt đầu để ra dấu.";
      showStatus(recognition, ready ? "Sẵn sàng. Bấm Bắt đầu ký hiệu." : state.status,
        ready ? "ready" : recording ? "working" : "warning");
    }
  },
  onConnection: connected => {
    connection++;
    online = connected;
    if (!connected) releaseCamera();
    recording = false;
    pending = false;
    gestureFeedback = false;
    renderDraft({ candidate: null, signs: [] });
    requestStatus.textContent = "";
    revision = -1;
    if (!online && demoStatus) demoStatus.textContent = "Mất kết nối. Lượt đang quay đã bị hủy.";
    showStatus(connectionStatus, online ? "Đã kết nối" : "Mất kết nối", online ? "ready" : "offline");
    showStatus(recognition, online ? "Sẵn sàng. Bấm Bắt đầu ký hiệu." : "Mất kết nối với quầy. Đang kết nối lại…",
      online ? "ready" : "offline");
  },
});

gestureAction.addEventListener("click", async () => {
  if (requestDraft.candidate) return;
  const finishing = recording;
  const useBrowser = browserCamera();
  const currentConnection = connection;
  const expectedLabel = demoLabel?.value || null;
  const finishedAt = finishing ? performance.now() : null;
  const elapsed = finishing && currentMeasurement ? finishedAt - currentMeasurement.started : 0;
  requestStatus.textContent = "";
  await requestAction(async () => {
    if (finishing && useBrowser) {
      stopCameraFrames();
      const prediction = classifier?.decide();
      classifier = null;
      if (!prediction) return { ok: true, accepted: false };
      return counter.sendPrediction(prediction);
    }
    if (finishing) return counter.finishGesture(Boolean(demoStatus));
    if (useBrowser) {
      showStatus(recognition, "Đang chuẩn bị nhận diện trên thiết bị này…", "connecting");
      const error = await openLocalCamera();
      if (error) return { ok: false, status: error };
      try {
        browserResources ??= prepareBrowserRecognition(message => {
          if (connection === currentConnection) showStatus(recognition, message, "connecting");
        });
        const resources = await browserResources;
        if (!online || connection !== currentConnection) return null;
        if (measureEnabled.checked) currentMeasurement = {
          utc: new Date().toISOString(), scenario: measureScenario.value,
          expected: measureExpected.value, frames: 0, started: performance.now(),
        };
        startCameraFrames(resources);
        return { ok: true, status: "Đang nhận diện trên thiết bị này…" };
      } catch (error) {
        console.error("Could not load browser recognition", error);
        browserResources = null;
        releaseCamera();
        const status = error.name === "TimeoutError"
          ? "Tải bộ nhận diện quá lâu. Hãy thử lại hoặc mở link mời bằng Chrome hoặc Safari."
          : "Không khởi động được bộ nhận diện. Nếu đang mở trong Messenger, hãy mở link mời bằng Chrome hoặc Safari.";
        return { ok: false, status };
      }
    }
    return counter.beginGesture(expectedLabel);
  }, result => {
    if (result || (finishing && useBrowser)) recording = !finishing && result?.ok === true;
    if (result?.draft) renderDraft(result.draft);
    const message = finishing && result?.ok && !requestDraft.candidate
      ? "Cần làm lại. Camera chưa nhận diện rõ ký hiệu."
      : result?.status || "Chưa thực hiện được. Vui lòng thử lại.";
    gestureFeedback = true;
    showStatus(recognition, message, requestDraft.candidate ? "ready" : recording ? "working" : "warning");
    if (finishing && useBrowser) addMeasurement(result, elapsed, finishedAt);
    if (!useBrowser && demoStatus && result?.ok) {
      if (!finishing) {
        demoStatus.textContent = "Đang ghi clip. Bấm Xong ký hiệu để lưu.";
      } else if (result.demo_clip) {
        const { id, truncated } = result.demo_clip;
        demoStatus.textContent = truncated
          ? `Đã lưu ${id}. Clip vượt giới hạn ghi và sẽ được bỏ qua khi tính điểm.`
          : `Đã lưu clip ${id}.`;
      } else {
        demoStatus.textContent = "Chưa lưu được clip. Hãy thử lại.";
      }
    }
  }, recognition);
  if (document.activeElement === document.body && online) {
    (requestDraft.candidate ? confirmSign : gestureAction).focus();
  }
});

candidate.addEventListener("click", async event => {
  if (event.target !== confirmSign && event.target !== retrySign) return;
  await editDraft(event.target === confirmSign ? "confirm" : "retry", requestDraft.candidate);
  if (document.activeElement === document.body && !gestureAction.hidden) gestureAction.focus();
});
submitRequest.addEventListener("click", () => {
  if (recording || requestDraft.candidate || !requestDraft.signs.length) return;
  const signIds = requestDraft.signs.map(sign => sign.id);
  const rows = measurements.filter(row => signIds.includes(row.signId));
  return requestAction(() => {
    const id = rows.length ? crypto.randomUUID() : undefined;
    if (id) {
      for (const row of rows) {
        row.requestId = id;
        row.staffAckMs = "";
      }
      requestsInFlight.set(id, { rows, started: performance.now() });
      setTimeout(() => requestsInFlight.delete(id), 15000);
    }
    return counter.submitRequest(signIds, id);
  }, result => {
    if (!result?.ok) {
      showStatus(requestStatus, "Chưa gửi được yêu cầu. Vui lòng thử lại.", "warning");
      return;
    }
    renderDraft({ candidate: null, signs: [] });
    showStatus(recognition, "Sẵn sàng cho yêu cầu tiếp theo.", "ready");
    showStatus(requestStatus, "Đã gửi yêu cầu cho nhân viên.", "ready");
  });
});
