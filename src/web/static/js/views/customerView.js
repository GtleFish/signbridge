import { connectCounter } from "../core/socketClient.js";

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
const signText = sign => vocabulary[sign.label]?.text ?? sign.label;
let requestDraft = { candidate: null, signs: [] };
let revision = -1;
let online = false;
let recording = false;
let pending = false;
let connection = 0;
let gestureFeedback = false;

function showStatus(element, message, state) {
  if (element.textContent !== message) element.textContent = message;
  element.dataset.state = state;
}

function updateGestureAction() {
  const locked = !online || pending;
  gestureAction.hidden = Boolean(requestDraft.candidate);
  gestureAction.disabled = locked;
  candidate.hidden = !requestDraft.candidate;
  confirmSign.disabled = retrySign.disabled = locked;
  if (requestDraft.candidate) candidateText.textContent = signText(requestDraft.candidate);
  submitRequest.disabled = locked || recording || Boolean(requestDraft.candidate) || !requestDraft.signs.length;
  for (const button of labels.querySelectorAll("button")) button.disabled = locked || recording;
  if (demoLabel) demoLabel.disabled = !online || recording || pending;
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
  onRecognition: state => {
    if (recording || !gestureFeedback) {
      const ready = state.status === "Bấm Bắt đầu để ra dấu.";
      showStatus(recognition, ready ? "Sẵn sàng. Bấm Bắt đầu ký hiệu." : state.status,
        ready ? "ready" : recording ? "working" : "warning");
    }
  },
  onConnection: connected => {
    connection++;
    online = connected;
    recording = false;
    pending = false;
    gestureFeedback = false;
    renderDraft({ candidate: null, signs: [] });
    requestStatus.textContent = "";
    revision = -1;
    if (!online && demoStatus) demoStatus.textContent = "Mất kết nối. Lượt đang quay đã bị hủy.";
    showStatus(connectionStatus, online ? "Đã kết nối" : "Mất kết nối", online ? "ready" : "offline");
    showStatus(recognition, online ? "Đang kết nối camera…" : "Mất kết nối với quầy. Đang kết nối lại…",
      online ? "connecting" : "offline");
  },
});

gestureAction.addEventListener("click", async () => {
  if (requestDraft.candidate) return;
  const finishing = recording;
  const expectedLabel = demoLabel?.value || null;
  requestStatus.textContent = "";
  await requestAction(() => finishing ? counter.finishGesture(Boolean(demoStatus)) : counter.beginGesture(expectedLabel), result => {
    if (result) recording = !finishing && result.ok === true;
    if (result?.draft) renderDraft(result.draft);
    const message = finishing && result?.ok && !requestDraft.candidate
      ? "Cần làm lại. Camera chưa nhận diện rõ ký hiệu."
      : result?.status || "Chưa thực hiện được. Vui lòng thử lại.";
    gestureFeedback = true;
    showStatus(recognition, message, requestDraft.candidate ? "ready" : recording ? "working" : "warning");
    if (demoStatus && result?.ok) {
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
  return requestAction(() => counter.submitRequest(requestDraft.signs.map(sign => sign.id)), result => {
    if (!result?.ok) {
      showStatus(requestStatus, "Chưa gửi được yêu cầu. Vui lòng thử lại.", "warning");
      return;
    }
    renderDraft({ candidate: null, signs: [] });
    showStatus(recognition, "Sẵn sàng cho yêu cầu tiếp theo.", "ready");
    showStatus(requestStatus, "Đã gửi yêu cầu cho nhân viên.", "ready");
  });
});
