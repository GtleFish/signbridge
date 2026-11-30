import { connectCounter } from "../core/socketClient.js";
import { readIntent } from "../core/intent.js";

const vocabulary = JSON.parse(document.querySelector("#vocabulary").textContent);
const recognition = document.querySelector("#recognition");
const intentText = document.querySelector("#intentText");
const labels = document.querySelector("#signLabels");
const reply = document.querySelector("#staffReply");
const gestureAction = document.querySelector("#gestureAction");
let revision = -1;
let online = false;
let recording = false;
let pending = false;
let connection = 0;

function updateGestureAction() {
  gestureAction.disabled = !online || pending;
  gestureAction.textContent = recording ? "Xong ký hiệu" : "Bắt đầu ký hiệu";
}

function render(snapshot) {
  if (snapshot.revision <= revision) return;
  revision = snapshot.revision;
  const intent = readIntent(snapshot.turn, vocabulary);
  intentText.textContent = intent?.intentText || "Chưa có yêu cầu.";
  labels.replaceChildren(...(intent?.labels ?? []).map(label => {
    const item = document.createElement("li");
    item.textContent = label;
    return item;
  }));
  if (snapshot.reply && reply.dataset.id !== snapshot.reply.id) {
    reply.dataset.id = snapshot.reply.id;
    reply.textContent = snapshot.reply.text;
  } else if (!snapshot.reply) {
    delete reply.dataset.id;
    reply.textContent = "Đang chờ nhân viên phản hồi.";
  }
}

const counter = connectCounter("customer", {
  onSnapshot: render,
  onRecognition: state => {
    if (recognition.textContent !== state.status) recognition.textContent = state.status;
  },
  onConnection: connected => {
    connection++;
    online = connected;
    recording = false;
    pending = false;
    updateGestureAction();
    revision = -1;
    recognition.textContent = online ? "Đang kết nối camera…" : "Mất kết nối với quầy. Đang kết nối lại…";
  },
});

gestureAction.addEventListener("click", async () => {
  if (!online || pending) return;
  const currentConnection = connection;
  pending = true;
  updateGestureAction();
  try {
    const result = await (recording ? counter.finishGesture() : counter.beginGesture());
    if (connection !== currentConnection) return;
    if (result) recording = !recording && result.ok === true;
    recognition.textContent = result?.status || "Chưa thực hiện được. Vui lòng thử lại.";
  } catch {
    if (connection === currentConnection) recognition.textContent = "Chưa nhận được phản hồi từ quầy.";
  } finally {
    if (connection === currentConnection) {
      pending = false;
      updateGestureAction();
    }
  }
});
