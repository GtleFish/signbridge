import { connectCounter } from "../core/socketClient.js";
import { isCurrentTurn, readIntent } from "../core/intent.js";
import { requestSuggestion } from "../core/gemini.js";
import { createSpeaker } from "../core/speech.js";

const vocabulary = JSON.parse(document.querySelector("#vocabulary").textContent);
const intentText = document.querySelector("#intentText");
const slotList = document.querySelector("#slotList");
const replyForm = document.querySelector("#replyForm");
const draft = document.querySelector("#draft");
const connection = document.querySelector("#connection");
const recognition = document.querySelector("#recognition");
const presetGroups = document.querySelector("#presets");
const lastReply = document.querySelector("#lastReply");
const mockGrid = document.querySelector("#mock");
const generate = document.querySelector("#generate");
const useSuggestion = document.querySelector("#useSuggestion");
const suggestion = document.querySelector("#suggestion");
const notice = document.querySelector("#notice");
const voiceSwitch = document.querySelector("#voice");
const speaker = createSpeaker();

let snapshot = null;
let intent = null;
let enhanced = null;
let pending = false;
let online = false;
let sending = false;
let requestVersion = 0;
let suggestedDraft = null;

function updateActions() {
  const ready = online && snapshot?.turn?.committed && !sending;
  generate.disabled = !ready || pending;
  useSuggestion.disabled = !ready || !intent?.suggestion;
  replyForm.querySelector("button").disabled = !online || sending;
  for (const button of presetGroups.querySelectorAll("button")) button.disabled = !online || sending;
  for (const button of mockGrid.querySelectorAll("button")) button.disabled = !online;
}

function clearSuggestedDraft() {
  if (suggestedDraft && draft.value === suggestedDraft.value) draft.value = "";
  suggestedDraft = null;
}

function render(next) {
  if (snapshot && next.revision <= snapshot.revision) return;
  // Only speak fresh camera signs. A reconnect snapshot can contain older signs.
  if (snapshot && next.turn?.source === "camera" && voiceSwitch.checked) {
    const previous = snapshot.turn?.id === next.turn.id ? snapshot.turn.signs.length : 0;
    for (const { label } of next.turn.signs.slice(previous)) {
      if (vocabulary[label]) speaker.speak(vocabulary[label].text);
    }
  }
  clearSuggestedDraft();
  snapshot = next;
  intent = readIntent(next.turn, vocabulary);
  enhanced = null;
  if (pending) notice.textContent = "";
  pending = false;
  intentText.textContent = intent?.intentText || "Chưa có yêu cầu.";
  suggestion.textContent = intent?.suggestion || "Gợi ý sẽ hiện khi có yêu cầu từ khách.";
  lastReply.textContent = next.reply?.text || "Chưa gửi tin nhắn.";
  slotList.replaceChildren(...(intent?.fields ?? []).flatMap(field => {
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = field.label;
    detail.textContent = field.value;
    return [term, detail];
  }));
  updateActions();
}

const socket = connectCounter("staff", {
  onSnapshot: render,
  onRecognition: state => {
    if (recognition.textContent !== state.status) recognition.textContent = state.status;
  },
  onConnection: connected => {
    requestVersion += 1;
    online = connected;
    clearSuggestedDraft();
    snapshot = null;
    enhanced = null;
    pending = false;
    connection.textContent = connected ? "Đã kết nối" : "Đang kết nối lại";
    if (!connected) notice.textContent = "Mất kết nối với màn hình khách.";
    else notice.textContent = "";
    updateActions();
  },
});

async function send(data) {
  if (!online || sending) return false;
  sending = true;
  requestVersion += 1;
  pending = false;
  updateActions();
  const ok = await socket.sendReply(data);
  sending = false;
  notice.textContent = ok ? "Đã gửi sang màn hình khách." : "Chưa gửi được tin nhắn. Vui lòng thử lại.";
  updateActions();
  return ok;
}

presetGroups.addEventListener("click", event => {
  const button = event.target.closest("[data-preset]");
  if (button) send({ mode: "preset", value: button.dataset.preset });
});

replyForm.addEventListener("submit", async event => {
  event.preventDefault();
  const value = draft.value.trim();
  if (!value) return;
  const origin = suggestedDraft ? { turnId: suggestedDraft.turnId, revision: suggestedDraft.revision } : {};
  if (await send({ mode: "manual", value, ...origin }) && draft.value.trim() === value) draft.value = "";
});

generate.addEventListener("click", async () => {
  if (!snapshot?.turn?.committed || pending) return;
  const { id: turnId } = snapshot.turn;
  const { revision } = snapshot;
  const version = requestVersion;
  pending = true;
  notice.textContent = "Đang lấy gợi ý…";
  updateActions();
  const result = await requestSuggestion(turnId, revision);
  if (version !== requestVersion || !isCurrentTurn(snapshot, turnId, revision)) return;
  pending = false;
  if (result) {
    enhanced = result;
    intentText.textContent = result.refined_customer_text;
    suggestion.textContent = result.staff_reply_suggestion;
  }
  notice.textContent = result ? "Đã cập nhật gợi ý." : "Đang dùng gợi ý có sẵn tại quầy.";
  updateActions();
});

useSuggestion.addEventListener("click", () => {
  if (!snapshot?.turn?.committed || !intent) return;
  const value = enhanced?.staff_reply_suggestion || intent.suggestion;
  // Preserve a draft that the employee has already written.
  if (draft.value.trim() && !suggestedDraft) {
    notice.textContent = "Ô nhập đang có tin nhắn. Hãy gửi hoặc xóa bản nháp trước khi dùng gợi ý.";
    draft.focus();
    return;
  }
  draft.value = value;
  suggestedDraft = { value, turnId: snapshot.turn.id, revision: snapshot.revision };
  draft.focus();
});

draft.addEventListener("input", () => {
  if (suggestedDraft && draft.value !== suggestedDraft.value) suggestedDraft = null;
});

mockGrid.addEventListener("click", async event => {
  const button = event.target.closest("[data-label]");
  if (button && !await socket.mockSign(button.dataset.label)) {
    notice.textContent = "Chưa gửi được cử chỉ giả lập.";
  }
});

voiceSwitch.addEventListener("change", () => {
  if (!voiceSwitch.checked) {
    speaker.stop();
  } else if (!speaker.available()) {
    voiceSwitch.checked = false;
    notice.textContent = "Thiết bị chưa có giọng tiếng Việt ngoại tuyến.";
  }
});

updateActions();
