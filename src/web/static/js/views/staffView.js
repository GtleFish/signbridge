import { connectCounter } from "../core/socketClient.js";
import { readIntent } from "../core/intent.js";

const vocabulary = JSON.parse(document.querySelector("#vocabulary").textContent);
const intentText = document.querySelector("#intentText");
const slotList = document.querySelector("#slotList");
const replyForm = document.querySelector("#replyForm");
const draft = document.querySelector("#draft");
const sendManual = replyForm.querySelector('button[type="submit"]');
const connection = document.querySelector("#connection");
const requestState = document.querySelector("#requestState");
const presetGroups = document.querySelector("#presets");
const lastReply = document.querySelector("#lastReply");
const confirmedSigns = document.querySelector("#confirmedSigns");
const signList = confirmedSigns.querySelector("ul");
const useSuggestion = document.querySelector("#useSuggestion");
const suggestion = document.querySelector("#suggestion");
const suggestionCard = document.querySelector("#suggestionCard");
const notice = document.querySelector("#notice");

let snapshot = null;
let intent = null;
let online = false;
let sending = false;
let suggestedDraft = null;

function updateActions() {
  const ready = online && snapshot?.turn?.committed && !sending;
  useSuggestion.disabled = !ready || !intent?.suggestion;
  sendManual.disabled = !online || sending || !draft.value.trim();
  for (const button of presetGroups.querySelectorAll("button")) button.disabled = !online || sending;
}

function clearSuggestedDraft() {
  if (suggestedDraft && draft.value === suggestedDraft.value) draft.value = "";
  suggestedDraft = null;
}

function render(next) {
  if (snapshot && next.revision <= snapshot.revision) return;
  const measuredTurn = next.turn?.measurementId && snapshot?.turn?.id !== next.turn.id ? next.turn.id : null;
  if (snapshot?.turn?.id !== next.turn?.id) clearSuggestedDraft();
  else if (suggestedDraft) suggestedDraft.revision = next.revision;
  snapshot = next;
  intent = readIntent(next.turn, vocabulary);
  intentText.textContent = intent?.intentText || "Chưa có yêu cầu.";
  requestState.textContent = next.turn?.committed ? "Đã nhận yêu cầu" : next.turn ? "Đang nhận ký hiệu" : "Đang chờ yêu cầu";
  requestState.dataset.state = next.turn?.committed ? "ready" : next.turn ? "working" : "idle";
  suggestion.textContent = intent?.suggestion || "";
  suggestionCard.hidden = !suggestion.textContent || !next.turn?.committed;
  confirmedSigns.hidden = !intent?.labels.length;
  signList.replaceChildren(...(intent?.labels ?? []).map(label => {
    const item = document.createElement("li");
    item.textContent = label;
    return item;
  }));
  lastReply.textContent = next.reply?.text || "Chưa gửi tin nhắn.";
  slotList.replaceChildren(...(intent?.fields ?? []).flatMap(field => {
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = field.label;
    detail.textContent = field.value;
    return [term, detail];
  }));
  updateActions();
  if (measuredTurn) void socket.acknowledgeRequest(measuredTurn);
}

const socket = connectCounter("staff", {
  onSnapshot: render,
  onConnection: connected => {
    online = connected;
    clearSuggestedDraft();
    snapshot = null;
    connection.textContent = connected ? "Đã kết nối" : "Mất kết nối";
    connection.dataset.state = connected ? "ready" : "offline";
    notice.dataset.state = "warning";
    if (!connected) notice.textContent = "Mất kết nối với màn hình khách. Đang kết nối lại…";
    else notice.textContent = "";
    updateActions();
  },
});

async function send(data) {
  if (!online || sending) return false;
  sending = true;
  updateActions();
  const ok = await socket.sendReply(data);
  sending = false;
  notice.dataset.state = ok ? "ready" : "warning";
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
  updateActions();
});

useSuggestion.addEventListener("click", () => {
  if (!snapshot?.turn?.committed || !intent) return;
  const value = intent.suggestion;
  // Preserve a draft that the employee has already written.
  if (draft.value.trim() && !suggestedDraft) {
    notice.dataset.state = "warning";
    notice.textContent = "Ô nhập đang có tin nhắn. Hãy gửi hoặc xóa bản nháp trước khi dùng gợi ý.";
    draft.focus();
    return;
  }
  draft.value = value;
  suggestedDraft = { value, turnId: snapshot.turn.id, revision: snapshot.revision };
  notice.textContent = "";
  updateActions();
  draft.focus();
});

draft.addEventListener("input", () => {
  if (suggestedDraft && draft.value !== suggestedDraft.value) suggestedDraft = null;
  updateActions();
});

updateActions();
