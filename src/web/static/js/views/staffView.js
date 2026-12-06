import { connectCounter } from "../core/socketClient.js";
import { readIntent } from "../core/intent.js";
import { createSpeaker } from "../core/speech.js";

const vocabulary = JSON.parse(document.querySelector("#vocabulary").textContent);
const intentText = document.querySelector("#intentText");
const slotList = document.querySelector("#slotList");
const replyForm = document.querySelector("#replyForm");
const draft = document.querySelector("#draft");
const sendManual = replyForm.querySelector('button[type="submit"]');
const connection = document.querySelector("#connection");
const requestState = document.querySelector("#requestState");
const recognition = document.querySelector("#recognition");
const presetGroups = document.querySelector("#presets");
const lastReply = document.querySelector("#lastReply");
const mockGrid = document.querySelector("#mock");
const confirmedSigns = document.querySelector("#confirmedSigns");
const signList = confirmedSigns.querySelector("ul");
const enhancementStatus = document.querySelector("#enhancementStatus");
const generateSuggestion = document.querySelector("#generateSuggestion");
const useSuggestion = document.querySelector("#useSuggestion");
const suggestion = document.querySelector("#suggestion");
const suggestionCard = document.querySelector("#suggestionCard");
const suggestionTitle = document.querySelector("#suggestionTitle");
const notice = document.querySelector("#notice");
const voiceSwitch = document.querySelector("#voice");
const speaker = createSpeaker();

let snapshot = null;
let intent = null;
let enhanced = null;
let online = false;
let sending = false;
let requesting = false;
let suggestedDraft = null;

function updateActions() {
  const ready = online && snapshot?.turn?.committed && !sending;
  generateSuggestion.disabled = !ready || requesting ||
    ["pending", "ready"].includes(snapshot?.turn?.enhancement_status);
  useSuggestion.disabled = !ready || !(enhanced?.staff_reply_suggestion || intent?.suggestion);
  sendManual.disabled = !online || sending || !draft.value.trim();
  for (const button of presetGroups.querySelectorAll("button")) button.disabled = !online || sending;
  for (const button of mockGrid.querySelectorAll("button")) button.disabled = !online;
}

function clearSuggestedDraft() {
  if (suggestedDraft && draft.value === suggestedDraft.value) draft.value = "";
  suggestedDraft = null;
}

function render(next) {
  if (snapshot && next.revision <= snapshot.revision) return;
  const measuredTurn = next.turn?.measurementId && snapshot?.turn?.id !== next.turn.id ? next.turn.id : null;
  // Only speak fresh camera signs. A reconnect snapshot can contain older signs.
  if (snapshot && next.turn?.source === "camera" && voiceSwitch.checked) {
    const previous = snapshot.turn?.id === next.turn.id ? snapshot.turn.signs.length : 0;
    for (const { label } of next.turn.signs.slice(previous)) {
      if (vocabulary[label]) speaker.speak(vocabulary[label].text);
    }
  }
  if (snapshot?.turn?.id !== next.turn?.id) clearSuggestedDraft();
  else if (suggestedDraft) suggestedDraft.revision = next.revision;
  snapshot = next;
  intent = readIntent(next.turn, vocabulary);
  enhanced = next.turn?.enhancement ?? null;
  intentText.textContent = intent?.intentText || "Chưa có yêu cầu.";
  requestState.textContent = next.turn?.committed ? "Đã nhận yêu cầu" : next.turn ? "Đang nhận ký hiệu" : "Đang chờ yêu cầu";
  requestState.dataset.state = next.turn?.committed ? "ready" : next.turn ? "working" : "idle";
  suggestion.textContent = enhanced?.staff_reply_suggestion || intent?.suggestion || "";
  suggestionTitle.textContent = enhanced?.staff_reply_suggestion ? "Gợi ý từ Gemini" : "Gợi ý tại quầy";
  suggestionCard.hidden = !suggestion.textContent || !next.turn?.committed;
  confirmedSigns.hidden = !intent?.labels.length;
  signList.replaceChildren(...(intent?.labels ?? []).map(label => {
    const item = document.createElement("li");
    item.textContent = label;
    return item;
  }));
  const enhancementMessages = {
    pending: "Gemini đang soạn gợi ý…",
    unconfigured: "Gemini chưa được cấu hình. Bạn vẫn có thể tự soạn và gửi.",
    timeout: "Gemini hết thời gian chờ. Bạn vẫn có thể tự soạn và gửi.",
    unavailable: "Chưa lấy được gợi ý trả lời từ Gemini.",
    connection_error: "Không kết nối được Gemini.",
    invalid_response: "Phản hồi Gemini thiếu nội dung hoặc sai định dạng.",
    gemini_location: "Gemini chưa hỗ trợ vị trí mạng của máy chủ. Bạn có thể dùng gợi ý tại quầy.",
    gemini_precondition: "Dự án chưa đáp ứng điều kiện sử dụng Gemini. Bạn có thể dùng gợi ý tại quầy.",
    gemini_key_invalid: "Khóa API Gemini không hợp lệ. Bạn có thể dùng gợi ý tại quầy.",
    http_400: "Gemini từ chối yêu cầu (HTTP 400). Bạn có thể dùng gợi ý tại quầy.",
    http_401: "Gemini không xác thực được yêu cầu (HTTP 401).",
    http_403: "Gemini từ chối quyền truy cập (HTTP 403).",
    http_404: "Không tìm thấy model hoặc endpoint Gemini (HTTP 404).",
    http_429: "Gemini giới hạn lượt gọi hoặc đã hết hạn mức (HTTP 429).",
  };
  const enhancementStatusCode = next.turn?.enhancement_status;
  const httpError = /^http_(\d{3})$/.exec(enhancementStatusCode ?? "");
  const enhancementMessage = enhancementMessages[enhancementStatusCode] ||
    (httpError ? `Gemini trả về lỗi HTTP ${httpError[1]}.` : "");
  enhancementStatus.hidden = !enhancementMessage;
  enhancementStatus.textContent = enhancementMessage || "";
  enhancementStatus.dataset.state = enhancementStatusCode === "pending" ? "working" : "warning";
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
  onRecognition: state => {
    if (recognition.textContent !== state.status) recognition.textContent = state.status;
  },
  onConnection: connected => {
    online = connected;
    clearSuggestedDraft();
    snapshot = null;
    enhanced = null;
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

generateSuggestion.addEventListener("click", async () => {
  if (generateSuggestion.disabled) return;
  const turnId = snapshot.turn.id;
  requesting = true;
  updateActions();
  try {
    const result = await socket.suggestReply(turnId);
    if (!result?.ok && snapshot?.turn?.id === turnId && online) {
      enhancementStatus.hidden = false;
      enhancementStatus.dataset.state = "warning";
      enhancementStatus.textContent = "Chưa lấy được gợi ý cho lượt này. Vui lòng thử lại.";
    }
  } finally {
    requesting = false;
    updateActions();
  }
});

useSuggestion.addEventListener("click", () => {
  if (!snapshot?.turn?.committed || !intent) return;
  const value = enhanced?.staff_reply_suggestion || intent.suggestion;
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

mockGrid.addEventListener("click", async event => {
  const button = event.target.closest("[data-label]");
  if (button && !await socket.mockSign(button.dataset.label)) {
    notice.dataset.state = "warning";
    notice.textContent = "Chưa gửi được cử chỉ giả lập.";
  }
});

voiceSwitch.addEventListener("change", () => {
  if (!voiceSwitch.checked) {
    speaker.stop();
  } else if (!speaker.available()) {
    voiceSwitch.checked = false;
    notice.dataset.state = "warning";
    notice.textContent = "Thiết bị chưa có giọng tiếng Việt ngoại tuyến.";
  }
});

updateActions();
