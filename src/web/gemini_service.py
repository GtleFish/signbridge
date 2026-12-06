"""Gemini only enriches the current staff suggestion."""
import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import BoundedSemaphore
from time import monotonic
from urllib.request import Request, urlopen

MODEL = "gemini-3.5-flash-lite"
TIMEOUT = 12.0
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
FIELDS = ("staff_reply_suggestion",)
_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gemini")
_capacity = BoundedSemaphore(2)


def http_failure(error):
    fallback = f"http_{error.code}"
    if error.code != 400:
        return fallback
    try:
        body = json.loads(error.read(16384))["error"]
        if body.get("status") == "FAILED_PRECONDITION":
            message = str(body.get("message", "")).lower()
            if "location" in message or "country" in message:
                return "gemini_location"
            return "gemini_precondition"
        if any(detail.get("reason") == "API_KEY_INVALID" for detail in body.get("details", [])):
            return "gemini_key_invalid"
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        pass
    return fallback


def _generate(api_key, slot_texts, deadline):
    payload = {
        "systemInstruction": {"parts": [{"text": (
            "Bạn đang soạn lời đáp để nhân viên quầy đồ ăn và thức uống gửi trực tiếp cho khách. "
            "Viết tiếng Việt tự nhiên, thân thiện và gọn như đang nói chuyện tại quầy. "
            "Chọn cách nói phù hợp với nội dung từng lượt, không cần mở đầu bằng lời chào hay câu xác nhận cố định. "
            "Giữ các chi tiết giúp khách biết nhân viên đã hiểu đúng, tránh lặp nguyên danh sách ký hiệu. "
            "Nếu khách hỏi giá hoặc cần thông tin chưa có, nói rõ nhân viên sẽ kiểm tra hoặc hỏi lại ngắn gọn. "
            "Không tự đặt giá, mật khẩu, vị trí, thời gian chờ, số lượng, tình trạng món hay xác nhận đã thanh toán. "
            "Chỉ trả về lời đáp gửi cho khách, tối đa hai câu ngắn. Không giải thích hay đề cập đến AI."
        )}]},
        "contents": [{"parts": [{"text": json.dumps(slot_texts, ensure_ascii=False)}]}],
        "generationConfig": {
            "thinkingConfig": {"thinkingLevel": "LOW"},
            "maxOutputTokens": 512,
            "responseMimeType": "application/json",
            "responseJsonSchema": {
                "type": "object",
                "properties": {field: {"type": "string"} for field in FIELDS},
                "required": list(FIELDS),
                "additionalProperties": False,
            },
        },
    }
    req = Request(
        URL, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
    )
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError()
    with urlopen(req, timeout=remaining) as response:
        result = json.load(response)
    candidate = result["candidates"][0]
    if candidate.get("finishReason") != "STOP":
        raise ValueError("Incomplete Gemini response")
    parts = candidate["content"]["parts"]
    output = json.loads("".join(part.get("text", "") for part in parts if not part.get("thought")))
    if not isinstance(output, dict) or set(output) != set(FIELDS):
        raise ValueError("Invalid Gemini response schema")
    if any(not isinstance(output[field], str) or not 1 <= len(output[field].strip()) <= 500
           for field in FIELDS):
        raise ValueError("Invalid Gemini response text")
    return {field: output[field].strip() for field in FIELDS}


def enhance(api_key, slot_texts, deadline):
    if not _capacity.acquire(blocking=False):
        raise TimeoutError()
    try:
        future = _workers.submit(_generate, api_key, slot_texts, deadline)
    except Exception:
        _capacity.release()
        raise
    future.add_done_callback(lambda _: _capacity.release())
    try:
        return future.result(timeout=max(0, deadline - monotonic()))
    finally:
        future.cancel()
