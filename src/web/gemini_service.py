"""Gemini only enriches the current staff suggestion."""
import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import BoundedSemaphore
from time import monotonic
from urllib.request import Request, urlopen

MODEL = "gemini-3.8-flash"
TIMEOUT = 2.5
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
FIELDS = ("refined_customer_text", "staff_reply_suggestion")
_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gemini")
_capacity = BoundedSemaphore(2)


def _generate(api_key, slot_texts, deadline):
    payload = {
        "systemInstruction": {"parts": [{"text": (
            "Bạn hỗ trợ giao tiếp tại quầy F&B. Viết tiếng Việt có dấu chuẩn. "
            "refined_customer_text diễn đạt đúng ý khách. staff_reply_suggestion là lời nhân viên có thể gửi. "
            "Mỗi trường tối đa hai câu ngắn. Giữ mọi ý độc lập. Cùng nhóm tùy chỉnh, "
            "ưu tiên giá trị cuối. Hỏi giá và phương thức thanh toán là hai ý riêng. "
            "Không tự bịa giá, mật khẩu, vị trí, thời gian chờ hoặc tình trạng món."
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
