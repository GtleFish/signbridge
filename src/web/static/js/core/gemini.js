const DEADLINE_MS = 2500;

export async function requestSuggestion(turnId, revision) {
  const controller = new AbortController();
  const deadline = performance.now() + DEADLINE_MS;
  const timer = setTimeout(() => controller.abort(), DEADLINE_MS);
  try {
    const response = await fetch("/api/gemini", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ turnId, revision }),
      signal: controller.signal,
    });
    if (!response.ok) return null;
    const suggestion = await response.json();
    if (performance.now() >= deadline || suggestion?.turnId !== turnId || suggestion.revision !== revision) {
      return null;
    }
    for (const field of ["refined_customer_text", "staff_reply_suggestion"]) {
      if (typeof suggestion[field] !== "string" || !suggestion[field].trim() ||
          suggestion[field].length > 500) return null;
    }
    return suggestion;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}
