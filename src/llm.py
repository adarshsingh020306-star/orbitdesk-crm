"""LLM provider abstraction for OrbitDesk CRM.

Three interchangeable backends behind LangChain's `BaseChatModel` interface:

  gemini  — Option B from the task spec (Google Gemini free developer tier)
  ollama  — Option A from the task spec (local Llama-3 via Ollama)
  mock    — deterministic, dependency-free fallback so every chain, LangGraph
            workflow and demo runs offline with zero API cost.

Because the mock implements `BaseChatModel`, the *same* LangChain chains and
LangGraph state machines execute regardless of provider — provider choice is
pure configuration (LLM_PROVIDER env var), which we justify in the report.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src import config

STOPWORDS = set("""a an the and or but if then else for to of in on at by with from is are was were be been
this that these those it its we our you your they their as not no do does did have has had can could should
would will just about into over under again more most some such only own same so than too very s t don now
please our us my me i""".split())

_URGENT_WORDS = ["urgent", "asap", "blocked", "blocking", "outage", "down", "critical",
                 "data loss", "security", "breach", "immediately", "escalate", "embarrassing"]
_NEGATIVE_WORDS = ["fail", "fails", "failed", "crash", "crashes", "freezes", "corrupt", "wrong", "missed",
                   "missing", "slow", "stuck", "refuses", "error", "duplicate", "charged twice", "hurting"]
_POSITIVE_WORDS = ["thanks", "appreciate", "great", "resolved", "worked", "fine", "quick"]

_CATEGORY_KEYWORDS = {
    "billing": ["invoice", "charge", "charged", "refund", "billing", "gst", "seat", "renewal", "price", "downgrade", "₹", "$"],
    "bug": ["bug", "crash", "freezes", "corrupt", "duplicate", "console", "err-", "nullref", "broken", "out of order", "notifications"],
    "how_to": ["how do", "how to", "is there a way", "best way", "which settings", "can the", "recommended", "?"],
    "integration": ["webhook", "api", "oauth", "connector", "sync", "slack", "zapier", "integration", "rate limit"],
    "performance": ["slow", "latency", "takes", "timeout", "load", "p95", "times out", "lags", "spiked"],
    "security": ["security", "sso", "2fa", "login", "breach", "permissions", "pii", "residency", "audit log", "suspicious"],
    "feature_request": ["feature", "would", "dark mode", "request", "add", "native", "localised", "custom fields"],
}


def tokenize(text: str) -> list[str]:
    words = (w.strip("'-") for w in re.findall(r"[a-z0-9₹$'-]+", text.lower()))
    return [w for w in words if w and w not in STOPWORDS and len(w) > 2]


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "e", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def grounding_score(answer: str, context: str) -> float:
    """Fraction of answer content-tokens present in the supplied context
    (plural/tense-insensitive via light stemming).

    This is the core hallucination signal: an answer inventing entities the
    context never mentioned scores low and gets blocked by the guard.
    """
    a = {_stem(w) for w in tokenize(answer)}
    c = {_stem(w) for w in tokenize(context)}
    if not a:
        return 0.0
    return round(len(a & c) / len(a), 3)


def parse_json_output(text: str) -> dict | None:
    """Tolerant JSON extraction from LLM output (handles code fences, prose)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0)
    try:
        out = json.loads(text)
        return out if isinstance(out, dict) else None
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Deterministic mock backend
# ---------------------------------------------------------------------------
def _section(prompt: str, name: str) -> str:
    """Extract a '== NAME ==' delimited section from a prompt."""
    m = re.search(rf"== {name} ==\n(.*?)(?:\n== [A-Z_ ]+ ==|\Z)", prompt, re.DOTALL)
    return m.group(1).strip() if m else ""


def _first_sentences(text: str, n: int = 2) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n])


def _classify_category(text: str) -> tuple[str, float]:
    low = text.lower()
    scores = {cat: sum(low.count(k) for k in kws) for cat, kws in _CATEGORY_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    total = sum(scores.values()) or 1
    conf = 0.55 + 0.4 * (scores[best] / total)
    return (best if scores[best] > 0 else "how_to"), round(min(conf, 0.95), 2)


def _detect_urgency(text: str, priority_hint: str = "") -> str:
    low = text.lower()
    hits = sum(1 for w in _URGENT_WORDS if w in low)
    if priority_hint == "critical" or hits >= 2:
        return "high"
    if priority_hint == "high" or hits == 1:
        return "medium"
    return "low"


def _detect_sentiment(text: str) -> str:
    low = text.lower()
    neg = sum(1 for w in _NEGATIVE_WORDS if w in low)
    pos = sum(1 for w in _POSITIVE_WORDS if w in low)
    return "negative" if neg > pos + 1 else ("positive" if pos > neg else "neutral")


def _key_issues(text: str) -> list[str]:
    """Issue labels that quote the triggering source span verbatim, so every
    issue is lexically traceable to the ticket (auditable grounding)."""
    issues: list[str] = []
    low = text.lower()
    for pattern, label in [
        (r"(err-\d+|timeout-\d+|auth-\d+|sync-\d+|rate-\d+|nullref-\d+|csv-\d+)", "error code"),
        (r"charged .{0,30}?twice", "duplicate charge"),
        (r"(₹[\d,]+|\$\d+)", "amount involved"),
        (r"refund[a-z]*", "refund pending"),
        (r"(sso|2fa|saml|suspicious login|permissions gap)", "security requirement"),
        (r"webhooks?[a-z ]{0,12}", "webhook delivery"),
        (r"(slow|latency|times? out|timeout|freezes|lags)", "performance degradation"),
        (r"duplicat[a-z]+", "duplicated records"),
        (r"invoice[s]?", "invoice issue"),
        (r"(onboarding|bulk_import|import)", "onboarding / data import"),
    ]:
        m = re.search(pattern, low)
        if m and len(issues) < 4:
            issues.append(f"{label} ('{m.group(0).strip()[:40]}')")
    if not issues:  # fall back to the ticket's own dominant terms
        toks = [t for t in tokenize(text) if len(t) > 3][:2] or ["request"]
        issues.append("question about " + " ".join(toks))
    return issues


_RESOLUTION_PATHS = {
    "billing": ["Verify charge history in billing console", "Issue credit note / corrected invoice", "Confirm resolution with customer"],
    "bug": ["Reproduce with customer's browser/version", "File engineering defect with console trace", "Ship fix and confirm on customer workspace"],
    "how_to": ["Share step-by-step guide for the workflow", "Link relevant documentation", "Offer a 15-min walkthrough call"],
    "integration": ["Check connector logs and OAuth scopes", "Replay failed deliveries from retry queue", "Validate field mapping with a dry run"],
    "performance": ["Pull workspace latency profile", "Check indexing / batch limits for account size", "Apply server-side mitigation and monitor"],
    "security": ["Triage with security on-call", "Share audit logs and rotate credentials", "Provide written compliance statement"],
    "feature_request": ["Log request against product roadmap", "Link ticket for closure notification", "Suggest interim workaround"],
}


def _mock_summarize(prompt: str) -> str:
    ticket = _section(prompt, "TICKET")
    priority = (re.search(r"priority:\s*(\w+)", ticket, re.I) or [None, ""])[1]
    desc_m = re.search(r"description:\s*(.*?)(?:\nthread:|\Z)", ticket, re.DOTALL | re.I)
    desc = desc_m.group(1).strip() if desc_m else ticket
    length = (re.search(r"summary length:\s*(\w+)", prompt, re.I) or [None, "standard"])[1]
    n_sent = {"short": 1, "standard": 2, "detailed": 4}.get(length, 2)
    category, _ = _classify_category(desc)
    return json.dumps({
        "summary": _first_sentences(desc, n_sent),
        "key_issues": _key_issues(desc),
        "urgency": _detect_urgency(desc, priority.lower()),
        "sentiment": _detect_sentiment(ticket),
        "resolution_path": _RESOLUTION_PATHS.get(category, _RESOLUTION_PATHS["how_to"]),
        "suggested_response": ("Thanks for the detailed report — we've reproduced the issue and routed it to the right team. "
                               "You'll get an update on this thread shortly."),
    })


def _mock_route(prompt: str) -> str:
    ticket = _section(prompt, "TICKET")
    category, conf = _classify_category(ticket)
    urgency = _detect_urgency(ticket, (re.search(r"priority:\s*(\w+)", ticket, re.I) or [None, ""])[1].lower())
    group = "Tier-2" if category in ("security", "performance", "integration") or urgency == "high" else "Tier-1"
    return json.dumps({
        "category": category,
        "priority": {"high": "high", "medium": "medium", "low": "low"}[urgency],
        "assigned_group": group,
        "confidence": conf,
        "rationale": f"keyword profile matches '{category}'; urgency '{urgency}' from language signals",
    })


def _mock_agent_answer(prompt: str) -> str:
    context = _section(prompt, "CONTEXT")
    query = _section(prompt, "QUERY") or prompt.splitlines()[-1]
    stem = lambda ws: {w.rstrip("s") for w in ws}  # noqa: E731 — plural-insensitive overlap
    q_tokens = stem(tokenize(query))
    lines = [ln.strip() for ln in context.splitlines() if ln.strip().startswith("[S")]
    scored = []
    for ln in lines:
        overlap = len(q_tokens & stem(tokenize(ln)))
        if overlap:
            scored.append((overlap, ln))
    scored.sort(key=lambda x: -x[0])
    top = scored[:3]
    if not top:
        return json.dumps({
            "answer": "I don't have enough information in this customer's records to answer that reliably. "
                      "I can escalate to a human agent or open a ticket to investigate.",
            "citations": [], "confidence": 0.3,
        })
    cites = [re.match(r"\[(S\d+)\]", ln).group(1) for _, ln in top]
    facts = "; ".join(re.sub(r"^\[S\d+\]\s*", "", ln) for _, ln in top)
    return json.dumps({
        "answer": f"Based on this customer's records: {facts}. "
                  f"(sources: {', '.join(cites)})",
        "citations": cites,
        "confidence": round(min(0.6 + 0.1 * len(top), 0.9), 2),
    })


def _mock_draft_reply(prompt: str) -> str:
    summary = _section(prompt, "SUMMARY") or "the reported issue"
    name = (re.search(r"customer name:\s*(.+)", prompt, re.I) or [None, "there"])[1].strip()
    steps = _section(prompt, "RESOLUTION PATH")
    step_lines = "\n".join(f"  {i+1}. {s.strip('- ').strip()}" for i, s in enumerate(steps.splitlines()) if s.strip())
    return (f"Hi {name.split()[0] if name != 'there' else name},\n\n"
            f"Thanks for reaching out — I've reviewed your report ({_first_sentences(summary, 1)}) "
            f"and here's how we're handling it:\n{step_lines}\n\n"
            "I'll keep this thread updated at every step. If anything changes on your side, just reply here.\n\n"
            "Best,\nOrbitDesk Support")


def _mock_compress(prompt: str) -> str:
    convo = _section(prompt, "CONVERSATION")
    existing = _section(prompt, "EXISTING SUMMARY")
    points = []
    for ln in convo.splitlines():
        ln = ln.strip()
        if ln.lower().startswith("customer:"):
            points.append("- " + _first_sentences(ln.split(":", 1)[1].strip(), 1))
    merged = (existing + "\n" if existing else "") + "\n".join(points[-6:])
    return merged.strip()[:1200]


def _route_mock(prompt: str) -> str:
    if "TASK: SUMMARIZE_TICKET" in prompt:
        return _mock_summarize(prompt)
    if "TASK: ROUTE_TICKET" in prompt:
        return _mock_route(prompt)
    if "TASK: AGENT_ANSWER" in prompt:
        return _mock_agent_answer(prompt)
    if "TASK: DRAFT_REPLY" in prompt:
        return _mock_draft_reply(prompt)
    if "TASK: COMPRESS_MEMORY" in prompt:
        return _mock_compress(prompt)
    if "TASK: REWRITE_TICKET" in prompt:
        return prompt.split("\n\n", 1)[-1]
    return _first_sentences(prompt, 1)


class MockChatModel(BaseChatModel):
    """Deterministic BaseChatModel so LangChain/LangGraph run with no API."""

    model_name: str = "mock-deterministic-v1"

    @property
    def _llm_type(self) -> str:
        return "mock-deterministic"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        prompt = "\n\n".join(str(m.content) for m in messages)
        text = _route_mock(prompt)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


# ---------------------------------------------------------------------------
# Provider selection
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def detect_provider() -> str:
    choice = config.LLM_PROVIDER
    if choice in ("gemini", "ollama", "mock"):
        return choice
    if config.GEMINI_API_KEY:
        return "gemini"
    try:  # is a local Ollama server reachable?
        import httpx
        r = httpx.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=1.5)
        if r.status_code == 200:
            return "ollama"
    except Exception:  # noqa: BLE001
        pass
    return "mock"


def provider_info() -> dict[str, str]:
    provider = detect_provider()
    model = {"gemini": config.GEMINI_MODEL, "ollama": config.OLLAMA_MODEL,
             "mock": "mock-deterministic-v1"}[provider]
    return {"provider": provider, "model": model}


def get_chat_model(temperature: float = 0.2) -> BaseChatModel:
    provider = detect_provider()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, temperature=temperature,
                                      google_api_key=config.GEMINI_API_KEY)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=config.OLLAMA_MODEL, temperature=temperature,
                          base_url=config.OLLAMA_BASE_URL)
    return MockChatModel()


if __name__ == "__main__":
    print("Active provider:", provider_info())
    m = get_chat_model()
    demo = m.invoke("TASK: SUMMARIZE_TICKET\nsummary length: short\n== TICKET ==\npriority: high\n"
                    "description: Our card was charged ₹12,500 twice this month for the Growth plan. "
                    "Please reverse the duplicate charge. ERR-4092 shows on the billing page.")
    print(demo.content)
