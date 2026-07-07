"""Central configuration for OrbitDesk CRM.

Every tunable used across modules lives here so behaviour is configurable
without touching business logic (segmentation rules, churn windows, RBAC keys,
LLM provider selection).
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

# Windows consoles default to cp1252; our data/output is UTF-8 (₹, →, …).
for _stream in (sys.stdout, sys.stderr):
    if _stream and _stream.encoding and _stream.encoding.lower() not in ("utf-8", "utf8"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
PROMPTS_DIR = MODELS_DIR / "prompts"
REPORTS_DIR = BASE_DIR / "reports"
DOCS_ASSETS_DIR = BASE_DIR / "docs" / "assets"
DASHBOARD_DIR = BASE_DIR / "dashboard"

DB_PATH = DATA_DIR / "crm.db"
DB_URL = f"sqlite:///{DB_PATH}"

APP_NAME = "OrbitDesk CRM"
COMPANY = "Ignitia Labs (fictional E-Cell venture)"
API_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# LLM provider selection
#   LLM_PROVIDER = auto | gemini | ollama | mock
#   auto: Gemini if a key is present, else Ollama if reachable, else mock.
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

# ---------------------------------------------------------------------------
# RBAC: four distinct roles. Keys are demo credentials, overridable via env.
# ---------------------------------------------------------------------------
API_KEYS: dict[str, str] = {
    os.getenv("ORBITDESK_ADMIN_KEY", "ecell-admin-key"): "admin",
    os.getenv("ORBITDESK_SUPERVISOR_KEY", "ecell-supervisor-key"): "supervisor",
    os.getenv("ORBITDESK_AGENT_KEY", "ecell-agent-key"): "agent",
    os.getenv("ORBITDESK_ANALYST_KEY", "ecell-analyst-key"): "analyst",
}

# ---------------------------------------------------------------------------
# Ticket lifecycle state machine
# ---------------------------------------------------------------------------
TICKET_STATES = ["open", "in_progress", "escalated", "resolved", "closed"]
ALLOWED_TRANSITIONS: dict[str, list[str]] = {
    "open": ["in_progress", "escalated", "closed"],
    "in_progress": ["escalated", "resolved", "open"],
    "escalated": ["in_progress", "resolved"],
    "resolved": ["closed", "open"],  # open = customer reopened
    "closed": [],
}

TICKET_CATEGORIES = [
    "billing", "bug", "how_to", "integration",
    "performance", "security", "feature_request",
]
TICKET_PRIORITIES = ["low", "medium", "high", "critical"]

# SLA targets (minutes to resolution) per priority, used for SLA attainment.
SLA_TARGET_MINUTES = {
    "critical": 4 * 60,
    "high": 24 * 60,
    "medium": 72 * 60,
    "low": 7 * 24 * 60,
}

AGENT_GROUPS = {
    "Tier-1": ["Priya Raman", "Karthik Iyer", "Meera Nair"],
    "Tier-2": ["Aditya Menon", "Sneha Kulkarni", "Rahul Verma"],
    "Success": ["Divya Srinivasan", "Arjun Pillai"],
}

# ---------------------------------------------------------------------------
# Segmentation rules (Module 1) — configurable rule logic
# ---------------------------------------------------------------------------
SEGMENT_RULES = {
    "tenure_days": {"new": (0, 90), "growing": (90, 365), "established": (365, 10_000)},
    "engagement_score": {"low": (0, 35), "medium": (35, 70), "high": (70, 101)},
    "tickets_per_90d": {"quiet": (0, 1), "normal": (1, 4), "frequent": (4, 1_000)},
}

# ---------------------------------------------------------------------------
# Cohort / churn parameters (Module 3)
# ---------------------------------------------------------------------------
CHURN_INACTIVITY_DAYS = 60      # no events/interactions for 60d => churned label
REENGAGEMENT_GAP_DAYS = 30      # dormant >=30d then active again => re-engaged
CHURN_FLAG_THRESHOLD = 0.60     # churn probability above which we flag

# ---------------------------------------------------------------------------
# Memory (Module 2)
# ---------------------------------------------------------------------------
SHORT_TERM_WINDOW = 12          # messages kept verbatim per customer
COMPRESS_AFTER_MESSAGES = 18    # compress into long-term summary beyond this

# Hallucination guard
MIN_GROUNDING_SCORE = 0.35      # token-overlap of answer vs supplied context
MIN_CONFIDENCE = 0.55


def utcnow() -> datetime:
    """Naive UTC timestamp used consistently across the system."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def ensure_dirs() -> None:
    for d in (DATA_DIR, PROMPTS_DIR, REPORTS_DIR, DOCS_ASSETS_DIR):
        d.mkdir(parents=True, exist_ok=True)
