"""Synthetic dataset generator for OrbitDesk CRM.

Generates 500+ customer profiles, 1,000+ support tickets across 7 categories,
18 months of interaction logs and per-customer behavioural event sequences.

Generation strategy (documented in the System Report):
- The ticket/interaction corpus is LLM-authored as a parameterized template
  grammar (written by an LLM, expanded programmatically with seeded sampling)
  so the dataset is reproducible and free.
- With a live provider (`--llm` flag + GEMINI_API_KEY or Ollama), ticket
  descriptions are additionally rewritten by the LLM for extra surface
  variety before being saved.

Customers follow behavioural archetypes (power / steady / at_risk / churned)
whose activity simulation produces realistic retention decay curves and a
learnable churn signal for Module 3.

Run:  python -m src.datagen --customers 520 --tickets 1050 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import uuid
from datetime import date, datetime, timedelta

from faker import Faker

from src import config

DATA_START = date(2025, 1, 1)
DATA_END = date(2026, 6, 30)          # gives every cohort >= 1 month of history

INDUSTRIES = {
    "SaaS": 0.22, "FinTech": 0.16, "E-commerce": 0.15, "EdTech": 0.12,
    "HealthTech": 0.10, "Logistics": 0.10, "Manufacturing": 0.08, "Media": 0.07,
}
TIERS = {"free": 0.30, "starter": 0.30, "growth": 0.25, "enterprise": 0.15}
CHANNELS = {"organic": 0.35, "referral": 0.20, "outbound": 0.15, "campus_event": 0.15, "partner": 0.15}
REGIONS = {"IN-South": 0.4, "IN-North": 0.25, "IN-West": 0.2, "SEA": 0.1, "MEA": 0.05}

# Archetypes drive the activity simulation -> retention curves + churn labels.
#   sessions_per_week, monthly_decay, churn_probability_by_end
ARCHETYPES = {
    "power":   {"weight": 0.28, "spw": 1.6, "decay": 0.995, "churn_p": 0.03},
    "steady":  {"weight": 0.40, "spw": 0.9, "decay": 0.985, "churn_p": 0.12},
    "at_risk": {"weight": 0.22, "spw": 0.5, "decay": 0.94,  "churn_p": 0.55},
    "early_churn": {"weight": 0.10, "spw": 0.8, "decay": 0.90, "churn_p": 0.95},
}

FEATURES = [
    ("contacts", "crm_core"), ("pipeline_board", "crm_core"), ("ticket_inbox", "support"),
    ("ai_assistant", "ai"), ("ticket_summaries", "ai"), ("cohort_reports", "analytics"),
    ("heart_dashboard", "analytics"), ("bulk_import", "crm_core"), ("api_keys", "platform"),
    ("webhooks", "platform"), ("email_sync", "integrations"), ("slack_bridge", "integrations"),
]
EVENT_TYPES = ["login", "feature_use", "report_export", "api_call", "dashboard_view", "invite_user", "search"]

# ---------------------------------------------------------------------------
# LLM-authored ticket template grammar: {category: [(title_tmpl, body_tmpl)]}
# Slots are filled with seeded random choices for wide surface variety.
# ---------------------------------------------------------------------------
SLOTS = {
    "feature": [f for f, _ in FEATURES],
    "err": ["ERR-4092", "TIMEOUT-504", "AUTH-401", "SYNC-1187", "RATE-429", "NULLREF-77", "CSV-22"],
    "amount": ["₹4,999", "₹12,500", "₹49,000", "$129", "$540", "₹1,08,000"],
    "n": ["3", "7", "12", "40", "150", "600"],
    "browser": ["Chrome 126", "Edge 125", "Firefox 127", "Safari 17"],
    "integration": ["Slack", "Zapier", "HubSpot import", "Google Sheets", "Razorpay", "Zoho Books", "WhatsApp Business"],
    "plan": ["Starter", "Growth", "Enterprise"],
    "period": ["this month", "since last Tuesday", "for the past two weeks", "after the latest release"],
}

TICKET_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "billing": [
        ("Charged twice for {plan} plan", "Our card was charged {amount} twice {period} for the {plan} subscription. Only one invoice shows in the billing page. Please reverse the duplicate charge and confirm our renewal date."),
        ("Invoice mismatch of {amount}", "The latest invoice shows {amount} but our agreed contract pricing is lower. We were promised a campus-partner discount. Need a corrected invoice for finance approval."),
        ("GST details missing on invoice", "Invoices downloaded {period} do not carry our GSTIN and legal entity name. Accounts cannot process reimbursement without it. How do we set this permanently?"),
        ("Downgrade not reflected", "We moved from {plan} to a lower plan {period} but the portal still bills the old amount ({amount}). Seat count also looks wrong — we only have {n} active users."),
        ("Refund pending for {n} seats", "We removed {n} seats {period} and support promised a prorated refund of {amount}. Nothing has arrived yet and the billing page still shows the old seat count."),
    ],
    "bug": [
        ("Pipeline board freezes with {err}", "The pipeline_board view freezes when dragging deals between stages. Console shows {err}. Happens on {browser} {period}. Refreshing loses unsaved notes, which is hurting the team."),
        ("CSV export corrupt ({err})", "Exports from cohort_reports produce a corrupt CSV — every {n}th row is shifted by one column and the log shows {err}. Excel refuses to open the file."),
        ("Duplicate contacts after sync", "After enabling email_sync, roughly {n} contacts were duplicated with slightly different names. Merge tool crashes with {err} when we select more than {n} records."),
        ("Notifications fire {n} times", "Every ticket update sends {n} identical notifications to all members. Started {period}. The team has muted the workspace, so real escalations are being missed."),
        ("Timeline events out of order", "Customer timeline shows chats before the calls that triggered them, {period}. Sorting flag seems ignored on {browser}. Screenshot attached with {err} from console."),
    ],
    "how_to": [
        ("How to set up cohort filters?", "We want cohorts split by acquisition month and product tier for our monthly investor update. Which settings define the cohort window, and can we save the view as a template?"),
        ("Assigning tickets automatically", "Is there a way to route new tickets by category so {feature} issues land with the right group? We currently triage manually and it takes hours every day."),
        ("Best way to import {n}k legacy contacts", "We have about {n}k contacts in spreadsheets from our old tool. What is the recommended bulk_import flow that avoids duplicates and keeps acquisition dates intact?"),
        ("Enable AI summaries for the whole team", "Only admins can see ticket_summaries right now. How do we grant agents access to the ai_assistant while keeping analytics read-only for interns?"),
        ("Weekly HEART report to email", "Can the heart_dashboard send a weekly digest to founders automatically? If yes, which metrics can be included and in what format?"),
    ],
    "integration": [
        ("{integration} connector fails with {err}", "Connecting {integration} fails at the OAuth step with {err}. Token screen loops back to login. We rely on this for our daily standup workflow, so it is fairly urgent."),
        ("Webhooks not firing to our endpoint", "Webhooks configured {period} stopped delivering ticket.created payloads. Endpoint returns 200 on manual tests. Retry queue shows {n} stuck deliveries with {err}."),
        ("API rate limits too low for sync", "Our nightly sync pushes {n}k events and hits RATE-429 after a few minutes. What are the documented limits per plan, and can {plan} get a higher quota?"),
        ("{integration} field mapping wrong", "After the latest {integration} sync, company names landed in the notes field for around {n} records. Need a way to remap fields and re-run without duplicating contacts."),
    ],
    "performance": [
        ("Dashboard takes {n}s to load", "The heart_dashboard takes {n}s to render for our workspace {period}. Other pages are fine. We present this to stakeholders weekly, so the delay is embarrassing."),
        ("Search extremely slow beyond {n}k records", "Global search crawls once contacts crossed {n}k. Typing lags and results take several seconds. Is there an indexing option or a known fix?"),
        ("Bulk import of {n}k rows times out", "bulk_import times out with TIMEOUT-504 on files above {n}k rows. Splitting files works but loses the single-batch dedup. Any server-side batching planned?"),
        ("API latency spiked {period}", "Our monitoring shows p95 latency on /customers up from 180ms to over {n}00ms {period}. No changes on our side. Is there an incident or noisy-neighbour issue?"),
    ],
    "security": [
        ("Suspicious login from unknown location", "An admin account shows a login {period} from an unfamiliar location. We rotated the password. Please share audit logs for the session and confirm no API keys were created."),
        ("Need SSO before security review", "Our {plan} renewal requires SAML SSO and enforced 2FA for all seats. Which plans include it and what is the setup lead time? Security review is in {n} days."),
        ("api_keys visible to non-admins", "Members with the agent role can view live api_keys under settings. This looks like a permissions gap — expected admin-only. Please confirm and patch."),
        ("Data residency question", "Compliance asks where customer PII is stored at rest and whether backups leave the region. Need a written answer for our DPA before we can expand seats."),
    ],
    "feature_request": [
        ("Custom fields on cohort exports", "Investor reporting needs two custom fields (campus, batch) included in cohort_reports exports. Today we merge spreadsheets manually every month."),
        ("Dark mode for the portal", "Half our team works nights during fest season and asks for a proper dark theme across the portal, not just the dashboard."),
        ("WhatsApp as a support channel", "Most of our customers reply on WhatsApp, not email. Native WhatsApp Business threads inside the ticket inbox would remove our biggest workaround."),
        ("Churn flag webhook", "When a customer's churn probability crosses a threshold, fire a webhook so our success team can act the same day. Today we export CSVs weekly."),
        ("Hindi + Tamil response templates", "Our support base is bilingual. Localised response templates with tone control would cut handle time for {n}% of tickets."),
    ],
}

FIRST_NAMES_HINT = None  # Faker('en_IN') already gives locally plausible names

AGENT_REPLIES = [
    "Thanks for flagging this — I could reproduce it on our side and have raised it with the {group} team. I'll keep this thread updated.",
    "Appreciate the details. Could you confirm your workspace ID and whether this also happens for other members?",
    "We've shipped a fix to production. Please hard-refresh and let me know if the behaviour persists.",
    "I've applied the correction from our side and added a credit note where applicable. You should see it reflected within 24 hours.",
    "This is expected behaviour on the current plan, but I've logged your use-case with the product team and linked this ticket.",
]
CUSTOMER_FOLLOWUPS = [
    "Thanks — tried again after the fix and it looks fine now.",
    "Still seeing the same issue on our side, sharing a screen recording.",
    "That worked. Appreciate the quick turnaround!",
    "Any update on this? It's blocking our weekly review.",
    "Confirmed resolved from our end, you can close this.",
]


def _wchoice(rng: random.Random, table: dict[str, float]) -> str:
    return rng.choices(list(table.keys()), weights=list(table.values()), k=1)[0]


def _fill(rng: random.Random, tmpl: str) -> str:
    out = tmpl
    for slot, values in SLOTS.items():
        while "{" + slot + "}" in out:
            out = out.replace("{" + slot + "}", rng.choice(values), 1)
    return out


def _rand_dt(rng: random.Random, d0: date, d1: date) -> datetime:
    span = max((d1 - d0).days, 1)
    return datetime.combine(d0, datetime.min.time()) + timedelta(
        days=rng.randrange(span), hours=rng.randrange(8, 22), minutes=rng.randrange(60)
    )


# ---------------------------------------------------------------------------
# Customers + behavioural event simulation
# ---------------------------------------------------------------------------
def generate_customers(rng: random.Random, fake: Faker, n: int) -> list[dict]:
    customers = []
    seen_emails: set[str] = set()
    for i in range(1, n + 1):
        arch_name = rng.choices(list(ARCHETYPES), weights=[a["weight"] for a in ARCHETYPES.values()])[0]
        arch = ARCHETYPES[arch_name]
        acq = DATA_START + timedelta(days=rng.randrange((date(2026, 5, 31) - DATA_START).days))
        name = fake.name()
        email = f"{name.lower().replace(' ', '.').replace('..', '.')}{i}@{fake.free_email_domain()}"
        if email in seen_emails:
            email = f"user{i}@{fake.free_email_domain()}"
        seen_emails.add(email)

        churned = rng.random() < arch["churn_p"]
        lifespan_days = (DATA_END - acq).days
        churn_after = None
        if churned and lifespan_days > 45:
            # churn somewhere in the middle of the customer's window
            churn_after = rng.randrange(30, max(31, int(lifespan_days * 0.8)))

        customers.append({
            "id": f"CUST-{i:04d}",
            "name": name,
            "email": email,
            "company": fake.company(),
            "industry": _wchoice(rng, INDUSTRIES),
            "product_tier": _wchoice(rng, TIERS),
            "region": _wchoice(rng, REGIONS),
            "signup_channel": _wchoice(rng, CHANNELS),
            "acquisition_date": acq.isoformat(),
            "onboarding_completed": rng.random() < (0.92 if arch_name == "power" else 0.78 if arch_name == "steady" else 0.55),
            "behavior_tags": sorted(rng.sample(
                ["beta_tester", "price_sensitive", "api_first", "founder_led", "high_touch", "self_serve"],
                k=rng.randrange(1, 3))),
            "meta": {"archetype": arch_name, "team_size": rng.choice([2, 3, 5, 8, 12, 25, 60])},
            "_archetype": arch_name,
            "_churn_after_days": churn_after,
        })
    return customers


def generate_events(rng: random.Random, customers: list[dict]) -> list[dict]:
    events = []
    for c in customers:
        arch = ARCHETYPES[c["_archetype"]]
        acq = date.fromisoformat(c["acquisition_date"])
        end = DATA_END
        if c["_churn_after_days"]:
            end = min(end, acq + timedelta(days=c["_churn_after_days"]))
        week, rate = 0, arch["spw"]
        d = acq
        while d <= end:
            # weekly session count ~ decaying Poisson-ish
            n_sessions = sum(1 for _ in range(3) if rng.random() < rate / 3)
            for _ in range(n_sessions):
                sid = uuid.uuid4().hex[:12]
                at = _rand_dt(rng, d, min(d + timedelta(days=6), end))
                depth = rng.randrange(1, 5)
                for k in range(depth):
                    etype = rng.choice(EVENT_TYPES)
                    feature = rng.choice(FEATURES)[0] if etype in ("feature_use", "dashboard_view") else None
                    events.append({
                        "customer_id": c["id"], "session_id": sid,
                        "event_type": etype, "feature": feature,
                        "at": (at + timedelta(minutes=3 * k)).isoformat(sep=" ", timespec="seconds"),
                        "seconds": rng.randrange(20, 420),
                    })
            week += 1
            rate *= arch["decay"] ** 4  # monthly decay applied weekly-ish
            d += timedelta(days=7)
    return events


def _engagement_score(events_by_cust: dict[str, int], c: dict) -> float:
    """0-100 engagement proxy: activity volume vs tenure, capped."""
    n = events_by_cust.get(c["id"], 0)
    tenure_weeks = max(((DATA_END - date.fromisoformat(c["acquisition_date"])).days) / 7, 1)
    per_week = n / tenure_weeks
    return round(min(per_week / 6.0, 1.0) * 100, 1)


# ---------------------------------------------------------------------------
# Tickets + interactions
# ---------------------------------------------------------------------------
def generate_tickets(rng: random.Random, customers: list[dict], n: int) -> list[dict]:
    tickets = []
    cat_weights = {"billing": 0.18, "bug": 0.24, "how_to": 0.20, "integration": 0.13,
                   "performance": 0.10, "security": 0.06, "feature_request": 0.09}
    pri_weights = {"low": 0.3, "medium": 0.42, "high": 0.2, "critical": 0.08}
    agents_flat = [(a, g) for g, ags in config.AGENT_GROUPS.items() for a in ags]

    # active customers file more tickets
    weights = [1 + (3 if c["_archetype"] == "power" else 1.5 if c["_archetype"] == "steady" else 0.8) for c in customers]

    for i in range(1, n + 1):
        c = rng.choices(customers, weights=weights, k=1)[0]
        acq = date.fromisoformat(c["acquisition_date"])
        last_active = DATA_END if not c["_churn_after_days"] else min(DATA_END, acq + timedelta(days=c["_churn_after_days"]))
        if (last_active - acq).days < 5:
            last_active = min(acq + timedelta(days=20), DATA_END)
        created = _rand_dt(rng, acq + timedelta(days=2), last_active)

        category = _wchoice(rng, cat_weights)
        priority = _wchoice(rng, pri_weights)
        title_t, body_t = rng.choice(TICKET_TEMPLATES[category])
        title, body = _fill(rng, title_t), _fill(rng, body_t)

        agent, group = rng.choice(agents_flat)
        ai_assisted = rng.random() < 0.55

        # Lifecycle simulation. Recent tickets skew open/in_progress.
        age_days = (datetime.combine(DATA_END, datetime.min.time()) - created).days
        r = rng.random()
        if age_days < 4:
            status = "open" if r < 0.6 else "in_progress"
        elif age_days < 12:
            status = rng.choices(["in_progress", "escalated", "resolved", "closed"], weights=[0.3, 0.12, 0.38, 0.2])[0]
        else:
            status = rng.choices(["resolved", "closed", "escalated", "in_progress"], weights=[0.28, 0.6, 0.05, 0.07])[0]

        base_res = {"critical": 3.5, "high": 14, "medium": 40, "low": 90}[priority]
        res_minutes = round(rng.uniform(0.4, 2.2) * base_res * 60 * (0.75 if ai_assisted else 1.0), 1)
        first_resp = round(rng.uniform(4, 240) * (0.6 if ai_assisted else 1.0), 1)

        history, thread = [], [{"role": "customer", "content": body,
                                "at": created.isoformat(sep=" ", timespec="seconds")}]
        history.append({"to": "open", "at": created.isoformat(sep=" ", timespec="seconds"), "by": "system"})
        t = created
        escalated_flag = status == "escalated" or (status in ("resolved", "closed") and rng.random() < 0.12)

        def _advance(minutes_lo, minutes_hi):
            nonlocal t
            t = t + timedelta(minutes=rng.uniform(minutes_lo, minutes_hi))
            return t.isoformat(sep=" ", timespec="seconds")

        if status != "open":
            history.append({"to": "in_progress", "at": _advance(10, first_resp + 60), "by": agent})
            thread.append({"role": "agent", "content": _fill(rng, rng.choice(AGENT_REPLIES)).replace("{group}", group),
                           "at": t.isoformat(sep=" ", timespec="seconds")})
        if escalated_flag:
            history.append({"to": "escalated", "at": _advance(30, 600), "by": agent, "note": "handoff to Tier-2"})
            if status in ("resolved", "closed"):
                history.append({"to": "in_progress", "at": _advance(60, 1200), "by": "Tier-2"})
        if status in ("resolved", "closed"):
            for _ in range(rng.randrange(0, 3)):
                thread.append({"role": rng.choice(["customer", "agent"]),
                               "content": _fill(rng, rng.choice(CUSTOMER_FOLLOWUPS if rng.random() < 0.5 else AGENT_REPLIES)).replace("{group}", group),
                               "at": _advance(20, 900)})
            resolved_at = created + timedelta(minutes=res_minutes)
            t = max(t, resolved_at)
            history.append({"to": "resolved", "at": t.isoformat(sep=" ", timespec="seconds"), "by": agent})
        if status == "closed":
            history.append({"to": "closed", "at": _advance(600, 4000), "by": "system", "note": "auto-close after confirmation"})

        resolved = status in ("resolved", "closed")
        csat = None
        nps = None
        if resolved and rng.random() < 0.8:
            speed_bonus = 1.0 if res_minutes < base_res * 60 else -0.6
            arch_bonus = {"power": 0.5, "steady": 0.2, "at_risk": -0.5, "early_churn": -0.9}[c["_archetype"]]
            csat = max(1, min(5, round(rng.gauss(3.7 + speed_bonus * 0.5 + arch_bonus, 0.8))))
        if resolved and rng.random() < 0.7:
            base_nps = {"power": 8.6, "steady": 7.6, "at_risk": 5.8, "early_churn": 4.5}[c["_archetype"]]
            nps = max(0, min(10, round(rng.gauss(base_nps, 1.6))))

        tickets.append({
            "id": f"TKT-{i:05d}",
            "customer_id": c["id"],
            "title": title, "description": body,
            "category": category, "priority": priority, "status": status,
            "assigned_agent": agent, "agent_group": group,
            "ai_assisted": ai_assisted,
            "source_channel": rng.choice(["portal", "email", "chat", "phone"]),
            "created_at": created.isoformat(sep=" ", timespec="seconds"),
            "first_response_minutes": first_resp if status != "open" else None,
            "resolution_minutes": res_minutes if resolved else None,
            "csat": csat, "nps_response": nps,
            "thread": thread, "history": history,
        })
    return tickets


def generate_interactions(rng: random.Random, customers: list[dict], tickets: list[dict]) -> list[dict]:
    interactions = []
    by_cust: dict[str, list[dict]] = {}
    for t in tickets:
        by_cust.setdefault(t["customer_id"], []).append(t)
    idx = 1
    for c in customers:
        acq = date.fromisoformat(c["acquisition_date"])
        end = DATA_END if not c["_churn_after_days"] else min(DATA_END, acq + timedelta(days=c["_churn_after_days"]))
        n = rng.randrange(2, 6) + (6 if c["_archetype"] == "power" else 3 if c["_archetype"] == "steady" else 1)
        sentiment_bias = {"power": 0.75, "steady": 0.6, "at_risk": 0.35, "early_churn": 0.25}[c["_archetype"]]
        for _ in range(n):
            channel = rng.choices(["chat", "email", "call"], weights=[0.45, 0.35, 0.2])[0]
            at = _rand_dt(rng, acq, max(end, acq + timedelta(days=3)))
            related = None
            if c["id"] in by_cust and rng.random() < 0.4:
                related = rng.choice(by_cust[c["id"]])["id"]
            interactions.append({
                "id": f"INT-{idx:05d}",
                "customer_id": c["id"], "channel": channel,
                "at": at.isoformat(sep=" ", timespec="seconds"),
                "duration_minutes": round(rng.uniform(2, 35), 1) if channel == "call" else round(rng.uniform(1, 12), 1),
                "subject": rng.choice([
                    "Onboarding walkthrough", "Renewal discussion", "Usage review",
                    "Follow-up on ticket", "Feature demo request", "Billing clarification",
                    "Quarterly check-in", "Escalation call",
                ]),
                "sentiment": "positive" if rng.random() < sentiment_bias else ("neutral" if rng.random() < 0.6 else "negative"),
                "related_ticket_id": related,
                "notes": None,
            })
            idx += 1
    return interactions


# ---------------------------------------------------------------------------
# Optional live-LLM rewrite pass (Gemini / Ollama) for extra text variety
# ---------------------------------------------------------------------------
def llm_rewrite_pass(tickets: list[dict], limit: int = 60) -> int:
    from src.llm import get_chat_model, provider_info
    info = provider_info()
    if info["provider"] == "mock":
        print("LLM rewrite skipped: no live provider configured (mock active).")
        return 0
    model = get_chat_model(temperature=0.7)
    done = 0
    for t in tickets[:limit]:
        prompt = ("TASK: REWRITE_TICKET\nRewrite this support ticket description in a natural, specific "
                  "customer voice. Keep all facts, error codes and amounts. 60-110 words.\n\n" + t["description"])
        try:
            t["description"] = model.invoke(prompt).content.strip()
            t["thread"][0]["content"] = t["description"]
            done += 1
        except Exception as e:  # noqa: BLE001 — best-effort enrichment only
            print(f"rewrite stopped at {done}: {e}")
            break
    return done


def write_dataset_card(counts: dict, seed: int, llm_rewritten: int) -> None:
    card = f"""# Synthetic Dataset Card — OrbitDesk CRM

Generated: {config.utcnow().isoformat()}Z · seed={seed}

| Artifact | Count | File |
|---|---|---|
| Customer profiles | {counts['customers']} | customers.json |
| Support tickets | {counts['tickets']} | tickets.json |
| Interaction logs | {counts['interactions']} | interactions.json |
| Behavioural events | {counts['events']} | events.json |

Window: {DATA_START} → {DATA_END} (18 months; task requires ≥ 6).

## Methodology
- Corpus authored by an LLM as a parameterized template grammar
  (7 ticket categories × 4-5 scenario templates × seeded slot filling),
  expanded programmatically for reproducibility at zero API cost.
- `python -m src.datagen --llm` additionally rewrites ticket descriptions
  through the configured live provider (Gemini / Ollama) for surface variety.
  LLM-rewritten descriptions in this build: {llm_rewritten}.
- Customer behaviour simulated from four archetypes (power / steady /
  at_risk / early_churn) with weekly activity decay, producing realistic
  retention curves and a learnable churn signal.
- CSAT and NPS correlate with resolution speed and archetype, so HEART
  Happiness varies meaningfully across cohorts.
"""
    (config.DATA_DIR / "DATASET_CARD.md").write_text(card, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the OrbitDesk synthetic dataset")
    parser.add_argument("--customers", type=int, default=520)
    parser.add_argument("--tickets", type=int, default=1050)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm", action="store_true", help="rewrite a sample of tickets via the live LLM provider")
    args = parser.parse_args()

    config.ensure_dirs()
    rng = random.Random(args.seed)
    fake = Faker("en_IN")
    fake.seed_instance(args.seed)

    print(f"Generating {args.customers} customers ...")
    customers = generate_customers(rng, fake, args.customers)
    print("Simulating behavioural event sequences ...")
    events = generate_events(rng, customers)
    ev_counts: dict[str, int] = {}
    for e in events:
        ev_counts[e["customer_id"]] = ev_counts.get(e["customer_id"], 0) + 1
    for c in customers:
        c["engagement_score"] = _engagement_score(ev_counts, c)
    print(f"Generating {args.tickets} tickets ...")
    tickets = generate_tickets(rng, customers, args.tickets)
    print("Generating interaction logs ...")
    interactions = generate_interactions(rng, customers, tickets)

    llm_rewritten = llm_rewrite_pass(tickets) if args.llm else 0

    for c in customers:  # strip simulation-only fields before saving
        c.pop("_archetype", None)
        c.pop("_churn_after_days", None)

    (config.DATA_DIR / "customers.json").write_text(json.dumps(customers, indent=1), encoding="utf-8")
    (config.DATA_DIR / "tickets.json").write_text(json.dumps(tickets, indent=1), encoding="utf-8")
    (config.DATA_DIR / "interactions.json").write_text(json.dumps(interactions, separators=(",", ":")), encoding="utf-8")
    (config.DATA_DIR / "events.json").write_text(json.dumps(events, separators=(",", ":")), encoding="utf-8")

    counts = {"customers": len(customers), "tickets": len(tickets),
              "interactions": len(interactions), "events": len(events)}
    write_dataset_card(counts, args.seed, llm_rewritten)
    print("Dataset written to data/:", counts)


if __name__ == "__main__":
    main()
