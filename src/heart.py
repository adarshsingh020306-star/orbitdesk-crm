"""Module 4 — Google HEART framework computation.

Every dimension is computed live from CRM data with an explicit signal source
and methodology (mirrored in the System Report):

  H Happiness    CSAT per cohort & channel; NPS per ticket category & agent.
  E Engagement   Weekly active customers, ticket open rate, thread depth,
                 average portal session duration.
  A Adoption     Feature adoption per CRM module, onboarding completion,
                 % customers using AI-assisted interactions.
  R Retention    Monthly retention curves, cohort survival, churn flags,
                 average customer lifespan by segment.
  T Task success Resolution rate, AI vs human comparison, escalation
                 frequency, first-contact resolution.

Run standalone:  python -m src.heart
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from src import config
from src.cohort import CohortEngine, _month_key
from src.database import BehaviorEvent, ChatMessage, Customer, Interaction, Ticket, session_scope

_cache: dict[str, Any] = {}
CACHE_TTL_SECONDS = 120


def _week_key(d: date) -> str:
    iso = d.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def compute_heart(session: Session, use_cache: bool = True) -> dict[str, Any]:
    if use_cache and _cache.get("at", 0) > time.time() - CACHE_TTL_SECONDS:
        return _cache["value"]

    engine = CohortEngine(session)
    customers, tickets = engine.customers, engine.tickets
    data_end = engine.data_end

    # ---------------- H — Happiness ----------------
    csats = [t.csat for t in tickets if t.csat is not None]
    avg_csat = float(np.mean(csats)) if csats else 0.0

    csat_by_cohort = defaultdict(list)
    csat_by_channel = defaultdict(list)
    for t in tickets:
        if t.csat is None:
            continue
        c = engine.by_id.get(t.customer_id)
        if c:
            csat_by_cohort[_month_key(c.acquisition_date)].append(t.csat)
        csat_by_channel[t.source_channel].append(t.csat)

    def _nps(values: list[int]) -> float | None:
        if not values:
            return None
        promoters = sum(1 for v in values if v >= 9)
        detractors = sum(1 for v in values if v <= 6)
        return round(100 * (promoters - detractors) / len(values), 1)

    nps_all = [t.nps_response for t in tickets if t.nps_response is not None]
    nps_by_category = defaultdict(list)
    nps_by_agent = defaultdict(list)
    for t in tickets:
        if t.nps_response is None:
            continue
        nps_by_category[t.category].append(t.nps_response)
        if t.assigned_agent:
            nps_by_agent[t.assigned_agent].append(t.nps_response)

    nps_overall = _nps(nps_all) or 0.0
    happiness_score = round(0.7 * (avg_csat / 5 * 100) + 0.3 * ((nps_overall + 100) / 2), 1)

    happiness = {
        "score": happiness_score,
        "methodology": "0.7 × CSAT% (avg CSAT/5) + 0.3 × normalized NPS ((NPS+100)/2). "
                       "Signals: per-ticket CSAT surveys (1-5) and NPS responses (0-10).",
        "signals": {
            "avg_csat": round(avg_csat, 2), "csat_responses": len(csats),
            "nps_overall": nps_overall, "nps_responses": len(nps_all),
        },
        "csat_per_cohort": {k: round(float(np.mean(v)), 2) for k, v in sorted(csat_by_cohort.items())},
        "csat_per_channel": {k: round(float(np.mean(v)), 2) for k, v in sorted(csat_by_channel.items())},
        "nps_per_category": {k: _nps(v) for k, v in sorted(nps_by_category.items())},
        "nps_per_agent": {k: _nps(v) for k, v in sorted(nps_by_agent.items())},
    }

    # ---------------- E — Engagement ----------------
    weekly_active: dict[str, set[str]] = defaultdict(set)
    for cid, days in engine.activity_days.items():
        for d in days:
            weekly_active[_week_key(d)].add(cid)
    weeks_sorted = sorted(weekly_active)[-12:]
    wau_series = {w: len(weekly_active[w]) for w in weeks_sorted}
    avg_wau = float(np.mean(list(wau_series.values()))) if wau_series else 0.0

    active_90d = sum(1 for c in customers
                     if engine.last_activity(c.id) and (data_end - engine.last_activity(c.id)).days <= 90)

    tickets_90d = sum(1 for t in tickets if (data_end - t.created_at.date()).days <= 90)
    open_rate = tickets_90d / max(active_90d, 1)  # tickets per active customer / 90d

    thread_depths = [len(t.thread or []) for t in tickets]
    avg_depth = float(np.mean(thread_depths)) if thread_depths else 0.0

    sess_secs: dict[str, int] = defaultdict(int)
    for sid, secs in session.execute(select(BehaviorEvent.session_id, BehaviorEvent.seconds)):
        sess_secs[sid] += secs
    avg_session_min = float(np.mean(list(sess_secs.values()))) / 60 if sess_secs else 0.0

    engagement_score = round(float(np.mean([
        min(avg_wau / max(active_90d, 1), 1.0) * 100,
        min(avg_session_min / 10.0, 1.0) * 100,
        min(avg_depth / 5.0, 1.0) * 100,
    ])), 1)
    engagement = {
        "score": engagement_score,
        "methodology": "Mean of: avg WAU / 90d-active base, avg portal session minutes vs 10-min target, "
                       "avg ticket thread depth vs 5-message target. Signals: behavioural events, "
                       "session durations, ticket threads.",
        "signals": {
            "avg_weekly_active": round(avg_wau, 1), "active_customers_90d": active_90d,
            "tickets_per_active_customer_90d": round(open_rate, 2),
            "avg_thread_depth": round(avg_depth, 2),
            "avg_session_minutes": round(avg_session_min, 1),
        },
        "wau_trend": wau_series,
    }

    # ---------------- A — Adoption ----------------
    from src.datagen import FEATURES
    module_users: dict[str, set[str]] = defaultdict(set)
    feature_module = dict(FEATURES)
    for cid, feature in session.execute(
            select(BehaviorEvent.customer_id, BehaviorEvent.feature)
            .where(BehaviorEvent.feature.is_not(None)).distinct()):
        module_users[feature_module.get(feature, "other")].add(cid)
    n_cust = len(customers)
    module_adoption = {m: round(100 * len(u) / n_cust, 1) for m, u in sorted(module_users.items())}

    onboarding_pct = round(100 * sum(c.onboarding_completed for c in customers) / n_cust, 1)

    ai_ticket_customers = {t.customer_id for t in tickets if t.ai_assisted}
    ai_chat_customers = {cid for (cid,) in session.execute(select(ChatMessage.customer_id).distinct())}
    ai_adoption_pct = round(100 * len(ai_ticket_customers | ai_chat_customers) / n_cust, 1)

    adoption_score = round(float(np.mean(
        list(module_adoption.values()) + [onboarding_pct, ai_adoption_pct])), 1)
    adoption = {
        "score": adoption_score,
        "methodology": "Mean of per-module feature adoption %, onboarding completion %, and "
                       "% of customers touched by AI-assisted interactions (AI tickets or AI chat).",
        "signals": {
            "module_adoption_pct": module_adoption,
            "onboarding_completion_pct": onboarding_pct,
            "ai_assisted_customers_pct": ai_adoption_pct,
        },
    }

    # ---------------- R — Retention ----------------
    matrix = engine.retention_matrix()
    avg_curve = engine.average_curve(matrix)
    churn = engine.churn_summary()

    lifespans_by_tier = defaultdict(list)
    for c in customers:
        last = engine.last_activity(c.id)
        if last:
            lifespans_by_tier[c.product_tier].append((last - c.acquisition_date).days)
    lifespan_by_segment = {k: round(float(np.mean(v)), 0) for k, v in sorted(lifespans_by_tier.items())}

    m1 = avg_curve[1] if len(avg_curve) > 1 and avg_curve[1] is not None else 0
    m3 = avg_curve[3] if len(avg_curve) > 3 and avg_curve[3] is not None else 0
    retention_score = round(0.6 * m1 + 0.4 * m3, 1)
    retention = {
        "score": retention_score,
        "methodology": "0.6 × month-1 + 0.4 × month-3 average cohort retention. Signals: monthly "
                       "activity per acquisition cohort; churn = 60d inactivity; flags from the "
                       "logistic churn model (see /cohorts/analysis).",
        "signals": {
            "month1_retention_pct": m1, "month3_retention_pct": m3,
            "overall_churn_rate_pct": churn["overall_churn_rate"],
            "avg_lifespan_days_by_tier": lifespan_by_segment,
        },
        "average_retention_curve": avg_curve,
        "cohort_survival": {k: v["curve"] for k, v in
                            sorted(matrix.items(), key=lambda kv: -kv[1]["size"])[:6]},
    }

    # ---------------- T — Task success ----------------
    n_tickets = len(tickets)
    resolved = [t for t in tickets if t.status in ("resolved", "closed")]
    resolution_rate = round(100 * len(resolved) / n_tickets, 1) if n_tickets else 0.0
    escalation_rate = round(100 * len({t.id for t in tickets} & engine.escalated_ids) / n_tickets, 1)

    def _fcr(t: Ticket) -> bool:
        agent_msgs = sum(1 for m in (t.thread or []) if m["role"] == "agent")
        return agent_msgs <= 2 and t.id not in engine.escalated_ids

    fcr_rate = round(100 * sum(_fcr(t) for t in resolved) / max(len(resolved), 1), 1)

    ai_res = [t.resolution_minutes for t in resolved if t.ai_assisted and t.resolution_minutes]
    hu_res = [t.resolution_minutes for t in resolved if not t.ai_assisted and t.resolution_minutes]
    ai_tickets = [t for t in tickets if t.ai_assisted]
    hu_tickets = [t for t in tickets if not t.ai_assisted]
    ai_vs_human = {
        "ai_assisted_tickets": len(ai_tickets),
        "human_only_tickets": len(hu_tickets),
        "ai_resolution_rate_pct": round(100 * sum(t.status in ("resolved", "closed") for t in ai_tickets)
                                        / max(len(ai_tickets), 1), 1),
        "human_resolution_rate_pct": round(100 * sum(t.status in ("resolved", "closed") for t in hu_tickets)
                                           / max(len(hu_tickets), 1), 1),
        "ai_median_resolution_hours": round(float(np.median(ai_res)) / 60, 1) if ai_res else None,
        "human_median_resolution_hours": round(float(np.median(hu_res)) / 60, 1) if hu_res else None,
    }

    sla = engine.resolution_metrics()
    sla_overall = round(float(np.mean([v["sla_attainment_pct"]
                                       for v in sla["by_category"].values()])), 1)

    task_score = round(float(np.mean([resolution_rate, fcr_rate, 100 - escalation_rate, sla_overall])), 1)
    task_success = {
        "score": task_score,
        "methodology": "Mean of resolution rate, first-contact-resolution rate, (100 − escalation rate) "
                       "and mean SLA attainment. Signals: ticket lifecycle events and threads.",
        "signals": {
            "resolution_rate_pct": resolution_rate,
            "first_contact_resolution_pct": fcr_rate,
            "escalation_rate_pct": escalation_rate,
            "sla_attainment_mean_pct": sla_overall,
        },
        "ai_vs_human": ai_vs_human,
    }

    # ---------------- weekly resolution trend for the dashboard ----------------
    weekly_created: dict[str, int] = defaultdict(int)
    weekly_resolved: dict[str, int] = defaultdict(int)
    for t in tickets:
        weekly_created[_week_key(t.created_at.date())] += 1
        if t.resolved_at:
            weekly_resolved[_week_key(t.resolved_at.date())] += 1
    trend_weeks = sorted(set(weekly_created) | set(weekly_resolved))[-12:]

    result = {
        "generated_at": config.utcnow().isoformat(timespec="seconds"),
        "data_window_end": data_end.isoformat(),
        "overall_heart_score": round(float(np.mean([
            happiness_score, engagement_score, adoption_score, retention_score, task_score])), 1),
        "happiness": happiness,
        "engagement": engagement,
        "adoption": adoption,
        "retention": retention,
        "task_success": task_success,
        "ticket_trend": {w: {"created": weekly_created.get(w, 0),
                             "resolved": weekly_resolved.get(w, 0)} for w in trend_weeks},
    }
    _cache.update(at=time.time(), value=result)
    return result


def clear_cache() -> None:
    _cache.clear()


if __name__ == "__main__":
    from src.crm import ingest_dataset
    print("== Module 4: HEART framework ==")
    ingest_dataset(verbose=False)
    with session_scope() as s:
        heart = compute_heart(s, use_cache=False)
    print(f"Overall HEART score: {heart['overall_heart_score']}")
    for dim in ("happiness", "engagement", "adoption", "retention", "task_success"):
        d = heart[dim]
        print(f"  {dim:<12} {d['score']:>6}  | {json.dumps(d['signals'])[:110]}")
    out = config.REPORTS_DIR / "heart_scores.json"
    out.write_text(json.dumps(heart, indent=2), encoding="utf-8")
    print("saved ->", out)
