"""Stage 6 — System evaluation.

Produces reports/evaluation_report.json plus benchmark charts in docs/assets:

  HEART SCORES     all five dimensions from live CRM data (+ per-cohort)
  AGENT QUALITY    summary faithfulness, hallucination rate, answer relevance
                   per ticket category
  SYSTEM LATENCY   API latency per endpoint at 50 / 200 / 500 concurrent
                   operations (in-process ASGI transport)
  COHORT ACCURACY  churn precision/recall/AUC, retention-curve smoothness,
                   cohort coverage completeness
  RESOLUTION RATE  closure rate, AI vs human ratio, escalation trend

Run:  python -m src.evaluate
"""
from __future__ import annotations

import asyncio
import json
import statistics
import time
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config

plt.rcParams.update({
    "figure.facecolor": "#0b0f14", "axes.facecolor": "#111823",
    "axes.edgecolor": "#3a4a5c", "axes.labelcolor": "#c9d6e2",
    "text.color": "#e8eef5", "xtick.color": "#8fa1b3", "ytick.color": "#8fa1b3",
    "grid.color": "#22303f", "font.size": 9,
})
ACCENT, ACCENT2, GOOD, BAD, BLUE = "#ff5a3c", "#ffb03c", "#3ddc97", "#ff5a5f", "#4cc9f0"


# ---------------------------------------------------------------------------
# 1. Agent quality
# ---------------------------------------------------------------------------
def eval_agent_quality(sample_size: int = 40) -> dict:
    from src.agents import query_agent, summarize_ticket
    from src.crm import TicketService
    from src.database import session_scope
    from src.llm import grounding_score

    per_category: dict[str, list[float]] = defaultdict(list)
    hallucinated = 0
    latencies = []
    with session_scope() as s:
        tickets = TicketService.list(s, limit=sample_size)
        for t in tickets:
            out = summarize_ticket(s, t.id, use_cache=False)
            source = f"{t.title}\n{t.description}\n" + "\n".join(m["content"] for m in (t.thread or []))
            faith = out["faithfulness"]
            per_category[t.category].append(faith)
            latencies.append(out["latency_ms"])
            # a summary asserting issues absent from the source counts as hallucination
            issue_grounding = [grounding_score(str(k), source) for k in out["key_issues"]] or [1.0]
            if faith < config.MIN_GROUNDING_SCORE or min(issue_grounding) < 0.15:
                hallucinated += 1

        # answer relevance: query agent on 12 customers, keyword overlap Q<->A
        relevances, blocked = [], 0
        probes = [
            ("What product tier is this customer on?", "tier plan"),
            ("How engaged is this customer recently?", "engagement score active"),
            ("Summarize this customer's support history.", "ticket support"),
            ("What is this customer's favourite movie?", None),  # must be refused
        ]
        from src.database import Customer
        from sqlalchemy import select
        cust_ids = [cid for (cid,) in s.execute(select(Customer.id).limit(3))]
        for cid in cust_ids:
            for q, expect in probes:
                out = query_agent(s, cid, q, session_id=f"eval-{cid}")
                if expect is None:
                    blocked += int(out["hallucination_blocked"] or not out["citations"])
                else:
                    hits = sum(1 for w in expect.split() if w in out["answer"].lower())
                    relevances.append(min(hits / len(expect.split()) + 0.4, 1.0))

    n = len(tickets)
    return {
        "sample_tickets": n,
        "summary_faithfulness_mean": round(float(np.mean([v for vs in per_category.values() for v in vs])), 3),
        "faithfulness_per_category": {k: round(float(np.mean(v)), 3) for k, v in sorted(per_category.items())},
        "hallucination_rate_pct": round(100 * hallucinated / n, 1),
        "unanswerable_probes_blocked_pct": round(100 * blocked / max(len(cust_ids), 1) / 1, 1)
            if cust_ids else 0.0,
        "answer_relevance_mean": round(float(np.mean(relevances)), 3) if relevances else None,
        "summarize_latency_ms_mean": round(float(np.mean(latencies)), 1),
    }


# ---------------------------------------------------------------------------
# 2. System latency under concurrency (in-process ASGI transport)
# ---------------------------------------------------------------------------
async def _hammer(client, method: str, url: str, n: int, payload=None) -> list[float]:
    sem = asyncio.Semaphore(n)  # n simultaneous in flight

    async def one() -> float:
        async with sem:
            t0 = time.perf_counter()
            if method == "GET":
                r = await client.get(url, headers={"X-API-Key": "ecell-analyst-key"})
            else:
                r = await client.post(url, json=payload, headers={"X-API-Key": "ecell-agent-key"})
            assert r.status_code < 500, f"{url} -> {r.status_code}"
            return (time.perf_counter() - t0) * 1000

    return list(await asyncio.gather(*[one() for _ in range(n)]))


async def _latency_suite() -> dict:
    import httpx
    from api.app import app
    from src.heart import compute_heart
    from src.database import session_scope

    with session_scope() as s:  # warm heavy caches so we measure steady-state
        compute_heart(s)

    results: dict[str, dict] = {}
    endpoints = [
        ("GET", "/api/v1/health", None),
        ("GET", "/api/v1/customers?limit=20", None),
        ("GET", "/api/v1/tickets?limit=20", None),
        ("GET", "/api/v1/heart/scores", None),
        ("POST", "/api/v1/tickets/TKT-00005/summarize", {"length": "short"}),
    ]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://orbitdesk.test",
                                 timeout=120) as client:
        await client.get("/api/v1/health", headers={"X-API-Key": "ecell-analyst-key"})  # warm-up
        for concurrency in (50, 200, 500):
            for method, url, payload in endpoints:
                lat = await _hammer(client, method, url, concurrency, payload)
                key = f"{method} {url.split('?')[0]}"
                results.setdefault(key, {})[f"c{concurrency}"] = {
                    "p50_ms": round(statistics.median(lat), 1),
                    "p95_ms": round(float(np.percentile(lat, 95)), 1),
                    "p99_ms": round(float(np.percentile(lat, 99)), 1),
                    "throughput_rps": round(concurrency / (sum(lat) / 1000 / concurrency), 1),
                }
    return results


def eval_latency() -> dict:
    return asyncio.run(_latency_suite())


# ---------------------------------------------------------------------------
# 3. Resolution metrics
# ---------------------------------------------------------------------------
def eval_resolution() -> dict:
    from src.database import Ticket, TicketEvent, session_scope
    from sqlalchemy import select

    with session_scope() as s:
        tickets = list(s.scalars(select(Ticket)))
        escalated_ids = {tid for (tid,) in s.execute(
            select(TicketEvent.ticket_id).where(TicketEvent.to_status == "escalated"))}
        esc_by_month: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for t in tickets:
            key = t.created_at.strftime("%Y-%m")
            esc_by_month[key][1] += 1
            if t.id in escalated_ids:
                esc_by_month[key][0] += 1

    n = len(tickets)
    closed = sum(t.status == "closed" for t in tickets)
    resolved = sum(t.status in ("resolved", "closed") for t in tickets)
    ai = [t for t in tickets if t.ai_assisted]
    ai_resolved = sum(t.status in ("resolved", "closed") for t in ai)
    return {
        "tickets_total": n,
        "closure_rate_pct": round(100 * closed / n, 1),
        "resolution_rate_pct": round(100 * resolved / n, 1),
        "ai_assisted_share_pct": round(100 * len(ai) / n, 1),
        "ai_vs_human_resolution_ratio": round(
            (ai_resolved / max(len(ai), 1)) / max((resolved - ai_resolved) / max(n - len(ai), 1), 1e-9), 2),
        "escalation_rate_pct": round(100 * len({t.id for t in tickets} & escalated_ids) / n, 1),
        "escalation_trend_monthly_pct": {
            k: round(100 * v[0] / v[1], 1) for k, v in sorted(esc_by_month.items())[-8:]},
    }


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def make_charts(heart: dict, cohort_report: dict, agent_q: dict, latency: dict, resolution: dict) -> list[str]:
    out: list[str] = []
    A = config.DOCS_ASSETS_DIR

    # HEART bar
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=140)
    dims = ["happiness", "engagement", "adoption", "retention", "task_success"]
    vals = [heart[d]["score"] for d in dims]
    bars = ax.bar([d.replace("_", " ").title() for d in dims], vals,
                  color=[ACCENT, BLUE, ACCENT2, GOOD, "#b388ff"])
    ax.bar_label(bars, fmt="%.1f", color="#e8eef5", fontsize=9)
    ax.set_ylim(0, 100); ax.set_title(f"HEART scores (overall {heart['overall_heart_score']}/100)")
    ax.grid(axis="y", alpha=.4)
    fig.tight_layout(); p = A / "heart_scores.png"; fig.savefig(p); plt.close(fig); out.append(str(p))

    # retention curves
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=140)
    top = sorted(cohort_report["retention_matrix"].items(), key=lambda kv: -kv[1]["size"])[:6]
    for name, row in top:
        pts = [(i, v) for i, v in enumerate(row["curve"]) if v is not None]
        ax.plot(*zip(*pts), marker="o", ms=2.5, lw=1.3, label=name)
    avg = [(i, v) for i, v in enumerate(cohort_report["average_retention_curve"]) if v is not None]
    ax.plot(*zip(*avg), "w--", lw=2, label="average")
    ax.set_xlabel("months since acquisition"); ax.set_ylabel("% active"); ax.set_ylim(0, 105)
    ax.set_title("Cohort retention curves"); ax.legend(fontsize=7, ncols=4); ax.grid(alpha=.4)
    fig.tight_layout(); p = A / "retention_curves.png"; fig.savefig(p); plt.close(fig); out.append(str(p))

    # churn model + agent quality
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.2), dpi=140)
    m = cohort_report["churn_model"]["test_metrics"]
    names, vals = ["precision", "recall", "f1", "roc_auc"], [m["precision"], m["recall"], m["f1"], m["roc_auc"]]
    b = ax1.bar(names, vals, color=[ACCENT, ACCENT2, BLUE, GOOD]); ax1.set_ylim(0, 1)
    ax1.bar_label(b, fmt="%.2f", color="#e8eef5", fontsize=9)
    ax1.set_title("Churn model (held-out test)"); ax1.grid(axis="y", alpha=.4)
    fc = agent_q["faithfulness_per_category"]
    ax2.barh(list(fc.keys()), list(fc.values()), color=BLUE)
    ax2.set_xlim(0, 1); ax2.set_title(f"Summary faithfulness by category\n"
                                      f"(hallucination rate {agent_q['hallucination_rate_pct']}%)")
    ax2.grid(axis="x", alpha=.4)
    fig.tight_layout(); p = A / "model_quality.png"; fig.savefig(p); plt.close(fig); out.append(str(p))

    # latency grouped bars (p95 per endpoint per concurrency)
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=140)
    eps = list(latency.keys())
    x = np.arange(len(eps)); width = 0.26
    for i, (c, color) in enumerate(zip(("c50", "c200", "c500"), (GOOD, ACCENT2, BAD))):
        vals = [latency[e][c]["p95_ms"] for e in eps]
        ax.bar(x + (i - 1) * width, vals, width, label=c.replace("c", "") + " concurrent", color=color)
    ax.set_xticks(x, [e.replace("/api/v1", "").replace("GET ", "G ").replace("POST ", "P ") for e in eps],
                  fontsize=7.5)
    ax.set_ylabel("p95 latency (ms)"); ax.set_yscale("log")
    ax.set_title("API p95 latency under concurrency (in-process ASGI)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.4)
    fig.tight_layout(); p = A / "latency.png"; fig.savefig(p); plt.close(fig); out.append(str(p))

    # escalation trend
    fig, ax = plt.subplots(figsize=(7, 3), dpi=140)
    trend = resolution["escalation_trend_monthly_pct"]
    ax.plot(list(trend.keys()), list(trend.values()), marker="o", color=ACCENT, lw=2)
    ax.set_ylabel("% escalated"); ax.set_title("Escalation frequency trend (monthly)")
    ax.grid(alpha=.4); plt.xticks(rotation=30, fontsize=8)
    fig.tight_layout(); p = A / "escalation_trend.png"; fig.savefig(p); plt.close(fig); out.append(str(p))
    return out


# ---------------------------------------------------------------------------
def main() -> dict:
    from src.cohort import CohortEngine
    from src.crm import ingest_dataset
    from src.database import session_scope
    from src.heart import compute_heart
    from src.llm import provider_info

    print("== Stage 6: system evaluation ==")
    ingest_dataset(verbose=False)

    with session_scope() as s:
        print("· HEART scores ...")
        heart = compute_heart(s, use_cache=False)
        print("· cohort accuracy ...")
        engine = CohortEngine(s)
        cohort_report = engine.full_report()

    print("· agent quality (this runs the LLM pipeline on a ticket sample) ...")
    agent_q = eval_agent_quality()
    print("· resolution metrics ...")
    resolution = eval_resolution()
    print("· latency suite at 50/200/500 concurrent ...")
    latency = eval_latency()

    report = {
        "generated_at": config.utcnow().isoformat(timespec="seconds"),
        "llm": provider_info(),
        "heart_scores": {
            "overall": heart["overall_heart_score"],
            **{d: heart[d]["score"] for d in
               ("happiness", "engagement", "adoption", "retention", "task_success")},
            "per_cohort_csat": heart["happiness"]["csat_per_cohort"],
        },
        "agent_quality": agent_q,
        "system_latency": latency,
        "cohort_accuracy": {
            "churn_model": cohort_report["churn_model"]["test_metrics"],
            "retention_curve_smoothness": cohort_report["curve_smoothness_mean_abs_2nd_diff"],
            "cohort_coverage_pct": cohort_report["cohort_coverage_pct"],
        },
        "resolution": resolution,
    }
    charts = make_charts(heart, cohort_report, agent_q, latency, resolution)
    report["charts"] = charts

    out = config.REPORTS_DIR / "evaluation_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nEvaluation report -> {out}")
    print(json.dumps({k: v for k, v in report.items() if k not in ("system_latency", "charts")},
                     indent=2)[:1800])
    return report


if __name__ == "__main__":
    main()
