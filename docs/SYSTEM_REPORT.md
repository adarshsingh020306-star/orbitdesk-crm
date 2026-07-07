# OrbitDesk CRM — System Report

**E-Cell NIT Trichy · AI & Automation Domain · Task 3**
Fictional operating company: *Ignitia Labs* · Product: *OrbitDesk CRM*
Repository: modular Python (`src/`, `api/`, `dashboard/`) — every module independently runnable.

All numbers in this report are computed live from the ingested dataset in this repository
(seed 42) and reproduced by `python -m src.evaluate`
(machine-readable copy: [`reports/evaluation_report.json`](../reports/evaluation_report.json)).

---

## 1. Architecture decisions

| Decision | Choice | Rationale |
|---|---|---|
| Persistence | SQLite (WAL) + SQLAlchemy 2.0 | Zero-setup portability for evaluation; WAL keeps reads unblocked under concurrent load; the full CRM state (profiles, ticket index + lifecycle events, cohort config, agent memory snapshots, prompt templates, audit logs) is serialized in one file, satisfying Module 5's state-persistence requirement. Pool sized (40+120) for the 500-concurrency latency suite. |
| API | FastAPI, versioned `/api/v1/`, Swagger at `/docs` | Task requirement; sync handlers run in FastAPI's threadpool which matches SQLite's threading model. The five task-spec endpoints are additionally aliased unversioned (`POST /customers`, …) so the PDF's exact paths work. |
| Orchestration | LangChain LCEL chains + LangGraph `StateGraph` | Task requirement. Chains: summarization, routing, reply-drafting, memory compression. The resolution pipeline is a compiled LangGraph state machine (§4.2). |
| LLM access | Provider abstraction (`src/llm.py`) behind LangChain's `BaseChatModel` | The *same* chains/graphs run on Gemini, Ollama, or a deterministic mock — provider choice is pure configuration (§2). |
| Dashboard | Static HTML + Chart.js served by the API | One origin, no build step; reads only public analytics endpoints with the read-only analyst key. |
| Analytics | numpy + scikit-learn | Transparent, auditable metric computation; logistic regression keeps churn scoring explainable (coefficients in §5.3). |

## 2. LLM selection rationale

The task offers **Option A (local Ollama/Llama-3)** or **Option B (Gemini free tier)**. We implemented
**both plus a deterministic fallback**, selected at runtime (`LLM_PROVIDER=auto|gemini|ollama|mock`):

- **Option B — `gemini-1.5-flash`** (used when `GEMINI_API_KEY` is set): best reasoning-per-rupee at
  zero cost on the developer tier, 1M-token context comfortably holds long ticket threads + memory.
- **Option A — Ollama** (used when a local server is reachable): full data privacy, no rate limits
  for bulk cohort operations.
- **`mock` — deterministic `BaseChatModel`** (default when neither is available): rule-based
  summarization/routing/answering that emits the same JSON contracts. This guarantees the live demo
  and CI never depend on network/keys, gives sub-5 ms inference for the 500-concurrency latency
  suite, and — because it subclasses `BaseChatModel` — exercises the *identical* LangChain/LangGraph
  code paths. All quality numbers in §7 state the active provider.

This design converts "which LLM?" from an architecture decision into a config flag — the justified
engineering answer for a startup that must demo anywhere and scale later.

## 3. Dataset methodology

`python -m src.datagen --customers 520 --tickets 1050 --seed 42` produced (see
[`data/DATASET_CARD.md`](../data/DATASET_CARD.md)):

| Artifact | Count | Window |
|---|---|---|
| Customer profiles | 520 | acquisitions 2025-01 → 2026-05 |
| Support tickets (7 categories) | 1,050 | full lifecycle histories |
| Interaction logs (call/chat/email) | 3,526 | 18 months (≥ 6 required) |
| Behavioural events (sessions) | 23,286 | per-customer sequences |

- **LLM-generated corpus**: ticket titles/bodies come from an LLM-authored parameterized template
  grammar (7 categories × 4–5 scenarios × seeded slot filling) — reproducible and free; with a live
  provider, `--llm` additionally rewrites descriptions through Gemini/Ollama for surface variety.
- **Behavioural realism**: each customer follows an archetype (power 28 % / steady 40 % / at-risk
  22 % / early-churn 10 %) with weekly activity decay. This produces smooth retention decay and a
  *learnable* churn signal instead of noise.
- **Metric coupling**: CSAT/NPS correlate with resolution speed and archetype, so HEART Happiness
  varies meaningfully across cohorts rather than being uniform noise.
- Ingestion on startup validates (email format, enum states, FK existence) and deduplicates
  (customer id/email, ticket id); re-ingestion is idempotent (verified: 5,096 duplicates skipped, 0 inserted).

## 4. Module 2 — LLM intelligence layer

### 4.1 Prompt design

Prompt templates are versioned files in [`models/prompts/`](../models/prompts) and registered into
the `prompt_templates` DB table at startup (persisted CRM state). Design rules common to all:

1. **Task tag** (`TASK: SUMMARIZE_TICKET` …) — makes intent explicit for any provider.
2. **Delimited sections** (`== TICKET ==`, `== CONTEXT ==`) — no instruction/data mixing.
3. **JSON-only contracts** with enumerated keys — parsed by a tolerant extractor.
4. **Grounding rules stated in the prompt** ("use ONLY facts present…", "never invent ids/amounts")
   *and* enforced post-hoc by the guard (§4.4) — instructions alone are not trusted.

| Template | Used by | Output contract |
|---|---|---|
| `summarize_ticket` | summarization chain | `summary, key_issues[], urgency, sentiment, resolution_path[], suggested_response` (+ configurable `length`/`tone`) |
| `route_ticket` | LangGraph `classify` node | `category, priority, assigned_group, confidence, rationale` |
| `agent_answer` | query agent | `answer, citations[S#], confidence` |
| `draft_reply` | LangGraph `draft` node | formatted reply (tone rules, fixed template) |
| `compress_memory` | memory layer | merged long-term summary (≤ 10 bullets) |

### 4.2 LangGraph resolution state machine

Mermaid exported from the **compiled** graph (`python -m src.agents` prints it):

```mermaid
graph TD;
    __start__([start]) --> classify;
    classify -.->|priority = critical| escalate;
    classify -.->|else| summarize;
    summarize --> retrieve_context;
    retrieve_context --> draft;
    draft --> guard;
    guard -.->|grounding ≥ 0.35 ∧ confidence ≥ 0.5| finalize;
    guard -.->|else| escalate;
    finalize --> __end__([end]);
    escalate --> __end__;
```

| Node | Behaviour (agent behaviour definition) |
|---|---|
| `classify` | Routing chain assigns category/priority/agent-group + confidence; writes assignment to the ticket; spec'd `critical` priority can never be downgraded by the router. |
| `summarize` | Summarization chain (§4.1); faithfulness score attached. |
| `retrieve_context` | Builds [S#]-tagged context: customer profile + long/short-term memory + up to 2 *resolved precedent tickets* of the same category. |
| `draft` | Reply chain drafts a customer-facing response under tone rules — marked "pending human review", never auto-sent. |
| `guard` | Hallucination guard (§4.4). Pass → `finalize`; fail → `escalate`. |
| `finalize` | Draft appended to the ticket thread, lifecycle `open → in_progress`. |
| `escalate` | Lifecycle transition to `escalated`, hand-off to Tier-2 recorded in state (`handoffs[]`), reason logged. |

Every run's final state is snapshotted to `models/agent_runs.json` (Module 5 agent-state persistence).
Escalation/hand-off transitions double as the lifecycle audit trail (`ticket_events` table).

### 4.3 Interaction memory

Two DB-backed layers per customer (survives restarts ⇒ **cross-session** by construction):

- **Short-term**: last 12 chat messages verbatim.
- **Long-term**: rolling summary; when >18 uncompressed messages accumulate, the `compress_memory`
  chain folds overflow into ≤10 stable bullets (preferences, environment, recurring issues).

`context_block()` renders profile + long-term + tickets + recent *customer* messages as `[S#]`
source lines. Two anti-echo rules we adopted after testing: **agent questions and the assistant's
own prior answers are never citable sources** (only customer-authored statements are); the
conversation tail is appended in an explicitly *non-citable* section for multi-turn continuity.
Memory snapshots export to `models/memory_snapshots.json`.

### 4.4 Hallucination handling (task "important note" requirement)

Three independent mechanisms, all measurable:

1. **Grounding score** — stemmed content-token overlap of the output against its supplied
   sources; outputs below 0.35 are rejected.
2. **Citation whitelist** — the query agent may only cite `[S#]` tags that exist in its context;
   uncited or invalid-cited answers are replaced with an explicit refusal
   ("I don't have enough grounded information…", confidence ≤ 0.3) — the user is never shown an
   ungrounded answer.
3. **Traceable key-issues** — summarizer issue labels quote the triggering source span verbatim
   (e.g. `duplicate charge ('charged twice')`), making every claim lexically auditable.

Measured on this dataset (mock provider, 40-ticket sample + 12 probe queries):
**hallucination rate 0.0 %**, **summary faithfulness 1.00**, **100 % of deliberately unanswerable
probes refused** (e.g. "What is their favourite colour?" → refusal, no citations, confidence 0.3).

## 5. Module 3 — Cohort analysis engine

### 5.1 Segmentation methodology

Primary cohort key: **acquisition month** (17 cohorts) — chosen because retention/churn are
lifecycle phenomena and acquisition-time cohorts are the standard investor view. The engine also
segments by **industry**, **product tier** and **behavioural tag** (`?dimension=` on
`/cohorts/analysis`). Rule-based customer segments (tenure, engagement, ticket frequency) are
configurable thresholds in `config.SEGMENT_RULES`, applied at read time — no re-ingestion needed
to re-segment. Cohort coverage: **100 %** of customers assigned and observable.

### 5.2 Retention curve analysis

Retention(k) = share of a cohort with ≥1 behavioural event or interaction in calendar-month
offset k, **counting only cohorts old enough to be observable at k** (no survivorship inflation).

Average curve (months 0–9): `83.3, 94.7, 86.2, 79.3, 74.1, 70.8, 65.5, 64.2, 58.8, 52.2` %.
Month 0 is a partial month (mid-month sign-ups), hence below month 1 — a known cohort-chart
artifact we report rather than smooth away. Curve smoothness (mean |2nd difference|): **5.46 pp**.
Overall churn (60-day inactivity definition): **27.3 %** · re-engagement after ≥1 dormant month:
**74.3 %** (269 customers went dormant, 200 returned).

![Retention curves](assets/retention_curves.png)

### 5.3 Churn model evaluation

**Leakage-safe design** (the subtle failure mode of naive churn models): features are computed at
an observation cutoff `data_end − 60d`; the label is "no activity in the following 60-day
window". Recency-style features therefore *predict* rather than *restate* the label.
474 customers trainable (base churn rate 30.0 %), stratified 75/25 split, standardized logistic
regression (`class_weight=balanced`).

| precision | recall | F1 | ROC-AUC | confusion (tn/fp/fn/tp) |
|---|---|---|---|---|
| 0.63 | 0.81 | 0.71 | **0.90** | 66 / 17 / 7 / 29 |

We tuned for **recall** (0.81): missing a churning customer costs more than a false save-call.
Top coefficients confirm sane signal, not leakage: `active_days_30d −1.65`, `recency_days +1.43`,
`active_days_per_week −0.78`, `tenure_days −0.56`, `onboarding_completed −0.35`.
146 customers flagged at probability ≥ 0.60; flags surface on the dashboard and in exports.

![Model quality](assets/model_quality.png)

### 5.4 Exports

`GET /api/v1/cohorts/export?format=json|pdf` → structured JSON and a stakeholder PDF
(retention chart, per-cohort churn + time-to-first-resolution, model metrics, top churn flags):
[`reports/cohort_report.json`](../reports/cohort_report.json) ·
[`reports/cohort_report.pdf`](../reports/cohort_report.pdf).
SLA attainment is additionally segmented by cohort, ticket category and agent group
(targets: critical 4 h · high 24 h · medium 72 h · low 7 d).

## 6. Module 4 — HEART framework

Signal sources and computation are explicit; scores are 0–100. Overall: **74.4**.

| Dim | Score | Signal source | Computation |
|---|---|---|---|
| **H**appiness | 70.3 | per-ticket CSAT (718 surveys, avg 3.87/5) + NPS (633 responses, NPS +7.4); broken down per cohort, channel, category, agent | `0.7·CSAT% + 0.3·(NPS+100)/2` |
| **E**ngagement | 63.3 | behavioural events + threads: avg WAU 166.5, 403 active-90d, session 9.1 min, thread depth 2.86 | mean of WAU/active-base, session vs 10-min target, depth vs 5-msg target |
| **A**doption | 65.7 | distinct feature users per CRM module (crm_core 73.8 %, ai 66.9 %, analytics 66.7 %, integrations 66.7 %, platform 61.0 %, support 49.0 %), onboarding 76.7 %, AI-assisted usage 64.6 % | mean of module %, onboarding %, AI-usage % |
| **R**etention | 88.5 | cohort activity matrix: M1 94.7 %, M3 79.3 %; churn 27.3 %; lifespan by tier 211–228 d | `0.6·M1 + 0.4·M3` |
| **T**ask success | 84.0 | lifecycle events + threads: resolution 86.0 %, FCR 80.2 %, escalations 17.0 %, SLA 86.9 % | mean of the four signals |

![HEART scores](assets/heart_scores.png)

**Commentary.** Retention (88.5) and task success (84.0) lead; engagement (63.3) lags — session
duration (9.1 min) is near target but thread depth (2.86 of 5) drags the composite, suggesting
threads resolve quickly rather than customers disengaging (consistent with FCR 80.2 %). The
sharpest business lever is the AI effect on task success: **AI-assisted tickets resolve in a
median 32.8 h vs 49.3 h human-only (1.5× faster) at an identical 86 % resolution rate** — speed
without quality loss. Happiness varies by cohort (CSAT 3.5–4.2), tracking archetype mix, which is
exactly the coupling the dataset was designed to expose.

## 7. Module 5 — API, RBAC, audit

- **RBAC** (four roles, key-based): analyst = read-only GET; agent = + ticket ops & AI endpoints;
  supervisor = + customer management; admin = + destructive ops & state snapshots. Verified by the
  smoke suite (401 missing key, 403 wrong role — 26/26 checks pass).
- **Audit metadata** on every response: `timestamp, request_id, actor_role, llm{provider,model},
  processing_latency_ms, api_version` (+ `confidence`, `source` on AI payloads). Requests are also
  buffered into an `audit_logs` table that powers `GET /api/v1/metrics`.
- **State persistence**: `POST /api/v1/system/state-snapshot` serializes counts, segment rules,
  prompt templates and memory summaries to `models/state_snapshot.json`.

## 8. Stage 6 — evaluation results

Provider under test: `mock-deterministic-v1` (§2 explains why this is the honest offline baseline;
rerun with `GEMINI_API_KEY` set to benchmark Gemini on identical prompts).

**Agent quality** — faithfulness 1.00 (all 7 categories), hallucination 0.0 %, answer relevance
0.93, unanswerable-probe refusal 100 %, summarize latency 3.3 ms mean.

**System latency** — p95 ms per endpoint at 50/200/500 *simultaneous* in-process requests
(includes queueing; SQLite + threadpool on a laptop):

| Endpoint | c=50 | c=200 | c=500 |
|---|---|---|---|
| GET /health | 462 | 1322 | 3541 |
| GET /customers | 326 | 1413 | 3000 |
| GET /tickets | 450 | 1341 | 4679 |
| GET /heart/scores (cached) | **113** | **595** | **1447** |
| POST /tickets/{id}/summarize | 205 | 1041 | 2968 |

![Latency](assets/latency.png)

**Cohort accuracy** — churn precision 0.63 / recall 0.81 / ROC-AUC 0.90; retention-curve
smoothness 5.46 pp; cohort coverage 100 %.

**Resolution** — closure 56.6 %, resolution 86.0 %, AI-assisted share 55.7 %, AI:human resolution
ratio 1.0 (at 1.5× speed), escalation 17.0 % with a declining monthly trend:

![Escalation trend](assets/escalation_trend.png)

## 9. Limitations & future work

- The mock provider is extractive: summaries are faithful by construction, so §8's 0 % hallucination
  is a *floor* check of the guard pipeline, not an LLM benchmark — swap in Gemini and rerun
  `src.evaluate` for provider benchmarking (same harness, same metrics).
- Churn labels derive from simulated behaviour; the leakage-safe protocol is the contribution, the
  absolute AUC is dataset-dependent.
- Latency was measured in-process (ASGI transport) to isolate app cost from network noise; a
  production deployment would put Postgres + a process pool behind the same interfaces.
- Precedent-ticket retrieval is keyword/category-based; a vector index (e.g. FAISS) is the natural
  next step and slots behind `retrieve_context` without touching the graph.
