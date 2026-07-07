# OrbitDesk CRM — AI-integrated CRM platform

**E-Cell NIT Trichy · AI & Automation Domain · Task 3**

OrbitDesk is the operations platform of **Ignitia Labs**, a fictional startup founded by the
E-Cell heads. It manages customers, support tickets, interaction history and workflows like an
enterprise CRM — with an LLM-native layer: LangChain ticket summarization, LangGraph resolution
agents, per-customer memory, a cohort/churn analytics engine and a live Google-HEART dashboard.

- **System Report** (architecture, prompt design, methodology, evaluation): [`docs/SYSTEM_REPORT.md`](docs/SYSTEM_REPORT.md)
- **Dataset card**: [`data/DATASET_CARD.md`](data/DATASET_CARD.md)
- **Machine-readable eval**: [`reports/evaluation_report.json`](reports/evaluation_report.json)

---

## Architecture

```mermaid
flowchart LR
    subgraph data["data/ · synthetic dataset (LLM-authored)"]
        DJ[customers · tickets · interactions · events]
    end
    subgraph src["src/ · core modules"]
        CRM[crm.py<br/>Module 1 · CRUD + lifecycle + segmentation]
        AG[agents.py<br/>Module 2 · LangChain chains + LangGraph]
        MEM[memory.py<br/>Module 2 · short/long-term memory]
        CO[cohort.py<br/>Module 3 · retention + churn model]
        HE[heart.py<br/>Module 4 · HEART metrics]
        LLM[llm.py · provider abstraction<br/>Gemini / Ollama / deterministic mock]
    end
    API[api/app.py<br/>Module 5 · FastAPI + RBAC + audit]
    DB[(SQLite · WAL<br/>full CRM state)]
    DASH[dashboard/<br/>HEART dashboard]

    DJ -->|bulk ingest + validate + dedup| CRM
    CRM --> DB
    AG --> LLM
    MEM --> LLM
    AG --> MEM
    API --> CRM & AG & CO & HE
    DASH -->|/api/v1| API
    CO --> DB
    HE --> DB
```

## Quickstart

**Windows (one click):** double-click `run.bat` — creates the venv, installs dependencies,
generates the dataset if missing, starts the API and opens the dashboard.

**Manual (any OS):**

```bash
python -m venv .venv && .venv/Scripts/activate   # or source .venv/bin/activate
pip install -r requirements.txt
python -m src.datagen          # 520 customers · 1,050 tickets · 18 months of logs
python -m api.app              # http://127.0.0.1:8000  →  /dashboard  ·  /docs
```

On first start the API bulk-ingests `data/*.json` with validation + deduplication.

### LLM provider

The same LangChain chains and LangGraph graphs run on any of three interchangeable backends
(auto-detected, or forced via `LLM_PROVIDER`):

| Provider | Enable with | Notes |
|---|---|---|
| `mock` *(default)* | nothing | deterministic `BaseChatModel`; zero cost, offline, fully demoable |
| `gemini` *(Option B)* | `GEMINI_API_KEY=...` env or `.env` | `gemini-1.5-flash` free developer tier (`GEMINI_MODEL` to override) |
| `ollama` *(Option A)* | run Ollama locally | `llama3` by default (`OLLAMA_MODEL` to override) |

### Independently runnable modules

| Command | Demonstrates |
|---|---|
| `python -m src.datagen` | synthetic dataset generation (`--llm` for live-LLM rewrite pass) |
| `python -m src.crm` | CRUD, lifecycle walk `open→…→closed`, illegal-transition blocking, timeline |
| `python -m src.memory` | cross-session memory, long-term compression, [S#] context |
| `python -m src.agents` | LangGraph pipeline runs + multi-turn guarded query agent |
| `python -m src.cohort` | retention matrix, churn model, JSON + PDF export |
| `python -m src.heart` | all five HEART dimensions from live data |
| `python -m src.evaluate` | Stage-6 evaluation: quality, latency @ 50/200/500, charts |

## API (Module 5)

Swagger UI at **`/docs`**, versioned routes under **`/api/v1/`**. Authenticate with `X-API-Key`.

| Role | Demo key | Permissions |
|---|---|---|
| admin | `ecell-admin-key` | everything, incl. DELETE + state snapshots |
| supervisor | `ecell-supervisor-key` | customer management + all agent abilities |
| agent | `ecell-agent-key` | ticket ops + AI endpoints |
| analyst | `ecell-analyst-key` | **read-only** analytics |

Core endpoints (task-spec paths also work unversioned):

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/customers` | create → `{id, status, cohort_assignment}` |
| `POST /api/v1/tickets/create` | create + LangGraph auto-routing → `{ticket_id, category, assigned_agent}` |
| `POST /api/v1/tickets/{id}/summarize` | LangChain summary → `{summary, key_issues, suggested_response}` |
| `POST /api/v1/query/agent` | grounded agent → `{answer, source, confidence, agent_id}` |
| `GET /api/v1/cohorts/analysis` | `{retention_curve, churn_rate, heart_scores, …}` |
| `GET /api/v1/heart/scores` · `GET /api/v1/customers/{id}/timeline` · `PATCH /api/v1/tickets/{id}/state` · `GET /api/v1/cohorts/export?format=json\|pdf` · `GET /api/v1/metrics` | analytics + ops |

Every response is structured JSON with an `audit` block: timestamp, request id, actor role,
LLM provider, processing latency — plus confidence + source for AI outputs.

## Live-demo script

```bash
# 1 · ticket ingestion → summarization → LangGraph resolution
curl -s -X POST localhost:8000/tickets/create -H "X-API-Key: ecell-agent-key" -H "Content-Type: application/json" \
  -d '{"customer_id":"CUST-0007","title":"Webhook deliveries stuck","description":"Webhooks stopped delivering ticket.created payloads. Retry queue shows 40 stuck deliveries with SYNC-1187.","priority":"high"}'

# 2 · HEART dashboard with live cohort metrics, retention curves, churn flags
#     → open http://127.0.0.1:8000/dashboard

# 3 · /query/agent on a multi-turn customer situation (repeat with follow-ups, same session_id)
curl -s -X POST localhost:8000/query/agent -H "X-API-Key: ecell-agent-key" -H "Content-Type: application/json" \
  -d '{"customer_id":"CUST-0001","query":"Summarize this customer'\''s support history and churn risk.","session_id":"demo"}'

# 4 · cohort analysis export with metric tracing + churn scores
curl -s -o cohort_report.pdf "localhost:8000/api/v1/cohorts/export?format=pdf" -H "X-API-Key: ecell-analyst-key"
```

## Headline evaluation results (mock provider, this repo's dataset)

| Metric | Value |
|---|---|
| HEART overall | **74.4 / 100** (H 70.3 · E 63.3 · A 65.7 · R 88.5 · T 84.0) |
| Churn model (held-out) | precision 0.63 · recall 0.81 · **ROC-AUC 0.90** |
| Summary faithfulness / hallucination rate | 1.00 / **0.0 %** (unanswerable probes 100 % refused) |
| AI-assisted vs human median resolution | **32.8 h vs 49.3 h** |
| p95 latency @ 500 concurrent (in-process) | 1.4 s (HEART) – 4.7 s (ticket list) |

Full numbers, charts and methodology: [`docs/SYSTEM_REPORT.md`](docs/SYSTEM_REPORT.md).

## Repository layout

```
├── data/            synthetic dataset + DATASET_CARD.md   (crm.db is generated, gitignored)
├── notebooks/       exploratory prototyping
├── src/             crm · agents · memory · cohort · heart · llm · datagen · evaluate
├── api/             FastAPI app + RBAC
├── dashboard/       HEART dashboard (served at /dashboard)
├── models/          prompt templates · agent run snapshots · memory snapshots · state snapshot
├── reports/         cohort_report.json/.pdf · heart_scores.json · evaluation_report.json
├── docs/            SYSTEM_REPORT.md + benchmark charts
└── run.bat          one-click launcher (Windows)
```
