"""Module 5 — OrbitDesk CRM FastAPI backend.

- OpenAPI auto-docs at /docs, versioned routing under /api/v1/
  (the five endpoints named in the task spec are also aliased unversioned).
- RBAC via X-API-Key with four roles (api/auth.py).
- Every response carries audit metadata: timestamp, request id, actor role,
  LLM provider, processing latency; AI payloads add confidence + sources.
- On startup the synthetic dataset is bulk-ingested (validated + deduplicated)
  if the database is empty, and prompt templates are registered as CRM state.

Run:  python -m api.app        (serves http://127.0.0.1:8000, dashboard at /)
"""
from __future__ import annotations

import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Iterator

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.auth import admin_access, agent_access, read_access, resolve_role, supervisor_access
from src import config
from src.database import AuditLog, init_db, open_session, session_scope, table_counts
from src.llm import provider_info

TAGS = [
    {"name": "System"}, {"name": "Customers"}, {"name": "Tickets"},
    {"name": "AI"}, {"name": "Cohorts"}, {"name": "HEART"},
    {"name": "Spec aliases (unversioned)"},
]


# ---------------------------------------------------------------------------
# App + lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    from src.crm import ingest_dataset
    from src.agents import register_prompts_in_db
    init_db()
    with session_scope() as s:
        counts = table_counts(s)
    if counts["customers"] == 0:
        print("Empty database — bulk-ingesting synthetic dataset ...")
        ingest_dataset(verbose=True)
    register_prompts_in_db()
    print(f"OrbitDesk ready · LLM provider: {provider_info()}")
    yield
    _flush_audit_buffer()


app = FastAPI(
    title="OrbitDesk CRM API",
    version=config.API_VERSION,
    description=f"AI-integrated CRM for {config.COMPANY} — E-Cell NIT Trichy "
                "AI & Automation Task 3. Authenticate with the X-API-Key header "
                "(demo keys: ecell-admin-key / ecell-supervisor-key / ecell-agent-key / "
                "ecell-analyst-key).",
    openapi_tags=TAGS,
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Audit middleware (buffered writes so load tests aren't dominated by logging)
# ---------------------------------------------------------------------------
_audit_buffer: list[dict[str, Any]] = []
_audit_lock = threading.Lock()


def _flush_audit_buffer() -> None:
    with _audit_lock:
        rows, _audit_buffer[:] = list(_audit_buffer), []
    if not rows:
        return
    try:
        with session_scope() as s:
            s.bulk_insert_mappings(AuditLog, rows)
    except Exception:  # noqa: BLE001 — audit logging must never break requests
        pass


@app.middleware("http")
async def audit_middleware(request: Request, call_next):
    request.state.t0 = time.perf_counter()
    request.state.request_id = uuid.uuid4().hex[:12]
    request.state.actor_role = "anonymous"
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - request.state.t0) * 1000, 2)
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["X-Process-Time-MS"] = str(latency_ms)
    path = request.url.path
    if path.startswith("/api") or path in ("/customers", "/tickets/create", "/query/agent", "/cohorts/analysis"):
        with _audit_lock:
            _audit_buffer.append({
                "at": config.utcnow(), "request_id": request.state.request_id,
                "actor_role": getattr(request.state, "actor_role", "anonymous"),
                "method": request.method, "path": path,
                "status_code": response.status_code, "latency_ms": latency_ms,
            })
            need_flush = len(_audit_buffer) >= 200
        if need_flush:
            _flush_audit_buffer()
    return response


def envelope(data: Any, request: Request, **extra: Any) -> dict[str, Any]:
    """Structured JSON with verifiable audit metadata (Module 5 requirement)."""
    return {
        "data": data,
        "audit": {
            "timestamp": config.utcnow().isoformat(timespec="milliseconds") + "Z",
            "request_id": request.state.request_id,
            "actor_role": getattr(request.state, "actor_role", "anonymous"),
            "llm": provider_info(),
            "processing_latency_ms": round((time.perf_counter() - request.state.t0) * 1000, 2),
            "api_version": config.API_VERSION,
            **extra,
        },
    }


# ---------------------------------------------------------------------------
# Dependencies / error mapping
# ---------------------------------------------------------------------------
def db() -> Iterator[Session]:
    session = open_session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@app.exception_handler(KeyError)
async def not_found_handler(request: Request, exc: KeyError):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=404, content={"detail": str(exc).strip("'\"")})


@app.exception_handler(ValueError)
async def bad_request_handler(request: Request, exc: ValueError):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=400, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------
class CustomerIn(BaseModel):
    name: str
    email: str
    company: str
    industry: str
    product_tier: str = Field(pattern="^(free|starter|growth|enterprise)$")
    region: str = "IN"
    signup_channel: str = "organic"
    acquisition_date: str | None = None
    onboarding_completed: bool = False
    behavior_tags: list[str] = []
    meta: dict[str, Any] = {}


class CustomerPatch(BaseModel):
    name: str | None = None
    email: str | None = None
    company: str | None = None
    industry: str | None = None
    product_tier: str | None = None
    region: str | None = None
    onboarding_completed: bool | None = None
    engagement_score: float | None = None
    behavior_tags: list[str] | None = None
    meta: dict[str, Any] | None = None


class TicketIn(BaseModel):
    customer_id: str
    title: str
    description: str
    priority: str = Field(default="medium", pattern="^(low|medium|high|critical)$")
    category: str | None = None
    source_channel: str = "portal"
    auto_route: bool = True


class StatePatch(BaseModel):
    to_status: str
    note: str | None = None
    by_agent: str = "api-user"


class SummarizeIn(BaseModel):
    length: str = Field(default="standard", pattern="^(short|standard|detailed)$")
    tone: str = "professional"
    force_refresh: bool = False


class QueryIn(BaseModel):
    customer_id: str
    query: str
    session_id: str = "api-session"


def _customer_out(session: Session, c) -> dict[str, Any]:
    from src.crm import segment_customer
    return {
        "id": c.id, "name": c.name, "email": c.email, "company": c.company,
        "industry": c.industry, "product_tier": c.product_tier, "region": c.region,
        "signup_channel": c.signup_channel, "acquisition_date": str(c.acquisition_date),
        "onboarding_completed": c.onboarding_completed,
        "engagement_score": c.engagement_score, "behavior_tags": c.behavior_tags,
        "meta": c.meta, "segments": segment_customer(session, c),
    }


def _ticket_out(t) -> dict[str, Any]:
    return {
        "ticket_id": t.id, "customer_id": t.customer_id, "title": t.title,
        "description": t.description, "category": t.category, "priority": t.priority,
        "status": t.status, "assigned_agent": t.assigned_agent, "agent_group": t.agent_group,
        "ai_assisted": t.ai_assisted, "source_channel": t.source_channel,
        "created_at": str(t.created_at), "resolved_at": str(t.resolved_at) if t.resolved_at else None,
        "csat": t.csat, "resolution_minutes": t.resolution_minutes,
        "thread": t.thread, "lifecycle": [
            {"from": e.from_status, "to": e.to_status, "at": str(e.at), "by": e.by_agent, "note": e.note}
            for e in sorted(t.events, key=lambda e: e.at)
        ],
    }


# ---------------------------------------------------------------------------
# System endpoints
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse("/dashboard/")


@app.get("/api/v1/health", tags=["System"])
def health(request: Request, session: Session = Depends(db)):
    return envelope({"status": "ok", "llm": provider_info(), "db": table_counts(session)}, request)


@app.get("/api/v1/auth/whoami", tags=["System"])
def whoami(request: Request, role: str = Depends(resolve_role)):
    request.state.actor_role = role
    return envelope({"role": role, "permissions": {
        "read": True, "ticket_ops": role in ("agent", "supervisor", "admin"),
        "customer_management": role in ("supervisor", "admin"), "destructive": role == "admin",
    }}, request)


@app.get("/api/v1/metrics", tags=["System"])
def metrics(request: Request, session: Session = Depends(db), _: str = Depends(read_access)):
    _flush_audit_buffer()
    rows = session.query(AuditLog).order_by(AuditLog.id.desc()).limit(5000).all()
    by_path: dict[str, list[float]] = {}
    for r in rows:
        by_path.setdefault(f"{r.method} {r.path}", []).append(r.latency_ms)
    stats = {
        path: {"count": len(v), "p50_ms": round(float(np.percentile(v, 50)), 2),
               "p95_ms": round(float(np.percentile(v, 95)), 2),
               "p99_ms": round(float(np.percentile(v, 99)), 2)}
        for path, v in sorted(by_path.items())
    }
    return envelope({"windows_last_requests": len(rows), "per_endpoint": stats}, request)


@app.post("/api/v1/system/state-snapshot", tags=["System"])
def state_snapshot(request: Request, _: str = Depends(admin_access)):
    from src.database import export_state_snapshot
    snap = export_state_snapshot()
    return envelope({"snapshot_file": "models/state_snapshot.json",
                     "counts": snap["counts"]}, request)


# ---------------------------------------------------------------------------
# Customers
# ---------------------------------------------------------------------------
@app.post("/api/v1/customers", tags=["Customers"], status_code=201)
def create_customer(payload: CustomerIn, request: Request,
                    session: Session = Depends(db), _: str = Depends(supervisor_access)):
    from src.crm import CustomerService, segment_customer
    c = CustomerService.create(session, payload.model_dump())
    segments = segment_customer(session, c)
    return envelope({"id": c.id, "status": "created", "cohort_assignment": segments}, request,
                    source=f"customer:{c.id}")


@app.get("/api/v1/customers", tags=["Customers"])
def list_customers(request: Request, industry: str | None = None, tier: str | None = None,
                   limit: int = Query(50, le=200), offset: int = 0,
                   session: Session = Depends(db), _: str = Depends(read_access)):
    from src.crm import CustomerService
    rows = CustomerService.list(session, industry=industry, tier=tier, limit=limit, offset=offset)
    return envelope({"count": len(rows), "customers": [
        {"id": c.id, "name": c.name, "company": c.company, "industry": c.industry,
         "product_tier": c.product_tier, "engagement_score": c.engagement_score,
         "acquisition_date": str(c.acquisition_date)} for c in rows]}, request)


@app.get("/api/v1/customers/{customer_id}", tags=["Customers"])
def get_customer(customer_id: str, request: Request,
                 session: Session = Depends(db), _: str = Depends(read_access)):
    from src.crm import CustomerService
    c = CustomerService.get(session, customer_id)
    return envelope(_customer_out(session, c), request, source=f"customer:{customer_id}")


@app.put("/api/v1/customers/{customer_id}", tags=["Customers"])
def update_customer(customer_id: str, patch: CustomerPatch, request: Request,
                    session: Session = Depends(db), _: str = Depends(supervisor_access)):
    from src.crm import CustomerService
    c = CustomerService.update(session, customer_id,
                               {k: v for k, v in patch.model_dump().items() if v is not None})
    return envelope(_customer_out(session, c), request, source=f"customer:{customer_id}")


@app.delete("/api/v1/customers/{customer_id}", tags=["Customers"])
def delete_customer(customer_id: str, request: Request,
                    session: Session = Depends(db), _: str = Depends(admin_access)):
    from src.crm import CustomerService
    CustomerService.delete(session, customer_id)
    return envelope({"id": customer_id, "status": "deleted"}, request)


@app.get("/api/v1/customers/{customer_id}/timeline", tags=["Customers"])
def timeline(customer_id: str, request: Request, limit: int = Query(60, le=300),
             session: Session = Depends(db), _: str = Depends(read_access)):
    from src.crm import customer_timeline
    items = customer_timeline(session, customer_id, limit=limit)
    return envelope({"customer_id": customer_id, "events": items}, request,
                    source=f"customer:{customer_id}")


# ---------------------------------------------------------------------------
# Tickets
# ---------------------------------------------------------------------------
@app.post("/api/v1/tickets/create", tags=["Tickets"], status_code=201)
def create_ticket(payload: TicketIn, request: Request,
                  session: Session = Depends(db), _: str = Depends(agent_access)):
    from src.crm import TicketService
    t = TicketService.create(session, payload.model_dump())
    routed = None
    if payload.auto_route:
        session.commit()  # pipeline uses its own sessions; ticket must be visible
        from src.agents import run_ticket_pipeline
        state = run_ticket_pipeline(t.id)
        session.expire_all()
        t = TicketService.get(session, t.id)
        routed = {"outcome": state.get("outcome"), "route_confidence": state.get("route_confidence"),
                  "pipeline_log": state.get("log", [])}
    return envelope({"ticket_id": t.id, "category": t.category, "priority": t.priority,
                     "status": t.status, "assigned_agent": t.assigned_agent,
                     "agent_group": t.agent_group, "routing": routed}, request,
                    source=f"ticket:{t.id}",
                    confidence=(routed or {}).get("route_confidence"))


@app.get("/api/v1/tickets", tags=["Tickets"])
def list_tickets(request: Request, status: str | None = None, category: str | None = None,
                 customer_id: str | None = None, limit: int = Query(50, le=200), offset: int = 0,
                 session: Session = Depends(db), _: str = Depends(read_access)):
    from src.crm import TicketService
    rows = TicketService.list(session, status=status, category=category,
                              customer_id=customer_id, limit=limit, offset=offset)
    return envelope({"count": len(rows), "tickets": [
        {"ticket_id": t.id, "customer_id": t.customer_id, "title": t.title,
         "category": t.category, "priority": t.priority, "status": t.status,
         "assigned_agent": t.assigned_agent, "created_at": str(t.created_at)} for t in rows]}, request)


@app.get("/api/v1/tickets/{ticket_id}", tags=["Tickets"])
def get_ticket(ticket_id: str, request: Request,
               session: Session = Depends(db), _: str = Depends(read_access)):
    from src.crm import TicketService
    return envelope(_ticket_out(TicketService.get(session, ticket_id)), request,
                    source=f"ticket:{ticket_id}")


@app.patch("/api/v1/tickets/{ticket_id}/state", tags=["Tickets"])
def transition_ticket(ticket_id: str, patch: StatePatch, request: Request,
                      session: Session = Depends(db), _: str = Depends(agent_access)):
    from src.crm import TicketService
    t = TicketService.transition(session, ticket_id, patch.to_status,
                                 by_agent=patch.by_agent, note=patch.note)
    return envelope({"ticket_id": t.id, "status": t.status,
                     "allowed_next": config.ALLOWED_TRANSITIONS[t.status]}, request,
                    source=f"ticket:{ticket_id}")


@app.post("/api/v1/tickets/{ticket_id}/summarize", tags=["AI"])
def summarize(ticket_id: str, request: Request, payload: SummarizeIn = SummarizeIn(),
              session: Session = Depends(db), _: str = Depends(agent_access)):
    from src.agents import summarize_ticket
    out = summarize_ticket(session, ticket_id, length=payload.length, tone=payload.tone,
                           use_cache=not payload.force_refresh)
    return envelope({"summary": out["summary"], "key_issues": out["key_issues"],
                     "urgency": out["urgency"], "sentiment": out["sentiment"],
                     "resolution_path": out["resolution_path"],
                     "suggested_response": out["suggested_response"],
                     "faithfulness": out["faithfulness"], "grounded": out["grounded"],
                     "cached": out["cached"]}, request,
                    source=f"ticket:{ticket_id}", confidence=out["faithfulness"])


@app.post("/api/v1/tickets/{ticket_id}/resolve-pipeline", tags=["AI"])
def resolve_pipeline(ticket_id: str, request: Request, _: str = Depends(agent_access)):
    from src.agents import run_ticket_pipeline
    state = run_ticket_pipeline(ticket_id)
    slim = {k: v for k, v in state.items() if k not in ("context", "sources", "summary")}
    return envelope(slim, request, source=f"ticket:{ticket_id}",
                    confidence=state.get("route_confidence"))


# ---------------------------------------------------------------------------
# AI query agent
# ---------------------------------------------------------------------------
@app.post("/api/v1/query/agent", tags=["AI"])
def query_agent_endpoint(payload: QueryIn, request: Request,
                         session: Session = Depends(db), _: str = Depends(agent_access)):
    from src.agents import query_agent
    out = query_agent(session, payload.customer_id, payload.query, session_id=payload.session_id)
    return envelope({"answer": out["answer"], "source": out["source"],
                     "citations": out["citations"], "confidence": out["confidence"],
                     "grounding": out["grounding"],
                     "hallucination_blocked": out["hallucination_blocked"],
                     "agent_id": out["agent_id"]}, request,
                    source=out["source"], confidence=out["confidence"])


# ---------------------------------------------------------------------------
# Cohorts + HEART
# ---------------------------------------------------------------------------
@app.get("/api/v1/cohorts/analysis", tags=["Cohorts"])
def cohorts_analysis(request: Request, dimension: str = "acquisition", full: bool = False,
                     session: Session = Depends(db), _: str = Depends(read_access)):
    from src.cohort import CohortEngine
    from src.heart import compute_heart
    engine = CohortEngine(session)
    report = engine.full_report(dimension)
    heart = compute_heart(session)
    heart_scores = {dim: heart[dim]["score"] for dim in
                    ("happiness", "engagement", "adoption", "retention", "task_success")}
    if full:
        data = {**report, "heart_scores": heart_scores}
    else:
        data = {
            "cohort_id": f"{dimension}-cohorts",
            "dimension": dimension,
            "cohorts": report["cohorts"],
            "retention_curve": report["average_retention_curve"],
            "retention_matrix_top": dict(sorted(report["retention_matrix"].items(),
                                                key=lambda kv: -kv[1]["size"])[:8]),
            "churn_rate": report["churn"]["overall_churn_rate"],
            "churn_per_cohort": report["churn"]["per_cohort"],
            "churn_model_metrics": report["churn_model"]["test_metrics"],
            "churn_flags_top": report["churn_model"]["flagged_top20"][:10],
            "re_engagement": report["re_engagement"],
            "heart_scores": heart_scores,
        }
    return envelope(data, request, source="cohort-engine",
                    confidence=report["churn_model"]["test_metrics"]["roc_auc"])


@app.get("/api/v1/cohorts/export", tags=["Cohorts"])
def cohorts_export(request: Request, format: str = Query("json", pattern="^(json|pdf)$"),
                   session: Session = Depends(db), _: str = Depends(read_access)):
    from src.cohort import CohortEngine
    engine = CohortEngine(session)
    report = engine.full_report()
    if format == "json":
        path = engine.export_json(report)
        return FileResponse(path, media_type="application/json", filename="cohort_report.json")
    path = engine.export_pdf(report)
    return FileResponse(path, media_type="application/pdf", filename="cohort_report.pdf")


@app.get("/api/v1/heart/scores", tags=["HEART"])
def heart_scores(request: Request, session: Session = Depends(db), _: str = Depends(read_access)):
    from src.heart import compute_heart
    return envelope(compute_heart(session), request, source="heart-engine")


# ---------------------------------------------------------------------------
# Unversioned aliases for the exact endpoint paths named in the task PDF
# ---------------------------------------------------------------------------
app.add_api_route("/customers", create_customer, methods=["POST"], status_code=201,
                  tags=["Spec aliases (unversioned)"])
app.add_api_route("/tickets/create", create_ticket, methods=["POST"], status_code=201,
                  tags=["Spec aliases (unversioned)"])
app.add_api_route("/tickets/{ticket_id}/summarize", summarize, methods=["POST"],
                  tags=["Spec aliases (unversioned)"])
app.add_api_route("/query/agent", query_agent_endpoint, methods=["POST"],
                  tags=["Spec aliases (unversioned)"])
app.add_api_route("/cohorts/analysis", cohorts_analysis, methods=["GET"],
                  tags=["Spec aliases (unversioned)"])

# HEART dashboard (Module 4 frontend)
app.mount("/dashboard", StaticFiles(directory=str(config.DASHBOARD_DIR), html=True),
          name="dashboard")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="127.0.0.1", port=8000, log_level="info")
