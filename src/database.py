"""SQLAlchemy persistence layer for OrbitDesk CRM.

All CRM state is serialized here: customer profiles, ticket index + lifecycle
events, interactions, behavioural events, per-customer chat memory, long-term
memory summaries, prompt templates and API audit logs (Module 5 requirement).
SQLite in WAL mode keeps the whole system zero-setup and portable.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any, Iterator

from sqlalchemy import (
    JSON, Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text,
    create_engine, event, func,
)
from sqlalchemy.orm import (
    DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker,
)

from src import config


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    company: Mapped[str] = mapped_column(String(160))
    industry: Mapped[str] = mapped_column(String(60), index=True)
    product_tier: Mapped[str] = mapped_column(String(30), index=True)
    region: Mapped[str] = mapped_column(String(60), default="IN")
    signup_channel: Mapped[str] = mapped_column(String(40), default="organic")
    acquisition_date: Mapped[date] = mapped_column(Date, index=True)
    onboarding_completed: Mapped[bool] = mapped_column(Boolean, default=False)
    engagement_score: Mapped[float] = mapped_column(Float, default=0.0)
    behavior_tags: Mapped[list] = mapped_column(JSON, default=list)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)  # configurable metadata fields
    created_at: Mapped[datetime] = mapped_column(DateTime, default=config.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=config.utcnow, onupdate=config.utcnow)

    tickets: Mapped[list["Ticket"]] = relationship(back_populates="customer", cascade="all, delete-orphan")


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), index=True)
    title: Mapped[str] = mapped_column(String(240))
    description: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(40), index=True)
    priority: Mapped[str] = mapped_column(String(16), index=True)
    status: Mapped[str] = mapped_column(String(20), default="open", index=True)
    assigned_agent: Mapped[str | None] = mapped_column(String(80), nullable=True)
    agent_group: Mapped[str | None] = mapped_column(String(40), nullable=True)
    ai_assisted: Mapped[bool] = mapped_column(Boolean, default=False)
    source_channel: Mapped[str] = mapped_column(String(30), default="portal")
    thread: Mapped[list] = mapped_column(JSON, default=list)          # [{role, content, at}]
    summary_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # cached AI summary
    csat: Mapped[float | None] = mapped_column(Float, nullable=True)         # 1..5
    nps_response: Mapped[int | None] = mapped_column(Integer, nullable=True)  # 0..10
    first_response_minutes: Mapped[float | None] = mapped_column(Float, nullable=True)
    resolution_minutes: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=config.utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=config.utcnow, onupdate=config.utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    customer: Mapped[Customer] = relationship(back_populates="tickets")
    events: Mapped[list["TicketEvent"]] = relationship(back_populates="ticket", cascade="all, delete-orphan")


class TicketEvent(Base):
    """Lifecycle transition audit trail for tickets."""
    __tablename__ = "ticket_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.id"), index=True)
    from_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    to_status: Mapped[str] = mapped_column(String(20))
    at: Mapped[datetime] = mapped_column(DateTime, default=config.utcnow, index=True)
    by_agent: Mapped[str] = mapped_column(String(80), default="system")
    note: Mapped[str | None] = mapped_column(Text, nullable=True)

    ticket: Mapped[Ticket] = relationship(back_populates="events")


class Interaction(Base):
    """Cross-channel interaction log (calls, chats, emails, portal visits)."""
    __tablename__ = "interactions"

    id: Mapped[str] = mapped_column(String(20), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), index=True)
    channel: Mapped[str] = mapped_column(String(20), index=True)  # call|chat|email
    at: Mapped[datetime] = mapped_column(DateTime, index=True)
    duration_minutes: Mapped[float | None] = mapped_column(Float, nullable=True)
    subject: Mapped[str] = mapped_column(String(240), default="")
    sentiment: Mapped[str] = mapped_column(String(16), default="neutral")
    related_ticket_id: Mapped[str | None] = mapped_column(String(16), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class BehaviorEvent(Base):
    """Per-customer product usage event sequence (dataset requirement)."""
    __tablename__ = "behavior_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), index=True)
    session_id: Mapped[str] = mapped_column(String(32), index=True)
    event_type: Mapped[str] = mapped_column(String(40), index=True)
    feature: Mapped[str | None] = mapped_column(String(60), nullable=True)
    at: Mapped[datetime] = mapped_column(DateTime, index=True)
    seconds: Mapped[int] = mapped_column(Integer, default=0)


class ChatMessage(Base):
    """AI-assistant chat history (short-term memory source, cross-session)."""
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), index=True)
    session_id: Mapped[str] = mapped_column(String(40), index=True)
    role: Mapped[str] = mapped_column(String(16))  # customer|assistant|agent
    content: Mapped[str] = mapped_column(Text)
    at: Mapped[datetime] = mapped_column(DateTime, default=config.utcnow, index=True)


class MemorySummary(Base):
    """Long-term compressed memory per customer (Module 2)."""
    __tablename__ = "memory_summaries"

    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), primary_key=True)
    long_term_summary: Mapped[str] = mapped_column(Text, default="")
    messages_seen: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=config.utcnow, onupdate=config.utcnow)


class PromptTemplate(Base):
    """System prompt templates persisted as CRM state (Module 5)."""
    __tablename__ = "prompt_templates"

    name: Mapped[str] = mapped_column(String(60), primary_key=True)
    description: Mapped[str] = mapped_column(String(240), default="")
    template: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=config.utcnow, onupdate=config.utcnow)


class AuditLog(Base):
    """API request audit trail powering /metrics latency reporting."""
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime, default=config.utcnow, index=True)
    request_id: Mapped[str] = mapped_column(String(40), index=True)
    actor_role: Mapped[str] = mapped_column(String(20), default="anonymous")
    method: Mapped[str] = mapped_column(String(8))
    path: Mapped[str] = mapped_column(String(200), index=True)
    status_code: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[float] = mapped_column(Float)


# ---------------------------------------------------------------------------
# Engine / session helpers
# ---------------------------------------------------------------------------
_engine = None
_SessionLocal: sessionmaker | None = None


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        config.ensure_dirs()
        # pool sized for FastAPI's threadpool under the 500-concurrency
        # latency suite; SQLite in WAL mode serves many readers happily
        _engine = create_engine(
            config.DB_URL,
            connect_args={"check_same_thread": False, "timeout": 30},
            pool_size=40, max_overflow=120, pool_timeout=60,
        )

        @event.listens_for(_engine, "connect")
        def _set_sqlite_pragma(dbapi_conn, _):  # WAL keeps reads unblocked during writes
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=30000")
            cur.close()

        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def init_db() -> None:
    Base.metadata.create_all(get_engine())


@contextmanager
def session_scope() -> Iterator[Session]:
    get_engine()
    session: Session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def open_session() -> Session:
    """Caller-managed session (FastAPI dependency uses this)."""
    get_engine()
    return _SessionLocal()


def table_counts(session: Session) -> dict[str, int]:
    return {
        "customers": session.query(func.count(Customer.id)).scalar() or 0,
        "tickets": session.query(func.count(Ticket.id)).scalar() or 0,
        "ticket_events": session.query(func.count(TicketEvent.id)).scalar() or 0,
        "interactions": session.query(func.count(Interaction.id)).scalar() or 0,
        "behavior_events": session.query(func.count(BehaviorEvent.id)).scalar() or 0,
        "chat_messages": session.query(func.count(ChatMessage.id)).scalar() or 0,
    }


def export_state_snapshot(path=None) -> dict[str, Any]:
    """Serialize a snapshot of full CRM state metadata (Module 5 requirement).

    Row data already persists in SQLite; this snapshot captures counts, cohort
    configuration, prompt templates and memory summaries for portability.
    """
    path = path or (config.MODELS_DIR / "state_snapshot.json")
    with session_scope() as s:
        snapshot = {
            "generated_at": config.utcnow().isoformat(),
            "app": config.APP_NAME,
            "counts": table_counts(s),
            "segment_rules": config.SEGMENT_RULES,
            "sla_targets_minutes": config.SLA_TARGET_MINUTES,
            "prompt_templates": {
                p.name: {"description": p.description, "template": p.template}
                for p in s.query(PromptTemplate).all()
            },
            "memory_summaries": [
                {
                    "customer_id": m.customer_id,
                    "summary": m.long_term_summary,
                    "messages_seen": m.messages_seen,
                }
                for m in s.query(MemorySummary).all()
            ],
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")
    return snapshot
