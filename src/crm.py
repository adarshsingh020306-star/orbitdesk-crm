"""Module 1 — Customer & Ticket Management.

Full CRUD, ticket lifecycle state management with validated transitions,
configurable rule-based segmentation, cross-channel per-customer timelines,
and bulk ingestion of the synthetic dataset with validation + deduplication.

Run standalone demo:  python -m src.crm
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src import config
from src.database import (
    BehaviorEvent, ChatMessage, Customer, Interaction, Ticket, TicketEvent,
    init_db, session_scope, table_counts,
)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _parse_dt(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value)


def _parse_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


# ---------------------------------------------------------------------------
# Segmentation (configurable rule logic from config.SEGMENT_RULES)
# ---------------------------------------------------------------------------
def _bucket(value: float, rules: dict[str, tuple[float, float]]) -> str:
    for name, (lo, hi) in rules.items():
        if lo <= value < hi:
            return name
    return list(rules)[-1]


def segment_customer(session: Session, customer: Customer, reference: datetime | None = None) -> dict[str, Any]:
    ref = reference or config.utcnow()
    tenure_days = (ref.date() - customer.acquisition_date).days
    tickets_90d = session.scalar(
        select(func.count(Ticket.id)).where(
            Ticket.customer_id == customer.id,
            Ticket.created_at >= ref - timedelta(days=90),
        )
    ) or 0
    rules = config.SEGMENT_RULES
    return {
        "cohort": customer.acquisition_date.strftime("%Y-%m"),
        "industry": customer.industry,
        "product_tier": customer.product_tier,
        "tenure_segment": _bucket(tenure_days, rules["tenure_days"]),
        "engagement_segment": _bucket(customer.engagement_score, rules["engagement_score"]),
        "ticket_frequency_segment": _bucket(tickets_90d, rules["tickets_per_90d"]),
        "behavior_tags": customer.behavior_tags or [],
    }


# ---------------------------------------------------------------------------
# Customer CRUD
# ---------------------------------------------------------------------------
class CustomerService:
    @staticmethod
    def next_id(session: Session) -> str:
        last = session.scalar(select(Customer.id).order_by(Customer.id.desc()).limit(1))
        n = int(last.split("-")[1]) + 1 if last else 1
        return f"CUST-{n:04d}"

    @staticmethod
    def create(session: Session, data: dict[str, Any]) -> Customer:
        required = ["name", "email", "company", "industry", "product_tier"]
        missing = [f for f in required if not data.get(f)]
        if missing:
            raise ValueError(f"missing required fields: {missing}")
        if not EMAIL_RE.match(data["email"]):
            raise ValueError(f"invalid email: {data['email']}")
        if session.scalar(select(Customer).where(Customer.email == data["email"])):
            raise ValueError(f"duplicate email: {data['email']}")

        customer = Customer(
            id=data.get("id") or CustomerService.next_id(session),
            name=data["name"], email=data["email"], company=data["company"],
            industry=data["industry"], product_tier=data["product_tier"],
            region=data.get("region", "IN"), signup_channel=data.get("signup_channel", "organic"),
            acquisition_date=_parse_date(data.get("acquisition_date") or config.utcnow().date()),
            onboarding_completed=bool(data.get("onboarding_completed", False)),
            engagement_score=float(data.get("engagement_score", 0.0)),
            behavior_tags=data.get("behavior_tags", []),
            meta=data.get("meta", {}),
        )
        session.add(customer)
        session.flush()
        return customer

    @staticmethod
    def get(session: Session, customer_id: str) -> Customer:
        customer = session.get(Customer, customer_id)
        if not customer:
            raise KeyError(f"customer {customer_id} not found")
        return customer

    @staticmethod
    def update(session: Session, customer_id: str, patch: dict[str, Any]) -> Customer:
        customer = CustomerService.get(session, customer_id)
        allowed = {"name", "company", "industry", "product_tier", "region", "signup_channel",
                   "onboarding_completed", "engagement_score", "behavior_tags"}
        for key, value in patch.items():
            if key in allowed:
                setattr(customer, key, value)
            elif key == "email":
                if not EMAIL_RE.match(value):
                    raise ValueError(f"invalid email: {value}")
                customer.email = value
            elif key == "meta":  # configurable metadata fields merge, not replace
                customer.meta = {**(customer.meta or {}), **value}
        session.flush()
        return customer

    @staticmethod
    def delete(session: Session, customer_id: str) -> None:
        customer = CustomerService.get(session, customer_id)
        for model in (Interaction, BehaviorEvent, ChatMessage):
            session.query(model).filter_by(customer_id=customer_id).delete()
        session.delete(customer)

    @staticmethod
    def list(session: Session, industry: str | None = None, tier: str | None = None,
             limit: int = 50, offset: int = 0) -> list[Customer]:
        q = select(Customer).order_by(Customer.id)
        if industry:
            q = q.where(Customer.industry == industry)
        if tier:
            q = q.where(Customer.product_tier == tier)
        return list(session.scalars(q.limit(limit).offset(offset)))


# ---------------------------------------------------------------------------
# Ticket CRUD + lifecycle state machine
# ---------------------------------------------------------------------------
class TicketService:
    @staticmethod
    def next_id(session: Session) -> str:
        last = session.scalar(select(Ticket.id).order_by(Ticket.id.desc()).limit(1))
        n = int(last.split("-")[1]) + 1 if last else 1
        return f"TKT-{n:05d}"

    @staticmethod
    def create(session: Session, data: dict[str, Any]) -> Ticket:
        required = ["customer_id", "title", "description"]
        missing = [f for f in required if not data.get(f)]
        if missing:
            raise ValueError(f"missing required fields: {missing}")
        CustomerService.get(session, data["customer_id"])  # 404 if unknown

        priority = data.get("priority", "medium")
        if priority not in config.TICKET_PRIORITIES:
            raise ValueError(f"priority must be one of {config.TICKET_PRIORITIES}")
        category = data.get("category")
        if category and category not in config.TICKET_CATEGORIES:
            raise ValueError(f"category must be one of {config.TICKET_CATEGORIES}")

        now = config.utcnow()
        ticket = Ticket(
            id=data.get("id") or TicketService.next_id(session),
            customer_id=data["customer_id"], title=data["title"],
            description=data["description"], category=category or "how_to",
            priority=priority, status="open",
            source_channel=data.get("source_channel", "portal"),
            ai_assisted=bool(data.get("ai_assisted", False)),
            thread=[{"role": "customer", "content": data["description"],
                     "at": now.isoformat(sep=" ", timespec="seconds")}],
            created_at=now,
        )
        session.add(ticket)
        session.add(TicketEvent(ticket_id=ticket.id, from_status=None, to_status="open",
                                at=now, by_agent="system", note="ticket created"))
        session.flush()
        return ticket

    @staticmethod
    def get(session: Session, ticket_id: str) -> Ticket:
        ticket = session.get(Ticket, ticket_id)
        if not ticket:
            raise KeyError(f"ticket {ticket_id} not found")
        return ticket

    @staticmethod
    def transition(session: Session, ticket_id: str, to_status: str,
                   by_agent: str = "system", note: str | None = None) -> Ticket:
        ticket = TicketService.get(session, ticket_id)
        if to_status not in config.TICKET_STATES:
            raise ValueError(f"unknown state '{to_status}'")
        allowed = config.ALLOWED_TRANSITIONS[ticket.status]
        if to_status not in allowed:
            raise ValueError(
                f"illegal transition {ticket.status} -> {to_status}; allowed: {allowed}")
        now = config.utcnow()
        session.add(TicketEvent(ticket_id=ticket.id, from_status=ticket.status,
                                to_status=to_status, at=now, by_agent=by_agent, note=note))
        ticket.status = to_status
        if to_status == "resolved":
            ticket.resolved_at = now
            ticket.resolution_minutes = ticket.resolution_minutes or round(
                (now - ticket.created_at).total_seconds() / 60, 1)
        if to_status == "closed":
            ticket.closed_at = now
        session.flush()
        return ticket

    @staticmethod
    def update(session: Session, ticket_id: str, patch: dict[str, Any]) -> Ticket:
        ticket = TicketService.get(session, ticket_id)
        allowed = {"title", "description", "category", "priority", "assigned_agent",
                   "agent_group", "ai_assisted", "csat", "nps_response"}
        for key, value in patch.items():
            if key in allowed:
                setattr(ticket, key, value)
        session.flush()
        return ticket

    @staticmethod
    def append_message(session: Session, ticket_id: str, role: str, content: str) -> Ticket:
        ticket = TicketService.get(session, ticket_id)
        thread = list(ticket.thread or [])
        thread.append({"role": role, "content": content,
                       "at": config.utcnow().isoformat(sep=" ", timespec="seconds")})
        ticket.thread = thread
        session.flush()
        return ticket

    @staticmethod
    def list(session: Session, status: str | None = None, category: str | None = None,
             customer_id: str | None = None, limit: int = 50, offset: int = 0) -> list[Ticket]:
        q = select(Ticket).order_by(Ticket.created_at.desc())
        if status:
            q = q.where(Ticket.status == status)
        if category:
            q = q.where(Ticket.category == category)
        if customer_id:
            q = q.where(Ticket.customer_id == customer_id)
        return list(session.scalars(q.limit(limit).offset(offset)))


# ---------------------------------------------------------------------------
# Per-customer cross-channel timeline
# ---------------------------------------------------------------------------
def customer_timeline(session: Session, customer_id: str, limit: int = 100) -> list[dict[str, Any]]:
    CustomerService.get(session, customer_id)
    items: list[dict[str, Any]] = []

    for t in session.scalars(select(Ticket).where(Ticket.customer_id == customer_id)):
        items.append({"at": t.created_at, "channel": t.source_channel, "type": "ticket_created",
                      "title": f"[{t.id}] {t.title}", "ref": t.id})
        for ev in t.events:
            if ev.to_status != "open":
                items.append({"at": ev.at, "channel": "system", "type": "ticket_transition",
                              "title": f"[{t.id}] {ev.from_status} → {ev.to_status}", "ref": t.id})

    for i in session.scalars(select(Interaction).where(Interaction.customer_id == customer_id)):
        items.append({"at": i.at, "channel": i.channel, "type": f"{i.channel}_interaction",
                      "title": i.subject or f"{i.channel} interaction", "ref": i.id})

    for m in session.scalars(select(ChatMessage).where(ChatMessage.customer_id == customer_id)):
        items.append({"at": m.at, "channel": "ai_chat", "type": "ai_message",
                      "title": f"{m.role}: {m.content[:80]}", "ref": m.session_id})

    # behavioural events grouped into sessions to keep the timeline readable
    sessions: dict[str, dict[str, Any]] = {}
    for e in session.scalars(select(BehaviorEvent).where(BehaviorEvent.customer_id == customer_id)):
        s = sessions.setdefault(e.session_id, {"at": e.at, "n": 0, "secs": 0})
        s["at"] = min(s["at"], e.at)
        s["n"] += 1
        s["secs"] += e.seconds
    for sid, s in sessions.items():
        items.append({"at": s["at"], "channel": "portal", "type": "portal_session",
                      "title": f"Portal session · {s['n']} events · {s['secs'] // 60}m", "ref": sid})

    items.sort(key=lambda x: x["at"], reverse=True)
    for it in items:
        it["at"] = it["at"].isoformat(sep=" ", timespec="seconds")
    return items[:limit]


# ---------------------------------------------------------------------------
# Bulk ingestion with validation + deduplication (system startup)
# ---------------------------------------------------------------------------
def ingest_dataset(verbose: bool = True) -> dict[str, Any]:
    init_db()
    stats = {"customers": 0, "tickets": 0, "interactions": 0, "events": 0,
             "skipped_duplicates": 0, "validation_errors": 0}

    def _load(name: str) -> list[dict]:
        path = config.DATA_DIR / name
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing — run `python -m src.datagen` first")
        return json.loads(path.read_text(encoding="utf-8"))

    with session_scope() as s:
        existing_customers = {cid for (cid,) in s.query(Customer.id).all()}
        existing_emails = {e for (e,) in s.query(Customer.email).all()}
        for row in _load("customers.json"):
            if row["id"] in existing_customers or row["email"] in existing_emails:
                stats["skipped_duplicates"] += 1
                continue
            if not EMAIL_RE.match(row.get("email", "")) or not row.get("name"):
                stats["validation_errors"] += 1
                continue
            s.add(Customer(
                id=row["id"], name=row["name"], email=row["email"], company=row["company"],
                industry=row["industry"], product_tier=row["product_tier"], region=row["region"],
                signup_channel=row["signup_channel"],
                acquisition_date=_parse_date(row["acquisition_date"]),
                onboarding_completed=row["onboarding_completed"],
                engagement_score=row.get("engagement_score", 0.0),
                behavior_tags=row.get("behavior_tags", []), meta=row.get("meta", {}),
            ))
            existing_customers.add(row["id"])
            existing_emails.add(row["email"])
            stats["customers"] += 1

        existing_tickets = {tid for (tid,) in s.query(Ticket.id).all()}
        for row in _load("tickets.json"):
            if row["id"] in existing_tickets:
                stats["skipped_duplicates"] += 1
                continue
            if row["customer_id"] not in existing_customers or row["status"] not in config.TICKET_STATES:
                stats["validation_errors"] += 1
                continue
            history = row.pop("history", [])
            resolved_at = closed_at = None
            for h in history:
                if h["to"] == "resolved":
                    resolved_at = _parse_dt(h["at"])
                if h["to"] == "closed":
                    closed_at = _parse_dt(h["at"])
            s.add(Ticket(
                id=row["id"], customer_id=row["customer_id"], title=row["title"],
                description=row["description"], category=row["category"],
                priority=row["priority"], status=row["status"],
                assigned_agent=row.get("assigned_agent"), agent_group=row.get("agent_group"),
                ai_assisted=row.get("ai_assisted", False),
                source_channel=row.get("source_channel", "portal"),
                thread=row.get("thread", []), csat=row.get("csat"),
                nps_response=row.get("nps_response"),
                first_response_minutes=row.get("first_response_minutes"),
                resolution_minutes=row.get("resolution_minutes"),
                created_at=_parse_dt(row["created_at"]),
                resolved_at=resolved_at, closed_at=closed_at,
            ))
            prev = None
            for h in history:
                s.add(TicketEvent(ticket_id=row["id"], from_status=prev, to_status=h["to"],
                                  at=_parse_dt(h["at"]), by_agent=h.get("by", "system"),
                                  note=h.get("note")))
                prev = h["to"]
            existing_tickets.add(row["id"])
            stats["tickets"] += 1

        existing_interactions = {iid for (iid,) in s.query(Interaction.id).all()}
        for row in _load("interactions.json"):
            if row["id"] in existing_interactions:
                stats["skipped_duplicates"] += 1
                continue
            s.add(Interaction(
                id=row["id"], customer_id=row["customer_id"], channel=row["channel"],
                at=_parse_dt(row["at"]), duration_minutes=row.get("duration_minutes"),
                subject=row.get("subject", ""), sentiment=row.get("sentiment", "neutral"),
                related_ticket_id=row.get("related_ticket_id"), notes=row.get("notes"),
            ))
            stats["interactions"] += 1

        if (s.query(func.count(BehaviorEvent.id)).scalar() or 0) == 0:
            rows = _load("events.json")
            s.bulk_insert_mappings(BehaviorEvent, [
                {"customer_id": r["customer_id"], "session_id": r["session_id"],
                 "event_type": r["event_type"], "feature": r.get("feature"),
                 "at": _parse_dt(r["at"]), "seconds": r.get("seconds", 0)}
                for r in rows
            ])
            stats["events"] = len(rows)

    if verbose:
        print("Ingestion stats:", stats)
    return stats


def data_end(session: Session) -> datetime:
    """Reference 'now' for analytics = end of the observed data window."""
    latest = session.scalar(select(func.max(BehaviorEvent.at)))
    return latest or config.utcnow()


# ---------------------------------------------------------------------------
# Standalone demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("== Module 1: Customer & Ticket Management demo ==")
    stats = ingest_dataset()
    with session_scope() as s:
        print("DB counts:", table_counts(s))

        print("\n-- CRUD round-trip --")
        c = CustomerService.create(s, {
            "name": "Demo Founder", "email": "demo.founder@example.com",
            "company": "DemoStack", "industry": "SaaS", "product_tier": "growth",
        })
        print("created:", c.id, "| segments:", segment_customer(s, c))
        CustomerService.update(s, c.id, {"meta": {"campus": "NIT Trichy"}, "engagement_score": 44})
        print("updated meta:", CustomerService.get(s, c.id).meta)

        t = TicketService.create(s, {
            "customer_id": c.id, "title": "Cannot invite teammates",
            "description": "Invite emails never arrive for our domain. Console shows AUTH-401.",
            "priority": "high", "category": "bug",
        })
        print("\n-- lifecycle walk --")
        for state in ("in_progress", "escalated", "in_progress", "resolved", "closed"):
            TicketService.transition(s, t.id, state, by_agent="Priya Raman")
            print(" ->", state)
        try:
            TicketService.transition(s, t.id, "open")
        except ValueError as e:
            print("blocked illegal transition:", e)

        print("\n-- timeline sample (first ingested customer) --")
        for item in customer_timeline(s, "CUST-0001", limit=8):
            print(f"  {item['at']}  {item['type']:<18} {item['title'][:70]}")

        CustomerService.delete(s, c.id)
        print("\ndeleted demo customer", c.id)
