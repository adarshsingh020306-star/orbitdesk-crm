"""Module 2 — Per-customer interaction memory.

Two-layer persistent memory per customer:
  short-term  — last N chat messages verbatim (DB-backed, so it survives
                process restarts => cross-session retrieval)
  long-term   — rolling compressed summary, updated by a LangChain chain
                whenever the verbatim buffer overflows.

`context_block()` renders profile + long-term + short-term as [S#]-tagged
source lines: the same tags the hallucination guard verifies citations
against in `agents.py`.

Run standalone demo:  python -m src.memory
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from src import config
from src.database import ChatMessage, Customer, MemorySummary, Ticket, session_scope


class CustomerMemory:
    def __init__(self, session: Session, customer_id: str):
        self.session = session
        self.customer_id = customer_id
        self.customer: Customer | None = session.get(Customer, customer_id)
        if not self.customer:
            raise KeyError(f"customer {customer_id} not found")

    # -- write path ---------------------------------------------------------
    def add_message(self, role: str, content: str, session_id: str | None = None) -> ChatMessage:
        msg = ChatMessage(customer_id=self.customer_id, role=role, content=content,
                          session_id=session_id or uuid.uuid4().hex[:12])
        self.session.add(msg)
        self.session.flush()
        self._maybe_compress()
        return msg

    # -- read path ----------------------------------------------------------
    def short_term(self, limit: int = config.SHORT_TERM_WINDOW) -> list[ChatMessage]:
        rows = list(self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.customer_id == self.customer_id)
            .order_by(ChatMessage.at.desc(), ChatMessage.id.desc())
            .limit(limit)
        ))
        return list(reversed(rows))

    def long_term(self) -> MemorySummary | None:
        return self.session.get(MemorySummary, self.customer_id)

    def message_count(self) -> int:
        return len(list(self.session.scalars(
            select(ChatMessage.id).where(ChatMessage.customer_id == self.customer_id))))

    # -- compression --------------------------------------------------------
    def _maybe_compress(self) -> None:
        total = self.message_count()
        summary = self.long_term()
        seen = summary.messages_seen if summary else 0
        if total - seen < config.COMPRESS_AFTER_MESSAGES:
            return

        overflow = list(self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.customer_id == self.customer_id)
            .order_by(ChatMessage.at, ChatMessage.id)
            .offset(seen).limit(total - seen - config.SHORT_TERM_WINDOW // 2)
        ))
        if not overflow:
            return
        conversation = "\n".join(f"{m.role}: {m.content}" for m in overflow)

        # LangChain compression chain (prompt template | chat model)
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        from src.agents import load_prompt
        from src.llm import get_chat_model

        chain = (ChatPromptTemplate.from_template(load_prompt("compress_memory"))
                 | get_chat_model() | StrOutputParser())
        new_summary = chain.invoke({
            "existing_summary": summary.long_term_summary if summary else "",
            "conversation": conversation,
        }).strip()

        if summary is None:
            summary = MemorySummary(customer_id=self.customer_id)
            self.session.add(summary)
        summary.long_term_summary = new_summary[:4000]
        summary.messages_seen = seen + len(overflow)
        self.session.flush()

    # -- context assembly (consumed by the query agent) ----------------------
    def context_block(self, include_tickets: int = 3) -> tuple[str, dict[str, str]]:
        """Returns ([S#]-tagged context text, {tag: source_description})."""
        c = self.customer
        lines: list[str] = []
        sources: dict[str, str] = {}

        def tag(text: str, source: str) -> None:
            t = f"S{len(sources) + 1}"
            sources[t] = source
            lines.append(f"[{t}] {text}")

        tag(f"Customer profile: {c.name} at {c.company} ({c.industry}, {c.product_tier} tier), "
            f"customer since {c.acquisition_date}, engagement score {c.engagement_score}/100, "
            f"onboarding {'completed' if c.onboarding_completed else 'incomplete'}, "
            f"tags: {', '.join(c.behavior_tags or []) or 'none'}.",
            f"customer:{c.id}")

        summary = self.long_term()
        if summary and summary.long_term_summary:
            for bullet in summary.long_term_summary.splitlines():
                if bullet.strip():
                    tag(f"Long-term memory: {bullet.strip('- ').strip()}", f"memory:{c.id}")

        tickets = list(self.session.scalars(
            select(Ticket).where(Ticket.customer_id == c.id)
            .order_by(Ticket.created_at.desc()).limit(include_tickets)))
        for t in tickets:
            tag(f"Ticket {t.id} ({t.status}, {t.priority} {t.category}): {t.title} — "
                f"opened {t.created_at.date()}"
                + (f", resolved in {t.resolution_minutes:.0f} min" if t.resolution_minutes else "")
                + (f", CSAT {t.csat:.0f}/5" if t.csat else "") + ".",
                f"ticket:{t.id}")

        for m in self.short_term(limit=8):
            if m.role != "customer":
                continue  # only the customer's own statements are citable facts
            tag(f"Recent chat (customer): {m.content[:160]}", f"chat:{m.id}")

        # conversation tail for multi-turn continuity — deliberately NOT [S#]-tagged,
        # so the agent can follow the thread but can never cite itself as a source
        tail = self.short_term(limit=6)
        if tail:
            lines.append("\nRECENT CONVERSATION (continuity only, not citable):")
            for m in tail:
                lines.append(f"  {m.role}: {m.content[:120]}")

        return "\n".join(lines), sources

    # -- snapshots (Module 5: serialize agent memory state) ------------------
    @staticmethod
    def snapshot_all(path=None) -> int:
        path = path or (config.MODELS_DIR / "memory_snapshots.json")
        with session_scope() as s:
            data = [
                {"customer_id": m.customer_id, "long_term_summary": m.long_term_summary,
                 "messages_seen": m.messages_seen, "updated_at": str(m.updated_at)}
                for m in s.scalars(select(MemorySummary))
            ]
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return len(data)


if __name__ == "__main__":
    from src.crm import ingest_dataset
    print("== Module 2: Interaction memory demo ==")
    ingest_dataset(verbose=False)
    with session_scope() as s:
        mem = CustomerMemory(s, "CUST-0002")
        sid1 = "demo-session-1"
        print("-- session 1: customer chats with the AI assistant --")
        for role, text in [
            ("customer", "Hey, our Slack connector keeps failing with AUTH-401 since Monday."),
            ("assistant", "I can see the OAuth token expired. I've triggered a re-auth link to your admin email."),
            ("customer", "Also, we prefer replies on WhatsApp, email gets lost. And we're on the Growth plan."),
            ("assistant", "Noted your channel preference (WhatsApp) and plan (Growth). The re-auth link is live for 24h."),
        ]:
            mem.add_message(role, text, session_id=sid1)

        print("-- new process/session 2: cross-session retrieval --")
        mem2 = CustomerMemory(s, "CUST-0002")
        for m in mem2.short_term():
            print(f"   {m.at} {m.role}: {m.content[:70]}")

        # force enough volume to trigger long-term compression
        for i in range(config.COMPRESS_AFTER_MESSAGES):
            mem2.add_message("customer" if i % 2 == 0 else "assistant",
                             f"Follow-up message {i}: still tracking the Slack AUTH-401 issue.",
                             session_id="demo-session-2")
        lt = mem2.long_term()
        print("\n-- long-term summary after compression --")
        print(lt.long_term_summary if lt else "(none)")

        ctx, sources = mem2.context_block()
        print(f"\n-- context block ({len(sources)} tagged sources) --")
        print(ctx[:800])
    n = CustomerMemory.snapshot_all()
    print(f"\nsnapshotted {n} memory summaries -> models/memory_snapshots.json")
