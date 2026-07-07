"""Module 2 — LangChain chains + LangGraph agent workflows.

Components (all provider-agnostic via src.llm):

  1. Ticket summarization — LangChain LCEL chain
       ChatPromptTemplate | ChatModel | StrOutputParser -> guarded JSON
     with configurable summary length and tone.

  2. Ticket resolution pipeline — LangGraph state machine
       classify -> summarize -> retrieve_context -> draft -> guard
         -> finalize | escalate
     Automated routing by category/priority, escalation + handoff state
     transitions, hallucination-guarded output with source citation.

  3. Query agent — memory-aware multi-turn agent answering questions about a
     customer strictly from [S#]-tagged context, with citations + confidence.

Run standalone demo:  python -m src.agents
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Any, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from src import config
from src.crm import TicketService
from src.database import PromptTemplate, Ticket, session_scope
from src.llm import get_chat_model, grounding_score, parse_json_output, provider_info
from src.memory import CustomerMemory


# ---------------------------------------------------------------------------
# Prompt template registry (files in models/prompts -> DB persistence)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    path = config.PROMPTS_DIR / f"{name}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["template"]


def register_prompts_in_db() -> int:
    """Persist prompt templates as CRM state (Module 5 requirement)."""
    n = 0
    with session_scope() as s:
        for path in sorted(config.PROMPTS_DIR.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            row = s.get(PromptTemplate, data["name"])
            if row is None:
                row = PromptTemplate(name=data["name"])
                s.add(row)
            row.description = data.get("description", "")
            row.template = data["template"]
            n += 1
    return n


def _ticket_block(ticket: Ticket) -> str:
    thread = "\n".join(f"  {m['role']}: {m['content']}" for m in (ticket.thread or [])[:8])
    return (f"id: {ticket.id}\ntitle: {ticket.title}\ncategory: {ticket.category}\n"
            f"priority: {ticket.priority}\nstatus: {ticket.status}\n"
            f"description: {ticket.description}\nthread:\n{thread}")


# ---------------------------------------------------------------------------
# 1. LangChain summarization chain (configurable length + tone)
# ---------------------------------------------------------------------------
def summarize_ticket(session: Session, ticket_id: str, length: str = "standard",
                     tone: str = "professional", use_cache: bool = True) -> dict[str, Any]:
    ticket = TicketService.get(session, ticket_id)
    if use_cache and ticket.summary_json and ticket.summary_json.get("_length") == length:
        return {**ticket.summary_json, "cached": True}

    chain = (ChatPromptTemplate.from_template(load_prompt("summarize_ticket"))
             | get_chat_model(temperature=0.1) | StrOutputParser())

    t0 = time.perf_counter()
    raw = chain.invoke({"ticket_block": _ticket_block(ticket), "length": length, "tone": tone})
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    parsed = parse_json_output(raw) or {}
    source_text = f"{ticket.title}\n{ticket.description}\n" + \
        "\n".join(m["content"] for m in (ticket.thread or []))
    summary_text = str(parsed.get("summary", ""))
    faithfulness = grounding_score(summary_text, source_text)

    result = {
        "ticket_id": ticket.id,
        "summary": summary_text or ticket.description[:200],
        "key_issues": parsed.get("key_issues", []),
        "urgency": parsed.get("urgency", ticket.priority),
        "sentiment": parsed.get("sentiment", "neutral"),
        "resolution_path": parsed.get("resolution_path", []),
        "suggested_response": parsed.get("suggested_response", ""),
        "faithfulness": faithfulness,          # grounding of summary vs source
        "grounded": faithfulness >= config.MIN_GROUNDING_SCORE,
        "llm": provider_info(),
        "latency_ms": latency_ms,
        "_length": length,
        "cached": False,
    }
    ticket.summary_json = result
    session.flush()
    return result


# ---------------------------------------------------------------------------
# 2. LangGraph ticket resolution state machine
# ---------------------------------------------------------------------------
class TicketState(TypedDict, total=False):
    ticket_id: str
    category: str
    priority: str
    assigned_group: str
    route_confidence: float
    summary: dict
    context: str
    sources: dict
    draft: str
    grounding: float
    guard_passed: bool
    escalated: bool
    handoffs: list
    outcome: str
    log: list


def _log(state: TicketState, node: str, msg: str) -> None:
    state.setdefault("log", []).append({"node": node, "msg": msg,
                                        "at": config.utcnow().isoformat(timespec="seconds")})


def _node_classify(state: TicketState) -> TicketState:
    with session_scope() as s:
        ticket = TicketService.get(s, state["ticket_id"])
        chain = (ChatPromptTemplate.from_template(load_prompt("route_ticket"))
                 | get_chat_model(temperature=0.0) | StrOutputParser())
        parsed = parse_json_output(chain.invoke({"ticket_block": _ticket_block(ticket)})) or {}
        category = parsed.get("category", ticket.category)
        if category not in config.TICKET_CATEGORIES:
            category = ticket.category
        priority = parsed.get("priority", ticket.priority)
        if priority not in config.TICKET_PRIORITIES:
            priority = ticket.priority
        # spec'd critical tickets keep their priority even if the router is softer
        if ticket.priority == "critical":
            priority = "critical"
        group = parsed.get("assigned_group", "Tier-1")
        if group not in config.AGENT_GROUPS:
            group = "Tier-1"
        agent = config.AGENT_GROUPS[group][hash(ticket.id) % len(config.AGENT_GROUPS[group])]
        TicketService.update(s, ticket.id, {"category": category, "priority": priority,
                                            "assigned_agent": agent, "agent_group": group,
                                            "ai_assisted": True})
        state.update(category=category, priority=priority, assigned_group=group,
                     route_confidence=float(parsed.get("confidence", 0.6)))
        _log(state, "classify", f"category={category} priority={priority} -> {group}/{agent} "
                                f"(confidence {state['route_confidence']})")
    return state


def _node_summarize(state: TicketState) -> TicketState:
    with session_scope() as s:
        state["summary"] = summarize_ticket(s, state["ticket_id"], use_cache=False)
    _log(state, "summarize", f"urgency={state['summary']['urgency']} "
                             f"faithfulness={state['summary']['faithfulness']}")
    return state


def _node_retrieve_context(state: TicketState) -> TicketState:
    with session_scope() as s:
        ticket = TicketService.get(s, state["ticket_id"])
        mem = CustomerMemory(s, ticket.customer_id)
        ctx, sources = mem.context_block()
        # add up to 2 resolved tickets of the same category as precedent sources
        precedents = [t for t in TicketService.list(s, category=state.get("category"),
                                                    status="resolved", limit=10)
                      if t.id != ticket.id][:2]
        for p in precedents:
            tag = f"S{len(sources) + 1}"
            sources[tag] = f"precedent:{p.id}"
            resolution = next((m["content"] for m in reversed(p.thread or [])
                               if m["role"] == "agent"), "resolved by support")
            ctx += f"\n[{tag}] Precedent {p.id} ({p.category}): '{p.title}' — {resolution[:140]}"
        state["context"], state["sources"] = ctx, sources
    _log(state, "retrieve_context", f"{len(state['sources'])} sources "
                                    f"({sum(1 for v in state['sources'].values() if v.startswith('precedent'))} precedents)")
    return state


def _node_draft(state: TicketState) -> TicketState:
    with session_scope() as s:
        ticket = TicketService.get(s, state["ticket_id"])
        chain = (ChatPromptTemplate.from_template(load_prompt("draft_reply"))
                 | get_chat_model(temperature=0.3) | StrOutputParser())
        state["draft"] = chain.invoke({
            "customer_name": ticket.customer.name,
            "tone": "professional-warm",
            "summary": state["summary"]["summary"],
            "resolution_path": "\n".join(f"- {step}" for step in state["summary"]["resolution_path"]),
        }).strip()
    _log(state, "draft", f"drafted {len(state['draft'])} chars")
    return state


def _node_guard(state: TicketState) -> TicketState:
    """Hallucination guard: the draft must stay grounded in ticket + context."""
    with session_scope() as s:
        ticket = TicketService.get(s, state["ticket_id"])
        reference = (state.get("context", "") + "\n" + _ticket_block(ticket) + "\n"
                     + json.dumps(state.get("summary", {})))
    g = grounding_score(state.get("draft", ""), reference)
    state["grounding"] = g
    state["guard_passed"] = (g >= config.MIN_GROUNDING_SCORE
                             and state.get("route_confidence", 0) >= 0.5)
    _log(state, "guard", f"grounding={g} route_confidence={state.get('route_confidence')} "
                         f"passed={state['guard_passed']}")
    return state


def _node_escalate(state: TicketState) -> TicketState:
    with session_scope() as s:
        ticket = TicketService.get(s, state["ticket_id"])
        reason = ("critical priority" if state.get("priority") == "critical"
                  else f"guard failed (grounding {state.get('grounding')})")
        if ticket.status == "open":
            TicketService.transition(s, ticket.id, "in_progress", by_agent="langgraph-agent",
                                     note="picked up by AI pipeline")
        if ticket.status != "escalated":
            TicketService.transition(s, ticket.id, "escalated", by_agent="langgraph-agent",
                                     note=f"auto-escalation: {reason}")
        TicketService.update(s, ticket.id, {"agent_group": "Tier-2"})
        state.setdefault("handoffs", []).append({"to": "Tier-2", "reason": reason})
        state.update(escalated=True, outcome="escalated_to_human")
    _log(state, "escalate", reason)
    return state


def _node_finalize(state: TicketState) -> TicketState:
    with session_scope() as s:
        ticket = TicketService.get(s, state["ticket_id"])
        TicketService.append_message(s, ticket.id, "agent",
                                     "[AI draft — pending human review]\n" + state["draft"])
        if ticket.status == "open":
            TicketService.transition(s, ticket.id, "in_progress", by_agent="langgraph-agent",
                                     note="AI draft attached for human review")
        state["outcome"] = "draft_ready_for_human_review"
    _log(state, "finalize", "draft attached, ticket in_progress")
    return state


def _after_classify(state: TicketState) -> str:
    return "escalate" if state.get("priority") == "critical" else "summarize"


def _after_guard(state: TicketState) -> str:
    return "finalize" if state.get("guard_passed") else "escalate"


@lru_cache(maxsize=1)
def build_ticket_graph():
    g = StateGraph(TicketState)
    g.add_node("classify", _node_classify)
    g.add_node("summarize", _node_summarize)
    g.add_node("retrieve_context", _node_retrieve_context)
    g.add_node("draft", _node_draft)
    g.add_node("guard", _node_guard)
    g.add_node("escalate", _node_escalate)
    g.add_node("finalize", _node_finalize)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", _after_classify,
                            {"summarize": "summarize", "escalate": "escalate"})
    g.add_edge("summarize", "retrieve_context")
    g.add_edge("retrieve_context", "draft")
    g.add_edge("draft", "guard")
    g.add_conditional_edges("guard", _after_guard,
                            {"finalize": "finalize", "escalate": "escalate"})
    g.add_edge("finalize", END)
    g.add_edge("escalate", END)
    return g.compile()


def run_ticket_pipeline(ticket_id: str) -> TicketState:
    graph = build_ticket_graph()
    t0 = time.perf_counter()
    final: TicketState = graph.invoke({"ticket_id": ticket_id})
    final["pipeline_latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    _save_agent_run(final)
    return final


def _save_agent_run(state: TicketState) -> None:
    """Persist agent state snapshots (Module 5: serialize agent state)."""
    path = config.MODELS_DIR / "agent_runs.json"
    runs = []
    if path.exists():
        try:
            runs = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            runs = []
    slim = {k: v for k, v in state.items() if k not in ("context", "sources")}
    runs.append(slim)
    path.write_text(json.dumps(runs[-50:], indent=1, default=str), encoding="utf-8")


def graph_mermaid() -> str:
    """Mermaid source of the compiled LangGraph (embedded in the report)."""
    try:
        return build_ticket_graph().get_graph().draw_mermaid()
    except Exception as e:  # noqa: BLE001
        return f"%% mermaid export unavailable: {e}"


# ---------------------------------------------------------------------------
# 3. Memory-aware multi-turn query agent (hallucination-guarded)
# ---------------------------------------------------------------------------
def query_agent(session: Session, customer_id: str, query: str,
                session_id: str = "api-session") -> dict[str, Any]:
    mem = CustomerMemory(session, customer_id)
    context, sources = mem.context_block()  # built BEFORE storing the query, so it can't echo
    mem.add_message("agent_query", query, session_id=session_id)

    chain = (ChatPromptTemplate.from_template(load_prompt("agent_answer"))
             | get_chat_model(temperature=0.1) | StrOutputParser())
    t0 = time.perf_counter()
    raw = chain.invoke({"context_block": context, "query": query})
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    parsed = parse_json_output(raw) or {"answer": raw.strip(), "citations": [], "confidence": 0.4}
    answer = str(parsed.get("answer", "")).strip()
    citations = [c for c in parsed.get("citations", []) if c in sources]
    confidence = float(parsed.get("confidence", 0.5))
    g = grounding_score(answer, context)

    # Hallucination guard: uncited or ungrounded answers are replaced, never served.
    hallucination_blocked = False
    if not citations or g < config.MIN_GROUNDING_SCORE or confidence < 0.35:
        hallucination_blocked = not (not citations and "don't have enough information" in answer.lower())
        answer = ("I don't have enough grounded information in this customer's records to answer that "
                  "reliably. I can escalate to a human agent or open an investigation ticket.")
        citations, confidence = [], min(confidence, 0.3)

    mem.add_message("assistant", answer, session_id=session_id)
    return {
        "customer_id": customer_id,
        "query": query,
        "answer": answer,
        "citations": citations,
        "source": {c: sources[c] for c in citations},
        "confidence": round(confidence, 2),
        "grounding": g,
        "hallucination_blocked": hallucination_blocked,
        "llm": provider_info(),
        "latency_ms": latency_ms,
        "agent_id": "orbitdesk-query-agent-v1",
    }


# ---------------------------------------------------------------------------
# Standalone demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.crm import ingest_dataset
    print("== Module 2: LangChain + LangGraph demo ==")
    print("LLM provider:", provider_info())
    ingest_dataset(verbose=False)
    register_prompts_in_db()

    with session_scope() as s:
        open_tickets = TicketService.list(s, status="open", limit=3)
        crit = [t for t in TicketService.list(s, limit=400) if t.priority == "critical"
                and t.status in ("open", "in_progress")][:1]
        sample_ids = [t.id for t in open_tickets[:2]] + [t.id for t in crit]

    for tid in sample_ids:
        print(f"\n--- LangGraph pipeline on {tid} ---")
        final = run_ticket_pipeline(tid)
        for entry in final["log"]:
            print(f"  [{entry['node']:<16}] {entry['msg']}")
        print(f"  outcome: {final['outcome']} ({final['pipeline_latency_ms']} ms)")

    print("\n--- multi-turn query agent (CUST-0001) ---")
    with session_scope() as s:
        for q in ["What tier is this customer on and how engaged are they?",
                  "Summarize their recent tickets.",
                  "What is their favourite colour?"]:  # last one must be guarded
            out = query_agent(s, "CUST-0001", q, session_id="demo-multi-turn")
            print(f"\nQ: {q}\nA: {out['answer'][:220]}\n   confidence={out['confidence']} "
                  f"citations={out['citations']} blocked={out['hallucination_blocked']}")

    print("\n--- compiled LangGraph topology (mermaid) ---")
    print(graph_mermaid())
