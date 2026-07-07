"""Role-based access control for the OrbitDesk API (Module 5).

Four distinct roles authenticated via the X-API-Key header:

  admin       full control, including destructive ops and state snapshots
  supervisor  customer management, escalations, everything agents can do
  agent       ticket operations + all AI endpoints
  analyst     strictly read-only (GET) access to analytics and records

Demo keys ship in config.API_KEYS and are overridable via environment
variables (ORBITDESK_ADMIN_KEY etc.).
"""
from __future__ import annotations

from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from src import config

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False,
                              description="Role key: ecell-admin-key | ecell-supervisor-key | "
                                          "ecell-agent-key | ecell-analyst-key")

ROLE_ORDER = {"analyst": 0, "agent": 1, "supervisor": 2, "admin": 3}


def resolve_role(api_key: str | None = Security(api_key_header)) -> str:
    if not api_key:
        raise HTTPException(status_code=401, detail="missing X-API-Key header")
    role = config.API_KEYS.get(api_key)
    if role is None:
        raise HTTPException(status_code=403, detail="invalid API key")
    return role


def require(*allowed: str):
    """Dependency factory: allow only the listed roles (admin always passes)."""

    def checker(request: Request, role: str = Depends(resolve_role)) -> str:
        if role != "admin" and role not in allowed:
            raise HTTPException(
                status_code=403,
                detail=f"role '{role}' not permitted; requires one of {sorted({*allowed, 'admin'})}")
        request.state.actor_role = role
        return role

    return checker


# read access for every role, mutations tiered above it
read_access = require("analyst", "agent", "supervisor", "admin")
agent_access = require("agent", "supervisor")
supervisor_access = require("supervisor")
admin_access = require()
