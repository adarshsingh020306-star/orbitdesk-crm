# Synthetic Dataset Card — OrbitDesk CRM

Generated: 2026-07-07T04:58:00.251993Z · seed=42

| Artifact | Count | File |
|---|---|---|
| Customer profiles | 520 | customers.json |
| Support tickets | 1050 | tickets.json |
| Interaction logs | 3526 | interactions.json |
| Behavioural events | 23286 | events.json |

Window: 2025-01-01 → 2026-06-30 (18 months; task requires ≥ 6).

## Methodology
- Corpus authored by an LLM as a parameterized template grammar
  (7 ticket categories × 4-5 scenario templates × seeded slot filling),
  expanded programmatically for reproducibility at zero API cost.
- `python -m src.datagen --llm` additionally rewrites ticket descriptions
  through the configured live provider (Gemini / Ollama) for surface variety.
  LLM-rewritten descriptions in this build: 0.
- Customer behaviour simulated from four archetypes (power / steady /
  at_risk / early_churn) with weekly activity decay, producing realistic
  retention curves and a learnable churn signal.
- CSAT and NPS correlate with resolution speed and archetype, so HEART
  Happiness varies meaningfully across cohorts.
