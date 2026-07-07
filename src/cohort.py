"""Module 3 — Cohort analysis engine.

- Cohorts by acquisition month (plus industry / product-tier / behavioural-tag
  segment views).
- Retention matrix + curves, churn windows, re-engagement rate,
  time-to-first-resolution per cohort, SLA attainment by cohort/category/agent
  group.
- Predictive churn scoring: leakage-safe logistic regression — features are
  computed at an observation cutoff (data_end - 60d), the label is inactivity
  in the following 60-day window. Precision/recall/AUC reported on a held-out
  test split.
- Exports structured JSON and stakeholder-readable PDF reports.

Run standalone:  python -m src.cohort
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src import config
from src.database import BehaviorEvent, Customer, Interaction, Ticket, TicketEvent, session_scope


def _month_key(d: date) -> str:
    return f"{d.year:04d}-{d.month:02d}"


def _month_index(acq: date, other: date) -> int:
    return (other.year - acq.year) * 12 + (other.month - acq.month)


class CohortEngine:
    """Loads activity once, answers every cohort question from memory."""

    def __init__(self, session: Session):
        self.session = session
        self.customers: list[Customer] = list(session.scalars(select(Customer)))
        self.by_id = {c.id: c for c in self.customers}

        # distinct activity days per customer (events + interactions)
        self.activity_days: dict[str, set[date]] = defaultdict(set)
        for cid, at in session.execute(select(BehaviorEvent.customer_id, BehaviorEvent.at)):
            self.activity_days[cid].add(at.date())
        for cid, at in session.execute(select(Interaction.customer_id, Interaction.at)):
            self.activity_days[cid].add(at.date())

        self.session_depth: dict[str, float] = {
            cid: float(avg or 0) for cid, avg in session.execute(
                select(BehaviorEvent.customer_id, func.count(BehaviorEvent.id) * 1.0
                       / func.count(func.distinct(BehaviorEvent.session_id)))
                .group_by(BehaviorEvent.customer_id))
        }

        self.tickets: list[Ticket] = list(session.scalars(select(Ticket)))
        self.escalated_ids: set[str] = {
            tid for (tid,) in session.execute(
                select(TicketEvent.ticket_id).where(TicketEvent.to_status == "escalated"))
        }

        all_days = [d for days in self.activity_days.values() for d in days]
        self.data_end: date = max(all_days) if all_days else config.utcnow().date()

    # ------------------------------------------------------------------
    # Cohort segmentation
    # ------------------------------------------------------------------
    def cohort_of(self, c: Customer, dimension: str = "acquisition") -> str:
        if dimension == "acquisition":
            return _month_key(c.acquisition_date)
        if dimension == "industry":
            return c.industry
        if dimension == "tier":
            return c.product_tier
        if dimension == "tag":
            return (c.behavior_tags or ["untagged"])[0]
        raise ValueError(f"unknown cohort dimension '{dimension}'")

    def cohorts(self, dimension: str = "acquisition") -> dict[str, list[Customer]]:
        out: dict[str, list[Customer]] = defaultdict(list)
        for c in self.customers:
            out[self.cohort_of(c, dimension)].append(c)
        return dict(sorted(out.items()))

    # ------------------------------------------------------------------
    # Retention
    # ------------------------------------------------------------------
    def retention_matrix(self, dimension: str = "acquisition", max_months: int = 12) -> dict[str, Any]:
        matrix: dict[str, Any] = {}
        for cohort, members in self.cohorts(dimension).items():
            observable = [0] * (max_months + 1)   # cohort members old enough for month k
            active = [0] * (max_months + 1)
            for c in members:
                months_available = _month_index(c.acquisition_date, self.data_end)
                active_months = {_month_index(c.acquisition_date, d)
                                 for d in self.activity_days.get(c.id, set())}
                for k in range(0, min(months_available, max_months) + 1):
                    observable[k] += 1
                    if k in active_months:
                        active[k] += 1
            curve = [round(100 * a / o, 1) if o else None
                     for a, o in zip(active, observable)]
            matrix[cohort] = {"size": len(members), "curve": curve,
                              "observable": observable}
        return matrix

    def average_curve(self, matrix: dict[str, Any]) -> list[float]:
        max_len = max(len(v["curve"]) for v in matrix.values())
        out = []
        for k in range(max_len):
            vals = [v["curve"][k] for v in matrix.values()
                    if k < len(v["curve"]) and v["curve"][k] is not None and v["observable"][k] >= 5]
            out.append(round(float(np.mean(vals)), 1) if vals else None)
        return out

    def curve_smoothness(self, matrix: dict[str, Any]) -> float:
        """Mean |second difference| of the average curve — lower is smoother."""
        avg = [v for v in self.average_curve(matrix) if v is not None]
        if len(avg) < 3:
            return 0.0
        second = np.diff(avg, n=2)
        return round(float(np.mean(np.abs(second))), 2)

    # ------------------------------------------------------------------
    # Churn windows / re-engagement
    # ------------------------------------------------------------------
    def last_activity(self, cid: str) -> date | None:
        days = self.activity_days.get(cid)
        return max(days) if days else None

    def is_churned(self, c: Customer) -> bool:
        last = self.last_activity(c.id)
        if last is None:
            return True
        return (self.data_end - last).days >= config.CHURN_INACTIVITY_DAYS

    def churn_summary(self, dimension: str = "acquisition") -> dict[str, Any]:
        windows = {"active_0_30d": 0, "cooling_30_60d": 0, "churned_60_90d": 0, "churned_90d_plus": 0}
        per_cohort: dict[str, dict[str, int]] = defaultdict(lambda: {"churned": 0, "total": 0})
        for c in self.customers:
            last = self.last_activity(c.id)
            gap = (self.data_end - last).days if last else 999
            if gap < 30:
                windows["active_0_30d"] += 1
            elif gap < 60:
                windows["cooling_30_60d"] += 1
            elif gap < 90:
                windows["churned_60_90d"] += 1
            else:
                windows["churned_90d_plus"] += 1
            key = self.cohort_of(c, dimension)
            per_cohort[key]["total"] += 1
            per_cohort[key]["churned"] += int(self.is_churned(c))
        rates = {k: {"size": v["total"],
                     "churn_rate": round(100 * v["churned"] / v["total"], 1)}
                 for k, v in sorted(per_cohort.items())}
        overall = round(100 * sum(self.is_churned(c) for c in self.customers) / len(self.customers), 1)
        return {"inactivity_windows": windows, "per_cohort": rates, "overall_churn_rate": overall}

    def re_engagement_rate(self) -> dict[str, Any]:
        """Of customers who ever went dormant (>=1 full calendar month without
        activity, including a trailing dormancy at data_end), the share that
        became active again afterwards."""
        had_dormancy = re_engaged = 0
        for c in self.customers:
            months = sorted({_month_index(c.acquisition_date, d)
                             for d in self.activity_days.get(c.id, set())})
            if not months:
                continue
            interior_gap = any(b - a >= 2 for a, b in zip(months, months[1:]))
            trailing_gap = (_month_index(c.acquisition_date, self.data_end) - months[-1]) >= 2
            if interior_gap or trailing_gap:
                had_dormancy += 1
                re_engaged += int(interior_gap)  # returned after at least one dormant spell
        rate = round(100 * re_engaged / had_dormancy, 1) if had_dormancy else 0.0
        return {"customers_with_dormancy": had_dormancy, "re_engaged": re_engaged, "rate_pct": rate}

    # ------------------------------------------------------------------
    # Resolution / SLA metrics
    # ------------------------------------------------------------------
    def resolution_metrics(self) -> dict[str, Any]:
        def sla_ok(t: Ticket) -> bool:
            return (t.resolution_minutes or 1e9) <= config.SLA_TARGET_MINUTES[t.priority]

        resolved = [t for t in self.tickets if t.resolution_minutes is not None]

        by = {"cohort": defaultdict(list), "category": defaultdict(list), "agent_group": defaultdict(list)}
        for t in resolved:
            c = self.by_id.get(t.customer_id)
            if c:
                by["cohort"][_month_key(c.acquisition_date)].append(t)
            by["category"][t.category].append(t)
            by["agent_group"][t.agent_group or "unassigned"].append(t)

        def agg(tickets: list[Ticket]) -> dict[str, Any]:
            mins = [t.resolution_minutes for t in tickets]
            return {"tickets": len(tickets),
                    "median_resolution_hours": round(float(np.median(mins)) / 60, 1),
                    "sla_attainment_pct": round(100 * sum(sla_ok(t) for t in tickets) / len(tickets), 1)}

        # time-to-first-resolution per cohort: customer's first resolved ticket
        first_res: dict[str, list[float]] = defaultdict(list)
        seen: set[str] = set()
        for t in sorted(resolved, key=lambda t: t.created_at):
            if t.customer_id in seen:
                continue
            seen.add(t.customer_id)
            c = self.by_id.get(t.customer_id)
            if c:
                first_res[_month_key(c.acquisition_date)].append(t.resolution_minutes)

        return {
            "sla_targets_minutes": config.SLA_TARGET_MINUTES,
            "by_cohort": {k: agg(v) for k, v in sorted(by["cohort"].items())},
            "by_category": {k: agg(v) for k, v in sorted(by["category"].items())},
            "by_agent_group": {k: agg(v) for k, v in sorted(by["agent_group"].items())},
            "time_to_first_resolution_hours_by_cohort": {
                k: round(float(np.median(v)) / 60, 1) for k, v in sorted(first_res.items()) if v},
        }

    # ------------------------------------------------------------------
    # Predictive churn scoring (leakage-safe)
    # ------------------------------------------------------------------
    def _features_at(self, c: Customer, cutoff: date) -> list[float] | None:
        days = sorted(d for d in self.activity_days.get(c.id, set()) if d <= cutoff)
        tenure = (cutoff - c.acquisition_date).days
        if tenure < 14:
            return None  # not enough observation history to train on
        last = days[-1] if days else None
        recency = (cutoff - last).days if last else tenure
        d30 = sum(1 for d in days if (cutoff - d).days <= 30)
        d90 = sum(1 for d in days if (cutoff - d).days <= 90)
        tickets = [t for t in self.tickets if t.customer_id == c.id and t.created_at.date() <= cutoff]
        csats = [t.csat for t in tickets if t.csat is not None]
        escalations = sum(1 for t in tickets if t.id in self.escalated_ids)
        weeks = max(tenure / 7, 1)
        return [
            recency, d30, d90, len(days) / weeks,
            len(tickets), escalations,
            float(np.mean(csats)) if csats else 3.0,
            self.session_depth.get(c.id, 0.0),
            tenure,
            float(c.onboarding_completed),
        ]

    FEATURE_NAMES = ["recency_days", "active_days_30d", "active_days_90d", "active_days_per_week",
                     "tickets_total", "escalations", "avg_csat", "avg_session_depth",
                     "tenure_days", "onboarding_completed"]

    def churn_model(self) -> dict[str, Any]:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                                     recall_score, roc_auc_score)
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        cutoff = self.data_end - timedelta(days=config.CHURN_INACTIVITY_DAYS)
        X, y, ids = [], [], []
        for c in self.customers:
            feats = self._features_at(c, cutoff)
            if feats is None:
                continue
            future_active = any(cutoff < d <= self.data_end
                                for d in self.activity_days.get(c.id, set()))
            X.append(feats)
            y.append(0 if future_active else 1)
            ids.append(c.id)

        X, y = np.array(X), np.array(y)
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(class_weight="balanced", max_iter=1000))
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        model.fit(Xtr, ytr)
        proba_te = model.predict_proba(Xte)[:, 1]
        pred_te = (proba_te >= 0.5).astype(int)

        lr = model.named_steps["logisticregression"]
        coefs = dict(zip(self.FEATURE_NAMES, [round(float(v), 3) for v in lr.coef_[0]]))

        # score the full base with the trained model
        proba_all = model.predict_proba(X)[:, 1]
        scores = {cid: round(float(p), 3) for cid, p in zip(ids, proba_all)}
        flagged = sorted(
            ({"customer_id": cid, "churn_probability": p,
              "name": self.by_id[cid].name, "company": self.by_id[cid].company,
              "cohort": _month_key(self.by_id[cid].acquisition_date)}
             for cid, p in scores.items() if p >= config.CHURN_FLAG_THRESHOLD),
            key=lambda r: -r["churn_probability"])

        cm = confusion_matrix(yte, pred_te).tolist()
        return {
            "observation_cutoff": cutoff.isoformat(),
            "label_definition": f"no activity in the {config.CHURN_INACTIVITY_DAYS}d window after cutoff",
            "training_customers": int(len(y)),
            "churn_base_rate_pct": round(100 * float(y.mean()), 1),
            "test_metrics": {
                "precision": round(float(precision_score(yte, pred_te)), 3),
                "recall": round(float(recall_score(yte, pred_te)), 3),
                "f1": round(float(f1_score(yte, pred_te)), 3),
                "roc_auc": round(float(roc_auc_score(yte, proba_te)), 3),
                "confusion_matrix": {"tn": cm[0][0], "fp": cm[0][1], "fn": cm[1][0], "tp": cm[1][1]},
            },
            "feature_coefficients": coefs,
            "flag_threshold": config.CHURN_FLAG_THRESHOLD,
            "flagged_count": len(flagged),
            "flagged_top20": flagged[:20],
            "scores": scores,
        }

    # ------------------------------------------------------------------
    # Full report + exports
    # ------------------------------------------------------------------
    def full_report(self, dimension: str = "acquisition") -> dict[str, Any]:
        matrix = self.retention_matrix(dimension)
        churn = self.churn_summary(dimension)
        model = self.churn_model()
        report = {
            "generated_at": config.utcnow().isoformat(timespec="seconds"),
            "data_window_end": self.data_end.isoformat(),
            "dimension": dimension,
            "customers": len(self.customers),
            "cohorts": {k: v["size"] for k, v in matrix.items()},
            "cohort_coverage_pct": round(
                100 * sum(1 for c in self.customers if self.activity_days.get(c.id)) / len(self.customers), 1),
            "retention_matrix": matrix,
            "average_retention_curve": self.average_curve(matrix),
            "curve_smoothness_mean_abs_2nd_diff": self.curve_smoothness(matrix),
            "churn": churn,
            "re_engagement": self.re_engagement_rate(),
            "resolution": self.resolution_metrics(),
            "churn_model": {k: v for k, v in model.items() if k != "scores"},
        }
        return report

    def export_json(self, report: dict[str, Any], path=None) -> str:
        path = path or (config.REPORTS_DIR / "cohort_report.json")
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        return str(path)

    def export_pdf(self, report: dict[str, Any], path=None) -> str:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer, Table,
                                        TableStyle)

        path = path or (config.REPORTS_DIR / "cohort_report.pdf")

        # retention curve chart
        chart_path = config.REPORTS_DIR / "_retention_curve.png"
        fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=140)
        top = sorted(report["retention_matrix"].items(), key=lambda kv: -kv[1]["size"])[:6]
        for name, row in top:
            pts = [(i, v) for i, v in enumerate(row["curve"]) if v is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.4, label=name)
        avg = report["average_retention_curve"]
        pts = [(i, v) for i, v in enumerate(avg) if v is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "k--", lw=2.2, label="average")
        ax.set_xlabel("months since acquisition"); ax.set_ylabel("% active")
        ax.set_title("Cohort retention curves"); ax.legend(fontsize=7, ncols=4); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(chart_path); plt.close(fig)

        styles = getSampleStyleSheet()
        story = [
            Paragraph(f"{config.APP_NAME} — Cohort Analysis Report", styles["Title"]),
            Paragraph(f"{config.COMPANY} · generated {report['generated_at']} · "
                      f"data window ends {report['data_window_end']}", styles["Normal"]),
            Spacer(1, 0.4 * cm),
            Paragraph(f"Customers: <b>{report['customers']}</b> · cohorts: <b>{len(report['cohorts'])}</b> · "
                      f"coverage: <b>{report['cohort_coverage_pct']}%</b> · overall churn: "
                      f"<b>{report['churn']['overall_churn_rate']}%</b> · re-engagement: "
                      f"<b>{report['re_engagement']['rate_pct']}%</b>", styles["Normal"]),
            Spacer(1, 0.4 * cm),
            Image(str(chart_path), width=17 * cm, height=8.2 * cm),
            Spacer(1, 0.4 * cm),
        ]

        churn_rows = [["Cohort", "Size", "Churn %", "Median first-resolution (h)"]]
        ttfr = report["resolution"]["time_to_first_resolution_hours_by_cohort"]
        for cohort, row in report["churn"]["per_cohort"].items():
            churn_rows.append([cohort, row["size"], row["churn_rate"], ttfr.get(cohort, "—")])
        t = Table(churn_rows, colWidths=[3.5 * cm, 2.5 * cm, 2.5 * cm, 6 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12232e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa8b3")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f6")]),
        ]))
        story += [Paragraph("Churn and time-to-first-resolution per cohort", styles["Heading2"]), t,
                  Spacer(1, 0.4 * cm)]

        m = report["churn_model"]["test_metrics"]
        story += [
            Paragraph("Churn prediction model (logistic regression, leakage-safe split)", styles["Heading2"]),
            Paragraph(f"Precision <b>{m['precision']}</b> · Recall <b>{m['recall']}</b> · "
                      f"F1 <b>{m['f1']}</b> · ROC-AUC <b>{m['roc_auc']}</b> · "
                      f"flagged at ≥{report['churn_model']['flag_threshold']}: "
                      f"<b>{report['churn_model']['flagged_count']}</b> customers", styles["Normal"]),
        ]
        flagged_rows = [["Customer", "Company", "Cohort", "Churn probability"]]
        for r in report["churn_model"]["flagged_top20"][:12]:
            flagged_rows.append([r["customer_id"], r["company"][:28], r["cohort"], r["churn_probability"]])
        t2 = Table(flagged_rows, colWidths=[3 * cm, 6.5 * cm, 2.5 * cm, 3.5 * cm])
        t2.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#5d1f1a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa8b3")),
        ]))
        story += [Spacer(1, 0.3 * cm), Paragraph("Top churn-risk flags", styles["Heading3"]), t2]

        SimpleDocTemplate(str(path), pagesize=A4,
                          title="OrbitDesk Cohort Analysis").build(story)
        return str(path)


if __name__ == "__main__":
    from src.crm import ingest_dataset
    print("== Module 3: Cohort analysis engine ==")
    ingest_dataset(verbose=False)
    with session_scope() as s:
        engine = CohortEngine(s)
        report = engine.full_report()
        print(f"cohorts: {len(report['cohorts'])} | coverage {report['cohort_coverage_pct']}% "
              f"| overall churn {report['churn']['overall_churn_rate']}%")
        print("average retention curve:", report["average_retention_curve"][:7], "...")
        print("churn model:", report["churn_model"]["test_metrics"])
        print("re-engagement:", report["re_engagement"])
        pj = engine.export_json(report)
        pp = engine.export_pdf(report)
        print("exports:", pj, "|", pp)
