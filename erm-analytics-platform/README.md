# erm-analytics-platform

Analytics engineering platform for enterprise risk management in a dual-registered broker-dealer and investment adviser subject to FINRA and SEC oversight.

---

## Architecture

```mermaid
flowchart LR
    A[GRC REST API\nor Synthetic Data] -->|GRCClient| B[Extract]
    B --> C[Clean\nclean.py]
    C --> D[Derive\nderive.py]
    D --> E[Crosswalk\nFINRA Taxonomy]
    E --> F[Calibration Audit]
    F --> G[RADS Model]
    G --> H[KRI Evaluation]
    H --> I[(Parquet Output)]
    H --> J[Tableau Publisher]
    
    subgraph models[Models]
        G
        H
        K[Scoring Calibration]
    end
    
    subgraph quality[Quality]
        F
        L[DQ Checks]
        M[Completeness Report]
    end
    
    subgraph metrics[Metrics]
        N[Appetite Alignment]
        O[Action Plan Aging]
        P[Assessment Freshness]
        Q[Concentration]
    end
    
    I --> N
    I --> O
    I --> P
    I --> Q
```

Key outcomes from synthetic data (150 risks, seed=42):
- ~16-20 risks out of appetite across 8 risk categories; Technology and Cybersecurity carry the highest OOA concentration
- RADS model reveals severity distribution hidden by binary OOA classification: Critical and Significant breaches concentrate in Cybersecurity despite similar OOA counts across categories
- Calibration audit detects two injected problems: Technology department score compression (inherent_impact = 4 for 70% of Technology risks) and Regulatory/Compliance cross-department inconsistency (Compliance dept scores the category ~1 point higher than peers)
- Assessment staleness rate ~25% confirms that roughly 1 in 4 risk scores are outdated, flagging the metric reliability window

Project structure:
```
pipeline/    Extract (GRC client), transform (clean/derive/crosswalk), load (Parquet/Tableau)
models/      RADS scoring, KRI thresholds, calibration audit
metrics/     Appetite alignment, action plan aging, assessment freshness, concentration
quality/     DQ checks, calibration wrapper, completeness reporting
data/        Synthetic generators + FINRA regulatory reference data
tests/       Pytest suite: RADS model, KRI thresholds, DQ checks, derived fields
notebooks/   Four analytical notebooks: data overview, RADS walkthrough, KRI design, FINRA crosswalk
docs/        Metric catalog, data dictionary, design decisions
```

## Quickstart

```bash
git clone https://github.com/zferguson/portfolio
cd portfolio/erm-analytics-platform
pip install -e ".[dev,notebooks]"
make generate-data
make test
make ingest
```

## Module Overview

**pipeline/** — The ETL backbone. `extract/grc_client.py` operates in two modes: mock mode loads Parquet files from `data/synthetic/` (default, no credentials required); live mode authenticates to a GRC REST API with Bearer token and exponential backoff retry. The transform layer enforces three invariants: `clean.py` never drops rows silently (every dropped record is logged with reason), `derive.py` recomputes all scores from raw likelihood and impact values to prevent self-reported score manipulation, and `crosswalk.py` joins risks to the FINRA examination priority taxonomy using a two-pass keyword matching strategy.

**models/** — The analytical core. `rads.py` implements the Risk Appetite Deviation Score — a continuous breach severity measure normalized to [0, 1] that replaces binary OOA classification, enabling remediation queue prioritization. `kri_thresholds.py` defines six hardcoded KRIs with documented rationale; thresholds require a code change to modify, not a configuration edit, which ensures governance oversight. `scoring_calibration.py` detects three calibration failure patterns (score compression, cross-department inconsistency, staleness) and gates ratio-dependent metrics when the audit fails.

**metrics/** — Defensible analytical functions over the enriched risk inventory. `appetite_alignment.py` excludes OOA rate as a top-level KRI by design (see [Design Decisions](docs/design_decisions.md)). `action_plan_aging.py` provides aging buckets and overdue rate by priority. `assessment_freshness.py` measures staleness and scoring drift across assessment history. `concentration.py` enforces a minimum segment size of 5 to prevent misleading conclusions from thin strata.

**quality/** — The data integrity layer that runs before any metric computation. DQ checks run as a suite with a Protocol-based interface; the `DQReport.to_markdown()` method produces documentation-ready output. The calibration audit runs independently and writes a `calibration_report.md` artifact.

**data/** — `data/synthetic/` contains three deterministic generators (seed=42) that produce 150 risks, 300-450 assessments, and 180-220 action plans with intentional calibration problems for demonstration purposes. `data/regulatory/` contains the FINRA 2025 examination priority taxonomy used by the crosswalk.

## Design Principles

**Calibration-first.** Scoring calibration is checked before metric computation. Metrics that depend on relative score comparisons (RADS, cross-category analysis) are flagged as unreliable when calibration fails. This is not a performance optimization — it is a correctness gate.

**Derived fields are never self-reported.** Risk scores, OOA flags, and overdue status are computed by the pipeline from raw likelihood and impact values. If the GRC system stores derived fields, they are ignored. This prevents submitters from gaming their risk posture by manipulating derived values.

**Record type taxonomy.** Risks, assessments, and action plans are distinct record types with different analytical semantics. Closure rate and time-to-close metrics are valid for action plans; they are not valid for risks (risks are managed, not closed). Assessment metrics measure scoring history; risk metrics measure current portfolio state. Conflating these produces misleading KPIs.

See [docs/design_decisions.md](docs/design_decisions.md) for full rationale on each decision.
