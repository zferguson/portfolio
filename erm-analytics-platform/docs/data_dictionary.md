# Data Dictionary

Three record types flow through the pipeline: **Risks**, **Assessments**, and **Action Plans**. These are distinct analytical entities with different update cadences, different valid metrics, and different relationships to each other. Risks represent the current portfolio state; assessments represent scoring history for a given risk; action plans represent remediation commitments attached to out-of-appetite risks.

Fields marked `Derived? = Yes` are computed by `pipeline/transform/derive.py` and overwrite any values that may exist in the source system. Self-reported derived values are never trusted.

---

## Risks

| Field | Record Type | Python Type | Description | Derived? | Notes |
|-------|-------------|-------------|-------------|----------|-------|
| `risk_id` | Risk | `str` (UUID) | Unique identifier for the risk record | No | Primary key; records with null `risk_id` are dropped in `clean.py` |
| `risk_name` | Risk | `str` | Descriptive name of the risk | No | Used in FINRA crosswalk keyword scan (Pass 2) |
| `risk_category` | Risk | `str` | Risk taxonomy category; must be one of the eight categories in `APPETITE_THRESHOLDS` | No | Records with unrecognized categories are dropped in `clean.py`; valid values: Operational, Technology, Regulatory/Compliance, Financial, Strategic, Third-Party, Conduct, Cybersecurity |
| `department` | Risk | `str` | Owning business unit or department | No | Used in calibration audit cross-department inconsistency check and concentration metrics |
| `owner` | Risk | `str` | Named individual responsible for managing the risk | No | Used in `owner_overdue_concentration` metric |
| `inherent_likelihood` | Risk | `int` | Likelihood of the risk occurring absent controls, on a 1–5 scale | No | Raw input; never overwritten by pipeline |
| `inherent_impact` | Risk | `int` | Severity of impact absent controls, on a 1–5 scale | No | Raw input; used in calibration score compression check |
| `inherent_score` | Risk | `int` | Inherent risk score: `inherent_likelihood × inherent_impact` | Yes | Recomputed by `derive.py`; range 1–25; self-reported value is ignored |
| `residual_likelihood` | Risk | `int` | Likelihood after application of controls, on a 1–5 scale | No | Raw input; must be <= `inherent_likelihood` |
| `residual_impact` | Risk | `int` | Impact after application of controls, on a 1–5 scale | No | Raw input; must be <= `inherent_impact` |
| `residual_score` | Risk | `int` | Residual risk score: `residual_likelihood × residual_impact` | Yes | Recomputed by `derive.py`; range 1–25; compared against `appetite_threshold` to set `ooa_flag` |
| `appetite_threshold` | Risk | `int` | Category-specific risk appetite threshold from `APPETITE_THRESHOLDS` | Yes | Looked up from `models/rads.py` by `risk_category`; not stored in source system |
| `ooa_flag` | Risk | `bool` | True if `residual_score > appetite_threshold` | Yes | Recomputed by `derive.py`; self-reported value is always overwritten |
| `last_assessed_date` | Risk | `datetime` | Date of the most recent risk assessment | No | Parsed and validated in `clean.py`; used to compute `days_since_assessed` |
| `created_date` | Risk | `datetime` | Date the risk record was created in the GRC system | No | Parsed in `clean.py`; used for portfolio age analysis |
| `status` | Risk | `str` | Current record status; typically "Active" or "Under Review" | No | Not used in metric computation; informational only |
| `days_since_assessed` | Risk | `int` | Number of days elapsed since `last_assessed_date` | Yes | Computed by `derive.py` as `(today - last_assessed_date).days` |
| `staleness_flag` | Risk | `bool` | True if `days_since_assessed > 90` | Yes | Computed by `derive.py`; threshold matches calibration audit and KRI-005 |
| `rads_score` | Risk | `float` | Risk Appetite Deviation Score: normalized breach severity in [0, 1] | Yes | Added by `models/rads.add_rads_columns()`; 0.0 for within-appetite risks; formula: `(residual_score - threshold) / (25 - threshold)` |
| `rads_tier` | Risk | `str` | Severity tier label derived from `rads_score` | Yes | Added by `models/rads.add_rads_columns()`; one of: Within Appetite, Minor Breach, Moderate Breach, Significant Breach, Critical Breach |

---

## Assessments

| Field | Record Type | Python Type | Description | Derived? | Notes |
|-------|-------------|-------------|-------------|----------|-------|
| `assessment_id` | Assessment | `str` (UUID) | Unique identifier for the assessment record | No | Primary key; records with null `assessment_id` are dropped in `clean.py` |
| `risk_id` | Assessment | `str` (UUID) | Foreign key to the parent risk record | No | Orphaned assessments (no matching risk) are dropped in `clean.py` when `valid_risk_ids` is provided |
| `assessment_date` | Assessment | `datetime` | Date the assessment was conducted | No | Parsed in `clean.py`; used to compute `scoring_drift` and ordering in `freshness` metrics |
| `assessor` | Assessment | `str` | Name of the individual who conducted the assessment | No | Not used in current metric computation; retained for audit trail |
| `inherent_likelihood` | Assessment | `int` | Inherent likelihood score recorded at assessment time, 1–5 | No | Point-in-time snapshot; may differ from current risk record value |
| `inherent_impact` | Assessment | `int` | Inherent impact score recorded at assessment time, 1–5 | No | Point-in-time snapshot |
| `inherent_score` | Assessment | `int` | `inherent_likelihood × inherent_impact` at assessment time | No | Historical snapshot; not recomputed by pipeline (assessments are read-only history) |
| `residual_likelihood` | Assessment | `int` | Residual likelihood after controls at assessment time, 1–5 | No | Point-in-time snapshot |
| `residual_impact` | Assessment | `int` | Residual impact after controls at assessment time, 1–5 | No | Point-in-time snapshot |
| `residual_score` | Assessment | `int` | `residual_likelihood × residual_impact` at assessment time | No | Used in `scoring_drift` computation; historical snapshot |
| `notes` | Assessment | `str` | Free-text notes from the assessor | No | Not used in metric computation; retained for audit trail |

---

## Action Plans

| Field | Record Type | Python Type | Description | Derived? | Notes |
|-------|-------------|-------------|-------------|----------|-------|
| `action_plan_id` | Action Plan | `str` (UUID) | Unique identifier for the action plan record | No | Primary key; records with null `action_plan_id` are dropped in `clean.py` |
| `risk_id` | Action Plan | `str` (UUID) | Foreign key to the parent risk record | No | Orphaned action plans are dropped in `clean.py` when `valid_risk_ids` is provided |
| `title` | Action Plan | `str` | Description of the remediation action | No | Informational; not used in metric computation |
| `owner` | Action Plan | `str` | Named individual responsible for executing the action plan | No | Used in `owner_overdue_concentration` metric |
| `department` | Action Plan | `str` | Department responsible for the action plan | No | Available for departmental overdue analysis |
| `due_date` | Action Plan | `datetime` | Committed completion date for the remediation action | No | Parsed in `clean.py`; used in `action_plan_overdue_flag` and `days_overdue` computation |
| `status` | Action Plan | `str` | Current status; one of: Open, In Progress, Completed, Cancelled | No | Terminal statuses (Completed, Cancelled) exclude the record from overdue computation |
| `priority` | Action Plan | `str` | Remediation priority tier: High, Medium, or Low | No | Used in `overdue_by_priority`, `avg_days_overdue` filter, and KRI-003/KRI-004 |
| `created_date` | Action Plan | `datetime` | Date the action plan was created | No | Parsed in `clean.py`; available for time-to-create analysis |
| `completed_date` | Action Plan | `datetime` (nullable) | Date the action plan was completed; null for open plans | No | Null for non-completed records; available for time-to-close analysis |
| `days_overdue` | Action Plan | `int` | Number of days past `due_date`; 0 for non-overdue records | Yes | Computed by `derive.py` as `(today - due_date).days` clipped to 0 for non-overdue records |
| `action_plan_overdue_flag` | Action Plan | `bool` | True if `due_date < today` AND `status not in {Completed, Cancelled}` | Yes | Recomputed by `derive.py`; self-reported value is always overwritten |
