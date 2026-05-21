# Metric Catalog

All metrics are computed over the enriched risk inventory produced by the pipeline. Metrics marked as having a calibration dependency should be treated with caution when `scoring_calibration.run_calibration_audit()` returns `passed=False`.

---

## Appetite Alignment (`metrics/appetite_alignment.py`)

| Metric | Module | Formula / Logic | Calibration Dependency | Intended Use | Notes |
|--------|--------|-----------------|------------------------|--------------|-------|
| `ooa_count` | `appetite_alignment` | `sum(ooa_flag)` — count of risks where `residual_score > appetite_threshold` | None — count is not ratio-dependent | Top-level ELT KRI (KRI-001); absolute measure of out-of-appetite risks in the portfolio | `ooa_flag` is always derived downstream; self-reported flags are ignored |
| `ooa_by_category` | `appetite_alignment` | Group by `risk_category`; compute `ooa_count`, `total_risks`, `ooa_pct` per group; sort by `ooa_count` descending | Moderate — `ooa_pct` within a category is unreliable if calibration fails for that category | Actionable segmentation for remediation prioritization; identifies which risk categories carry the highest OOA concentration | Returns DataFrame with `risk_category`, `ooa_count`, `total_risks`, `ooa_pct` |
| `ooa_by_department` | `appetite_alignment` | Group by `department`; compute `ooa_count`, `total_risks`, `ooa_pct` per group; sort by `ooa_count` descending | Moderate — cross-department inconsistency finding invalidates `ooa_pct` comparisons across departments | Departmental accountability reporting; identifies which business units have the most risks operating outside appetite | Returns DataFrame with `department`, `ooa_count`, `total_risks`, `ooa_pct` |
| `ooa_persistence` | `appetite_alignment` | Filter risks where `ooa_flag=True` AND `days_since_assessed >= days_threshold` (default 60); sort by `days_since_assessed` descending | None for count; staleness finding flags that persistent OOA may reflect stale scoring rather than genuine persistence | KRI-002 numerator; identifies OOA risks that have not been resolved within the standard remediation window | `days_threshold` parameter defaults to 60 days; configurable per call |

---

## Action Plan Aging (`metrics/action_plan_aging.py`)

| Metric | Module | Formula / Logic | Calibration Dependency | Intended Use | Notes |
|--------|--------|-----------------|------------------------|--------------|-------|
| `overdue_actions` | `action_plan_aging` | Filter action plans where `action_plan_overdue_flag=True`; flag set where `due_date < today` AND `status not in {Completed, Cancelled}` | None — overdue determination is date-based, not score-based | Base filter used by all other aging metrics; returns full DataFrame of overdue records for drill-down | `action_plan_overdue_flag` is always derived downstream from `due_date` and `status` |
| `overdue_by_priority` | `action_plan_aging` | Count overdue action plans grouped by `priority`; sort High → Medium → Low | None | Priority-stratified view of overdue backlog; supports escalation triage | Returns DataFrame with `priority`, `overdue_count` |
| `avg_days_overdue` | `action_plan_aging` | `mean(days_overdue)` over overdue action plans; optional filter by `priority` tier | None | KRI-004 value input — average aging of overdue high-priority actions; reflects remediation execution discipline | Returns `0.0` if no overdue plans match the filter; `days_overdue` is `(today - due_date).days` for overdue items, else 0 |
| `aging_distribution` | `action_plan_aging` | Bucket `days_overdue` into `[0–30, 31–60, 61–90, 90+]` bins; compute count and pct per bucket | None | Visualizes aging spread; distinguishes recently-overdue from chronically-overdue action plans | Returns DataFrame with `bucket`, `count`, `pct`; empty DataFrame if no overdue plans |
| `high_severity_overdue_rate` | `action_plan_aging` | Fraction of high-severity risks (residual_score >= 12) that have at least one overdue action plan | None for overdue determination; high-severity threshold (12) is independent of calibration | KRI-003 value input; directly measures whether the most critical risks have slipping remediation commitments | Requires both `actions_df` and `risks_df`; returns `0.0` if no high-severity risks exist |

---

## Assessment Freshness (`metrics/assessment_freshness.py`)

| Metric | Module | Formula / Logic | Calibration Dependency | Intended Use | Notes |
|--------|--------|-----------------|------------------------|--------------|-------|
| `stale_assessments` | `assessment_freshness` | Filter risks where `days_since_assessed > threshold_days` (default 90) | Staleness finding in calibration audit directly flags when this metric is structurally elevated | Returns the subset of stale risks for drill-down; precursor to `staleness_rate` | Default threshold 90 days matches the calibration audit's staleness check and KRI-005 |
| `staleness_rate` | `assessment_freshness` | `count(days_since_assessed > threshold_days) / total_risks` | Direct — KRI-005 is unreliable when calibration's staleness check fires, because elevated staleness is both the calibration problem and the metric | KRI-005 value input; fraction of the risk inventory with outdated scores | Returns rate in [0, 1]; returns `0.0` on empty DataFrame |
| `freshness_by_department` | `assessment_freshness` | Group by `department`; compute `stale_count` (sum of `staleness_flag`) and `staleness_rate` per department; sort by `staleness_rate` descending | Moderate — cross-department staleness comparison is valid even when overall staleness is elevated | Identifies which departments are consistently late on reassessments; supports targeted governance follow-up | Returns DataFrame with `department`, `total_risks`, `stale_count`, `staleness_rate` |
| `scoring_drift` | `assessment_freshness` | Per risk: `drift = latest_residual_score - first_residual_score` across assessment history; sort by `abs(drift)` descending | High — drift comparisons across categories are invalid under cross-department inconsistency finding | Identifies risks whose severity trajectory has changed most significantly over time; supports reassessment prioritization | Requires assessments DataFrame with `assessment_date` and `residual_score`; risks with only one assessment have `drift=0` |

---

## Concentration (`metrics/concentration.py`)

All concentration metrics enforce `MIN_SEGMENT_SIZE = 5`. Segments with fewer than 5 records are suppressed with a logged warning to prevent statistically thin strata from producing misleading rates.

| Metric | Module | Formula / Logic | Calibration Dependency | Intended Use | Notes |
|--------|--------|-----------------|------------------------|--------------|-------|
| `dept_severity_matrix` | `concentration` | Pivot table: `department × rads_tier`, count of risks per cell; suppress departments with < 5 risks | High — requires `rads_tier` column from `add_rads_columns()`; RADS scores are unreliable under score compression or cross-department inconsistency findings | Reveals which departments carry the most severe risk breaches; exposes severity distribution hidden by binary OOA counts | Requires `rads_tier` column; raises `ValueError` if absent; call `add_rads_columns()` first |
| `owner_overdue_concentration` | `concentration` | Per owner: count overdue and total action plans; compute `overdue_rate`; suppress owners with < 5 total action plans | None | Identifies individual owners with concentrated overdue backlogs; supports targeted performance management | Returns DataFrame with `owner`, `overdue_count`, `total_count`, `overdue_rate` |
| `category_ooa_concentration` | `concentration` | Group by `risk_category`; compute `ooa_count`, `total_risks`, `ooa_pct`; suppress categories with < 5 risks | Same as `ooa_by_category` — `ooa_pct` comparisons across categories are unreliable under calibration failure | Concentration-safe version of `ooa_by_category`; preferred for ELT reporting where thin categories could distort summary views | Functionally similar to `ooa_by_category` but with minimum segment enforcement; use this for ELT-facing output |

---

## Excluded Metrics

| Metric | Reason for Exclusion |
|--------|----------------------|
| `ooa_rate` | Excluded from top-level KRI set. Denominator (total risks) reflects inventory comprehensiveness, not exposure. A well-documented portfolio with many low-severity risks will show a higher rate than a poorly-documented portfolio with few documented high-severity risks. Firms are thereby penalized for rigorous documentation and rewarded for incomplete risk registries, making the metric gameable without changing actual risk posture. Use `ooa_count` for absolute monitoring and `ooa_by_category` for actionable segmentation. |
