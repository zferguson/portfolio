# Design Decisions

---

## 1. Why RADS Instead of Binary OOA Classification

Binary out-of-appetite classification answers one question: is this risk's residual score above the threshold? It does not answer a more important question: by how much? Two risks can both be classified OOA while representing dramatically different situations — one barely exceeds its threshold, another sits at the theoretical maximum of the scoring scale. Treating them identically in the remediation queue misallocates limited remediation resources, understates the most severe breaches to senior leadership, and makes it impossible to track whether the portfolio is improving or worsening within the OOA population over time.

The Risk Appetite Deviation Score normalizes breach magnitude to [0, 1] using the formula `(residual_score - threshold) / (25 - threshold)`, where the denominator is the maximum possible deviation space above the threshold rather than the maximum observed deviation. This choice is deliberate: using the theoretical maximum makes RADS scores comparable across risk categories with different appetite thresholds and stable over time regardless of how the portfolio composition changes. A RADS score of 0.8 in the Cybersecurity category means the same thing in a portfolio with 20 Cybersecurity risks as in one with 5.

The five severity tiers — Within Appetite, Minor Breach, Moderate Breach, Significant Breach, Critical Breach — are designed to map to escalation protocols rather than to describe statistical distributions. A Critical Breach (RADS > 0.75) is defined as requiring immediate executive notification, not as being in the top quartile of the OOA population. This makes the tier labels actionable rather than descriptive, and means the tiers remain meaningful even if the portfolio's risk profile improves significantly over time.

---

## 2. Why OOA Rate Is Excluded from the ELT KRI Set

OOA rate — the fraction of documented risks that are out of appetite — seems like a natural summary statistic. It is not. The denominator is total documented risks, which measures how thoroughly the firm has inventoried and formally documented its risk exposure, not the magnitude of that exposure. A firm that maintains a comprehensive, well-documented risk registry covering 200 risks, most of them low-severity and within appetite, will report a lower OOA rate than a firm whose registry contains only 30 risks, all of them severe. The second firm is almost certainly worse-managed, but its OOA rate looks better.

This creates a perverse incentive: reducing documentation scope improves the KPI. Risk owners in a firm that uses OOA rate as a top-level ELT metric have a structural incentive to keep the risk registry small and to avoid formally documenting emerging risks until they are understood well enough to be managed into appetite. This is the opposite of what a risk governance program should encourage. The absolute OOA count (`ooa_count`) does not suffer from this problem — adding a new within-appetite risk to the registry does not change it. Category-level OOA segmentation provides actionable insight without the denominator problem.

---

## 3. Why Derived Fields Must Not Be Self-Reported

The pipeline recomputes every derived field — composite scores, OOA flags, overdue status — from raw inputs rather than accepting pre-computed values from the GRC system. The rationale has three components that are worth separating.

The first is integrity. GRC systems that store derived fields alongside raw inputs create an attack surface: any submitter who understands the scoring formula and the appetite threshold can report raw inputs that technically justify a within-appetite classification while their actual risk posture warrants an OOA determination. This is not a theoretical concern. Score inflation in risk self-assessments is well-documented in the ERM literature, and the gap between inherent and residual scores in most GRC inventories reflects optimism about control effectiveness as much as it reflects genuine measurement. Deriving scores in the pipeline, controlled by the analytics team, eliminates this attack surface entirely.

The second is consistency. When threshold values or scoring formulas change — which they do, because risk appetite evolves — a pipeline that recomputes derived fields automatically applies the new formula to all records on the next run. A system that stores self-reported derived values requires a manual update campaign that is error-prone and leaves the inventory in an inconsistent state until completed.

The third is auditability. When a regulator asks why a specific risk was or was not classified OOA on a particular date, the answer should be derivable from the pipeline's code and the raw inputs stored in the GRC system. Self-reported derived fields break this audit chain: the answer becomes "because the submitter entered that value," which is not a defensible response.

---

## 4. Why Calibration Auditing Runs Before Metric Computation

The calibration audit is positioned as a gate in the pipeline — it runs after derivation but before the RADS model and metric computation — because calibration failures do not merely add noise to output metrics; they make specific metrics structurally invalid. The distinction matters. A metric with random noise can still be directionally correct; a metric computed from systematically biased inputs produces directionally wrong conclusions with high confidence.

Score compression is the most common calibration failure in practice. When assessors in a department anchor to a default impact value — assigning 4 out of 5 to every risk rather than differentiating severity — the residual scores for that department cluster artificially. RADS scores computed from these compressed inputs will understate severity for the high-impact risks in that department and overstate it for the low-impact ones. Cross-department severity comparisons, which are a primary use case for the `dept_severity_matrix` metric, become invalid.

Cross-department inconsistency is subtler. When the same risk category is scored materially differently across departments, the RADS scores for that category are not comparable even though the formula treats them symmetrically. A Regulatory/Compliance risk scored by the Compliance department at mean impact 4 and the same category scored by the Technology department at mean impact 2.5 produces RADS scores that suggest the Compliance department's risks are more severe when the difference may reflect assessor calibration rather than actual severity.

The pipeline flags these conditions and continues rather than halting, because the business may need to see metrics from a degraded inventory. But the CalibrationReport is written to `output/` as an artifact, and downstream metric consumers are expected to check it before publishing results.

---

## 5. Why Parquet Over a Relational Database for This Pipeline

The choice of Parquet as the pipeline's landing layer rather than a relational database reflects the access pattern and operational context of this specific use case. The risk inventory is small — hundreds to low thousands of records across three record types — and the dominant access pattern is bulk analytical reads: load the full inventory, apply vectorized transformations, compute aggregate metrics. This is precisely the access pattern that columnar formats are optimized for and the one that relational databases handle least efficiently relative to their operational overhead.

More concretely: a relational database would require running and maintaining a database server, managing schema migrations as the pipeline evolves, handling connection pooling, rotating credentials, and managing backups. None of these are technically difficult, but all of them add operational surface area that needs to be maintained. For a pipeline that runs on a schedule and writes to a BI tool, the additional complexity of a database provides no benefit that Parquet does not provide more simply. The Parquet files are self-describing, portable, and readable by every analytical tool in the ecosystem without a database driver or connection string.

The tradeoff is that Parquet files do not support concurrent writes, transactional updates, or row-level queries efficiently. If the pipeline were extended to support near-real-time updates from the GRC system — where individual risk records update throughout the day and the analytics layer needs to reflect those updates with low latency — the access pattern would shift toward something a database handles better. That extension would warrant revisiting the storage layer. At the current scale and cadence, it would not.

---

## 6. Why the Crosswalk Is a Reference Table, Not Hardcoded Logic

The FINRA examination priority taxonomy changes annually. FINRA publishes updated examination priorities in January of each year, and the specific themes, subthemes, and emphasis areas shift to reflect current regulatory concerns. In the 2025 priorities, topics like AI governance, digital assets, and complex product supervision received increased attention relative to prior years. Hardcoding the crosswalk logic — embedding category-to-theme mappings and keywords directly in pipeline code — would require a code change every time FINRA updates its taxonomy, conflating a regulatory content update with a code deployment.

The reference table approach separates the regulatory content (`data/regulatory/crosswalk/finra_theme_taxonomy.csv`) from the matching logic (`pipeline/transform/crosswalk.py`). Updating the taxonomy for a new FINRA examination year requires editing the CSV and rerunning the pipeline. The matching logic does not change. This is the correct separation of concerns: the taxonomy is data, and data updates should not require code changes.

The two-pass matching strategy within the crosswalk — exact category match first, keyword scan of risk names second — reflects a precision-recall trade-off that is made explicit rather than hidden. Exact category matching is highly reliable for risks whose categories map cleanly to FINRA themes (Cybersecurity to Technology and Cybersecurity risks, Regulatory/Compliance to Sales Practices and Supervision). Keyword scanning extends coverage to risks in generic categories whose names contain theme-specific terminology. The fallback to "Unclassified" for unmatched risks, combined with logged match rates, makes the coverage and quality of the crosswalk observable on every pipeline run.
