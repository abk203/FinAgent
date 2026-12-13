# FinAgent M3 offline evaluation

Run `python analyze.py /path/to/zipfile.zip` with Python and matplotlib installed. The script expects the exact uploaded ZIP layout. It validates IDs, metadata, model/backend and record counts, and calculates metrics using the M2 scoring rule. It makes no API calls.

- `combined_results.csv`: 810 saved final records, including per-record correctness and execution errors.
- `summary_metrics.csv`: per-cohort, system and severity statistics, including pooled and M3-only results. Detection columns are meaningful only for C under corruption. Token means exclude one missing usage record.
- `complexity_metrics.csv`: clean/corrupted metrics by complexity.
- `paired_bootstrap.csv`: question-level percentile bootstrap (5,000 resamples, seed 42).
- `verification_trace_review.csv`: 270 corrupted C traces, with exact numeric magnitude matching of successful calculator expressions after a matching verification mismatch. This is a heuristic; manually confirm causal interpretation. The matching mismatch flag agrees with logged injected_error_detected for all 270 records.
- PNG figures: 300 DPI, ready for inclusion in Overleaf.
- `overleaf_results.tex`: draft sections to integrate into your existing report; not a complete standalone LaTeX paper. Update after team scoring/attempt audit.

Important: no audited labels, teammate scoring code, full config files, or attempt history supplied. All 810 latest saved records are used; errors count as incorrect. M2 and M3 may differ in sampling and retry history. The pooled analysis is descriptive; report the independent M3 expansion separately. No claim of fully identical settings or retry policies can be made. The model name is taken from supplied logs. No external sources used for the numerical analysis.
