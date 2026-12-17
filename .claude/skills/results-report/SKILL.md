---
name: results-report
description: Use for experiment results, comparisons, run pages and research status.
---

# Report results

Use copied metrics and the split for that run. Check earlier decisions with
`uv run python -m src.experiments.registry compare §25` (replace §25 as needed).
Give config, host, SHA and seeds. Report SL before the reader's GeneEffect scores.

Follow `docs/04-sl-ranking-protocol.md` §3. For seeds 0, 1 and 2, use the mean
of the individual runs. Exclude ensembles. Label seed-0 screens as development.
Show one row per named model or control in each table.

1. Four-metric mean on validation, all test lines and test lines without GeneEffect.
2. Normalized AUPRC, AUROC, recall and NDCG at 10% on both test sets.

Caption each table with benchmark, split, metric and direction. Give paired line
bootstrap intervals separately. Only validation selects. Never compare models
by the subset without GeneEffect. End with short findings supported by the tables.

## Record a run

- Keep copied reports, machine-readable metrics and a self-contained `summary.html`
  in local `results/<run>/`. Include the question, models, provenance, UTC times,
  source links and results. Use local SVG figures. Check that the page renders with the Chrome tool or a
  headless browser. Do not use `open`.
- Record benchmark revision, date, status, outcome and the user's decision and
  rationale in `results/_registry/studies.yaml`. Omit unknowns and metric values.
  Run the registry's `update` and `verify` commands. Report failures.
- Update `results/status.html` only on request. When a design finishes, update
  `model-status.html` with the design, figure and both test sets. Keep validation
  in the run record. Change protocols only for methods, metrics, rules or defaults.
