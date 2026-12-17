# Project instructions

Keep `CLAUDE.md` under 50 lines and under 500 words.

The goal is synthetic lethality (SL) ranking in unseen cell lines and on unseen pairs.
Report SL first. GeneEffect is an intermediate target. Call scRNA-seq **basal** and
other line data **context inputs**. Name models by function, with code labels once.

## Read only what the task needs

- Research decisions follow `docs/01-blueprint.md` §3, `docs/03-geneeffect-protocol.md`
  §5 or `docs/04-sl-ranking-protocol.md` §3. Read the relevant `docs/data/` card before
  using a dataset. Check the split revision before comparing results.
- See README for the default and CM-MIS status. Before you plan or run an experiment,
  search the registry (`results/registry.sqlite`):
  `uv run python -m src.experiments.registry search "<topic>" --json`,
  then `show` or `compare §N`. Results and
  `docs/specs/` are local. Keep decisions with people. Never gate runs on model quality.
- One null run does not close a route. Diagnose it first. Choose losses by rationale.
  Limit a new objective question to two arms at three seeds. No new mining or OHEM.

## Changes

- Baseline code changes with the README test command. Check skipped tests.
  Preserve strict config and manifest checks.
- At the end of each implementation wave, update all related documents, including
  the README. Replace outdated text in place. Do not append a history of changes.
- When plans change, update
  `docs/05-research-roadmap.md` by numbered question and approach, completed tasks first.
  Use `results-report` for results and `hpc-execution` for GPU work.
- For each implementation wave from a written spec, run `codex review` in the background
  with the spec path and base commit in the prompt. Use a fresh CODEX_HOME with auth,
  the project model and effort, and approval_policy "never". Check findings against code.
  Skip this for small changes and docs.
- Commit and push each verified, self-contained change to the current branch's
  upstream without waiting for a prompt, unless the user requests local work only.
  Review the staged diff first. Exclude unrelated edits and unfinished work.
  Use Conventional Commits. Verify the remote commit. Never force-push.
- Merge finished branches into main after tests, lint,
  required reviews and applicable H20 checks. Push main and delete the finished branch.
