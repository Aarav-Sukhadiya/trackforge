---
name: diagnose-run
description: One iteration of the TrackForge training diagnostics loop for a run folder (runs/<run_id>). Reads new log events, and only when there is a reason (new check failure, watchdog warning, plateau, 10M-step routine pass, or run end) exports the data, starts the read-only train-diagnostician subagent, and writes its report to runs/<id>/diagnostics/. Meant for `/loop 20m /diagnose-run runs/<run_id>`.
argument-hint: runs/<run_id>
---

# diagnose-run

Argument: the run folder, e.g. `runs/ppo-20261209-210000`. Call it `RUN` below. Work from the repo root.

This iteration observes the run; it never changes it. Do not stop, resume or restart training, do not touch `RUN/ckpt/`, do not edit code or configs, and never read `results/heldout/`.

## 1. Read the new events (cheap; most wake-ups end here)

```bash
uv run trackforge diag events RUN
```

It prints JSON: `global_step`, `running`, `ended`, `last_report_step`, new `requests`, `known_findings` (open or dismissed), `should_diagnose` and `reasons`.

## 2. Decide whether to go further

`should_diagnose` is already the rule from the PRD: a `diagnose_request` for a check that is not an open or dismissed finding, any watchdog or plateau request, at least 10M steps since the last report (routine pass), or the run has ended and has no final pass yet.

If it is false, print one line and stop, with no subagent and no report:

`RUN · step <global_step> · no new events · <running|stopped>`

## 3. Export the data

```bash
uv run trackforge diag export RUN
uv run trackforge diag check RUN > RUN/diagnostics/check-<global_step>.json
```

`diag check` exits 1 when a check fails; that is expected, the JSON is still written.

## 4. Start the subagent

Start the `train-diagnostician` subagent (Agent tool, `subagent_type: train-diagnostician`). Give it these paths and facts, not file contents:

- the export: `RUN/diagnostics/export-<global_step>.json`
- the full check output: `RUN/diagnostics/check-<global_step>.json`
- the resolved config: `RUN/config.yaml`
- the previous report: the highest-numbered `RUN/diagnostics/<step>.md`, if any
- the findings so far: `RUN/diagnostics/findings.json`, if any (open and dismissed ones)
- the run's git commit (`git.commit` in the first `run_start` event of `RUN/logs/train.jsonl`), so it can run `git diff <commit>`
- `reasons` from step 1, and whether this is the final pass

## 5. Write the report

The subagent returns a `<report>` block (Markdown) and a `<findings>` block (JSON). You, the main session, write the files:

1. `RUN/diagnostics/<global_step>.md` ← the report text, unchanged.
2. `RUN/diagnostics/findings.json` ← merge the returned findings into the existing file by `id`:
   - keep `"status": "dismissed"` on any finding a human dismissed, whatever the subagent says;
   - keep the original `first_seen_step`;
   - set `"last_report_step": <global_step>`, and on the final pass also `"final_pass_step": <global_step>`.

   File shape: `{"last_report_step": int, "final_pass_step": int|null, "findings": [{"id", "check", "title", "severity", "status", "first_seen_step", "last_seen_step", "confidence"}]}`. `check` is the check name for check-driven findings, else null.
3. Print one status line: `RUN · step <global_step> · <healthy|degraded|blocked> · <n new>, <n open> findings · report <path>`.
4. If any finding has severity `blocker`, also send a desktop notification:
   `notify-send -u critical "TrackForge <run_id>" "<status line>"` (skip silently if `notify-send` is missing).

## Fixes

Findings are proposals. For a confirmed logic bug, offer a fix; prepare it (with a regression test, on a separate git branch) only after the human approves. The running training is never changed. A human dismisses a finding by setting its status to `dismissed` in `findings.json`; a dismissed check failing again does not start the subagent.
