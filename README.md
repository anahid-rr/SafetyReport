# Agentic Workplace Incident Triage

This project evaluates prompt-based and agentic approaches for converting workplace
incident narratives into structured safety records. The proposal is
`docs/Anahid_M2_Proposal.pdf`; the implementation baseline plan is
`docs/baseline_experiment_plan.md`.

## Research comparison

1. Zero-shot single prompt
2. Few-shot single prompt with instructions, examples, and schema
3. Extractor-validator-clarifier agentic pipeline

The source fields are `EventTitle`, `Part_of_Body_Title`, and `NatureTitle`.
Model targets use their grouped counterparts: `EventGroup`, `BodyPartGroup`,
and `NatureGroup`.

## Local data source

The OSHA incident CSV is stored in `data/raw/SIRDataDownload.csv`. It has been
imported into SQL Server:

- Database: `WorkplaceIncidentDB`
- Table: `dbo.SafetyIncident`
- Current imported rows: 1,084

SQL Server authentication can use the local Windows identity. Copy
`.env.example` to `.env` and provide an API key before running LLM experiments.

## Project setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e .
```

## Expected commands

```powershell
python -m safety_triage.data.prepare_sample
python -m safety_triage.data.prepare_experiment --existing-splits
python -m safety_triage.experiments.run_zero_shot --limit 3
python -m safety_triage.experiments.run_few_shot --limit 3
python -m safety_triage.experiments.run_few_shot --split development --limit 30 --seed 7374
python -m safety_triage.experiments.run_agents --limit 3
python -m safety_triage.experiments.run_agents --few-shot --limit 3
python -m safety_triage.experiments.run_agents --split development --limit 30
python -m safety_triage.experiments.run_agents --split development --few-shot --limit 30
python -m safety_triage.experiments.run_agents --few-shot --split development --limit 30 --extract-only
python -m safety_triage.evaluation.evaluate_results outputs/runs/<model>/<run_directory>
python -m safety_triage.evaluation.evaluate_agents outputs/runs/<model>/<agent_run_directory>
```

Use `--extract-only` to run a single extractor request per target record without
calling the validator or clarifier. It disables client retries so a
`--limit 30` run makes at most 30 API attempts. Its predictions can be scored
with `evaluate_results` for extraction accuracy.

For a development-set zero-shot versus few-shot accuracy comparison, run both
commands with the same `--split development --limit` so they score the same
deterministic sample. Use `evaluate_results` on each run directory to compare
per-field accuracy, F1, and exact-match rate. Development results are
exploratory; confirm any prompt improvement on held-out records.

The full agentic run uses the same model and LLM client for three sequential
calls per record: extraction, validation, and clarification. It saves each
stage's raw and parsed outputs in the run predictions. The extractor returns event, body-part, and
injury-nature labels from the canonical labels loaded from the prepared dataset.
The validator supplies evidence excerpts in its field findings. Cause is not an
output field because the source data has no cause target. The agent evaluator
summarizes validator findings and question counts; use `evaluate_results` to
measure extraction accuracy. Question relevance and completeness need separate
human review.
The agent runner defaults to a zero-shot extractor; `--few-shot` adds development-set
examples for the three labeled fields to the extractor prompt only. It selects up
to eight examples, prioritizing event, body-part, and injury-nature grouping
boundaries; any remaining examples are representative development examples. The
selected example IDs are recorded in the run manifest. `--split` chooses target
records (`held_out` by default, or `development`); development targets are
excluded from the few-shot examples.

The existing-splits command preserves the current 210/90 split membership and
writes versioned `*_grouped.csv` files, three source-category mapping audits, and
a human-review list under `data/processed`. It does not overwrite the original
split or dataset files. Baseline experiments load the versioned grouped files.
Review-flagged records retain their current canonical labels in the grouped files;
the proposed label is recorded for human adjudication and is not applied
automatically. Review flagged categories before running an extraction pipeline.
Regeneration requires the explicit `--overwrite-grouped` option. LLM runs require
`OPENAI_API_KEY` in `.env`.

The few-shot development command selects up to 30 seed-reproducible records while
prioritizing coverage across observed labels. Review-flagged records are excluded
from both the target sample and its demonstrations, and target records are never
reused as demonstrations. Metrics from this development sample are exploratory;
use held-out records for final evaluation.

## Safety Intelligence demo

Install the showcase dependency into the project environment and start the app
from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\streamlit.exe run demo\app.py
```

The app opens in offline DEMO / REPLAY mode and uses the prerecorded traces in
`demo\traces`; replay does not initialize the LLM client or make API calls. Select
LIVE EXECUTION explicitly and submit an incident to run the existing
extractor-validator-clarifier pipeline. Live mode requires the configured
`OPENAI_API_KEY` and processed experiment data. Approach Comparison displays
saved results for the same 90-record held-out sample.

After a replay or live pipeline run completes, the dashboard displays a draft
safety incident report with editable classifications, human-review status, the
original narrative, and a printable preview. Use **Download report as PDF** to
export the report; incident date and location show as “Not provided” when absent
from the available pipeline data.
