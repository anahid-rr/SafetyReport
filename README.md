# Agentic Workplace Incident Triage

This project evaluates prompt-based and agentic approaches for converting workplace
incident narratives into structured safety records. The proposal is
`docs/Anahid_M2_Proposal.pdf`; the implementation baseline plan is
`docs/baseline_experiment_plan.md`.

## Research comparison

1. Zero-shot single prompt
2. Few-shot single prompt with instructions, examples, and schema
3. Extractor-validator-clarifier agentic pipeline

The primary target fields are `EventTitle`, `Part_of_Body_Title`, and
`NatureTitle`. Labels and model outputs are measured separately for each field.

## Local data source

The OSHA incident CSV is stored in `data/SIRDataDownload.csv`. It has been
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
python -m safety_triage.data.prepare_experiment
python -m safety_triage.experiments.run_zero_shot --limit 3
python -m safety_triage.experiments.run_few_shot --limit 3
python -m safety_triage.experiments.run_agents --limit 3
python -m safety_triage.evaluation.evaluate_results outputs/runs/<model>/<run_directory>
python -m safety_triage.evaluation.evaluate_agents outputs/runs/<model>/<agent_run_directory>
```

The agentic run uses the same model and LLM client for three sequential calls:
extraction, validation, and clarification. It saves each stage's raw and parsed
outputs in the run predictions. Event, body-part, and injury-nature values use the
existing canonical labels. Cause is a separate nullable, evidence-grounded
description because the current source data has no canonical cause field; cause is
therefore not scored as a classification label. The agent evaluator summarizes
validator findings and question counts; question relevance and completeness need
separate human review.

Prepare the processed sample and split before running experiments. LLM runs require
`OPENAI_API_KEY` in `.env`.
