# Agentic Triage for Workplace Incident Narratives
## From unstructured text to structured, evidence-linked safety reports

- **Project:** Safety Intelligence
- **Presenter:** Anahid Raisrohani
- **Affiliation:** Northeastern University · IE 7374 Generative AI

## Motivation

- Workplace incident reports begin as free-text narratives
- Safety analysis depends on consistent event, body-part, and injury labels
- Manual coding can be time-consuming and vary between reviewers
- Incorrect labels can distort safety analysis and reporting
- **Goal:** Evaluate LLM-supported triage with evidence and explicit human review

## Research Question

- Can an extractor–validator–clarifier workflow improve incident-triage reliability over single-prompt LLM approaches?
- **Targets:** Event type · Body part · Injury nature
- **Additional output:** Validator evidence excerpts · Follow-up questions
- **Not an autonomous reporting or decision-making system**

## Data & Methods

- **Source:** OSHA Severe Injury Reports
- **Prepared sample:** 300 records
- **Development split:** 210 records
- **Held-out evaluation:** 90 records
- **Model:** GPT-5.4-mini · Temperature 0
- **Same model, labels, and held-out records across four configurations**
- No task-specific model fine-tuning
- Few-shot examples selected deterministically from development data

### Compared Approaches

- Zero-shot single prompt · One model call
- Few-shot single prompt · One model call + 3 examples
- Zero-shot agentic pipeline · 3 sequential model calls
- Few-shot agentic pipeline · 3 sequential model calls + 3 extractor examples

### System Architecture

- Incident narrative + canonical label vocabulary
- **Single-prompt path:** Instructions → GPT-5.4-mini → structured labels + evidence
- **Agentic path:**
  - Extractor → three candidate labels
  - Validator → label checks, evidence excerpts, unresolved fields
  - Clarifier → targeted questions for unresolved fields
- Structured predictions + run manifests
- Evaluation against held-out labels
- Streamlit showcase → offline prerecorded replay or explicitly selected live mode
- Live follow-up answers → supplemental details → pipeline rerun

## Results

- **90 held-out incidents · 3 scored fields · 4 configurations**
- **Best exact match:** Few-shot agentic · **41.11% (37/90)**
- Exact match requires all three labels to be correct
- **Across individual fields:** 203/270 labels correct · **75.19%**
- **Few-shot agentic field accuracy:**
  - Event type: **60.00%**
  - Body part: **84.44%**
  - Injury nature: **81.11%**
- **Few-shot agentic macro-F1:**
  - Event type: **54.85%**
  - Body part: **84.92%**
  - Injury nature: **75.63%**

### Exact-Match Comparison

- Zero-shot single prompt: **38.89% (35/90)**
- Few-shot single prompt: **40.00% (36/90)**
- Zero-shot agentic: **40.00% (36/90)**
- Few-shot agentic: **41.11% (37/90)**
- Few-shot agentic vs. zero-shot agentic: **+1.11 percentage points**

### What the Results Mean

- Body-part classification was strongest in the final run
- Few-shot agentic nature macro-F1 exceeded zero-shot agentic by **6.69 points**
- Few-shot examples did not improve every field or metric
- Differences are descriptive; no paired significance test was performed
- Small, imbalanced held-out sample limits generalization claims

## Error Analysis & Limitations

- Explicit injury wording can suggest a label that conflicts with dataset taxonomy
- Multi-region injuries can be mapped to an intuitive but incorrect body-part group
- Evidence support does not guarantee agreement with ground-truth coding conventions
- Validator findings and question counts have not been independently human-rated
- One model · One 90-record test set · No repeated-seed analysis
- No controlled redaction study or human question-quality study
- Not validated for operational use

## Demonstration

- **Offline replay:** Prerecorded pipeline traces · No API calls
- **Live mode:** Explicit user selection · Actual extractor–validator–clarifier pipeline
- Inspect extracted fields, evidence, validation findings, and clarification questions
- Submit clarification answers and rerun the live workflow
- Compare saved zero-shot, few-shot, and agentic results
- **Use case:** Human-reviewed decision support, not replacement for safety professionals

## Future Work

- Human-adjudicate validator findings and representative classification errors
- Ask reviewers to rate follow-up question relevance, clarity, and usefulness
- Evaluate the clarification loop separately: unresolved-field detection, question quality, and exact match before vs. after verified answers
- Improve taxonomy guidance for ambiguous and multi-region injuries
- Run paired statistical tests and repeated-seed experiments
- Expand and diversify the held-out evaluation set
- Compare against conventional supervised baselines
- Evaluate subgroup performance, privacy, latency, and cost
- Test a practical human-review and correction workflow

## Key Takeaway

- A reproducible LLM prototype can extract candidate labels, attach evidence, flag unresolved fields, and ask follow-up questions
- Current accuracy and evaluation limits support **human-reviewed triage research**, not autonomous safety decisions

## Design Notes for Gemini

- Large title and one-sentence subtitle
- Three-column poster: **Why & Data** · **Workflow** · **Results & Next Steps**
- Make the extractor → validator → clarifier flow the central visual
- Use a compact exact-match comparison chart with all four approaches
- Emphasize **41.11% exact match** alongside the human-review caveat
- Use callouts for data size, model, and held-out sample
- Keep text sparse; prioritize a readable architecture diagram and results graphic
- Use a professional safety-analytics palette with high-contrast labels

## Source Notes

- Results: final project report and saved December 5, 2026 few-shot agent evaluation
- Dataset: OSHA Severe Injury Reports
- Citation details: use the project's final report reference list
- Cause-free active prompts are a later implementation update; reported metrics are from earlier runs
