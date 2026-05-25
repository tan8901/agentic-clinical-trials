# Clinical Trials Analytics [AI Agent Workflow]

A 5-agent pipeline that takes a natural-language analysis question and produces a knowledge graph plus data-driven answer from 280 ClinicalTrials.gov records. The system extracts demographic information, builds relationship networks between trials and populations, and generates statistical reports with visualizations.

Additionally contains two sample outputs in the `outputs/` directory for reference.

## Features

- Zero-shot question answering: Ask any analysis question in plain English
- Automated knowledge graph construction from semi-structured JSON data
- Cached LLM responses: identical prompts cost zero additional API calls
- Rate-limit aware: built for Gemini free tier (15 RPM, 1.5k RPD)
- Reproducible outputs: timestamped analysis files, charts, and metadata

## Sample Output
User Input: Which sponsors enroll the most racially diverse populations? 
<img width="1312" height="2601" alt="image" src="https://github.com/user-attachments/assets/bbe8424d-4035-459c-9f8e-1056c9e6a564" />

## Setup

```bash
# 1. Clone / copy this project into your VS Code workspace

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your data file
cp /path/to/ctg-studies.json data/ctg-studies.json

# 4. Set your Gemini API key
export GEMINI_API_KEY="your-key-here"
# Windows: set GEMINI_API_KEY=your-key-here
# Or pass it at runtime: python main.py "..." --key YOUR_KEY
```
Or, if you do not want to pass your GEMINI API KEY every time, you can just navigate to `main.py` and paste your key there.
```python
# ── default API key (override with --key or GEMINI_API_KEY env var) ────────
DEFAULT_API_KEY = "ENTER YOUR GEMINI API KEY HERE"
```

## Usage

```bash
# Basic query
python main.py "Analyze gender and racial imbalances in opioid trials"

# Different analysis angles
python main.py "Which sponsors enroll the most racially diverse populations?"
python main.py "How does trial phase affect demographic representation?"
python main.py "Compare enrollment patterns across US vs international sites"

# Force a full rebuild (clears all caches)
python main.py "..." --reset

# Use a non-default data file
python main.py "..." --data /path/to/ctg-studies.json
```

## Output

Each run produces:
- `outputs/answer.md` — full markdown analysis
- `outputs/chart_sex_distribution.png` — sex/gender pie chart
- `outputs/chart_race_distribution.png` — race/ethnicity bar chart
- `outputs/chart_sex_by_phase.png` — sex breakdown by trial phase
- `cache/knowledge_graph.pkl` — the NetworkX graph (reused on subsequent runs)

## How It Works

```
User Prompt
    │
    ▼
Agent 1 · Data Understanding
    Scans field presence in 280 records.
    Asks LLM: what analyses are possible? What's feasible?
    → cache/agent1_catalog.json
    │
    ▼
Agent 2 · Variable Selection
    Maps user prompt to specific JSON fields.
    Defines sub-questions, derived metrics, data filters.
    → cache/agent2_plan_<hash>.json
    │
    ▼
Agent 3 · Schema Design
    Designs graph node types, edge types, extraction rules.
    → cache/agent3_schema_<hash>.json
    │
    ▼
Agent 4 · Graph Builder  (NO LLM — deterministic + fast)
    Parses all 280 records using the schema.
    Builds NetworkX MultiDiGraph.
    → cache/knowledge_graph.pkl
    → cache/graph_meta.json
    │
    ▼
Agent 5 · Query & Answer
    Traverses graph for statistics.
    Generates matplotlib charts.
    Asks LLM to synthesize natural-language answer.
    → outputs/answer.md + charts
```

## Rate Limit Strategy

With Gemini's free tier (15 RPM, 1.5k RPD):
- **LLM calls per run**: 3-4 (Agents 1, 2, 3, 5)
- **Agent 4** makes zero LLM calls (pure Python)
- **Disk cache**: all LLM responses cached by prompt hash, so the same question never burns quota twice
- **Throttling**: 4.1s minimum between calls (enforced automatically)
- **Retry**: exponential backoff on 429 errors

Typical quota usage:
- First run (cold): ~4 API calls
- Same question again: 0 API calls (all cached)
- New question, same data: 1-2 API calls (catalog cached, plan/schema regenerated)

## Project Structure

```
clinical_trials_ai/
├── main.py                          ← Entry point
├── requirements.txt
├── data/
│   └── ctg-studies.json             ← Your data file (place here)
├── agents/
│   ├── agent1_data_understanding.py
│   ├── agent2_variable_selection.py
│   ├── agent3_schema_design.py
│   ├── agent4_graph_builder.py      ← No LLM, pure Python
│   └── agent5_query_answer.py
├── utils/
│   └── llm_client.py                ← Rate-limited Gemini wrapper
├── cache/                           ← Auto-created, all LLM outputs cached here
└── outputs/                         ← Charts + answer.md written here
```

## Extending the Project

**Add a new agent** (e.g. Agent 6 for report generation):
```python
# agents/agent6_report.py
def run(answer: str, charts: list[str], client: GeminiClient) -> str:
    # generate a PDF report, email, etc.
    ...
```
## Advanced Options

```python
# Force a full rebuild (clears all caches)
python main.py "..." --reset

# Use a non-default data file
python main.py "..." --data /path/to/ctg-studies.json

# Explicitly provide API key (overrides environment variable)
python main.py "..." --key YOUR_API_KEY
```

**Add a new analysis angle**: Just ask a different question. The agents re-plan automatically.

**Use a different LLM**: Edit `utils/llm_client.py` — swap `google.genai` for any OpenAI-compatible client. The agents only call `client.complete()` and `client.complete_json()`.

## License
This project is provided for research and educational purposes. ClinicalTrials.gov data is subject to its own terms of use.
