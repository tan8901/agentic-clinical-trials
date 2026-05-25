"""
Agent 2 · Variable Selection
─────────────────────────────
Maps the user's prompt to concrete JSON field paths and an analysis plan.
Prompt is kept small: ~400 tokens.
"""

import json
import hashlib
from pathlib import Path

from rich.console import Console
from utils.llm_client import GeminiClient

console = Console()

CACHE_DIR = Path(__file__).parent.parent / "cache"

SYSTEM = (
    "You are a clinical-trials research analyst specializing in health equity. "
    "Produce a precise, implementable analysis plan as JSON. "
    "Respond with ONLY valid JSON — no markdown, no explanation."
)


def run(user_prompt: str, catalog: dict, client: GeminiClient) -> dict:
    console.rule("[bold purple]Agent 2 · Variable Selection[/bold purple]")

    prompt_hash = hashlib.md5(user_prompt.encode()).hexdigest()[:8]
    cache_file = CACHE_DIR / f"agent2_plan_{prompt_hash}.json"

    if cache_file.exists():
        console.print("[dim]  💾 loading cached plan[/dim]")
        return json.loads(cache_file.read_text())

    # Send only the concise parts of the catalog — not the full field_stats dump
    available_analyses  = catalog.get("available_analyses", [])
    relevant_fields     = catalog.get("relevant_fields_for_user_prompt", [])
    coverage            = catalog.get("coverage_stats", {})

    prompt = f"""User analysis goal: "{user_prompt}"

Available analyses:
{json.dumps(available_analyses, indent=2)}

Relevant fields identified:
{json.dumps(relevant_fields, indent=2)}

Data coverage summary:
{json.dumps(coverage, indent=2)}

Known field paths for demographics:
- Sex measure: resultsSection.baselineCharacteristicsModule.measures where title contains "sex" or "gender"
- Race measure: resultsSection.baselineCharacteristicsModule.measures where title contains "race" or "ethnicity"
- Category labels: ...measures[].classes[].categories[].title  (e.g. "Female", "Black or African American")
- Category counts: ...measures[].classes[].categories[].measurements[].value
- Total N: resultsSection.baselineCharacteristicsModule.denoms[].counts[].value
- Eligibility sex: protocolSection.eligibilityModule.sex (ALL/MALE/FEMALE)
- Phases: protocolSection.designModule.phases[]
- Conditions: protocolSection.conditionsModule.conditions[]
- Sponsor: protocolSection.sponsorCollaboratorsModule.leadSponsor.name
- Countries: protocolSection.contactsLocationsModule.locations[].country

Produce a JSON analysis plan:
{{
  "analysis_focus": "one sentence",
  "key_variables": [
    {{
      "name": "variable_name",
      "field_path": "exact.json.path",
      "extraction_logic": "how to extract (e.g. search baseline measures for title containing race/ethnicity)",
      "type": "categorical|numeric|geographic|temporal",
      "importance": "primary|secondary"
    }}
  ],
  "sub_questions": ["question 1", "question 2", "..."],
  "derived_metrics": [
    {{"name": "metric", "description": "what it measures", "formula_description": "how to compute"}}
  ],
  "data_filters": [
    {{"field": "field.path", "condition": "contains|equals|greater_than", "value": "...", "rationale": "..."}}
  ],
  "entity_types": ["Trial", "DemographicGroup", "Sponsor", "Condition", "Country"]
}}
"""

    plan = client.complete_json(prompt, system=SYSTEM, label="Agent2")

    cache_file.write_text(json.dumps(plan, indent=2))
    console.print(
        f"  [green]✓[/green] Plan saved — "
        f"{len(plan.get('sub_questions', []))} questions, "
        f"{len(plan.get('key_variables', []))} variables"
    )
    return plan
