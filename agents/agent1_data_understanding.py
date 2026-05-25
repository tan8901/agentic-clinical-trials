"""
Agent 1 · Data Understanding
────────────────────────────
Scans ctg-studies.json and produces a structured data catalog.
Key design: we NEVER send raw record data to the LLM.
Instead we build a compact, human-readable schema summary locally,
then send only ~500 tokens to the model to generate the analysis plan.
"""

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from utils.llm_client import GeminiClient

console = Console()

CATALOG_CACHE = Path(__file__).parent.parent / "cache" / "agent1_catalog.json"

# Hardcoded schema description — we know the structure from the data spec.
# This saves ~3000 tokens per run and avoids overwhelming the API.
SCHEMA_DESCRIPTION = """
Clinical trials dataset (ctg-studies.json) — 280 records, each with:

PROTOCOL SECTION (100% records):
  identificationModule: nctId, briefTitle, officialTitle, acronym
  statusModule: overallStatus, startDate, completionDate, studyFirstSubmitDate
  sponsorCollaboratorsModule: leadSponsor.name, leadSponsor.class, collaborators[]
  conditionsModule: conditions[], keywords[]
  designModule: studyType, phases[], enrollmentInfo.count, designInfo.allocation/interventionModel/masking
  eligibilityModule: sex (ALL/MALE/FEMALE), stdAges[], healthyVolunteers
  contactsLocationsModule: locations[].{facility, city, state, country, geoPoint.lat/lon}
  outcomesModule: primaryOutcomes[].{measure, timeFrame}, secondaryOutcomes[]
  armsInterventionsModule: interventions[].{type, name}

RESULTS SECTION (100% records have key, ~65-70% have real demographic data):
  participantFlowModule: periods[].milestones[].achievements[].numSubjects
  baselineCharacteristicsModule:
    groups[].{id, title}
    denoms[].counts[].value  ← total N per arm
    measures[].{title, paramType, classes[].categories[].{title, measurements[].value}}
    ← demographic measures include sex, race/ethnicity, age (detected by title keywords)
  outcomeMeasuresModule: outcomeMeasures[].{type, title, groups, classes}
  adverseEventsModule: eventGroups[].{deathsNumAffected, seriousNumAffected, otherNumAffected}

DERIVED SECTION (100% records):
  conditionBrowseModule: meshes[].{id, term}  ← standardized condition terms
"""

KEY_FIELDS_MAP = {
    "demographics": [
        "resultsSection.baselineCharacteristicsModule.measures[].title",
        "resultsSection.baselineCharacteristicsModule.measures[].classes[].categories[].title",
        "resultsSection.baselineCharacteristicsModule.measures[].classes[].categories[].measurements[].value",
        "protocolSection.eligibilityModule.sex",
        "protocolSection.eligibilityModule.stdAges",
    ],
    "enrollment": [
        "protocolSection.designModule.enrollmentInfo.count",
        "resultsSection.baselineCharacteristicsModule.denoms[].counts[].value",
        "resultsSection.participantFlowModule.periods[].milestones[].achievements[].numSubjects",
    ],
    "trial_info": [
        "protocolSection.identificationModule.nctId",
        "protocolSection.identificationModule.briefTitle",
        "protocolSection.conditionsModule.conditions",
        "protocolSection.designModule.phases",
        "protocolSection.sponsorCollaboratorsModule.leadSponsor.name",
    ],
    "geography": [
        "protocolSection.contactsLocationsModule.locations[].country",
        "protocolSection.contactsLocationsModule.locations[].state",
        "protocolSection.contactsLocationsModule.locations[].geoPoint",
    ],
    "outcomes": [
        "protocolSection.outcomesModule.primaryOutcomes[].measure",
        "resultsSection.outcomeMeasuresModule.outcomeMeasures[].title",
    ],
    "safety": [
        "resultsSection.adverseEventsModule.eventGroups[].deathsNumAffected",
        "resultsSection.adverseEventsModule.eventGroups[].seriousNumAffected",
    ],
    "conditions_mesh": [
        "derivedSection.conditionBrowseModule.meshes[].term",
    ],
}

SYSTEM = (
    "You are a clinical-trials data analyst. "
    "Given a dataset schema and a user analysis goal, produce a structured data catalog as JSON. "
    "Respond with ONLY valid JSON — no markdown, no explanation."
)


def _count_demographic_coverage(records: list[dict]) -> dict:
    """Count how many records actually have demographic data — done locally, no LLM."""
    total = len(records)
    has_any_demo = 0
    has_sex_demo = 0
    has_race_demo = 0
    has_results = sum(1 for r in records if r.get("hasResults"))

    RACE_KW = {"race", "ethnicity", "ethnic"}
    SEX_KW  = {"sex", "gender"}

    for rec in records:
        try:
            measures = (
                rec["resultsSection"]
                   ["baselineCharacteristicsModule"]
                   .get("measures", [])
            )
        except (KeyError, TypeError):
            continue

        titles = [m.get("title", "").lower() for m in measures]
        has_sex  = any(any(kw in t for kw in SEX_KW)  for t in titles)
        has_race = any(any(kw in t for kw in RACE_KW) for t in titles)

        if has_sex or has_race:
            has_any_demo += 1
        if has_sex:
            has_sex_demo += 1
        if has_race:
            has_race_demo += 1

    return {
        "total": total,
        "has_results": has_results,
        "has_any_demographics": has_any_demo,
        "has_sex_data": has_sex_demo,
        "has_race_data": has_race_demo,
        "pct_with_demographics": round(has_any_demo / total * 100, 1),
        "pct_with_sex": round(has_sex_demo / total * 100, 1),
        "pct_with_race": round(has_race_demo / total * 100, 1),
    }


def run(data_path: str, client: GeminiClient, user_prompt: str) -> dict:
    """
    Returns a data catalog dict. Cached after first run.
    """
    console.rule("[bold cyan]Agent 1 · Data Understanding[/bold cyan]")

    if CATALOG_CACHE.exists():
        console.print("[dim]  💾 loading cached catalog[/dim]")
        return json.loads(CATALOG_CACHE.read_text())

    records = json.loads(Path(data_path).read_text(encoding='utf-8'))
    console.print(f"  Loaded {len(records)} records")

    # Local computation — no LLM tokens spent
    coverage = _count_demographic_coverage(records)
    console.print(
        f"  Demographics coverage: "
        f"sex={coverage['has_sex_data']}, race={coverage['has_race_data']} / {coverage['total']}"
    )

    # Compact prompt — schema description + coverage stats + user goal
    # Total: ~600 tokens, well within model limits
    coverage_summary = json.dumps(coverage, indent=2)
    prompt = f"""Dataset schema:
{SCHEMA_DESCRIPTION}

Actual demographic coverage (computed from data):
{coverage_summary}

User's analysis goal: "{user_prompt}"

Return a JSON object with exactly these keys:
{{
  "available_analyses": [
    {{"name": "...", "description": "...", "required_fields": ["field.path"], "feasibility": "high|medium|low"}}
  ],
  "feasibility_notes": ["note about data coverage or caveats"],
  "relevant_fields_for_user_prompt": ["field.path", ...]
}}

List 4-6 available analyses. Be specific about which fields are needed.
"""

    llm_output = client.complete_json(prompt, system=SYSTEM, label="Agent1")

    catalog = {
        "total_records": coverage["total"],
        "coverage_stats": coverage,
        "key_fields_map": KEY_FIELDS_MAP,
        "schema_description": SCHEMA_DESCRIPTION,
        **llm_output,
    }

    CATALOG_CACHE.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_CACHE.write_text(json.dumps(catalog, indent=2))
    console.print(
        f"  [green]✓[/green] Catalog saved — "
        f"{len(catalog.get('available_analyses', []))} analyses identified"
    )
    return catalog
