"""
Agent 3 · Graph Schema Design
──────────────────────────────
Designs the NetworkX graph schema based on the analysis plan.
Prompt kept tight: ~500 tokens.
"""

import json
import hashlib
import time
from pathlib import Path

from rich.console import Console
from utils.llm_client import GeminiClient

console = Console()

CACHE_DIR = Path(__file__).parent.parent / "cache"

SYSTEM = (
    "You are a knowledge graph architect for biomedical data. "
    "Design a precise, implementable NetworkX graph schema as JSON. "
    "Respond with ONLY valid JSON — no markdown, no explanation."
)


def run(analysis_plan: dict, catalog: dict, client: GeminiClient) -> dict:
    start_total = time.time()
    console.rule("[bold blue]Agent 3 · Schema Design[/bold blue]")

    # Step 1: Generate cache key
    console.print("[dim]  🔑 Generating cache key...[/dim]")
    step_start = time.time()
    plan_hash = hashlib.md5(
        json.dumps(analysis_plan, sort_keys=True).encode()
    ).hexdigest()[:8]
    cache_file = CACHE_DIR / f"agent3_schema_{plan_hash}.json"
    console.print(f"[dim]     ✓ Cache key: {plan_hash} (took {time.time()-step_start:.2f}s)[/dim]")

    # Step 2: Check cache
    console.print("[dim]  💾 Checking cache...[/dim]")
    step_start = time.time()
    if cache_file.exists():
        console.print(f"[dim]     ✓ Cache HIT! Loading from {cache_file}[/dim]")
        console.print(f"[dim]     ⏱️  Cache check took {time.time()-step_start:.2f}s[/dim]")
        console.print("[green]  ✓ Schema loaded from cache (skipped LLM call)[/green]")
        console.print(f"[dim]⏱️  Agent 3 total time: {time.time()-start_total:.2f}s[/dim]")
        return json.loads(cache_file.read_text())
    else:
        console.print(f"[dim]     Cache MISS (took {time.time()-step_start:.2f}s)[/dim]")

    # Step 3: Extract data from analysis_plan
    console.print("[dim]  📊 Extracting entity types and variables...[/dim]")
    step_start = time.time()
    entity_types = analysis_plan.get("entity_types", [])
    key_variables = analysis_plan.get("key_variables", [])
    focus = analysis_plan.get("analysis_focus", "")
    console.print(f"[dim]     ✓ Found {len(entity_types)} entity types[/dim]")
    console.print(f"[dim]     ✓ Found {len(key_variables)} key variables[/dim]")
    console.print(f"[dim]     ✓ Focus: '{focus[:60]}...'[/dim]")
    console.print(f"[dim]     ⏱️  Extraction took {time.time()-step_start:.2f}s[/dim]")

    # Step 4: Build compact variables list
    console.print("[dim]  🔧 Building compact variable list...[/dim]")
    step_start = time.time()
    variables_compact = [
        {"name": v["name"], "type": v["type"], "importance": v["importance"]}
        for v in key_variables
    ]
    console.print(f"[dim]     ✓ Created {len(variables_compact)} compact variables[/dim]")
    console.print(f"[dim]     ⏱️  Building took {time.time()-step_start:.2f}s[/dim]")

    # Step 5: Build prompt
    console.print("[dim]  📝 Building prompt for LLM...[/dim]")
    step_start = time.time()
    prompt = f"""Design a NetworkX MultiDiGraph schema for this analysis:

Focus: "{focus}"
Entity types: {json.dumps(entity_types)}
Key variables: {json.dumps(variables_compact, indent=2)}

Source data structure (what the graph builder will extract):
- Trial nodes: nctId, title, phases, enrollment, sex_eligibility, has_results
- Demographics: parsed from baselineCharacteristicsModule.measures[] by title keyword
- Sponsors: leadSponsor.name
- Conditions: conditionsModule.conditions[]
- Countries: locations[].country

Produce a JSON schema:
{{
  "node_types": [
    {{
      "type": "NodeTypeName",
      "id_field": "which attribute is the unique ID",
      "attributes": [
        {{"name": "attr", "type": "string|int|float|list|bool", "description": "..."}}
      ]
    }}
  ],
  "edge_types": [
    {{
      "type": "EDGE_TYPE",
      "source_node": "SourceType",
      "target_node": "TargetType",
      "description": "relationship meaning",
      "attributes": ["attr_name"]
    }}
  ],
  "indexes": ["attribute names for fast lookup"],
  "extraction_rules": {{
    "race_title_keywords": ["race", "ethnicity", "ethnic"],
    "sex_title_keywords": ["sex", "gender"],
    "age_title_keywords": ["age"]
  }}
}}
"""
    prompt_length = len(prompt)
    console.print(f"[dim]     ✓ Prompt built: {prompt_length} chars (~{prompt_length//4} tokens)[/dim]")
    console.print(f"[dim]     ⏱️  Prompt building took {time.time()-step_start:.2f}s[/dim]")

    # Step 6: Call LLM (this is the slow part)
    console.print("[dim]  🤖 Calling Gemini API...[/dim]")
    console.print(f"[dim]     ⏰ Started at {time.strftime('%H:%M:%S')}[/dim]")
    llm_start = time.time()
    
    # Simple periodic status update (every 15 seconds)
    import threading
    
    class StatusReporter:
        def __init__(self, start_time):
            self.start_time = start_time
            self.stop = False
            self.thread = None
        
        def report(self):
            while not self.stop:
                elapsed = int(time.time() - self.start_time)
                console.print(f"[dim]        Still waiting... ({elapsed}s elapsed)[/dim]")
                time.sleep(15)
        
        def start(self):
            self.thread = threading.Thread(target=self.report)
            self.thread.daemon = True
            self.thread.start()
        
        def finish(self):
            self.stop = True
            if self.thread:
                self.thread.join(timeout=1)
    
    reporter = StatusReporter(llm_start)
    reporter.start()
    
    try:
        schema = client.complete_json(prompt, system=SYSTEM, label="Agent3")
    finally:
        reporter.finish()
    
    llm_elapsed = time.time() - llm_start
    console.print(f"[dim]     ✓ LLM responded at {time.strftime('%H:%M:%S')} (took {llm_elapsed:.1f}s)[/dim]")

    # Step 7: Save to cache
    console.print("[dim]  💾 Saving schema to cache...[/dim]")
    step_start = time.time()
    cache_file.write_text(json.dumps(schema, indent=2))
    console.print(f"[dim]     ✓ Saved to {cache_file} (took {time.time()-step_start:.2f}s)[/dim]")

    # Summary
    total_elapsed = time.time() - start_total
    console.print(
        f"  [green]✓[/green] Schema complete — "
        f"{len(schema.get('node_types', []))} node types, "
        f"{len(schema.get('edge_types', []))} edge types"
    )
    console.print(f"[dim]⏱️  Agent 3 total time: {total_elapsed:.1f}s[/dim]")
    console.print(f"[dim]    - LLM API call: {llm_elapsed:.1f}s ({llm_elapsed/total_elapsed*100:.0f}%)[/dim]")
    console.print(f"[dim]    - Processing: {total_elapsed - llm_elapsed:.1f}s[/dim]")

    return schema