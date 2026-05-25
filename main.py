"""
Clinical Trials Analytics — Agentic Workflow
─────────────────────────────────────────────
Usage:
    python main.py "Analyze gender and racial imbalances in opioid trials"
    python main.py --reset "How do sponsors differ in demographic diversity?"
    python main.py --data /other/path/ctg-studies.json "..."

Arguments:
    prompt          Your analysis question (in quotes)
    --data PATH     Path to ctg-studies.json  (default: data/ctg-studies.json)
    --reset         Clear cache and rebuild everything from scratch
    --key KEY       Gemini API key (overrides default / GEMINI_API_KEY env var)
"""

import argparse
import shutil
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

sys.path.insert(0, str(Path(__file__).parent))

from utils.llm_client import GeminiClient
import agents.agent1_data_understanding as agent1
import agents.agent2_variable_selection  as agent2
import agents.agent3_schema_design       as agent3
import agents.agent4_graph_builder       as agent4
import agents.agent5_query_answer        as agent5

console = Console()

# ── default API key (override with --key or GEMINI_API_KEY env var) ────────
DEFAULT_API_KEY = "[ENTER YOUR GEMINI API KEY HERE]"


def clear_cache():
    cache_dir = Path(__file__).parent / "cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir()
    console.print("[yellow]  Cache cleared.[/yellow]")


def main():
    parser = argparse.ArgumentParser(
        description="Clinical Trials Analytics — 5-Agent AI Workflow"
    )
    parser.add_argument("prompt", help="Your analysis question")
    parser.add_argument("--data",  default="data/ctg-studies.json")
    parser.add_argument("--reset", action="store_true", help="Clear all caches before running")
    parser.add_argument("--key",   default=DEFAULT_API_KEY, help="Gemini API key")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        console.print(f"[red]Data file not found: {data_path}[/red]")
        console.print("Place ctg-studies.json in the data/ folder or pass --data PATH")
        sys.exit(1)

    if args.reset:
        clear_cache()

    console.print(Panel(
        f"[bold]Clinical Trials Analytics — Agentic Workflow[/bold]\n\n"
        f"[cyan]Question:[/cyan] {args.prompt}\n"
        f"[dim]Data: {data_path} | Model: models/gemma-4-26b-a4b-it[/dim]",
        border_style="cyan",
    ))

    try:
        client = GeminiClient(api_key=args.key)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    catalog       = agent1.run(str(data_path), client, args.prompt)
    analysis_plan = agent2.run(args.prompt, catalog, client)
    schema        = agent3.run(analysis_plan, catalog, client)
    G, meta       = agent4.run(str(data_path), schema, analysis_plan,
                               force_rebuild=args.reset)
    answer        = agent5.run(args.prompt, G, meta, analysis_plan, client)

    console.print(Panel(
        "[bold green]✓ Complete![/bold green]\n\n"
        "  outputs/answer.md       ← written analysis\n"
        "  outputs/chart_*.png     ← visualizations",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
