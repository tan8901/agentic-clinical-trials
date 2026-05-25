"""
Agent 5 · Query & Answer
─────────────────────────
Computes statistics from the graph/meta, generates charts, then calls
the LLM with a compact (~800 token) stats summary to synthesize the answer.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Any

import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console
from rich.markdown import Markdown
from utils.llm_client import GeminiClient

console = Console()

# Create timestamped output folder
TIMESTAMP = datetime.now().strftime("%d%m%Y_%H%M%S")
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / f"output_{TIMESTAMP}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

console.print(f"[dim]  📁 Output folder: {OUTPUT_DIR}[/dim]")

SYSTEM = (
    "You are a clinical-trials health-equity analyst. "
    "Write a clear, insightful markdown analysis using the statistics provided. "
    "Cite actual numbers. Highlight disparities. End with 2-3 recommendations."
)


# ── stat helpers ───────────────────────────────────────────────────────────

def _sex_stats(meta: dict) -> dict:
    totals: dict[str, int] = {}
    coverage = 0
    for t in meta["trials"].values():
        sd = t["demographics"]["sex"]
        if sd:
            coverage += 1
            for cat, cnt in sd.items():
                totals[cat] = totals.get(cat, 0) + cnt
    grand = sum(totals.values())
    pcts  = {k: round(v / grand * 100, 1) for k, v in totals.items()} if grand else {}
    return {"totals": totals, "percentages": pcts, "grand_total": grand, "trial_coverage": coverage}


def _race_stats(meta: dict) -> dict:
    totals: dict[str, int] = {}
    coverage = 0
    for t in meta["trials"].values():
        rd = t["demographics"]["race"]
        if rd:
            coverage += 1
            for cat, cnt in rd.items():
                totals[cat.strip()] = totals.get(cat.strip(), 0) + cnt
    grand = sum(totals.values())
    top   = dict(sorted(totals.items(), key=lambda x: x[1], reverse=True)[:12])
    pcts  = {k: round(v / grand * 100, 2) for k, v in top.items()} if grand else {}
    return {
        "totals": top, "percentages": pcts, "grand_total": grand,
        "trial_coverage": coverage, "unique_categories": len(totals),
    }


def _phase_stats(meta: dict) -> dict:
    data: dict[str, dict] = {}
    for t in meta["trials"].values():
        phases = t.get("phases") or ["UNKNOWN"]
        phase  = phases[0] if phases else "UNKNOWN"
        if phase not in data:
            data[phase] = {"sex": {}, "race": {}, "trial_count": 0}
        data[phase]["trial_count"] += 1
        for cat, cnt in t["demographics"]["sex"].items():
            data[phase]["sex"][cat] = data[phase]["sex"].get(cat, 0) + cnt
        for cat, cnt in t["demographics"]["race"].items():
            data[phase]["race"][cat] = data[phase]["race"].get(cat, 0) + cnt
    return data


def _top_conditions(meta: dict, n: int = 5) -> dict:
    top = sorted(meta["conditions"].items(), key=lambda x: len(x[1]), reverse=True)[:n]
    result = {}
    for cond, ids in top:
        sex_t: dict[str, int] = {}
        for nct in ids:
            for cat, cnt in meta["trials"].get(nct, {}).get("demographics", {}).get("sex", {}).items():
                sex_t[cat] = sex_t.get(cat, 0) + cnt
        result[cond] = {"trial_count": len(ids), "sex_breakdown": sex_t}
    return result


# ── charts ─────────────────────────────────────────────────────────────────

COLORS = ["#4C6EF5","#F76707","#2F9E44","#E64980","#7950F2","#1098AD",
          "#F59F00","#74C0FC","#FF8787","#63E6BE","#A9E34B","#FFD43B"]


def _make_charts(sex: dict, race: dict, phase: dict) -> list[str]:
    plt.style.use("seaborn-v0_8-whitegrid")
    paths = []

    # Chart 1 — sex pie
    if sex["totals"]:
        fig, ax = plt.subplots(figsize=(7, 5))
        sizes  = list(sex["percentages"].values())
        labels = list(sex["percentages"].keys())
        ax.pie(sizes, labels=labels, autopct="%1.1f%%",
               colors=COLORS[:len(labels)], startangle=90, pctdistance=0.8)
        ax.set_title(
            f"Sex/Gender Distribution\n"
            f"(n={sex['grand_total']:,} participants, {sex['trial_coverage']} trials)",
            fontsize=12, pad=12,
        )
        p = OUTPUT_DIR / "chart_sex_distribution.png"
        plt.tight_layout(); plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
        paths.append(str(p))
        console.print(f"  📊 {p.name}")

    # Chart 2 — race bar
    if race["totals"]:
        cats = list(race["totals"].keys())
        vals = list(race["totals"].values())
        pcts = [race["percentages"].get(c, 0) for c in cats]
        fig, ax = plt.subplots(figsize=(9, max(4, len(cats) * 0.55 + 1)))
        bars = ax.barh(range(len(cats)), vals,
                       color=COLORS[:len(cats)], alpha=0.85, height=0.65)
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels(cats, fontsize=10)
        ax.set_xlabel("Total Participants", fontsize=11)
        ax.set_title(
            f"Race/Ethnicity Distribution\n"
            f"({race['trial_coverage']} trials, {race['unique_categories']} categories)",
            fontsize=12,
        )
        mx = max(vals) if vals else 1
        for bar, pct in zip(bars, pcts):
            ax.text(bar.get_width() + mx * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{pct:.1f}%", va="center", ha="left", fontsize=9)
        ax.invert_yaxis()
        p = OUTPUT_DIR / "chart_race_distribution.png"
        plt.tight_layout(); plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
        paths.append(str(p))
        console.print(f"  📊 {p.name}")

    # Chart 3 — sex by phase
    if phase:
        PHASE_ORDER = ["PHASE1","PHASE2","PHASE3","PHASE4","NA","EARLY_PHASE1","UNKNOWN"]
        phases = [p for p in PHASE_ORDER if p in phase] or list(phase.keys())[:6]
        female_pct, male_pct = [], []
        for ph in phases:
            sx = phase[ph]["sex"]
            tot = sum(sx.values())
            if tot == 0:
                female_pct.append(0); male_pct.append(0); continue
            f = sum(v for k, v in sx.items() if "female" in k.lower())
            m = sum(v for k, v in sx.items() if "male" in k.lower() and "fe" not in k.lower())
            female_pct.append(f / tot * 100)
            male_pct.append(m / tot * 100)
        x = np.arange(len(phases))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(x - w/2, female_pct, w, label="Female", color="#F76707", alpha=0.85)
        ax.bar(x + w/2, male_pct,   w, label="Male",   color="#4C6EF5", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([ph.replace("PHASE", "Phase ") for ph in phases], fontsize=10)
        ax.set_ylabel("% of Enrolled Participants", fontsize=11)
        ax.set_title("Sex Distribution by Trial Phase", fontsize=12)
        ax.legend(fontsize=10); ax.set_ylim(0, 100)
        p = OUTPUT_DIR / "chart_sex_by_phase.png"
        plt.tight_layout(); plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
        paths.append(str(p))
        console.print(f"  📊 {p.name}")

    return paths


# ── main ───────────────────────────────────────────────────────────────────

def run(
    user_prompt: str,
    G: nx.MultiDiGraph,
    meta: dict,
    analysis_plan: dict,
    client: GeminiClient,
) -> str:
    console.rule("[bold green]Agent 5 · Query & Answer[/bold green]")

    console.print(f"[dim]  📁 Saving outputs to: {OUTPUT_DIR}[/dim]")
    console.print("  Computing statistics…")
    sex   = _sex_stats(meta)
    race  = _race_stats(meta)
    phase = _phase_stats(meta)
    cond  = _top_conditions(meta)
    gs    = meta.get("stats", {})

    console.print("  Generating charts…")
    chart_paths = _make_charts(sex, race, phase)

    # Compact stats summary — ~600 tokens
    summary = {
        "total_trials": gs.get("total_trials"),
        "trials_with_sex_data": sex["trial_coverage"],
        "trials_with_race_data": race["trial_coverage"],
        "sex_percentages": sex["percentages"],
        "sex_grand_total": sex["grand_total"],
        "race_top12_percentages": race["percentages"],
        "race_grand_total": race["grand_total"],
        "race_unique_categories": race["unique_categories"],
        "top_conditions": {
            k: {"trial_count": v["trial_count"],
                "sex_breakdown": v["sex_breakdown"]}
            for k, v in cond.items()
        },
        "sub_questions_to_answer": analysis_plan.get("sub_questions", []),
    }

    prompt = f"""User question: "{user_prompt}"

Statistics from {gs.get('total_trials', 280)} clinical trial records:
{json.dumps(summary, indent=2)}

Write a comprehensive markdown analysis. Be specific with numbers.
Use ## headers. End with a "## Recommendations" section.
"""

    answer = client.complete(prompt, system=SYSTEM, label="Agent5")

    console.print()
    console.print(Markdown(answer))

    answer_path = OUTPUT_DIR / "answer.md"
    answer_path.write_text(f"# {user_prompt}\n\n{answer}\n")
    
    # Create a README file in the output folder
    readme_path = OUTPUT_DIR / "README.txt"
    readme_path.write_text(f"""
Output folder: {OUTPUT_DIR}
Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Query: {user_prompt}

Files saved:
  - answer.md           (Full analysis)
  - chart_*.png         (Visualizations)

To reproduce this analysis, run:
  python main.py "{user_prompt}"
""")

    console.print(f"\n  [green]✓[/green] Analysis saved to: [bold]{OUTPUT_DIR}[/bold]")
    console.print(f"  [green]✓[/green] Answer → {OUTPUT_DIR / 'answer.md'}")
    console.print(f"  [green]✓[/green] Charts → {OUTPUT_DIR / 'chart_*.png'}")
    console.print(f"\n[cyan]💡 Tip: Each run creates a timestamped folder. Previous outputs are preserved![/cyan]")

    return answer