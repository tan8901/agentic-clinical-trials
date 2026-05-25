"""
Agent 4 · Graph Builder
────────────────────────
Pure Python — ZERO LLM calls. Parses all 280 records and builds a
NetworkX MultiDiGraph. Results pickled to disk for fast reloading.
"""

import json
import pickle
from pathlib import Path
from typing import Any, Optional

import networkx as nx
from rich.console import Console
from rich.progress import track

console = Console()

GRAPH_CACHE = Path(__file__).parent.parent / "cache" / "knowledge_graph.pkl"
META_CACHE  = Path(__file__).parent.parent / "cache" / "graph_meta.json"


# ── keyword sets ───────────────────────────────────────────────────────────

RACE_KW = {"race", "racial", "ethnicity", "ethnic"}
SEX_KW  = {"sex", "gender"}
AGE_KW  = {"age"}


def _title_matches(title: str, kw_set: set) -> bool:
    t = title.lower()
    return any(kw in t for kw in kw_set)


# ── demographic parsing ────────────────────────────────────────────────────

def _parse_demographics(trial: dict) -> dict:
    """
    Returns {"sex": {cat: count}, "race": {cat: count},
             "age": {cat: count}, "total_enrolled": int}
    Safe against any missing/malformed data.
    """
    out = {"sex": {}, "race": {}, "age": {}, "total_enrolled": 0}

    try:
        bcm = trial["resultsSection"]["baselineCharacteristicsModule"]
    except (KeyError, TypeError):
        return out

    # Total enrolled = sum of denom counts across all groups
    try:
        denom_counts = bcm.get("denoms", [{}])[0].get("counts", [])
        out["total_enrolled"] = sum(
            _safe_int(c.get("value")) for c in denom_counts
        )
    except (IndexError, TypeError):
        pass

    for measure in bcm.get("measures", []):
        title = measure.get("title", "")
        if _title_matches(title, RACE_KW):
            bucket = "race"
        elif _title_matches(title, SEX_KW):
            bucket = "sex"
        elif _title_matches(title, AGE_KW):
            bucket = "age"
        else:
            continue

        for cls in measure.get("classes", []):
            for cat in cls.get("categories", []):
                cat_title = (cat.get("title") or "Unknown").strip()
                if not cat_title or cat_title.lower() in ("", "unknown"):
                    continue
                total = sum(
                    _safe_int(m.get("value"))
                    for m in cat.get("measurements", [])
                )
                if total > 0:
                    out[bucket][cat_title] = out[bucket].get(cat_title, 0) + total

    return out


def _safe_int(val: Any) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return 0


def _safe_get(obj: dict, *keys, default=None):
    for k in keys:
        if not isinstance(obj, dict):
            return default
        obj = obj.get(k, default)
        if obj is default:
            return default
    return obj


# ── extraction helpers ─────────────────────────────────────────────────────

def _get_conditions(trial: dict) -> list[str]:
    return _safe_get(
        trial, "protocolSection", "conditionsModule", default={}
    ).get("conditions", []) or []


def _get_sponsor(trial: dict) -> Optional[str]:
    return _safe_get(
        trial, "protocolSection", "sponsorCollaboratorsModule", "leadSponsor", "name"
    )


def _get_countries(trial: dict) -> list[str]:
    locs = _safe_get(
        trial, "protocolSection", "contactsLocationsModule", default={}
    ).get("locations", []) or []
    return list({loc.get("country", "") for loc in locs if loc.get("country")})


def _get_phases(trial: dict) -> list[str]:
    return _safe_get(
        trial, "protocolSection", "designModule", default={}
    ).get("phases", []) or []


def _get_enrollment(trial: dict) -> int:
    return _safe_int(
        _safe_get(trial, "protocolSection", "designModule", "enrollmentInfo", "count")
    )


def _get_sex_eligibility(trial: dict) -> str:
    return _safe_get(
        trial, "protocolSection", "eligibilityModule", default={}
    ).get("sex", "ALL") or "ALL"


def _get_nct_id(trial: dict) -> Optional[str]:
    return _safe_get(trial, "protocolSection", "identificationModule", "nctId")


def _get_title(trial: dict) -> str:
    return _safe_get(
        trial, "protocolSection", "identificationModule", default={}
    ).get("briefTitle", "") or ""


# ── main build function ────────────────────────────────────────────────────

def run(
    data_path: str,
    schema: dict,
    analysis_plan: dict,
    force_rebuild: bool = False,
) -> tuple[nx.MultiDiGraph, dict]:
    console.rule("[bold]Agent 4 · Graph Builder[/bold]")

    if not force_rebuild and GRAPH_CACHE.exists() and META_CACHE.exists():
        console.print("[dim]  💾 loading cached graph[/dim]")
        G    = pickle.loads(GRAPH_CACHE.read_bytes())
        meta = json.loads(META_CACHE.read_text())
        console.print(
            f"  Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
        )
        return G, meta

    records = json.loads(Path(data_path).read_text(encoding='utf-8'))
    console.print(f"  Parsing {len(records)} records…")

    G    = nx.MultiDiGraph()
    meta: dict[str, Any] = {
        "trials": {},
        "sponsors": {},
        "conditions": {},
        "countries": {},
        "demographic_groups": {},
    }

    n_demo = n_race = n_sex = 0

    for trial in track(records, description="  Building graph…"):
        nct_id = _get_nct_id(trial)
        if not nct_id:
            continue

        title      = _get_title(trial)
        demo       = _parse_demographics(trial)
        conditions = _get_conditions(trial)
        sponsor    = _get_sponsor(trial)
        countries  = _get_countries(trial)
        phases     = _get_phases(trial)
        enrollment = _get_enrollment(trial)
        sex_elig   = _get_sex_eligibility(trial)
        has_res    = bool(trial.get("hasResults"))

        if demo["sex"] or demo["race"]:
            n_demo += 1
        if demo["race"]:
            n_race += 1
        if demo["sex"]:
            n_sex += 1

        # ── Trial node ──
        G.add_node(
            nct_id,
            node_type="Trial",
            title=title,
            phases=phases,
            enrollment=enrollment,
            sex_eligibility=sex_elig,
            has_results=has_res,
            total_enrolled=demo["total_enrolled"],
            sex_data=demo["sex"],
            race_data=demo["race"],
            age_data=demo["age"],
        )
        meta["trials"][nct_id] = {
            "title": title,
            "conditions": conditions,
            "sponsor": sponsor,
            "countries": countries,
            "phases": phases,
            "enrollment": enrollment,
            "sex_eligibility": sex_elig,
            "has_results": has_res,
            "demographics": demo,
        }

        # ── Condition nodes ──
        for cond in conditions:
            cid = f"COND:{cond[:80]}"
            if not G.has_node(cid):
                G.add_node(cid, node_type="Condition", name=cond)
            meta["conditions"].setdefault(cond, []).append(nct_id)
            G.add_edge(nct_id, cid, edge_type="STUDIES_CONDITION")

        # ── Sponsor node ──
        if sponsor:
            sid = f"SPONSOR:{sponsor[:80]}"
            if not G.has_node(sid):
                G.add_node(sid, node_type="Sponsor", name=sponsor)
            meta["sponsors"].setdefault(sponsor, []).append(nct_id)
            G.add_edge(sid, nct_id, edge_type="SPONSORS")

        # ── Country nodes ──
        for country in countries:
            cid = f"COUNTRY:{country}"
            if not G.has_node(cid):
                G.add_node(cid, node_type="Country", name=country)
            meta["countries"].setdefault(country, []).append(nct_id)
            G.add_edge(nct_id, cid, edge_type="CONDUCTED_IN")

        # ── Demographic group nodes ──
        for demo_type, counts in [("sex", demo["sex"]), ("race", demo["race"])]:
            for category, count in counts.items():
                dgid = f"DEMO:{demo_type}:{category}"
                if not G.has_node(dgid):
                    G.add_node(
                        dgid,
                        node_type="DemographicGroup",
                        demo_type=demo_type,
                        category=category,
                    )
                grp = meta["demographic_groups"].setdefault(
                    dgid, {"trials": [], "total_count": 0}
                )
                grp["trials"].append(nct_id)
                grp["total_count"] += count

                pct = (count / demo["total_enrolled"] * 100
                       if demo["total_enrolled"] > 0 else None)
                G.add_edge(
                    nct_id, dgid,
                    edge_type="ENROLLS_DEMOGRAPHIC",
                    count=count,
                    demo_type=demo_type,
                    pct=pct,
                )

    n = len(records)
    stats = {
        "total_trials": n,
        "trials_with_demographics": n_demo,
        "trials_with_race_data": n_race,
        "trials_with_sex_data": n_sex,
        "pct_with_demographics": round(n_demo / n * 100, 1),
        "pct_with_race": round(n_race / n * 100, 1),
        "pct_with_sex": round(n_sex / n * 100, 1),
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "unique_conditions": len(meta["conditions"]),
        "unique_sponsors": len(meta["sponsors"]),
        "unique_countries": len(meta["countries"]),
    }
    meta["stats"] = stats

    GRAPH_CACHE.parent.mkdir(parents=True, exist_ok=True)
    GRAPH_CACHE.write_bytes(pickle.dumps(G))
    META_CACHE.write_text(json.dumps(meta, indent=2))

    console.print(
        f"  [green]✓[/green] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
    )
    console.print(
        f"  Sex data: {n_sex} trials | Race data: {n_race} trials | "
        f"Either: {n_demo} / {n} ({stats['pct_with_demographics']}%)"
    )
    return G, meta
