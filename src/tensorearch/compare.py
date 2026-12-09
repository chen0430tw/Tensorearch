from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

from .graph import ArchitectureGraph
from .metrics import (
    compliance_index,
    estimated_total_effects,
    freedom_index,
    global_coupling_efficiency,
    global_intelligence_score,
    global_obedience_score,
    propagated_costs,
    slice_costs,
)


@dataclass
class ComparisonSummary:
    left_name: str
    right_name: str
    left_predicted_bottleneck: str
    right_predicted_bottleneck: str
    left_obedience: float
    right_obedience: float
    left_intelligence: float
    right_intelligence: float
    left_coupling: float
    right_coupling: float


def _predicted_bottleneck(graph: ArchitectureGraph) -> str:
    costs = slice_costs(graph)
    propagated = propagated_costs(graph, costs, eta=0.8)
    return max(propagated.items(), key=lambda kv: kv[1])[0]


def compare_graphs(left: ArchitectureGraph, right: ArchitectureGraph) -> ComparisonSummary:
    left_costs = slice_costs(left)
    right_costs = slice_costs(right)
    left_prop = propagated_costs(left, left_costs, eta=0.8)
    right_prop = propagated_costs(right, right_costs, eta=0.8)
    left_ete = estimated_total_effects(left, left_prop)
    right_ete = estimated_total_effects(right, right_prop)
    return ComparisonSummary(
        left_name=left.system.name if left.system else "left",
        right_name=right.system.name if right.system else "right",
        left_predicted_bottleneck=_predicted_bottleneck(left),
        right_predicted_bottleneck=_predicted_bottleneck(right),
        left_obedience=global_obedience_score(left),
        right_obedience=global_obedience_score(right),
        left_intelligence=global_intelligence_score(left, left_ete),
        right_intelligence=global_intelligence_score(right, right_ete),
        left_coupling=global_coupling_efficiency(left),
        right_coupling=global_coupling_efficiency(right),
    )


_WEIGHT_KEYS = ("weight_norm", "weight_rms", "max_abs", "nonfinite", "params")


def _weight_meta(graph: ArchitectureGraph) -> dict[str, dict]:
    return {s.slice_id: s.metadata for s in graph.slices
            if isinstance(getattr(s, "metadata", None), dict) and "weight_norm" in s.metadata}


def _pct(left: float, right: float) -> float | None:
    return (right - left) / left * 100.0 if left else None


def weight_comparison(left: ArchitectureGraph, right: ArchitectureGraph) -> dict | None:
    """Per-slice weight-norm diff (right relative to left).

    Only available when both graphs carry weight statistics in slice metadata, i.e. they
    were built from checkpoints (or from `adapt --adapter checkpoint` traces). Returns
    None otherwise. Tied slices (metadata.tied_to) are listed but not double counted in
    the global norm.
    """
    lw, rw = _weight_meta(left), _weight_meta(right)
    if not lw or not rw:
        return None
    slices = []
    for sid, lm in lw.items():
        rm = rw.get(sid)
        if rm is None:
            continue
        row = {"slice_id": sid}
        for k in _WEIGHT_KEYS:
            row[f"left_{k}"] = lm.get(k)
            row[f"right_{k}"] = rm.get(k)
        ln, rn = float(lm["weight_norm"]), float(rm["weight_norm"])
        row["norm_delta"] = rn - ln
        row["norm_delta_pct"] = _pct(ln, rn)
        if lm.get("tied_to") or rm.get("tied_to"):
            row["tied_to"] = lm.get("tied_to") or rm.get("tied_to")
        slices.append(row)

    def global_norm(meta: dict[str, dict]) -> float:
        return math.sqrt(sum(float(m["weight_norm"]) ** 2 for m in meta.values() if not m.get("tied_to")))

    lg, rg = global_norm(lw), global_norm(rw)
    pcts = [abs(r["norm_delta_pct"]) for r in slices if r["norm_delta_pct"] is not None]
    lsys = left.system.metadata if left.system else {}
    rsys = right.system.metadata if right.system else {}
    return {
        "left_global_norm": lg,
        "right_global_norm": rg,
        "global_norm_delta_pct": _pct(lg, rg),
        "left_total_params": lsys.get("total_params"),
        "right_total_params": rsys.get("total_params"),
        "left_global_step": lsys.get("global_step"),
        "right_global_step": rsys.get("global_step"),
        "matched_slices": len(slices),
        "mean_abs_delta_pct": sum(pcts) / len(pcts) if pcts else None,
        "max_abs_delta_pct": max(pcts) if pcts else None,
        "left_nonfinite": sum(int(m.get("nonfinite") or 0) for m in lw.values() if not m.get("tied_to")),
        "right_nonfinite": sum(int(m.get("nonfinite") or 0) for m in rw.values() if not m.get("tied_to")),
        "only_left": [sid for sid in lw if sid not in rw],
        "only_right": [sid for sid in rw if sid not in lw],
        "slices": slices,
    }


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:+.2f}%"


def _weight_report_lines(w: dict, top: int = 10) -> list[str]:
    lines = [
        "",
        "Weight norms (right vs left, from checkpoint statistics)",
        f"global_norm={w['left_global_norm']:.4f} -> {w['right_global_norm']:.4f} ({_fmt_pct(w['global_norm_delta_pct'])})",
    ]
    if w["left_total_params"] is not None or w["right_total_params"] is not None:
        lines.append(f"total_params={w['left_total_params']} -> {w['right_total_params']}")
    if w["left_global_step"] is not None or w["right_global_step"] is not None:
        lines.append(f"global_step={w['left_global_step']} -> {w['right_global_step']}")
    lines.append(f"nonfinite={w['left_nonfinite']} -> {w['right_nonfinite']}")
    lines.append(f"matched_slices={w['matched_slices']} mean_abs_delta={_fmt_pct(w['mean_abs_delta_pct']).lstrip('+')}"
                 f" max_abs_delta={_fmt_pct(w['max_abs_delta_pct']).lstrip('+')}")
    ranked = sorted(w["slices"], key=lambda r: abs(r["norm_delta_pct"] or 0.0), reverse=True)
    shown = ranked[:top]
    lines.append(f"top {len(shown)} slices by |norm change|:")
    width = max((len(r["slice_id"]) for r in shown), default=0)
    for r in shown:
        tied = f"  (tied to {r['tied_to']})" if r.get("tied_to") else ""
        lines.append(f"  {r['slice_id']:<{width}}  {r['left_weight_norm']:.4f} -> {r['right_weight_norm']:.4f}"
                     f"  {_fmt_pct(r['norm_delta_pct'])}{tied}")
    if w["only_left"]:
        lines.append(f"only_left={','.join(w['only_left'])}")
    if w["only_right"]:
        lines.append(f"only_right={','.join(w['only_right'])}")
    return lines


def comparison_report(left: ArchitectureGraph, right: ArchitectureGraph) -> str:
    summary = compare_graphs(left, right)
    lines = [
        "Tensorearch comparison report",
        f"left={summary.left_name}",
        f"right={summary.right_name}",
        f"left_bottleneck={summary.left_predicted_bottleneck}",
        f"right_bottleneck={summary.right_predicted_bottleneck}",
        f"left_obedience={summary.left_obedience:.4f}",
        f"right_obedience={summary.right_obedience:.4f}",
        f"left_intelligence={summary.left_intelligence:.4f}",
        f"right_intelligence={summary.right_intelligence:.4f}",
        f"left_coupling={summary.left_coupling:.4f}",
        f"right_coupling={summary.right_coupling:.4f}",
        f"obedience_delta={(summary.left_obedience - summary.right_obedience):.4f}",
        f"intelligence_delta={(summary.left_intelligence - summary.right_intelligence):.4f}",
        f"coupling_delta={(summary.left_coupling - summary.right_coupling):.4f}",
    ]
    weights = weight_comparison(left, right)
    if weights is not None:
        lines.extend(_weight_report_lines(weights))
    return "\n".join(lines)


def comparison_payload(left: ArchitectureGraph, right: ArchitectureGraph) -> dict:
    summary = compare_graphs(left, right)
    payload = asdict(summary) | {
        "obedience_delta": summary.left_obedience - summary.right_obedience,
        "intelligence_delta": summary.left_intelligence - summary.right_intelligence,
        "coupling_delta": summary.left_coupling - summary.right_coupling,
    }
    weights = weight_comparison(left, right)
    if weights is not None:
        payload["weights"] = weights
    return payload


def comparison_report_json(left: ArchitectureGraph, right: ArchitectureGraph) -> str:
    return json.dumps(comparison_payload(left, right), ensure_ascii=False, indent=2)
