"""Independently reconstruct the saved, retrospective incumbent diagnostics.

This auditor uses raw production NPZ/JSON arrays, never the analysis functions.
It performs no physics, optimization, or selection, and writes a supplement
outside the frozen production artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def same(actual, expected):
    if isinstance(expected, dict):
        for key, value in expected.items():
            same(actual[key], value)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), "List lengths differ")
        for left, right in zip(actual, expected):
            same(left, right)
    elif isinstance(expected, (bool, str)) or expected is None:
        require(actual == expected, f"Metadata differs: {actual!r} versus {expected!r}")
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)


def dist(values):
    x = np.asarray(values, float)
    return {"count": len(x), "mean": float(x.mean()), "median": float(np.median(x)),
            "max": float(x.max()), "min": float(x.min()), "p90": float(np.quantile(x, .9))}


def reconstruct(patch, full, absolute, relative):
    """Find strict record lows by cumulative minima, then threshold updates."""
    prefix_minimum = np.minimum.accumulate(patch)
    incumbent = np.r_[0, np.flatnonzero(patch[1:] < prefix_minimum[:-1]) + 1]
    best = int(np.argmin(patch))
    require(int(incumbent[-1]) == best, "Final incumbent differs from frozen first argmin")
    anchors = [0]
    reversals = []
    for j in incumbent[1:]:
        i = anchors[-1]
        if patch[i] - patch[j] > absolute + relative * abs(patch[i]):
            anchors.append(int(j))
            if full[j] - full[i] > absolute + relative * abs(full[i]):
                reversals.append({"from_call": i + 1, "to_call": int(j) + 1,
                                  "patch_cost_from": float(patch[i]), "patch_cost_to": float(patch[j]),
                                  "patch_cost_drop": float(patch[i] - patch[j]),
                                  "full_cost_from": float(full[i]), "full_cost_to": float(full[j]),
                                  "full_cost_increase": float(full[j] - full[i]),
                                  "full_cost_ratio": float(full[j] / full[i]) if full[i] > 1e-14 else None})
    minimum_indices = {
        "lowest_full_cost_among_all_queries": int(np.argmin(full)),
        "lowest_full_cost_before_final_patch_best": int(np.argmin(full[:best + 1])),
        "lowest_full_cost_among_patch_incumbents": int(incumbent[np.argmin(full[incumbent])]),
    }
    diagnostics = {}
    for name, i in minimum_indices.items():
        increase = float(full[best] - full[i])
        diagnostics[name] = {
            "call": i + 1, "full_cost": float(full[i]), "patch_cost": float(patch[i]),
            "final_full_cost_increase": increase,
            "final_over_min_full_cost": float(full[best] / full[i]) if full[i] > 1e-14 else None,
            "final_full_cost_significantly_worse": bool(increase > absolute + relative * abs(full[i])),
            "patch_cost_drop_to_final": float(patch[i] - patch[best]),
        }
    return {"query_count": len(patch), "strict_incumbent_calls": (incumbent + 1).tolist(),
            "significant_incumbent_calls": [i + 1 for i in anchors],
            "significant_late_reversals": reversals,
            "significant_late_reversal_count": len(reversals),
            "final_patch_best_call": best + 1,
            "final_patch_cost": float(patch[best]), "final_full_cost": float(full[best]),
            "diagnostic_only_no_reselection": True, **diagnostics}


def audit(production, analysis):
    production, analysis = Path(production), Path(analysis)
    destination = analysis / "independent_audit.json"
    require(not destination.exists(), "Refusing to overwrite an existing audit")
    manifest = read(analysis / "manifest.json")
    require(manifest["status"] == "completed", "Analysis incomplete")
    require(sha(manifest["source"]) == manifest["source_sha256"], "Analysis source changed")
    require(sha(production / "manifest.json") == manifest["production_manifest_sha256"],
            "Production manifest changed")
    for relative, digest in manifest["consumed_artifacts_sha256"].items():
        require(sha(production / relative) == digest, f"Production artifact changed: {relative}")
    for relative, digest in manifest["analysis_artifacts_sha256"].items():
        require(sha(analysis / relative) == digest, f"Analysis artifact changed: {relative}")
    require(not manifest["selections_changed"] and manifest["new_physics_evaluations"] == 0
            and manifest["new_optimization_runs"] == 0, "Scope changed")
    config = read(production / "config.json")
    absolute = config["flags"]["cost_absolute_margin"]
    relative = config["flags"]["cost_relative_margin"]
    summary = read(analysis / "summary.json")
    cases = read(analysis / "cases.json")
    reconstructed = []
    for case in cases:
        identifier = case["id"]
        record = read(production / f"records/{identifier}.json")
        optimization = read(production / f"records/{identifier}.optimization.json")
        require(case["winner_run_indices"] == record["winner_run_indices"]
                == optimization["winner_run_indices"], "Selected run changed")
        with np.load(production / f"records/{identifier}.npz", allow_pickle=False) as arrays:
            for i, saved in enumerate(case["runs"]):
                patch = arrays[f"patch_history_{i}_patch_cost"]
                full = arrays[f"patch_history_{i}_full_cost"]
                history = optimization["results"]["patch"][i]
                require(np.array_equal(patch, [h["cost"] for h in history["history"]]),
                        "Raw reward ledger differs from optimization history")
                row = reconstruct(patch, full, absolute, relative)
                same(saved, row)
                require(row["final_patch_best_call"] == history["best_call"], "Best call changed")
                selected = i == record["winner_run_indices"]["patch"]
                require(saved["selected_patch_run"] == selected, "Selected label incorrect")
                if selected:
                    require(case["selected_path"] == saved, "Selected path differs")
                row.update(id=identifier, n=case["n"], start_index=i, selected=selected)
                reconstructed.append(row)
    by_n = {}
    for n in (6, 8):
        rows = [r for r in reconstructed if r["n"] == n]
        selected = [r for r in rows if r["selected"]]
        diagnostic = "lowest_full_cost_among_patch_incumbents"
        row = {
            "case_count": len(selected), "patch_run_count": len(rows),
            "runs_with_significant_late_reversals": sum(r["significant_late_reversal_count"] > 0 for r in rows),
            "significant_late_reversal_count": sum(r["significant_late_reversal_count"] for r in rows),
            "selected_paths_with_significant_late_reversals": sum(r["significant_late_reversal_count"] > 0 for r in selected),
            "runs_final_full_reward_worse_than_best_incumbent": sum(r[diagnostic]["final_full_cost_significantly_worse"] for r in rows),
            "selected_final_full_reward_worse_than_best_incumbent": sum(r[diagnostic]["final_full_cost_significantly_worse"] for r in selected),
        }
        for prefix, subset in (("all_paths", rows), ("selected_paths", selected)):
            for name in (diagnostic, "lowest_full_cost_before_final_patch_best", "lowest_full_cost_among_all_queries"):
                row[f"{prefix}_{name}_final_ratio"] = dist([r[name]["final_over_min_full_cost"] for r in subset])
                row[f"{prefix}_{name}_final_absolute_increase"] = dist([r[name]["final_full_cost_increase"] for r in subset])
        same(summary["by_n"][str(n)], row)
        by_n[str(n)] = row
    result = {
        "status": "passed", "all_checks_passed": True,
        "histories_reconstructed": len(reconstructed), "by_n": by_n,
        "cost_absolute_margin": absolute, "cost_relative_margin": relative,
        "analysis_manifest_sha256": sha(analysis / "manifest.json"),
        "production_manifest_sha256": sha(production / "manifest.json"),
        "analysis_source_sha256": manifest["source_sha256"], "audit_source_sha256": sha(__file__),
        "production_artifacts_rechecked": len(manifest["consumed_artifacts_sha256"]),
        "analysis_artifacts_rechecked": len(manifest["analysis_artifacts_sha256"]),
        "new_physics_evaluations": 0, "selections_changed": False,
        "interpretation": [
            "Significant means exceeding the fixed absolute-plus-relative numerical margin, not statistical significance.",
            "Incumbents are best-so-far queried controls, which need not coincide with accepted L-BFGS-B iterations.",
            "Reversal counts are successive significant incumbent comparisons, not independent samples or a population failure probability.",
            "Full rewards at intermediate controls were evaluated offline. Their minima are retrospective diagnostics, not deployable early stopping rules.",
            "No hitting times were measured at intermediate incumbent controls, so these reversals establish reward bias, not worse actual convergence time along the path.",
            "All ten Hamiltonians and eighty patch paths still show zero seed-to-endpoint reversal under the production definitions."
        ],
    }
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--production", default=str(ROOT / "results/angle_study_v1"))
    parser.add_argument("--analysis", default=str(ROOT / "results/angle_study_analysis_v1"))
    args = parser.parse_args()
    result = audit(args.production, args.analysis)
    print(json.dumps({"status": result["status"], "histories_reconstructed": result["histories_reconstructed"],
                      "counts": {n: r["significant_late_reversal_count"] for n, r in result["by_n"].items()}}, indent=2))
