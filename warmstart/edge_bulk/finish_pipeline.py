"""Finish the already-running n4 experiment after its baseline records exist.

This coordinator never starts a second baseline generator. It waits for that
run to finish, assembles the refined dataset, trains, and renders validation
figures. Existing successful data/runs are preserved and checked on resumption.
"""

import json
from pathlib import Path
import subprocess
import sys
import time

from .refine_data import assemble, audit_refined_dataset


ROOT = Path(__file__).resolve().parents[2]


def main():
    config_path = ROOT / "configs/edge_bulk_n4_v2.json"
    config = json.loads(config_path.read_text())
    baseline_manifest = ROOT / config["baseline_dataset"] / "manifest.json"
    if not baseline_manifest.exists():
        raise RuntimeError("Start the frozen baseline generator before this coordinator")
    deadline = time.monotonic() + 2 * 60 * 60
    print("Waiting for the existing baseline generator to finish.", flush=True)
    while True:
        baseline = json.loads(baseline_manifest.read_text())
        if baseline["status"] in ("ready", "needs_review"):
            break
        if baseline["status"] not in ("generating", "generated_pending_audit"):
            raise RuntimeError("Baseline stopped with status: " + baseline["status"])
        if time.monotonic() >= deadline:
            raise TimeoutError("Baseline has not finished; inspect its process before resuming")
        time.sleep(5)

    staged = sorted((ROOT / "results/edge_bulk_n4_development").glob("extended_*.json"))
    print("Assembling the complete audited dataset.", flush=True)
    assemble(config, workers=4, precomputed_records=staged)
    audit = audit_refined_dataset(ROOT / config["dataset"])
    if not audit["passed"] or not audit["assembly_provenance_passed"]:
        raise RuntimeError("Refined dataset audit failed")

    output = ROOT / config["output_directory"]
    if output.exists():
        summary_path = output / "summary.json"
        if not summary_path.exists():
            raise RuntimeError("An incomplete training run exists; inspect it without overwriting")
        summary = json.loads(summary_path.read_text())
        if (summary["status"] != "trained_validation_selected_test_pending"
                or not summary["physical_verification_passed"] or summary["test_evaluated"]):
            raise RuntimeError("Existing training run does not match the completed validation-only stage")
        print("Preserving the existing completed training run.", flush=True)
    else:
        print("Starting the three-seed NN training run.", flush=True)
        # Spawned numerical workers re-import this module. Importing PyTorch
        # only after assembly keeps its OpenMP runtime out of those workers.
        from .train import run
        run(config_path)

    subprocess.run([
        sys.executable, "-m", "warmstart.edge_bulk.plot_training",
        "--run-dir", str(output), "--output-dir", str(ROOT / "results/edge_bulk_n4_v2"),
    ], cwd=ROOT, check=True)
    print("PIPELINE COMPLETE: trained model and validation figures saved; final test pending.", flush=True)


if __name__ == "__main__":
    main()
