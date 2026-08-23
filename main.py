"""
main.py — Corporate Bankruptcy Prediction: Full Pipeline Orchestrator

Runs the entire pipeline end-to-end in the correct order:
    1. EDA & Cleaning
    2. Feature Engineering
    3. Model Training & Comparison
    4. SHAP Explainability
    5. Dashboard Artifact Preparation

Usage
-----
Run the full pipeline:
    python main.py

Run only specific stages (e.g. after editing modeling code, skip EDA/features):
    python main.py --stages 3 4 5

Run a single stage:
    python main.py --stages 3

List available stages without running anything:
    python main.py --list

After this completes, launch the dashboard separately with:
    cd app
    streamlit run streamlit_app.py
"""
import argparse
import importlib.util
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

STAGES = [
    {
        "id": 1,
        "name": "EDA & Data Cleaning",
        "path": os.path.join(ROOT, "src", "data", "eda_cleaning.py"),
        "description": "Outlier detection/winsorization, correlation analysis, cleaned dataset",
    },
    {
        "id": 2,
        "name": "Feature Engineering",
        "path": os.path.join(ROOT, "src", "features", "build_features.py"),
        "description": "Altman-5 classical baseline features, stratified train/test split",
    },
    {
        "id": 3,
        "name": "Model Training & Comparison",
        "path": os.path.join(ROOT, "src", "models", "train.py"),
        "description": "Trains 9 model configs (LogReg/RF/XGBoost/LightGBM/MLP x imbalance strategies)",
    },
    {
        "id": 4,
        "name": "SHAP Explainability",
        "path": os.path.join(ROOT, "src", "explainability", "shap_analysis.py"),
        "description": "Global + local SHAP explanations for the best model",
    },
    {
        "id": 5,
        "name": "Dashboard Artifact Preparation",
        "path": os.path.join(ROOT, "src", "models", "prepare_app_artifacts.py"),
        "description": "Lightweight JSON/CSV artifacts consumed by the Streamlit app",
    },
]


def run_stage(stage: dict) -> float:
    """Run a single stage script in its own namespace and return elapsed seconds."""
    print("\n" + "=" * 70)
    print(f"STAGE {stage['id']}: {stage['name']}")
    print(f"  {stage['description']}")
    print("=" * 70)

    if not os.path.exists(stage["path"]):
        raise FileNotFoundError(f"Stage script not found: {stage['path']}")

    start = time.time()
    # Run as __main__ in a fresh namespace so each script's module-level
    # code executes exactly as it would via `python path/to/script.py`
    spec = importlib.util.spec_from_file_location("__main__", stage["path"])
    module = importlib.util.module_from_spec(spec)
    sys.modules["__main__"] = module
    spec.loader.exec_module(module)
    elapsed = time.time() - start

    print(f"\n✓ Stage {stage['id']} complete in {elapsed:.1f}s")
    return elapsed


def main():
    parser = argparse.ArgumentParser(
        description="Run the Corporate Bankruptcy Prediction pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--stages", type=int, nargs="+", default=None,
        help="Stage numbers to run, e.g. --stages 3 4 5 (default: all stages 1-5)",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all pipeline stages and exit without running anything",
    )
    args = parser.parse_args()

    if args.list:
        print("Available pipeline stages:\n")
        for s in STAGES:
            print(f"  {s['id']}. {s['name']}")
            print(f"     {s['description']}")
        return

    stage_ids = args.stages if args.stages else [s["id"] for s in STAGES]
    valid_ids = {s["id"] for s in STAGES}
    invalid = [i for i in stage_ids if i not in valid_ids]
    if invalid:
        print(f"Error: invalid stage number(s) {invalid}. Valid stages: {sorted(valid_ids)}")
        sys.exit(1)

    selected = [s for s in STAGES if s["id"] in stage_ids]

    print("Corporate Bankruptcy Prediction — Pipeline Runner")
    print(f"Running stages: {[s['id'] for s in selected]}")

    pipeline_start = time.time()
    timings = {}

    for stage in selected:
        try:
            timings[stage["id"]] = run_stage(stage)
        except Exception as e:
            print(f"\n✗ STAGE {stage['id']} FAILED: {stage['name']}")
            print(f"  Error: {e}")
            print("\nPipeline halted. Fix the error above and re-run, e.g.:")
            print(f"  python main.py --stages {stage['id']}")
            sys.exit(1)

    total_elapsed = time.time() - pipeline_start

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    for sid, t in timings.items():
        stage_name = next(s["name"] for s in STAGES if s["id"] == sid)
        print(f"  Stage {sid} ({stage_name}): {t:.1f}s")
    print(f"  Total: {total_elapsed:.1f}s")
    print("\nOutputs written to:")
    print("  data/processed/   — cleaned data, splits, results, SHAP output")
    print("  models/           — trained model .pkl files")
    print("  reports/figures/  — all analysis charts")
    print("\nNext step — launch the dashboard:")
    print("  cd app && streamlit run streamlit_app.py")


if __name__ == "__main__":
    main()
