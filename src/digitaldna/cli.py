"""CLI entry point — `python -m digitaldna.cli <command>`."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Any, Optional

import typer

app = typer.Typer(
    name="digitaldna",
    help="Digital DNA — Explainable, Time-Aware Student Dropout Early-Warning System",
    add_completion=False,
)

logger = logging.getLogger(__name__)


def _setup_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=level,
    )


def _get_project_root() -> Path:
    """Return the project root (parent of src/)."""
    return Path(__file__).parent.parent.parent


@app.command("build-data")
def build_data(
    debug: Annotated[bool, typer.Option("--debug", help="Use small synthetic data, fast run")] = False,
    config: Annotated[Optional[str], typer.Option("--config", help="Path to config.yaml")] = None,
) -> None:
    """Build raw OULAD data → student_week.parquet + splits.json."""
    _setup_logging(debug)
    from digitaldna.config import load_config
    from digitaldna.utils import seed_everything

    cfg = load_config(config, debug=debug)
    seed_everything(cfg.seed)

    root = _get_project_root()

    # Phase 1: generate synthetic data if needed
    from digitaldna.data.load import load_raw_tables
    from digitaldna.data.synthetic import generate_synthetic_oulad

    raw_dir = root / cfg.paths.raw
    if not any(raw_dir.glob("*.csv")):
        typer.echo("⚠  No real OULAD CSVs found — generating synthetic data …")
        generate_synthetic_oulad(raw_dir, seed=cfg.seed, debug=debug)
    else:
        typer.echo(f"✓  Using data from {raw_dir}")

    tables = load_raw_tables(raw_dir)
    typer.echo("\n── Dataset summary ──────────────────────────────")
    for name, df in tables.items():
        typer.echo(f"  {name:30s}: {len(df):>8,} rows × {df.shape[1]} cols")

    # Phase 2: build weekly feature table
    from digitaldna.data.build_weekly import build_weekly_table
    from digitaldna.data.splits import make_splits

    processed_dir = root / cfg.paths.processed
    processed_dir.mkdir(parents=True, exist_ok=True)

    out_parquet = processed_dir / "student_week.parquet"
    out_splits = processed_dir / "splits.json"

    typer.echo("\n── Building weekly feature table …")
    df = build_weekly_table(tables, cfg, root)
    df.to_parquet(out_parquet, index=False)
    typer.echo(f"✓  student_week.parquet: {len(df):,} rows × {df.shape[1]} cols")

    typer.echo("── Creating splits …")
    splits = make_splits(df, cfg, seed=cfg.seed)
    import json

    with open(out_splits, "w") as f:
        json.dump(splits, f)
    for split_name, keys in splits.items():
        typer.echo(f"  {split_name:5s}: {len(keys):>6,} enrolments")

    typer.echo("\n✓  build-data complete")


@app.command("train")
def train(
    model: Annotated[str, typer.Option("--model", help="Model: logreg|rf|xgb|dna_net")] = "xgb",
    features: Annotated[str, typer.Option("--features", help="Feature set: acad|beh|eng|acad_beh|all")] = "all",
    horizon: Annotated[str, typer.Option("--horizon", help="Label: eventual|h4")] = "eventual",
    debug: Annotated[bool, typer.Option("--debug")] = False,
    config: Annotated[Optional[str], typer.Option("--config")] = None,
) -> None:
    """Train a model and save checkpoints + predictions."""
    _setup_logging(debug)
    from digitaldna.config import load_config
    from digitaldna.utils import seed_everything

    cfg = load_config(config, debug=debug)
    seed_everything(cfg.seed)

    root = _get_project_root()
    typer.echo(f"Training model={model}, features={features}, horizon={horizon}")

    from digitaldna.data.load import load_processed
    from digitaldna.models.baselines import train_baseline

    df, splits = load_processed(root, cfg)
    label_col = "y_eventual" if horizon == "eventual" else "y_h4"

    if model in ("logreg", "rf", "xgb"):
        result = train_baseline(df, splits, cfg, model_name=model, feature_set=features, label_col=label_col, root=root)
        typer.echo(f"✓  PR-AUC val={result['val_prauc']:.4f}  test={result['test_prauc']:.4f}")
    elif model == "dna_net":
        from digitaldna.models.train_torch import train_dna_net

        result = train_dna_net(df, splits, cfg, feature_set=features, label_col=label_col, root=root)
        typer.echo(f"✓  PR-AUC mean±std: {result['mean_prauc']:.4f}±{result['std_prauc']:.4f}")
    else:
        typer.echo(f"Unknown model: {model}", err=True)
        raise typer.Exit(1)


@app.command("run-experiments")
def run_experiments(
    only: Annotated[Optional[str], typer.Option("--only", help="Run subset: baselines|torch|all")] = None,
    debug: Annotated[bool, typer.Option("--debug")] = False,
    config: Annotated[Optional[str], typer.Option("--config")] = None,
) -> None:
    """Run the full ablation experiment grid (E0–E15)."""
    _setup_logging(debug)
    from digitaldna.config import load_config
    from digitaldna.utils import seed_everything

    cfg = load_config(config, debug=debug)
    seed_everything(cfg.seed)

    root = _get_project_root()
    from digitaldna.data.load import load_processed
    from digitaldna.evaluation.report import generate_ablation_report

    subset = only or "all"
    typer.echo(f"Running experiments: {subset}")

    df, splits = load_processed(root, cfg)

    from digitaldna.models.baselines import run_baseline_experiments

    exp_results = run_baseline_experiments(df, splits, cfg, root=root, subset=subset)

    typer.echo(f"\n── Experiment results ({len(exp_results)} experiments) ──")
    for exp_id, res in sorted(exp_results.items()):
        prauc = res.get("test_prauc", res.get("mean_prauc", float("nan")))
        typer.echo(f"  {exp_id:4s}: PR-AUC={prauc:.4f}")

    generate_ablation_report(exp_results, cfg, root=root)
    typer.echo("\n✓  run-experiments complete")


@app.command("evaluate")
def evaluate(
    debug: Annotated[bool, typer.Option("--debug")] = False,
    config: Annotated[Optional[str], typer.Option("--config")] = None,
) -> None:
    """Compute metrics, earliness, calibration, fairness → artifacts."""
    _setup_logging(debug)
    from digitaldna.config import load_config
    from digitaldna.utils import seed_everything

    cfg = load_config(config, debug=debug)
    seed_everything(cfg.seed)

    root = _get_project_root()
    from digitaldna.data.load import load_processed
    from digitaldna.evaluation.report import run_full_evaluation

    df, splits = load_processed(root, cfg)
    run_full_evaluation(df, splits, cfg, root=root, debug=debug)
    typer.echo("\n✓  evaluate complete")


@app.command("explain")
def explain(
    debug: Annotated[bool, typer.Option("--debug")] = False,
    config: Annotated[Optional[str], typer.Option("--config")] = None,
) -> None:
    """Generate SHAP values and reason codes for test student-weeks."""
    _setup_logging(debug)
    from digitaldna.config import load_config
    from digitaldna.utils import seed_everything

    cfg = load_config(config, debug=debug)
    seed_everything(cfg.seed)

    root = _get_project_root()
    from digitaldna.data.load import load_processed
    from digitaldna.explain.shap_explainer import run_shap_pipeline

    df, splits = load_processed(root, cfg)
    run_shap_pipeline(df, splits, cfg, root=root, debug=debug)
    typer.echo("\n✓  explain complete")


@app.command("serve-api")
def serve_api(
    host: Annotated[str, typer.Option("--host")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port")] = 8000,
    debug: Annotated[bool, typer.Option("--debug")] = False,
    config: Annotated[Optional[str], typer.Option("--config")] = None,
) -> None:
    """Start the FastAPI backend on port 8000."""
    _setup_logging(debug)
    import uvicorn

    from digitaldna.config import load_config

    cfg = load_config(config, debug=debug)
    root = _get_project_root()

    # Precompute predictions if needed
    _ensure_precomputed(root, cfg, debug)

    typer.echo(f"Starting API on http://{host}:{port}")
    uvicorn.run("digitaldna.app.api:api_app", host=host, port=port, reload=False)


@app.command("serve-dashboard")
def serve_dashboard(
    debug: Annotated[bool, typer.Option("--debug")] = False,
    config: Annotated[Optional[str], typer.Option("--config")] = None,
) -> None:
    """Start the Streamlit dashboard on port 8501."""
    _setup_logging(debug)
    import subprocess
    import sys

    dashboard_path = Path(__file__).parent / "app" / "dashboard" / "Home.py"
    typer.echo(f"Starting dashboard: {dashboard_path}")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(dashboard_path), "--server.port=8501"], check=True)


@app.command("all")
def run_all(
    debug: Annotated[bool, typer.Option("--debug")] = False,
    config: Annotated[Optional[str], typer.Option("--config")] = None,
) -> None:
    """Run the full pipeline: build-data → train → experiments → evaluate → explain."""
    _setup_logging(debug)
    typer.echo("═" * 60)
    typer.echo("  Digital DNA — Full Pipeline")
    typer.echo("═" * 60)

    # Run steps directly (avoid runner overhead)
    _all_pipeline(debug=debug, config=config)


def _all_pipeline(debug: bool, config: Optional[str]) -> None:
    """Execute the full pipeline sequentially."""
    from digitaldna.config import load_config
    from digitaldna.utils import seed_everything

    cfg = load_config(config, debug=debug)
    seed_everything(cfg.seed)

    root = _get_project_root()

    # Step 1: build data
    typer.echo("\n[1/5] Building data …")
    from digitaldna.data.load import load_raw_tables
    from digitaldna.data.synthetic import generate_synthetic_oulad

    raw_dir = root / cfg.paths.raw
    if not any(raw_dir.glob("*.csv")):
        generate_synthetic_oulad(raw_dir, seed=cfg.seed, debug=debug)

    tables = load_raw_tables(raw_dir)
    for name, df in tables.items():
        typer.echo(f"  {name}: {len(df):,} rows")

    from digitaldna.data.build_weekly import build_weekly_table
    from digitaldna.data.splits import make_splits

    processed_dir = root / cfg.paths.processed
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = processed_dir / "student_week.parquet"
    out_splits = processed_dir / "splits.json"

    df_weekly = build_weekly_table(tables, cfg, root)
    df_weekly.to_parquet(out_parquet, index=False)

    import json

    splits = make_splits(df_weekly, cfg, seed=cfg.seed)
    with open(out_splits, "w") as f:
        json.dump(splits, f)
    typer.echo(f"  ✓ student_week.parquet: {len(df_weekly):,} rows")

    # Step 2: baseline experiments
    typer.echo("\n[2/5] Running baseline experiments …")
    from digitaldna.data.load import load_processed
    from digitaldna.evaluation.report import generate_ablation_report
    from digitaldna.models.baselines import run_baseline_experiments

    df_p, splits_p = load_processed(root, cfg)
    exp_results = run_baseline_experiments(df_p, splits_p, cfg, root=root, subset="baselines")
    typer.echo(f"  ✓ {len(exp_results)} baseline experiments done")

    # Step 3: torch experiments
    typer.echo("\n[3/5] Running torch experiments …")
    from digitaldna.models.train_torch import train_dna_net

    torch_res = train_dna_net(df_p, splits_p, cfg, feature_set="all", label_col="y_eventual", root=root)
    exp_results["E9_dna_net"] = torch_res
    typer.echo(f"  ✓ torch experiment done (E9_dna_net: PR-AUC={torch_res['mean_prauc']:.4f})")

    generate_ablation_report(exp_results, cfg, root=root)

    # Step 4: evaluate
    typer.echo("\n[4/5] Evaluating …")
    from digitaldna.evaluation.report import run_full_evaluation

    run_full_evaluation(df_p, splits_p, cfg, root=root, debug=debug)
    typer.echo("  ✓ evaluation done")

    # Step 5: explain
    typer.echo("\n[5/5] Generating explanations …")
    from digitaldna.explain.shap_explainer import run_shap_pipeline

    run_shap_pipeline(df_p, splits_p, cfg, root=root, debug=debug)
    typer.echo("  ✓ explain done")

    typer.echo("\n" + "═" * 60)
    typer.echo("  ✅ Full pipeline complete!")
    typer.echo("═" * 60)


def _ensure_precomputed(root: Path, cfg: Any, debug: bool) -> None:
    """Ensure predictions parquet exists; if not, run the pipeline."""
    pred_path = root / cfg.paths.artifacts / "predictions" / "test_predictions.parquet"
    if not pred_path.exists():
        typer.echo("⚠  Predictions not found — run `python -m digitaldna.cli all --debug` first")
        typer.echo(f"Expected: {pred_path}")


if __name__ == "__main__":
    app()
