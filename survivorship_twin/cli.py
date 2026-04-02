"""
SurvivorshipTwin CLI.

Usage:
    survivorship-twin train   --config path/to/config.yaml
    survivorship-twin eval    --checkpoint ckpt.pt --data path/
    survivorship-twin predict --checkpoint ckpt.pt --patient patient.json
    survivorship-twin serve   --checkpoint ckpt.pt [--port 8050]
    survivorship-twin synth   --n 500 --out synthetic_cohort/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-30s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("survivorship_twin.cli")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="survivorship-twin",
        description="SurvivorshipTwin — post-treatment cancer digital twin",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── train ──
    p_train = sub.add_parser("train", help="Run staged training pipeline")
    p_train.add_argument("--config", type=str, required=True, help="YAML config path")
    p_train.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")

    # ── eval ──
    p_eval = sub.add_parser("eval", help="Evaluate a trained model")
    p_eval.add_argument("--checkpoint", type=str, required=True)
    p_eval.add_argument("--data", type=str, required=True, help="Data directory")
    p_eval.add_argument("--output", type=str, default="eval_results.json")

    # ── predict ──
    p_pred = sub.add_parser("predict", help="Run inference for a single patient")
    p_pred.add_argument("--checkpoint", type=str, required=True)
    p_pred.add_argument("--patient", type=str, required=True, help="Patient JSON file")

    # ── serve ──
    p_serve = sub.add_parser("serve", help="Launch Recovery Arc dashboard")
    p_serve.add_argument("--checkpoint", type=str, default=None)
    p_serve.add_argument("--port", type=int, default=8050)
    p_serve.add_argument("--debug", action="store_true")

    # ── api ──
    p_api = sub.add_parser("api", help="Launch FastAPI prediction service")
    p_api.add_argument("--checkpoint", type=str, default=None)
    p_api.add_argument("--port", type=int, default=8000)
    p_api.add_argument("--host", type=str, default="0.0.0.0")
    p_api.add_argument("--workers", type=int, default=1)

    # ── synth ──
    p_synth = sub.add_parser("synth", help="Generate synthetic cohort")
    p_synth.add_argument("--n", type=int, default=500)
    p_synth.add_argument("--out", type=str, default="synthetic_cohort")
    p_synth.add_argument("--seed", type=int, default=42)

    # ── dashboard ──
    p_dash = sub.add_parser("dashboard", help="Launch professional platform dashboard")
    p_dash.add_argument("--port", type=int, default=8050)
    p_dash.add_argument("--debug", action="store_true")

    # ── launch (unified: api + dashboard + webapp) ──
    p_launch = sub.add_parser("launch", help="Launch all services (API + Dashboard + Web App)")
    p_launch.add_argument("--api-port", type=int, default=8000)
    p_launch.add_argument("--dashboard-port", type=int, default=8050)
    p_launch.add_argument("--host", type=str, default="0.0.0.0")
    p_launch.add_argument("--checkpoint", type=str, default=None)
    p_launch.add_argument("--debug", action="store_true")

    return parser


def cmd_train(args):
    from survivorship_twin.config.loader import load_config
    from survivorship_twin.training.trainer import SurvivorshipTrainer

    config = load_config(args.config)
    trainer = SurvivorshipTrainer(config)

    if args.resume:
        trainer.resume_from_checkpoint(Path(args.resume))

    trainer.run()
    logger.info("Training complete.")


def cmd_eval(args):
    import torch
    from survivorship_twin.inference import TwinInferenceEngine
    from survivorship_twin.evaluation.metrics import full_evaluation_report
    from survivorship_twin.datasets.synthetic import generate_synthetic_cohort

    logger.info(f"Loading checkpoint: {args.checkpoint}")
    engine = TwinInferenceEngine(args.checkpoint)

    # Load data directory — look for JSON patient files
    data_dir = Path(args.data)
    patient_files = list(data_dir.glob("*.json"))

    if not patient_files:
        logger.warning("No patient JSON files found, using synthetic cohort (n=50)")
        records = generate_synthetic_cohort(n=50, seed=42)
        patient_dicts = [r.model_dump() for r in records]
    else:
        patient_dicts = []
        for pf in patient_files:
            patient_dicts.append(json.loads(pf.read_text(encoding="utf-8")))
        logger.info(f"Loaded {len(patient_dicts)} patients from {data_dir}")

    # Run batch inference
    results = engine.predict_batch(patient_dicts)
    logger.info(f"Inference complete: {len(results)} patients")

    # Serialise results to JSON
    output_path = Path(args.output)
    output_data = []
    for r in results:
        output_data.append({
            "patient_id": r.patient_id,
            "risk_tier": r.recurrence.risk_tier,
            "composite_survival": r.recurrence.composite_survival,
            "late_effects": [
                {"domain": le.domain, "grade": le.predicted_grade}
                for le in r.late_effects
            ],
            "functional": {
                "adl": r.functional.adl_capacity,
                "rtw": r.functional.return_to_work_probability,
                "employment": r.functional.predicted_employment,
            },
            "care_priorities": [
                cp for cp in r.care_plan_priorities if cp.get("activated")
            ],
        })

    output_path.write_text(
        json.dumps(output_data, indent=2), encoding="utf-8"
    )
    logger.info(f"Results written to: {args.output}")


def cmd_predict(args):
    from survivorship_twin.inference import TwinInferenceEngine
    from survivorship_twin.care_plan.composer import CarePlanComposer, render_care_plan_markdown

    logger.info(f"Loading checkpoint: {args.checkpoint}")
    engine = TwinInferenceEngine(args.checkpoint)

    logger.info(f"Loading patient: {args.patient}")
    with open(args.patient, "r", encoding="utf-8") as f:
        patient_data = json.load(f)

    pid = patient_data.get("patient_id", "unknown")
    logger.info(f"Patient: {pid}")

    result = engine.predict(patient_data)

    # Print structured summary
    print(f"\n{'='*60}")
    print(f"  SurvivorshipTwin Prediction — {pid}")
    print(f"{'='*60}")
    print(f"\n  Risk Tier:  {result.recurrence.risk_tier.upper()}")
    print(f"  5-Year Recurrence-Free Survival: "
          f"{result.recurrence.composite_survival[-1]:.1%}")

    print(f"\n  Late Effects:")
    for le in result.late_effects:
        print(f"    {le.domain:25s}  Grade {le.predicted_grade}")

    print(f"\n  Functional Status:")
    print(f"    ADL Capacity:     {result.functional.adl_capacity:.2f}")
    print(f"    Return to Work:   {result.functional.return_to_work_probability:.1%}")
    print(f"    Employment:       {result.functional.predicted_employment}")

    print(f"\n  Care Plan Priorities:")
    for cp in result.care_plan_priorities:
        if cp.get("activated"):
            print(f"    ✓ {cp['priority']:30s} ({cp['probability']:.0%})")

    print(f"\n{'='*60}\n")
    logger.info("Prediction complete.")


def cmd_serve(args):
    from survivorship_twin.app.recovery_arc import create_app

    logger.info(f"Launching Recovery Arc on port {args.port}")
    app = create_app(debug=args.debug)
    app.run(port=args.port, debug=args.debug)


def cmd_api(args):
    import uvicorn
    from survivorship_twin.api import create_api

    logger.info(f"Launching FastAPI service on {args.host}:{args.port}")
    app = create_api(checkpoint_path=args.checkpoint, device=None)
    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers)


def cmd_dashboard(args):
    from survivorship_twin.app.dashboard import create_dashboard

    logger.info(f"Launching SurvivorshipTwin Dashboard on http://127.0.0.1:{args.port}")
    app = create_dashboard(debug=args.debug)
    app.run(port=args.port, debug=args.debug)


def cmd_synth(args):
    from survivorship_twin.datasets.synthetic import generate_synthetic_cohort

    logger.info(f"Generating {args.n} synthetic patients (seed={args.seed})")
    records = generate_synthetic_cohort(n=args.n, seed=args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for rec in records:
        fpath = out_dir / f"{rec.patient_id}.json"
        fpath.write_text(rec.model_dump_json(indent=2), encoding="utf-8")

    logger.info(f"Written {len(records)} records → {out_dir}/")


def cmd_launch(args):
    """Launch API server (with web app) + Dashboard concurrently."""
    import threading
    import uvicorn
    from survivorship_twin.api import create_api

    api_app = create_api(checkpoint_path=args.checkpoint, device=None)

    def run_api():
        logger.info(f"API + Web App → http://{args.host}:{args.api_port}")
        logger.info(f"  Web App     → http://127.0.0.1:{args.api_port}/app/")
        logger.info(f"  API Docs    → http://127.0.0.1:{args.api_port}/docs")
        uvicorn.run(api_app, host=args.host, port=args.api_port, log_level="warning")

    def run_dashboard():
        from survivorship_twin.app.dashboard import create_dashboard
        logger.info(f"Dashboard     → http://127.0.0.1:{args.dashboard_port}")
        dash_app = create_dashboard(debug=args.debug)
        dash_app.run(port=args.dashboard_port, debug=args.debug)

    api_thread = threading.Thread(target=run_api, daemon=True)
    api_thread.start()

    logger.info("=" * 60)
    logger.info("  SurvivorshipTwin Platform — All Services Starting")
    logger.info("=" * 60)

    # Dashboard runs on main thread
    run_dashboard()


def main():
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "train":     cmd_train,
        "eval":      cmd_eval,
        "predict":   cmd_predict,
        "serve":     cmd_serve,
        "api":       cmd_api,
        "dashboard": cmd_dashboard,
        "synth":     cmd_synth,
        "launch":    cmd_launch,
    }

    dispatch[args.command](args)


if __name__ == "__main__":
    main()
