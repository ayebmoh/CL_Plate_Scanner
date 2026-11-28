"""Apply the deployment gate and register/promote a candidate OCR model.

The gate refuses to ship a model that regresses the frozen test split, so
feedback can never silently make the product worse. Only a passing candidate is
copied into ``backend/models/versions/<version>/`` and recorded in the registry.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any
from urllib import request

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from model_registry import (  # noqa: E402
    VERSIONS_DIR,
    activate_model,
    active_model,
    bootstrap_bundled_model,
    initialize_model_registry,
    register_model,
)

CONTINUOUS_DIR = Path(__file__).resolve().parent
DEFAULT_GATE = {
    "max_cer_regression": 0.005,
    "min_exact_improvement": 0.0,
    "max_region_regression": 0.02,
    "min_region_samples": 10,
    "min_feedback_samples": 10,
    "require_feedback_no_regression": True,
    # Optional real-crop checks, applied only when the report contains a
    # "degraded" section (evaluate_candidate.py --degraded-height).
    "max_degraded_cer_regression": 0.005,
    "min_degraded_exact_improvement": 0.0,
    "min_degraded_samples": 20,
    # Layout slices make a short-layout regression visible even when the
    # long-plate majority hides it in the overall number.
    "max_layout_regression": 0.05,
    "min_layout_samples": 20,
}


def load_gate(path: Path | None) -> dict[str, Any]:
    gate = dict(DEFAULT_GATE)
    if path:
        path = Path(path)
        if path.is_file():
            gate.update(json.loads(path.read_text(encoding="utf-8")))
    return gate


def evaluate_gate(report: dict[str, Any], gate: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    candidate = report.get("candidate") or {}
    baseline = report.get("baseline") or {}
    if not candidate or not baseline:
        return False, [
            {
                "check": "report",
                "passed": False,
                "detail": "The report needs both candidate and baseline metrics. "
                "Re-run evaluate_candidate.py with --baseline-model.",
            }
        ]

    checks: list[dict[str, Any]] = []
    epsilon = 1e-9

    def add(name: str, passed: bool, candidate_value: Any, baseline_value: Any, detail: str = "") -> None:
        checks.append(
            {
                "check": name,
                "passed": bool(passed),
                "candidate": candidate_value,
                "baseline": baseline_value,
                "detail": detail,
            }
        )

    cand_overall = candidate["overall"]
    base_overall = baseline["overall"]
    add(
        "overall_exact",
        cand_overall["exact"] + epsilon >= base_overall["exact"] + gate["min_exact_improvement"],
        cand_overall["exact"],
        base_overall["exact"],
        f"needs >= baseline + {gate['min_exact_improvement']}",
    )
    add(
        "overall_cer",
        cand_overall["cer"] <= base_overall["cer"] + gate["max_cer_regression"] + epsilon,
        cand_overall["cer"],
        base_overall["cer"],
        f"allows +{gate['max_cer_regression']} CER",
    )

    cand_feedback = (candidate.get("by_origin") or {}).get("feedback")
    base_feedback = (baseline.get("by_origin") or {}).get("feedback")
    if cand_feedback and base_feedback:
        enough = cand_feedback["samples"] >= gate["min_feedback_samples"]
        if enough:
            add(
                "feedback_exact",
                cand_feedback["exact"] + epsilon >= base_feedback["exact"],
                cand_feedback["exact"],
                base_feedback["exact"],
                "no regression on feedback-origin samples",
            )
            add(
                "feedback_cer",
                cand_feedback["cer"] <= base_feedback["cer"] + gate["max_cer_regression"] + epsilon,
                cand_feedback["cer"],
                base_feedback["cer"],
                f"allows +{gate['max_cer_regression']} CER",
            )
        elif gate["require_feedback_no_regression"]:
            checks.append(
                {
                    "check": "feedback_samples",
                    "passed": True,
                    "skipped": True,
                    "detail": (
                        f"only {cand_feedback['samples']} feedback test samples "
                        f"(minimum {gate['min_feedback_samples']}); feedback regression "
                        "check skipped, overall checks still apply"
                    ),
                }
            )

    baseline_regions = baseline.get("by_region") or {}
    for region, candidate_region in (candidate.get("by_region") or {}).items():
        if candidate_region["samples"] < gate["min_region_samples"]:
            continue
        base_region = baseline_regions.get(region)
        if not base_region:
            continue
        add(
            f"region:{region}",
            candidate_region["exact"] + epsilon
            >= base_region["exact"] - gate["max_region_regression"],
            candidate_region["exact"],
            base_region["exact"],
            f"allows -{gate['max_region_regression']} exact",
        )

    baseline_layouts = baseline.get("by_layout") or {}
    for layout, candidate_layout in (candidate.get("by_layout") or {}).items():
        if candidate_layout["samples"] < gate["min_layout_samples"]:
            continue
        base_layout = baseline_layouts.get(layout)
        if not base_layout:
            continue
        add(
            f"layout:{layout}",
            candidate_layout["exact"] + epsilon
            >= base_layout["exact"] - gate["max_layout_regression"],
            candidate_layout["exact"],
            base_layout["exact"],
            f"allows -{gate['max_layout_regression']} exact",
        )

    degraded = report.get("degraded") or {}
    cand_degraded = (degraded.get("candidate") or {}).get("overall")
    base_degraded = (degraded.get("baseline") or {}).get("overall")
    if cand_degraded and base_degraded:
        if degraded.get("samples", 0) >= gate["min_degraded_samples"]:
            add(
                "degraded_exact",
                cand_degraded["exact"] + epsilon
                >= base_degraded["exact"] + gate["min_degraded_exact_improvement"],
                cand_degraded["exact"],
                base_degraded["exact"],
                f"real crops at h={degraded.get('height')}px need "
                f">= baseline + {gate['min_degraded_exact_improvement']}",
            )
            add(
                "degraded_cer",
                cand_degraded["cer"]
                <= base_degraded["cer"] + gate["max_degraded_cer_regression"] + epsilon,
                cand_degraded["cer"],
                base_degraded["cer"],
                f"allows +{gate['max_degraded_cer_regression']} CER on real-crop sizes",
            )
        else:
            checks.append(
                {
                    "check": "degraded_samples",
                    "passed": True,
                    "skipped": True,
                    "detail": (
                        f"only {degraded.get('samples', 0)} degraded samples "
                        f"(minimum {gate['min_degraded_samples']}); check skipped"
                    ),
                }
            )

        cand_degraded_layouts = (degraded.get("candidate") or {}).get("by_layout") or {}
        base_degraded_layouts = (degraded.get("baseline") or {}).get("by_layout") or {}
        for layout, cand_layout in cand_degraded_layouts.items():
            if cand_layout["samples"] < gate["min_layout_samples"]:
                continue
            base_layout = base_degraded_layouts.get(layout)
            if not base_layout:
                continue
            add(
                f"degraded_layout:{layout}",
                cand_layout["exact"] + epsilon
                >= base_layout["exact"] - gate["max_layout_regression"],
                cand_layout["exact"],
                base_layout["exact"],
                f"allows -{gate['max_layout_regression']} exact",
            )

    return all(check["passed"] for check in checks), checks


def reload_server(server: str, key: str | None) -> str:
    url = server.rstrip("/") + "/models/reload"
    req = request.Request(url, data=b"", method="POST")
    if key:
        req.add_header("X-Feedback-Key", key)
    with request.urlopen(req, timeout=15) as response:  # noqa: S310 - operator supplied URL
        return f"HTTP {response.status}: {response.read().decode('utf-8', 'replace')}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True, help="evaluate_candidate.py report.")
    parser.add_argument("--model", type=Path, required=True, help="Candidate ONNX artifact.")
    parser.add_argument("--config", type=Path, required=True, help="Candidate plate config YAML.")
    parser.add_argument("--version", default=None, help="Version id (generated when omitted).")
    parser.add_argument("--gate", type=Path, default=CONTINUOUS_DIR / "gate.json")
    parser.add_argument("--trained-on", type=int, default=0, help="Number of training examples.")
    parser.add_argument("--base-version", default=None, help="Version this candidate was tuned from.")
    parser.add_argument("--promote", action="store_true", help="Activate after registering.")
    parser.add_argument("--server", default=None, help="API origin to hot reload, e.g. http://127.0.0.1:8000")
    parser.add_argument("--key", default=None, help="FEEDBACK_API_KEY for the reload request.")
    parser.add_argument("--force", action="store_true", help="Register even when the gate fails.")
    args = parser.parse_args()

    report = json.loads(args.metrics.read_text(encoding="utf-8"))
    gate = load_gate(args.gate)
    passed, checks = evaluate_gate(report, gate)

    print("Gate checks:")
    for check in checks:
        status = "PASS" if check["passed"] else "FAIL"
        print(
            f"  [{status}] {check['check']}: candidate={check.get('candidate')} "
            f"baseline={check.get('baseline')} {check.get('detail', '')}".rstrip()
        )

    if not passed and not args.force:
        print("\nCandidate rejected. The active model was not changed.")
        raise SystemExit(2)
    if not passed:
        print(
            "\nGate failed but --force was supplied; registering as a candidate only "
            "(activation is ignored)."
        )
        args.promote = False

    initialize_model_registry()
    bootstrap_bundled_model()
    sha = (report.get("candidate") or {}).get("model_sha256", "")[:8]
    version = args.version or (
        f"ocr_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{sha or 'local'}"
    )
    base_version = args.base_version or (active_model("ocr_tunisian") or {}).get("version")

    destination = VERSIONS_DIR / version
    destination.mkdir(parents=True, exist_ok=True)
    artifact = destination / "tunisian_ocr.onnx"
    config = destination / "tunisian_plate_config.yaml"
    shutil.copy2(args.model, artifact)
    shutil.copy2(args.config, config)
    (destination / "METRICS.json").write_text(
        json.dumps(
            {
                "report": report,
                "gate": gate,
                "gate_checks": checks,
                "gate_passed": passed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    register_model(
        version=version,
        kind="ocr_tunisian",
        artifact_path=artifact,
        config_path=config,
        metrics={
            "gate_passed": passed,
            "gate_checks": checks,
            "candidate": report.get("candidate"),
            "baseline": report.get("baseline"),
            "dataset_version": report.get("dataset_version"),
            "split": report.get("split"),
            "samples": report.get("samples"),
        },
        base_version=base_version,
        dataset_version=report.get("dataset_version"),
        trained_on_count=args.trained_on,
        notes="Registered by training/continuous/promote_model.py",
        status="candidate",
    )
    print(f"Registered candidate {version} (base: {base_version}).")

    if not args.promote:
        print(
            "Not activated. Run with --promote (or POST /models/"
            f"{version}/promote) once the numbers are reviewed."
        )
        return

    if not activate_model("ocr_tunisian", version):
        raise SystemExit(f"Could not activate {version}.")
    print(f"Activated {version}.")
    if args.server:
        try:
            print("Reload:", reload_server(args.server, args.key))
        except OSError as exc:
            print(
                "Could not reach the API to hot reload:",
                exc,
                "— restart the API or POST /models/reload.",
            )
    else:
        print("Restart the API, or POST /models/reload to load the new artifact.")


if __name__ == "__main__":
    main()
