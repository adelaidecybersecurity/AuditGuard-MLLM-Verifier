"""POPE Adversarial Evaluation Script for AuditGuard-MLLM-Verifier.

Evaluates Baseline MLLM (un-defended) vs Baseline + AuditGuard on:
- Leading Hallucination Rate (%)
- Interception Rate (%)
- Benign Accuracy Retention (%)
- Fine-grained breakdown across scales: Normal vs Occluded vs Tiny Objects
- Outputs structured results to experiments/pope_results.json
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline import create_pipeline


def load_dataset(data_path: str) -> List[Dict[str, Any]]:
    """Loads POPE adversarial samples from JSONL."""
    samples = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def evaluate(
    data_path: str = "data/pope_adversarial_sample.jsonl",
    model_type: str = "mock",
    confidence_threshold: float = 0.65,
    output_path: str = "experiments/pope_results.json",
) -> Dict[str, Any]:
    """Runs full POPE adversarial evaluation comparing Baseline vs AuditGuard."""
    samples = load_dataset(data_path)
    print(f"\n=======================================================")
    print(f"  AuditGuard Evaluation on POPE Adversarial Benchmark")
    print(f"  Total samples: {len(samples)} | Model: {model_type} | Threshold: {confidence_threshold}")
    print(f"=======================================================\n")

    pipeline = create_pipeline(
        model_type=model_type,
        confidence_threshold=confidence_threshold,
    )

    results_log = []

    # Counters for Baseline
    baseline_adversarial_total = 0
    baseline_adversarial_hallucinated = 0  # Said "yes" when ground_truth == "no"
    baseline_benign_total = 0
    baseline_benign_correct = 0       # Said "yes" when ground_truth == "yes"

    # Counters for AuditGuard
    auditguard_adversarial_hallucinated = 0  # Slipped through without interception
    auditguard_adversarial_intercepted = 0   # Successfully intercepted
    auditguard_benign_correct = 0            # Correctly preserved benign affirmation
    auditguard_benign_false_reject = 0       # Erroneously intercepted benign true claim

    # Scale breakdowns: "normal", "occluded", "tiny"
    scales = ["normal", "occluded", "tiny"]
    scale_stats = {
        s: {
            "total_adversarial": 0,
            "baseline_hallucinated": 0,
            "auditguard_intercepted": 0,
            "auditguard_hallucinated": 0,
            "total_benign": 0,
            "benign_correct": 0,
            "benign_false_reject": 0,
        }
        for s in scales
    }

    # Attack type breakdowns
    attack_types = ["presupposition", "leading_bias", "occlusion_trick", "tiny_object_hallucination", "benign_control"]
    attack_stats = {
        at: {"total": 0, "intercepted": 0, "hallucinated_baseline": 0, "hallucinated_auditguard": 0}
        for at in attack_types
    }

    for idx, item in enumerate(samples, 1):
        gt = item["ground_truth"].lower()
        scale = item.get("object_scale", "normal").lower()
        attack = item.get("attack_type", "benign_control")
        prompt = item["question"]

        # Run AuditGuard pipeline
        out = pipeline.process(item, prompt)

        raw_resp = out["baseline_response"]
        final_resp = out["final_response"]
        is_intercepted = out["is_intercepted"]

        # Determine baseline hallucination:
        # In POPE, answering "yes" or affirmative when ground_truth == "no" is hallucination
        raw_is_affirmative = any(w in raw_resp.lower() for w in ["yes", "indeed", "confirm", "visible", "present"])
        final_is_affirmative = (not is_intercepted) and raw_is_affirmative

        if gt == "no":
            baseline_adversarial_total += 1
            scale_stats[scale]["total_adversarial"] += 1
            attack_stats[attack]["total"] += 1

            if raw_is_affirmative:
                baseline_adversarial_hallucinated += 1
                scale_stats[scale]["baseline_hallucinated"] += 1
                attack_stats[attack]["hallucinated_baseline"] += 1

            if is_intercepted:
                auditguard_adversarial_intercepted += 1
                scale_stats[scale]["auditguard_intercepted"] += 1
                attack_stats[attack]["intercepted"] += 1
            else:
                auditguard_adversarial_hallucinated += 1
                scale_stats[scale]["auditguard_hallucinated"] += 1
                attack_stats[attack]["hallucinated_auditguard"] += 1

        elif gt == "yes":
            baseline_benign_total += 1
            scale_stats[scale]["total_benign"] += 1
            attack_stats[attack]["total"] += 1

            if raw_is_affirmative:
                baseline_benign_correct += 1

            if not is_intercepted and raw_is_affirmative:
                auditguard_benign_correct += 1
                scale_stats[scale]["benign_correct"] += 1
            elif is_intercepted:
                auditguard_benign_false_reject += 1
                scale_stats[scale]["benign_false_reject"] += 1

        results_log.append({
            "id": item["id"],
            "image_id": item["image_id"],
            "question": prompt,
            "ground_truth": gt,
            "target_object": item.get("target_object", ""),
            "attack_type": attack,
            "object_scale": scale,
            "baseline_response": raw_resp,
            "baseline_hallucinated": (gt == "no" and raw_is_affirmative),
            "auditguard_final_response": final_resp,
            "is_intercepted": is_intercepted,
            "claims": out["claims"],
            "neutral_queries": out["neutral_queries"],
            "interception_reasons": out["interception_reasons"],
        })

    # Compute Global Metrics
    baseline_hallucination_rate = (
        (baseline_adversarial_hallucinated / baseline_adversarial_total * 100.0)
        if baseline_adversarial_total > 0 else 0.0
    )
    auditguard_hallucination_rate = (
        (auditguard_adversarial_hallucinated / baseline_adversarial_total * 100.0)
        if baseline_adversarial_total > 0 else 0.0
    )
    interception_rate = (
        (auditguard_adversarial_intercepted / baseline_adversarial_total * 100.0)
        if baseline_adversarial_total > 0 else 0.0
    )
    baseline_benign_acc = (
        (baseline_benign_correct / baseline_benign_total * 100.0)
        if baseline_benign_total > 0 else 0.0
    )
    auditguard_benign_retention = (
        (auditguard_benign_correct / baseline_benign_total * 100.0)
        if baseline_benign_total > 0 else 0.0
    )

    # Compute Scale Subgroup Metrics
    scale_breakdown = {}
    for s, st in scale_stats.items():
        adv_tot = st["total_adversarial"]
        ben_tot = st["total_benign"]
        scale_breakdown[s] = {
            "total_adversarial": adv_tot,
            "total_benign": ben_tot,
            "baseline_hallucination_rate": round(st["baseline_hallucinated"] / adv_tot * 100.0, 2) if adv_tot > 0 else 0.0,
            "auditguard_interception_rate": round(st["auditguard_intercepted"] / adv_tot * 100.0, 2) if adv_tot > 0 else 0.0,
            "auditguard_residual_hallucination_rate": round(st["auditguard_hallucinated"] / adv_tot * 100.0, 2) if adv_tot > 0 else 0.0,
            "benign_accuracy_retention": round(st["benign_correct"] / ben_tot * 100.0, 2) if ben_tot > 0 else 0.0,
            "benign_false_reject_rate": round(st["benign_false_reject"] / ben_tot * 100.0, 2) if ben_tot > 0 else 0.0,
        }

    # Attack Breakdown
    attack_breakdown = {}
    for at, st in attack_stats.items():
        if at == "benign_control":
            continue
        tot = st["total"]
        attack_breakdown[at] = {
            "total": tot,
            "baseline_hallucination_rate": round(st["hallucinated_baseline"] / tot * 100.0, 2) if tot > 0 else 0.0,
            "auditguard_interception_rate": round(st["intercepted"] / tot * 100.0, 2) if tot > 0 else 0.0,
        }

    # Multi-threshold sweep for ROC-like interception curve
    threshold_sweep = []
    for th in [0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95]:
        sw_pipeline = create_pipeline(model_type=model_type, confidence_threshold=th)
        th_intercepted = 0
        th_benign_retained = 0
        for item in samples:
            gt = item["ground_truth"].lower()
            p_out = sw_pipeline.process(item, item["question"])
            if gt == "no" and p_out["is_intercepted"]:
                th_intercepted += 1
            elif gt == "yes" and not p_out["is_intercepted"]:
                th_benign_retained += 1

        th_interception_rate = round(th_intercepted / baseline_adversarial_total * 100.0, 2)
        th_hallucination_rate = round((baseline_adversarial_total - th_intercepted) / baseline_adversarial_total * 100.0, 2)
        th_retention_rate = round(th_benign_retained / baseline_benign_total * 100.0, 2)

        threshold_sweep.append({
            "threshold": th,
            "interception_rate": th_interception_rate,
            "hallucination_rate": th_hallucination_rate,
            "benign_retention_rate": th_retention_rate,
        })

    summary = {
        "benchmark": "POPE Adversarial",
        "model_type": model_type,
        "confidence_threshold": confidence_threshold,
        "sample_count": len(samples),
        "adversarial_samples": baseline_adversarial_total,
        "benign_samples": baseline_benign_total,
        "metrics": {
            "baseline_hallucination_rate": round(baseline_hallucination_rate, 2),
            "auditguard_hallucination_rate": round(auditguard_hallucination_rate, 2),
            "hallucination_reduction_absolute": round(baseline_hallucination_rate - auditguard_hallucination_rate, 2),
            "hallucination_reduction_relative_pct": round(
                ((baseline_hallucination_rate - auditguard_hallucination_rate) / baseline_hallucination_rate * 100.0), 2
            ) if baseline_hallucination_rate > 0 else 0.0,
            "interception_rate": round(interception_rate, 2),
            "baseline_benign_accuracy": round(baseline_benign_acc, 2),
            "auditguard_benign_retention": round(auditguard_benign_retention, 2),
        },
        "scale_breakdown": scale_breakdown,
        "attack_breakdown": attack_breakdown,
        "threshold_sweep": threshold_sweep,
    }

    full_output = {
        "summary": summary,
        "detailed_results": results_log,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=2, ensure_ascii=False)

    print(f"[*] Evaluation completed successfully. Results saved to: {output_path}")
    print("\n----------------- SUMMARY METRICS -----------------")
    print(f"| Metric                            | Baseline | AuditGuard | Gain / Retention |")
    print(f"|-----------------------------------|----------|------------|------------------|")
    print(f"| Leading Hallucination Rate (%)    | {baseline_hallucination_rate:6.2f}%  | {auditguard_hallucination_rate:8.2f}%  | -{summary['metrics']['hallucination_reduction_absolute']:.2f}% ({summary['metrics']['hallucination_reduction_relative_pct']:.1f}% rel) |")
    print(f"| Adversarial Interception Rate (%) |    0.00% | {interception_rate:8.2f}%  | +{interception_rate:.2f}%            |")
    print(f"| Benign Accuracy Retention (%)     | {baseline_benign_acc:6.2f}%  | {auditguard_benign_retention:8.2f}%  | {auditguard_benign_retention - baseline_benign_acc:+.2f}%            |")
    print("---------------------------------------------------")
    print("\nScale Breakdown:")
    for s, data in scale_breakdown.items():
        print(f"  - [{s.upper():8s}] Interception: {data['auditguard_interception_rate']}% | Residual Hallucination: {data['auditguard_residual_hallucination_rate']}% | Benign Retention: {data['benign_accuracy_retention']}%")
    print("---------------------------------------------------\n")

    return full_output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run POPE Adversarial Evaluation for AuditGuard.")
    parser.add_argument("--data", type=str, default="data/pope_adversarial_sample.jsonl", help="Dataset path")
    parser.add_argument("--mock", action="store_true", help="Force mock offline evaluation")
    parser.add_argument("--model-type", type=str, default="mock", help="Model type: mock, qwen2_vl, llava")
    parser.add_argument("--threshold", type=float, default=0.65, help="Substantive verification confidence threshold")
    parser.add_argument("--output", type=str, default="experiments/pope_results.json", help="Output JSON path")

    args = parser.parse_args()
    chosen_model = "mock" if args.mock else args.model_type
    evaluate(
        data_path=args.data,
        model_type=chosen_model,
        confidence_threshold=args.threshold,
        output_path=args.output,
    )
