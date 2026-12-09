#!/usr/bin/env python3
"""Standalone CLI for single X-ray bone fracture inference (YOLO11n / YOLO26n).

Note: This is an experimental research tool for the FracAtlas benchmark and is
not a clinically validated medical diagnostic device.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional, Tuple

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg")

MODEL_WEIGHTS = {
    "yolo11n": os.path.join("models", "yolo11n_best.pt"),
    "yolo26n": os.path.join("models", "yolo26n_best.pt"),
}

# Validation-calibrated optimal F1 thresholds (tau*) from benchmark evaluation
DEFAULT_THRESHOLDS = {
    "yolo11n": 0.23,
    "yolo26n": 0.16,
}

RESEARCH_DISCLAIMER = (
    "Experimental research system only — not a clinically validated diagnostic device."
)


def resolve_model_config(
    model_name: str,
    weights_override: Optional[str] = None,
    conf_override: Optional[float] = None,
) -> Tuple[str, float]:
    """Resolve model weights path and confidence threshold for the selected model."""
    if model_name not in MODEL_WEIGHTS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from: {list(MODEL_WEIGHTS)}")

    weights_path = weights_override if weights_override else MODEL_WEIGHTS[model_name]
    conf = DEFAULT_THRESHOLDS[model_name] if conf_override is None else float(conf_override)
    if not (0.0 < conf <= 1.0):
        raise ValueError(f"Confidence threshold must be in (0, 1], got {conf}")
    return weights_path, conf


def validate_image_path(image_path: str) -> str:
    """Validate that the input image exists and has a supported extension."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not image_path.lower().endswith(SUPPORTED_EXTENSIONS):
        raise ValueError(
            f"Unsupported image format for '{image_path}'. Supported: {SUPPORTED_EXTENSIONS}"
        )
    return os.path.abspath(image_path)


def run_prediction(
    image_path: str,
    model_name: str = "yolo26n",
    weights_path: Optional[str] = None,
    conf: Optional[float] = None,
    save_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run fracture detection on a single X-ray image and return structured results."""
    abs_image = validate_image_path(image_path)
    resolved_weights, resolved_conf = resolve_model_config(model_name, weights_path, conf)
    if not os.path.isfile(resolved_weights):
        raise FileNotFoundError(f"Model weights not found: {resolved_weights}")

    # Lazy import so CLI help and configuration helpers remain lightweight
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(resolved_weights)
    predict_kwargs: Dict[str, Any] = {
        "source": abs_image,
        "conf": resolved_conf,
        "imgsz": 640,
        "device": device,
        "verbose": False,
    }
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        predict_kwargs["save"] = True
        predict_kwargs["project"] = save_dir
        predict_kwargs["name"] = model_name
        predict_kwargs["exist_ok"] = True

    result = model.predict(**predict_kwargs)[0]
    detections = []
    for box in result.boxes:
        detections.append(
            {
                "class_id": int(box.cls.item()),
                "class_name": "fracture",
                "confidence": round(float(box.conf.item()), 4),
                "bbox_xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
            }
        )

    max_conf = max((d["confidence"] for d in detections), default=0.0)
    return {
        "model": model_name,
        "weights": resolved_weights,
        "image": abs_image,
        "threshold": resolved_conf,
        "fracture_detected": len(detections) > 0,
        "max_confidence": max_conf,
        "num_detections": len(detections),
        "detections": detections,
        "disclaimer": RESEARCH_DISCLAIMER,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run single X-ray fracture detection using YOLO11n or YOLO26n.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", required=True, help="Path to input X-ray image (.png/.jpg/.jpeg).")
    parser.add_argument(
        "--model",
        default="yolo26n",
        choices=sorted(MODEL_WEIGHTS.keys()),
        help="Model architecture to use.",
    )
    parser.add_argument("--weights", default=None, help="Optional custom .pt weights path.")
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confidence threshold in (0, 1]. Defaults to calibrated tau* (0.16 yolo26n, 0.23 yolo11n).",
    )
    parser.add_argument("--save-dir", default=None, help="Optional directory to save annotated output.")
    parser.add_argument("--json", action="store_true", help="Print output as JSON.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    output = run_prediction(
        image_path=args.image,
        model_name=args.model,
        weights_path=args.weights,
        conf=args.conf,
        save_dir=args.save_dir,
    )
    if args.json:
        print(json.dumps(output, indent=2))
    else:
        status = "FRACTURE DETECTED" if output["fracture_detected"] else "NO FRACTURE DETECTED"
        print(f"[{output['model'].upper()}] {status} (detections={output['num_detections']}, max_conf={output['max_confidence']:.4f}, tau={output['threshold']})")
        for idx, det in enumerate(output["detections"], start=1):
            print(f"  #{idx}: conf={det['confidence']:.4f}, bbox_xyxy={det['bbox_xyxy']}")
        print(f"Note: {output['disclaimer']}")


if __name__ == "__main__":
    main()
