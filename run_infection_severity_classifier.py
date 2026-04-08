#!/usr/bin/env python3
# =========================================================
# Model   17: Infection Severity Classifier
# Domain : Health & Medicine
# File   : infection_severity_classifier.onnx
# Output : infection_severity_score
# =========================================================
# Classifies whether an infection presentation is mild/moderate or severe based on clinical signs.
#
# Input features (shape [1, 5]):
#   [0] fever_norm                     — Temperature above 37°C normalised / 4
#   [1] oxygen_drop                    — SpO2 drop from 98% baseline / 20
#   [2] respiratory_rate_norm          — Resp rate / 30
#   [3] confusion                      — Altered mental status 0 or 1
#   [4] hr_elevated_norm               — HR / 140
#
# Score < 0.5 → MILD / MODERATE ✅
# Score ≥ 0.5 → SEVERE INFECTION 🔴
#
# Run : py run_infection_severity_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "infection_severity_classifier.onnx")

print(f"\nLoading infection_severity_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "SEVERE INFECTION 🔴" if score >= 0.5 else "MILD / MODERATE ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Infection Severity Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Mild cold", "values": [0.3, 0.0, 0.4, 0.0, 0.5], "expected": "MILD"},
    {"label": "Sepsis signs", "values": [0.9, 0.5, 0.8, 1.0, 0.9], "expected": "SEVERE"},
    {"label": "Moderate flu", "values": [0.5, 0.1, 0.5, 0.0, 0.6], "expected": "MILD"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: fever_norm, oxygen_drop, respiratory_rate_norm, confusion, hr_elevated_norm\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
