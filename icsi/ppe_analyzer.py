"""
Advanced PPE Analysis Engine
Multi-signal ensemble: zone color (HSV), person detection confidence,
temporal smoothing, and OSHA compliance mapping.
"""
from typing import Dict, List, Any, Optional
import math

# OSHA / ANSI reference map
PPE_STANDARDS = {
    "hardhat": {"standard": "OSHA 1910.135 / ANSI Z89.1", "label": "Hard Hat", "severity": "critical"},
    "vest": {"standard": "OSHA 1910.132 / ANSI/ISEA 107", "label": "Safety Vest", "severity": "high"},
    "mask": {"standard": "OSHA 1910.134", "label": "Face Mask / Respirator", "severity": "high"},
    "glasses": {"standard": "OSHA 1910.133 / ANSI Z87.1", "label": "Safety Glasses", "severity": "medium"},
}

# HSV ranges for industrial PPE colors — calibrated for real-world footage
PPE_HSV_PROFILES = {
    "hardhat": [
        # Only distinctively coloured hard hats — avoids false positives from hair/background
        # Yellow/neon hardhats
        {"h_min": 35, "h_max": 75, "s_min": 0.35, "v_min": 0.40},
        # Orange/red hardhats
        {"h_min": 0,  "h_max": 22, "s_min": 0.40, "v_min": 0.35},
        {"h_min": 338,"h_max": 360,"s_min": 0.40, "v_min": 0.35},
        # Blue hardhats
        {"h_min": 185,"h_max": 245,"s_min": 0.40, "v_min": 0.30},
        # Green hardhats
        {"h_min": 80, "h_max": 150,"s_min": 0.40, "v_min": 0.30},
        # White/bright helmets — strict: very low saturation + very high brightness
        # (prevents background walls & bright skin from triggering)
        {"h_min": 0,  "h_max": 360,"s_max": 0.15, "v_min": 0.85},
        # NOTE: Grey/metallic and Black/dark profiles INTENTIONALLY REMOVED
        # They cause false positives: dark hair ≈ black helmet, background walls ≈ grey helmet
    ],
    "vest": [
        # ★ PRIMARY: Neon yellow-green (most common hi-vis) — WIDE range
        {"h_min": 35, "h_max": 95, "s_min": 0.30, "v_min": 0.35},
        # Neon orange hi-vis vest
        {"h_min": 8,  "h_max": 38, "s_min": 0.40, "v_min": 0.40},
        # Bright red safety vest
        {"h_min": 0,  "h_max": 10, "s_min": 0.45, "v_min": 0.35},
        {"h_min": 340,"h_max": 360,"s_min": 0.45, "v_min": 0.35},
        # Silver/white retroreflective stripes (often on vests)
        {"h_min": 0,  "h_max": 360,"s_max": 0.20, "v_min": 0.72},
        # Blue/navy hi-vis vest with reflective stripes
        {"h_min": 185,"h_max": 245,"s_min": 0.25, "v_min": 0.25},
    ],
    "mask": [
        # Surgical blue/cyan mask
        {"h_min": 175,"h_max": 235,"s_min": 0.30, "v_min": 0.25},
        # White surgical / N95 white
        {"h_min": 0,  "h_max": 360,"s_max": 0.18, "v_min": 0.78},
        # Grey N95/P100 respirator
        {"h_min": 0,  "h_max": 360,"s_max": 0.20, "v_min": 0.30, "v_max": 0.80},
        # Black cloth mask
        {"h_min": 0,  "h_max": 360,"s_max": 0.30, "v_max": 0.22},
    ],
    "glasses": [
        # Dark tinted lens
        {"h_min": 0,  "h_max": 360,"s_min": 0.0, "v_min": 0.0, "v_max": 0.20},
        # Clear/reflective lens (high brightness, very low sat)
        {"h_min": 0,  "h_max": 360,"s_max": 0.10, "v_min": 0.88},
    ],
}


def rgb_to_hsv(r: float, g: float, b: float) -> tuple:
    r, g, b = r / 255.0, g / 255.0, b / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    v = mx
    s = 0.0 if mx == 0 else d / mx
    if d == 0:
        h = 0.0
    elif mx == r:
        h = (60 * ((g - b) / d) + 360) % 360
    elif mx == g:
        h = (60 * ((b - r) / d) + 120) % 360
    else:
        h = (60 * ((r - g) / d) + 240) % 360
    return h, s, v


def _match_hsv(h: float, s: float, v: float, profile: dict) -> bool:
    h_min = profile.get("h_min", 0)
    h_max = profile.get("h_max", 360)
    s_min = profile.get("s_min", 0)
    s_max = profile.get("s_max", 1.0)
    v_min = profile.get("v_min", 0)
    v_max = profile.get("v_max", 1.0)
    if h_min <= h_max:
        h_ok = h_min <= h <= h_max
    else:
        h_ok = h >= h_min or h <= h_max

    return h_ok and (s_min <= s <= s_max) and (v_min <= v <= v_max)


def analyze_zone_pixels(pixels: List[List[int]], ppe_type: str) -> Dict[str, Any]:
    """Analyze RGB pixel grid [[r,g,b], ...] for PPE presence."""
    if not pixels:
        return {"detected": False, "confidence": 0.0, "match_ratio": 0.0}

    profiles = PPE_HSV_PROFILES.get(ppe_type, [])
    match_count = 0
    total = len(pixels)

    for px in pixels:
        if len(px) < 3:
            continue
        h, s, v = rgb_to_hsv(px[0], px[1], px[2])
        for prof in profiles:
            if _match_hsv(h, s, v, prof):
                match_count += 1
                break

    ratio = match_count / max(total, 1)
    # Calibrated thresholds: PPE items rarely dominate a crop zone because of
    # mixed clothing, straps, shadows — use lower thresholds but still require coverage
    # Note: hardhat uses a higher threshold (0.15) because its crop is very small and targeted
    thresholds = {"hardhat": 0.15, "vest": 0.07, "mask": 0.05, "glasses": 0.03}
    threshold = thresholds.get(ppe_type, 0.07)
    detected = ratio >= threshold

    confidence = min(99.9, max(0.0, (ratio / threshold) * 55 + (40 if detected else 0)))
    if detected:
        confidence = min(99.9, 80 + ratio * 80)

    return {
        "detected": detected,
        "confidence": round(confidence, 1),
        "match_ratio": round(ratio, 4),
        "standard": PPE_STANDARDS.get(ppe_type, {}).get("standard", "OSHA 1910.132"),
    }


def analyze_person(
    person_id: str,
    person_score: float,
    bbox: List[float],
    zone_samples: Dict[str, List[List[int]]],
    rules: Dict[str, bool],
    history: Optional[List[Dict]] = None,
) -> Dict[str, Any]:
    """
    Full person PPE analysis with temporal smoothing.
    history: last N frame results for this person_id
    """
    ppe_results = {}
    missing = []
    detected_items = []

    for ppe_type, required in rules.items():
        if not required:
            ppe_results[ppe_type] = {"detected": True, "confidence": 100.0, "required": False}
            continue
        samples = zone_samples.get(ppe_type, [])
        result = analyze_zone_pixels(samples, ppe_type)
        result["required"] = True
        result["label"] = PPE_STANDARDS.get(ppe_type, {}).get("label", ppe_type)
        result["severity"] = PPE_STANDARDS.get(ppe_type, {}).get("severity", "medium")
        ppe_results[ppe_type] = result

        if result["detected"]:
            detected_items.append(result["label"])
        else:
            missing.append(f"NO-{result['label'].replace(' ', '')}")

    # Temporal smoothing: require 2/3 recent frames to confirm violation
    confirmed_missing = list(missing)
    if history and len(history) >= 2:
        confirmed_missing = []
        for ppe_type, required in rules.items():
            if not required:
                continue
            if ppe_results[ppe_type]["detected"]:
                continue
            # Count how many recent frames also missed this PPE
            miss_count = sum(
                1 for h in history[-3:]
                if not h.get("ppe_results", {}).get(ppe_type, {}).get("detected", True)
            )
            if miss_count >= 2 or len(history) < 2:
                label = PPE_STANDARDS.get(ppe_type, {}).get("label", ppe_type)
                confirmed_missing.append(f"NO-{label.replace(' ', '')}")

    compliant = len(confirmed_missing) == 0
    avg_conf = sum(r["confidence"] for r in ppe_results.values() if r.get("required")) / max(
        sum(1 for r in rules.values() if r), 1
    )

    # Ensemble score: person detection + PPE analysis
    ensemble_score = min(99.9, person_score * 100 * 0.4 + avg_conf * 0.6)

    risk_level = "LOW"
    if confirmed_missing:
        severities = [
            PPE_STANDARDS.get(t, {}).get("severity", "medium")
            for t in rules
            if rules[t] and not ppe_results[t]["detected"]
        ]
        if "critical" in severities:
            risk_level = "CRITICAL"
        elif "high" in severities:
            risk_level = "HIGH"
        else:
            risk_level = "MEDIUM"

    return {
        "person_id": person_id,
        "bbox": bbox,
        "compliant": compliant,
        "missing_ppe": confirmed_missing,
        "detected_ppe": detected_items,
        "ppe_results": ppe_results,
        "person_confidence": round(person_score * 100, 1),
        "ensemble_confidence": round(ensemble_score, 1),
        "risk_level": risk_level,
        "osha_references": [
            PPE_STANDARDS[t]["standard"]
            for t in rules
            if rules[t] and not ppe_results[t]["detected"]
        ],
    }


def analyze_frame(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze full frame with multiple persons."""
    persons_in = payload.get("persons", [])
    rules = payload.get("rules", {"hardhat": True, "vest": True, "mask": True, "glasses": False})
    zone = payload.get("zone", "Live Camera")
    history_map = payload.get("history", {})

    results = []
    total_violations = 0
    total_compliant = 0

    for i, person in enumerate(persons_in):
        pid = person.get("id", f"worker_{i + 1}")
        hist = history_map.get(pid, [])
        analysis = analyze_person(
            person_id=pid,
            person_score=person.get("score", 0.8),
            bbox=person.get("bbox", [0, 0, 0, 0]),
            zone_samples=person.get("zone_samples", {}),
            rules=rules,
            history=hist,
        )
        results.append(analysis)
        if analysis["compliant"]:
            total_compliant += 1
        else:
            total_violations += 1

    compliance_pct = round(
        (total_compliant / max(len(results), 1)) * 100, 1
    ) if results else 100.0

    return {
        "zone": zone,
        "persons": results,
        "summary": {
            "total_persons": len(results),
            "violations": total_violations,
            "compliant": total_compliant,
            "compliance_pct": compliance_pct,
            "frame_confidence": round(
                sum(r["ensemble_confidence"] for r in results) / max(len(results), 1), 1
            ) if results else 0,
        },
        "timestamp": payload.get("timestamp"),
    }
