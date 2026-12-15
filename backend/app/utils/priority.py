"""Road defect severity and maintenance prioritization scoring."""
from typing import Dict, Any

# Domain-expert severity weights (0.0 to 1.0) aligned with highway pavement engineering
CLASS_SEVERITY_WEIGHTS: Dict[str, float] = {
    "waterlogged_pothole": 0.98,
    "pothole": 0.94,
    "potholes": 0.94,
    "d40": 0.94,
    "alligator": 0.88,
    "alligator_crack": 0.88,
    "alligator cracking": 0.88,
    "d20": 0.88,
    "rutting": 0.82,
    "surface_damage": 0.78,
    "edge_crack": 0.72,
    "edge cracking": 0.72,
    "crack": 0.62,
    "transverse_crack": 0.60,
    "transverse cracking": 0.60,
    "d10": 0.60,
    "longitudinal_crack": 0.52,
    "longitudinal cracking": 0.52,
    "d00": 0.52,
    "patching": 0.35,
    "repair": 0.35,
    "normal": 0.05,
    "no_damage": 0.05,
    "undamaged": 0.05,
}

MAINTENANCE_RECOMMENDATIONS: Dict[str, str] = {
    "waterlogged": "Emergency drainage clearing and full-depth hot-mix patching required immediately (hydroplaning & sub-base erosion risk).",
    "pothole": "Immediate full-depth asphalt patching and base compaction required within 24-48 hours.",
    "alligator": "Structural fatigue failure detected; schedule milling and hot-mix asphalt overlay.",
    "surface_damage": "Severe surface spalling/ravelling; schedule surface milling, tack coat, and asphalt resurfacing.",
    "rutting": "Wheel-path deformation detected; perform surface leveling and structural subgrade check.",
    "edge": "Road shoulder/edge deterioration; stabilize shoulder and apply edge sealing.",
    "crack": "Pavement cracking detected; perform crack routing and hot-poured bitumen sealant filling to prevent moisture ingress.",
    "transverse": "Thermal/shrinkage cracking; perform crack routing and hot-poured sealant filling.",
    "longitudinal": "Linear seam/load crack; apply crack sealing to prevent water infiltration.",
    "patching": "Existing repair patch; monitor perimeter bonding during routine inspection.",
    "normal": "Road surface appears structurally intact; no immediate intervention needed.",
}


def _match_weight(label: str) -> float:
    norm = label.lower().replace("-", "_").strip()
    if norm in CLASS_SEVERITY_WEIGHTS:
        return CLASS_SEVERITY_WEIGHTS[norm]
    for key, val in CLASS_SEVERITY_WEIGHTS.items():
        if key in norm or norm in key:
            return val
    return 0.65


def _match_recommendation(label: str) -> str:
    norm = label.lower()
    for key, rec in MAINTENANCE_RECOMMENDATIONS.items():
        if key in norm:
            return rec
    return "Inspect defect area and schedule preventive pavement sealing."


def compute_maintenance_priority(
    predicted_class: str,
    confidence: float,
    damage_extent_ratio: float = 0.25,
) -> Dict[str, Any]:
    """Compute a 0-100 Maintenance Priority Score, severity tier, and engineering action."""
    base_weight = _match_weight(predicted_class)
    extent_factor = min(1.0, max(0.1, float(damage_extent_ratio) * 2.0))
    raw_score = 100.0 * base_weight * (0.65 * float(confidence) + 0.35 * extent_factor)
    score = round(min(100.0, max(0.0, raw_score)), 1)

    if score >= 75.0:
        tier = "Critical"
        sla = "24-48 hours"
    elif score >= 55.0:
        tier = "High"
        sla = "Within 7 days"
    elif score >= 35.0:
        tier = "Medium"
        sla = "Within 30 days"
    else:
        tier = "Low"
        sla = "Routine quarterly cycle"

    return {
        "priority_score": score,
        "severity_tier": tier,
        "recommended_sla": sla,
        "action": _match_recommendation(predicted_class),
    }
