"""Request validation helpers for prediction and auth routes."""
from typing import Any, Dict, Optional, Tuple


def validate_gps_coords(lat: Any, lng: Any) -> Tuple[Optional[float], Optional[float]]:
    """Parse optional GPS latitude/longitude coordinates."""
    if lat in (None, "") or lng in (None, ""):
        return None, None
    try:
        lat_f = float(lat)
        lng_f = float(lng)
    except (TypeError, ValueError) as exc:
        raise ValueError("Latitude and longitude must be valid numbers.") from exc
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lng_f <= 180.0):
        raise ValueError("GPS coordinates out of range (lat [-90,90], lng [-180,180]).")
    return round(lat_f, 6), round(lng_f, 6)


def validate_auth_payload(data: Optional[Dict[str, Any]], require_name: bool = False) -> Dict[str, str]:
    """Validate login or registration JSON payload."""
    if not isinstance(data, dict):
        raise ValueError("Request body must be valid JSON.")
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))
    name = str(data.get("name", "")).strip()

    if not email or "@" not in email or "." not in email.split("@")[-1]:
        raise ValueError("Please provide a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    if require_name and len(name) < 2:
        raise ValueError("Full name must be at least 2 characters long.")
    return {"email": email, "password": password, "name": name}
