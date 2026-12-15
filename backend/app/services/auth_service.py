"""Lightweight JSON-backed authentication & inspection history service."""
import base64
import hashlib
import hmac
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

_LOCK = threading.Lock()


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    salt = salt or os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return f"{salt}${digest}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt, digest = stored.split("$", 1)
        return hmac.compare_digest(_hash_password(password, salt), stored)
    except ValueError:
        return False


class AuthService:
    """Manages user accounts, signed bearer tokens, and GIS inspection logs."""

    def __init__(self, users_path: str, history_path: str, secret_key: str):
        self.users_path = users_path
        self.history_path = history_path
        self.secret_key = secret_key.encode("utf-8")
        os.makedirs(os.path.dirname(users_path), exist_ok=True)
        self._ensure_seed_user()

    def _read_json(self, path: str, default: Any) -> Any:
        if not os.path.exists(path):
            return default
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default

    def _write_json(self, path: str, data: Any) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _ensure_seed_user(self) -> None:
        with _LOCK:
            users = self._read_json(self.users_path, {})
            if not users:
                users["inspector@roadvision.ai"] = {
                    "name": "Lead Road Inspector",
                    "email": "inspector@roadvision.ai",
                    "role": "Municipal Engineer",
                    "password_hash": _hash_password("RoadVision@2026"),
                    "created_at": time.time(),
                }
                self._write_json(self.users_path, users)
            history = self._read_json(self.history_path, None)
            if history is None:
                self._write_json(self.history_path, [])

    def _sign_token(self, email: str, name: str) -> str:
        payload = json.dumps({"email": email, "name": name, "iat": int(time.time())}).encode("utf-8")
        b64 = base64.urlsafe_b64encode(payload).decode("ascii")
        sig = hmac.new(self.secret_key, b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def verify_token(self, token: str) -> Optional[Dict[str, Any]]:
        if not token or "." not in token:
            return None
        try:
            b64, sig = token.rsplit(".", 1)
            expected = hmac.new(self.secret_key, b64.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return None
            return json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
        except Exception:
            return None

    def register(self, name: str, email: str, password: str) -> Dict[str, Any]:
        with _LOCK:
            users = self._read_json(self.users_path, {})
            if email in users:
                raise ValueError("An account with this email already exists.")
            users[email] = {
                "name": name,
                "email": email,
                "role": "Field Inspector",
                "password_hash": _hash_password(password),
                "created_at": time.time(),
            }
            self._write_json(self.users_path, users)
        token = self._sign_token(email, name)
        return {
            "token": token,
            "user": {"name": name, "email": email, "role": "Field Inspector"},
        }

    def login(self, email: str, password: str) -> Dict[str, Any]:
        with _LOCK:
            users = self._read_json(self.users_path, {})
            user = users.get(email)
        if not user or not _verify_password(password, user["password_hash"]):
            raise PermissionError("Invalid email or password.")
        token = self._sign_token(user["email"], user["name"])
        return {
            "token": token,
            "user": {"name": user["name"], "email": user["email"], "role": user.get("role", "Inspector")},
        }

    def add_history(self, record: Dict[str, Any]) -> None:
        with _LOCK:
            history: List[Dict[str, Any]] = self._read_json(self.history_path, [])
            history.insert(0, record)
            self._write_json(self.history_path, history[:100])

    def get_history(self, limit: int = 30) -> List[Dict[str, Any]]:
        with _LOCK:
            history: List[Dict[str, Any]] = self._read_json(self.history_path, [])
        return history[:limit]
