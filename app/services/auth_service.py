"""
Minimal local auth: user accounts + server-side sessions, stored as JSON
files next to the rest of this app's state (data/users.json,
data/sessions.json) - same lightweight file-store pattern as a job's
state.json, no database needed for a tool run by a handful of people.

Passwords are hashed with PBKDF2-HMAC-SHA256 (stdlib hashlib, no new
dependency) - 200k iterations is comfortably above OWASP's current minimum
for PBKDF2-SHA256.
"""

import hashlib
import hmac
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
USERS_PATH = DATA_DIR / "users.json"
SESSIONS_PATH = DATA_DIR / "sessions.json"

PBKDF2_ITERATIONS = 200_000
SESSION_COOKIE_NAME = "session_token"
SESSION_MAX_AGE_SECONDS = 30 * 24 * 60 * 60  # 30 days


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"{salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    salt_hex, _, _ = stored.partition("$")
    candidate = _hash_password(password, bytes.fromhex(salt_hex))
    return hmac.compare_digest(candidate, stored)


def _normalize_email(email: str) -> str:
    return email.strip().lower()


class AuthError(Exception):
    pass


def create_user(email: str, password: str) -> dict:
    email = _normalize_email(email)

    if "@" not in email or len(email) < 3:
        raise AuthError("Enter a valid email address")

    if len(password) < 8:
        raise AuthError("Password must be at least 8 characters")

    users = _read_json(USERS_PATH)

    if email in users:
        raise AuthError("An account with that email already exists")

    users[email] = {
        "email": email,
        "password_hash": _hash_password(password),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(USERS_PATH, users)

    return {"email": email}


def authenticate(email: str, password: str) -> dict:
    email = _normalize_email(email)
    users = _read_json(USERS_PATH)
    user = users.get(email)

    if not user or not _verify_password(password, user["password_hash"]):
        raise AuthError("Incorrect email or password")

    return {"email": email}


def create_session(email: str) -> str:
    sessions = _read_json(SESSIONS_PATH)
    token = secrets.token_urlsafe(32)

    sessions[token] = {
        "email": _normalize_email(email),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(SESSIONS_PATH, sessions)

    return token


def get_session_email(token: Optional[str]) -> Optional[str]:
    if not token:
        return None

    sessions = _read_json(SESSIONS_PATH)
    session = sessions.get(token)

    return session["email"] if session else None


def delete_session(token: Optional[str]) -> None:
    if not token:
        return

    sessions = _read_json(SESSIONS_PATH)

    if token in sessions:
        del sessions[token]
        _write_json(SESSIONS_PATH, sessions)
