import base64
import hashlib
import hmac
import os
import secrets
import threading
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SESSION_LIFETIME_SECONDS = 8 * 60 * 60
PASSWORD_HASH_ITERATIONS = 310_000
_sessions = {}
_sessions_lock = threading.Lock()


def load_local_environment():
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


load_local_environment()


class AuthenticationConfigurationError(RuntimeError):
    """Authentication credentials or session configuration are missing."""


def create_password_hash(password, salt=None):
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string.")
    salt_bytes = (
        base64.urlsafe_b64decode(salt.encode("ascii"))
        if salt is not None
        else secrets.token_bytes(16)
    )
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        PASSWORD_HASH_ITERATIONS,
    )
    return "pbkdf2_sha256${}${}${}".format(
        PASSWORD_HASH_ITERATIONS,
        base64.urlsafe_b64encode(salt_bytes).decode("ascii"),
        base64.urlsafe_b64encode(digest).decode("ascii"),
    )


def _configured_credentials():
    username = os.environ.get("DASHBOARD_USERNAME", "").strip()
    password_hash = os.environ.get("DASHBOARD_PASSWORD_HASH", "").strip()
    if not username or not password_hash:
        raise AuthenticationConfigurationError(
            "Dashboard sign-in is not configured."
        )
    try:
        algorithm, iteration_text, salt_text, expected_text = password_hash.split("$")
        iterations = int(iteration_text)
        salt = base64.urlsafe_b64decode(salt_text.encode("ascii"))
        expected = base64.urlsafe_b64decode(expected_text.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as error:
        raise AuthenticationConfigurationError(
            "Dashboard sign-in configuration is invalid."
        ) from error
    if algorithm != "pbkdf2_sha256" or not 100_000 <= iterations <= 2_000_000:
        raise AuthenticationConfigurationError(
            "Dashboard sign-in configuration is invalid."
        )
    return username, iterations, salt, expected


def verify_credentials(username, password):
    configured_username, iterations, salt, expected = _configured_credentials()
    if not isinstance(username, str) or not isinstance(password, str):
        return False
    normalized_username = "".join(username.strip().lower().split())
    normalized_configured_username = "".join(configured_username.lower().split())
    candidate_username = hmac.compare_digest(
        normalized_username.encode("utf-8"),
        normalized_configured_username.encode("utf-8"),
    )
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return candidate_username and hmac.compare_digest(digest, expected)


def create_session(username):
    configured_username, _, _, _ = _configured_credentials()
    normalized_username = "" if not isinstance(username, str) else "".join(username.strip().lower().split())
    normalized_configured_username = "".join(configured_username.lower().split())
    if not isinstance(username, str) or not hmac.compare_digest(
        normalized_username.encode("utf-8"),
        normalized_configured_username.encode("utf-8"),
    ):
        raise AuthenticationConfigurationError(
            "The authenticated user does not match the configured account."
        )
    token = secrets.token_urlsafe(32)
    expires_at = int(time.time()) + SESSION_LIFETIME_SECONDS
    with _sessions_lock:
        _sessions[token] = (configured_username, expires_at)
    return token


def is_valid_session(token):
    if not isinstance(token, str) or not token:
        return False
    now = int(time.time())
    with _sessions_lock:
        session = _sessions.get(token)
        if session is None:
            return False
        if session[1] <= now:
            _sessions.pop(token, None)
            return False
        return True


def revoke_session(token):
    if not isinstance(token, str) or not token:
        return
    with _sessions_lock:
        _sessions.pop(token, None)
