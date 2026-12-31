"""Encrypted storage for digital twin profiles (P9)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from .profile import DigitalTwinProfile


def _derive_key(password: str, salt: bytes) -> bytes:
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=100000)
    return base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8")))


def save_twin_profile(
    profile: DigitalTwinProfile,
    path: str | Path,
    password: str,
    consent_granted: bool = False,
) -> Path:
    if not consent_granted:
        raise PermissionError("consent required to save twin profile")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    salt = b"\x00" * 16  # deterministic salt for simplicity; replace with random in prod
    salt = os.urandom(16)
    key = _derive_key(password, salt)
    fernet = Fernet(key)
    payload = json.dumps(profile.to_dict(), ensure_ascii=False).encode("utf-8")
    token = fernet.encrypt(payload)
    envelope = {"salt": base64.b64encode(salt).decode("ascii"), "token": token.decode("ascii")}
    path.write_text(json.dumps(envelope), encoding="utf-8")
    return path


def load_twin_profile(path: str | Path, password: str) -> DigitalTwinProfile:
    path = Path(path)
    envelope = json.loads(path.read_text(encoding="utf-8"))
    salt = base64.b64decode(envelope["salt"])
    token = envelope["token"].encode("ascii")
    key = _derive_key(password, salt)
    fernet = Fernet(key)
    payload = fernet.decrypt(token)
    data = json.loads(payload.decode("utf-8"))
    return DigitalTwinProfile.from_dict(data)
