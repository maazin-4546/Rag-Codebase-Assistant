import os
import time
from pathlib import Path

import jwt
from dotenv import load_dotenv

load_dotenv()


def generate_github_app_jwt() -> str:
    app_id = os.getenv("GITHUB_APP_ID")
    private_key_path = os.getenv("GITHUB_APP_PRIVATE_KEY_PATH")

    if not app_id or not private_key_path:
        raise RuntimeError("GitHub App ID or private key path is missing.")

    key_path = Path(private_key_path)

    if not key_path.is_absolute():
        cwd_candidate = Path.cwd() / key_path
        root_candidate = Path(__file__).resolve().parents[3] / key_path
        key_path = cwd_candidate if cwd_candidate.exists() else root_candidate

    if not key_path.exists():
        raise FileNotFoundError(f"GitHub private key not found: {key_path}")

    private_key = key_path.read_text(encoding="utf-8")

    now = int(time.time())

    payload = {
        "iat": now - 60,
        "exp": now + (9 * 60),
        "iss": app_id,
    }

    return jwt.encode(
        payload,
        private_key,
        algorithm="RS256",
    )