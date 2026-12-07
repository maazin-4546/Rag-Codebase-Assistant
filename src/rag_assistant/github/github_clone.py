import os
import subprocess
import tempfile
from pathlib import Path


def clone_github_repository(
    clone_url: str,
    destination: str,
    installation_token: str,
    branch: str | None = None,
) -> str:
    destination_path = Path(destination).resolve()

    destination_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination_path.exists():
        if (destination_path / ".git").is_dir():
            return str(destination_path)

        raise FileExistsError(f"Repository directory already exists: {destination_path}")

    credential_file = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as file:
            credential_file = Path(file.name)

            file.write(f"https://x-access-token:{installation_token}@github.com\n")

        try:
            os.chmod(credential_file, 0o600)
        except OSError:
            pass

        env = os.environ.copy()

        # Git reads credentials from this temporary helper file.
        # The token is not included in the clone command or its URL.
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "credential.helper"
        env["GIT_CONFIG_VALUE_0"] = f'store --file="{credential_file.as_posix()}"'
        env["GIT_TERMINAL_PROMPT"] = "0"

        command = [
            "git",
            "clone",
            "--depth",
            "1",
            "--single-branch",
        ]

        if branch:
            command.extend(["--branch", branch])

        command.extend([
            clone_url,
            str(destination_path),
        ])

        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
        )

        return str(destination_path)

    except subprocess.CalledProcessError as exc:
        if destination_path.exists():
            import shutil
            shutil.rmtree(destination_path, ignore_errors=True)

        # Avoid exposing credentials in exception messages.
        raise RuntimeError(
            "GitHub repository cloning failed. "
            "Check repository access, branch name, and Git installation."
        ) from exc

    except subprocess.TimeoutExpired as exc:
        if destination_path.exists():
            import shutil
            shutil.rmtree(destination_path, ignore_errors=True)

        raise RuntimeError("GitHub repository cloning timed out.") from exc

    finally:
        if credential_file and credential_file.exists():
            credential_file.unlink()