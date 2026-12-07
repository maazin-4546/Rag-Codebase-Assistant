import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GitUpdateResult:
    local_path: str
    before_sha: str | None
    after_sha: str
    changed_files: list[str]
    removed_files: list[str]
    diff_available: bool


def _git_credential_env(credential_file: Path) -> dict[str, str]:
    env = os.environ.copy()
    # Git reads credentials from this temporary helper file.
    # The token is not included in the clone command or its URL.
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "credential.helper"
    env["GIT_CONFIG_VALUE_0"] = f'store --file="{credential_file.as_posix()}"'
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _create_credential_file(installation_token: str) -> Path:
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

    return credential_file


def _run_rev_parse_head(repo_path: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()
    return None


def update_github_repository(
    clone_url: str,
    local_path: str,
    installation_token: str,
    branch: str | None = None,
) -> GitUpdateResult:
    """
    Fetch and reset an existing cloned GitHub repository to the latest commit on branch.
    Clones the repository if local_path is missing.
    """
    destination_path = Path(local_path).resolve()

    if not (destination_path / ".git").is_dir():
        cloned = clone_github_repository(
            clone_url=clone_url,
            destination=str(destination_path),
            installation_token=installation_token,
            branch=branch,
        )
        head_sha = _run_rev_parse_head(Path(cloned)) or ""
        return GitUpdateResult(
            local_path=cloned,
            before_sha=None,
            after_sha=head_sha,
            changed_files=[],
            removed_files=[],
            diff_available=False,
        )

    before_sha = _run_rev_parse_head(destination_path)
    credential_file = None

    try:
        credential_file = _create_credential_file(installation_token)
        env = _git_credential_env(credential_file)

        fetch_cmd = [
            "git",
            "-C",
            str(destination_path),
            "fetch",
            "--depth",
            "1",
            "origin",
        ]
        if branch:
            fetch_cmd.append(branch)

        subprocess.run(
            fetch_cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
        )

        subprocess.run(
            ["git", "-C", str(destination_path), "reset", "--hard", "FETCH_HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )

        after_sha = _run_rev_parse_head(destination_path) or ""

        changed_files: list[str] = []
        removed_files: list[str] = []
        diff_available = False

        if before_sha and after_sha and before_sha != after_sha:
            diff_result = subprocess.run(
                [
                    "git",
                    "-C",
                    str(destination_path),
                    "diff",
                    "--name-status",
                    before_sha,
                    after_sha,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            if diff_result.returncode == 0:
                diff_available = True
                for line in diff_result.stdout.splitlines():
                    parts = line.split("\t")
                    if len(parts) < 2:
                        continue
                    status_code = parts[0]
                    if status_code.startswith("R") and len(parts) >= 3:
                        removed_files.append(parts[1].replace("\\", "/"))
                        changed_files.append(parts[2].replace("\\", "/"))
                    elif status_code.startswith("D"):
                        removed_files.append(parts[1].replace("\\", "/"))
                    else:
                        changed_files.append(parts[1].replace("\\", "/"))
        elif before_sha and after_sha and before_sha == after_sha:
            diff_available = True

        return GitUpdateResult(
            local_path=str(destination_path),
            before_sha=before_sha,
            after_sha=after_sha,
            changed_files=changed_files,
            removed_files=removed_files,
            diff_available=diff_available,
        )

    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "GitHub repository update failed. "
            "Check repository access, branch name, and Git installation."
        ) from exc

    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("GitHub repository update timed out.") from exc

    finally:
        if credential_file and credential_file.exists():
            credential_file.unlink()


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