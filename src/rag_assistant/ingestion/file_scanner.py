import os
from pathlib import Path
from dataclasses import dataclass

EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    "coverage",
    "vendor",
    ".next",
    ".nuxt",
    ".cache",
    "target",
    "out",
}

EXCLUDED_EXTENSIONS = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".crt",
    ".cer",
    ".der",
    ".jks",
    ".keystore",
}

EXCLUDED_FILE_NAMES = {
    ".env",
    "id_rsa",
    "id_ed25519",
}

GENERATED_SUFFIXES = (
    ".min.js",
    ".min.css",
    ".generated.js",
    ".generated.ts",
    ".generated.py",
    ".map",
)

SUPPORTED_EXTENSIONS = {
    # Backend
    ".py": "Python",
    ".js": "JavaScript",
    ".ts": "TypeScript",
    ".java": "Java",
    ".php": "PHP",
    ".go": "Go",
    ".rb": "Ruby",
    ".cs": "C#",
    ".cpp": "C++",
    ".c": "C",
    ".h": "C/C++",
    ".rs": "Rust",
    ".swift": "Swift",
    ".kt": "Kotlin",

    # Frontend
    ".jsx": "React",
    ".tsx": "React TypeScript",
    ".vue": "Vue",
    ".svelte": "Svelte",
    ".html": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",

    # Database
    ".sql": "SQL",

    # Documentation and configuration
    ".md": "Markdown",
    ".mdx": "MDX",
    ".rst": "reStructuredText",
    ".txt": "Text",
    ".json": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".toml": "TOML",
}

@dataclass
class FileRecord:
    file_path: str
    extension: str
    language: str
    size_bytes: int

def should_exclude_file(file_path: Path) -> bool:
    filename = file_path.name.lower()

    if filename in EXCLUDED_FILE_NAMES:
        return True

    if filename.startswith(".env"):
        return True

    if file_path.suffix.lower() in EXCLUDED_EXTENSIONS:
        return True

    if filename.endswith(GENERATED_SUFFIXES):
        return True

    return False

def scan_repository(repository_path: str) -> list[FileRecord]:

    root_path = Path(repository_path).resolve()

    if not root_path.exists():
        raise FileNotFoundError(
            f"Repository does not exist: {root_path}"
        )

    if not root_path.is_dir():
        raise NotADirectoryError(
            f"Expected a repository directory: {root_path}"
        )

    discovered_files = []

    for current_root, directories, filenames in os.walk(
        root_path,
        followlinks=False
    ):

        # Skip unwanted directories
        directories[:] = [
            directory
            for directory in directories
            if directory not in EXCLUDED_DIRECTORIES
            and not Path(current_root, directory).is_symlink()
        ]

        for filename in filenames:

            file_path = Path(current_root) / filename

            if file_path.is_symlink():
                continue

            if should_exclude_file(file_path):
                continue

            extension = file_path.suffix.lower()

            if extension not in SUPPORTED_EXTENSIONS:
                continue

            relative_path = file_path.relative_to(root_path)

            discovered_files.append(
                FileRecord(
                    file_path=relative_path.as_posix(),
                    extension=extension,
                    language=SUPPORTED_EXTENSIONS[extension],
                    size_bytes=file_path.stat().st_size
                )
            )

    return sorted(
        discovered_files,
        key=lambda file: file.file_path.lower()
    )
