from __future__ import annotations

import os
import json
from contextlib import ExitStack
from importlib.resources import as_file, files
from pathlib import Path


DEFAULT_PRESET = "tides"
PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent


def _data_root() -> Path:
    package_data = files("tides").joinpath("data")
    if package_data.is_dir():
        return Path(package_data)
    return REPO_ROOT / "data"


def _iter_json(relative_root, prefix: str = "") -> list[str]:
    results: list[str] = []
    for child in relative_root.iterdir():
        child_prefix = f"{prefix}/{child.name}" if prefix else child.name
        if child.is_dir():
            results.extend(_iter_json(child, child_prefix))
        elif child.is_file() and child.name.endswith(".json"):
            payload = json.loads(child.read_text(encoding="utf-8"))
            if "network_file" in payload and "ship_type_configs" in payload:
                results.append(child_prefix[:-5])
    return results


def available_presets() -> list[str]:
    return sorted(_iter_json(_data_root()))


def load_preset_payload(name: str) -> dict:
    data_root = _data_root()
    resource = data_root.joinpath(*name.split("/"))
    resource = resource.parent.joinpath(f"{resource.name}.json")
    if not resource.is_file():
        raise FileNotFoundError(f"Unknown preset '{name}'.")
    return json.loads(resource.read_text(encoding="utf-8"))


def resolve_resource_path(path: str, stack: ExitStack) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    if candidate.exists():
        return str(candidate.resolve())

    normalized = path.replace("\\", "/").lstrip("./")
    if normalized.startswith("data/"):
        repo_candidate = REPO_ROOT / normalized
        if repo_candidate.is_file():
            return str(repo_candidate.resolve())
        resource = files("tides").joinpath(*normalized.split("/"))
        if resource.is_file():
            return str(stack.enter_context(as_file(resource)))
    elif normalized.startswith("parameters/"):
        repo_candidate = REPO_ROOT / normalized
        if repo_candidate.is_file():
            return str(repo_candidate.resolve())
        resource = files("tides").joinpath(*normalized.split("/"))
        if resource.is_file():
            return str(stack.enter_context(as_file(resource)))
    else:
        resource = files("tides")
        for part in normalized.split("/"):
            resource = resource.joinpath(part)
        if resource.is_file():
            return str(stack.enter_context(as_file(resource)))
    raise FileNotFoundError(f"Could not resolve path '{path}' from the filesystem or bundled package data.")


def default_cache_dir() -> Path:
    env_value = os.environ.get("TIDES_CACHE_DIR")
    if env_value:
        root = Path(env_value)
    elif os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "tides"
    elif os.uname().sysname == "Darwin":
        root = Path.home() / "Library" / "Caches" / "tides"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tides"
    root.mkdir(parents=True, exist_ok=True)
    return root
