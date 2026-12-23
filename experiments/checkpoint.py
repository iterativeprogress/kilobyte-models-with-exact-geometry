"""Atomic, SHA-256-verified checkpoint and manifest manager for multi-seed runs."""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

try:
    from .stats_utils import (
        dump_json_strict,
        load_json_strict,
        sanitize_and_validate_json,
        sha256_file,
    )
except ImportError:
    from stats_utils import (  # type: ignore[no-redef]
        dump_json_strict,
        load_json_strict,
        sanitize_and_validate_json,
        sha256_file,
    )

PathLike = Union[str, Path]

_VALID_EXP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 ending with 'Z'."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _validate_exp_id(exp_id: str) -> str:
    if not isinstance(exp_id, str) or not _VALID_EXP_ID_RE.match(exp_id) or ".." in exp_id:
        raise ValueError(
            f"Invalid exp_id {exp_id!r}; must match {_VALID_EXP_ID_RE.pattern} without '..'"
        )
    return exp_id


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int (not bool), got {type(seed).__name__} ({seed!r})")
    return int(seed)


def _entry_key(exp_id: str, seed: int) -> str:
    return f"{exp_id}::seed_{seed}"


def collect_versions() -> Dict[str, Optional[str]]:
    """Collect Python and optional scientific library versions without failing if absent."""
    versions: Dict[str, Optional[str]] = {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "numpy": None,
        "scipy": None,
        "torch": None,
        "cuda": None,
    }
    for pkg in ("numpy", "scipy", "torch"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
            if pkg == "torch":
                cuda_ver = getattr(getattr(mod, "version", None), "cuda", None)
                versions["cuda"] = str(cuda_ver) if cuda_ver is not None else None
        except Exception:
            versions[pkg] = None
    return versions


def collect_hardware_info() -> Dict[str, Any]:
    """Collect host CPU/RAM/OS/GPU metadata using stdlib plus optional PyTorch."""
    mem_bytes: Optional[int] = None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
            mem_bytes = pages * page_size
    except (AttributeError, OSError, ValueError):
        mem_bytes = None

    gpus: List[Dict[str, Any]] = []
    cuda_available = False
    try:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpus.append(
                    {
                        "index": idx,
                        "name": str(props.name),
                        "total_memory_bytes": int(props.total_memory),
                        "major": int(props.major),
                        "minor": int(props.minor),
                    }
                )
    except Exception:
        cuda_available = False

    return sanitize_and_validate_json(
        {
            "hostname": platform.node() or None,
            "system": platform.system() or None,
            "release": platform.release() or None,
            "machine": platform.machine() or None,
            "processor": platform.processor() or None,
            "cpu_count_logical": os.cpu_count(),
            "memory_bytes": mem_bytes,
            "cuda_available": cuda_available,
            "gpu_count": len(gpus),
            "gpus": gpus,
        }
    )


def compute_code_hash(
    code_paths: Optional[Iterable[PathLike]] = None,
    repo_root: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Compute git revision (if inside a git repo) and deterministic SHA-256 of code files."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    git_commit: Optional[str] = None
    git_dirty: Optional[bool] = None
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_commit = proc.stdout.strip()
            st = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if st.returncode == 0:
                git_dirty = bool(st.stdout.strip())
    except Exception:
        git_commit = None
        git_dirty = None

    if code_paths is None:
        exp_dir = Path(__file__).resolve().parent
        paths = sorted(p for p in exp_dir.glob("*.py") if p.is_file())
    else:
        paths = sorted(Path(p).resolve() for p in code_paths if Path(p).is_file())

    digest = hashlib.sha256()
    file_hashes: Dict[str, str] = {}
    for p in paths:
        fh = sha256_file(p)
        try:
            key = p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            key = str(p)
        file_hashes[key] = fh
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(fh.encode("ascii"))
        digest.update(b"\n")

    return sanitize_and_validate_json(
        {
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "files_sha256": file_hashes,
            "combined_sha256": digest.hexdigest(),
        }
    )


class CheckpointManager:
    """Manages atomic per-experiment, per-seed JSON checkpoints and SHA-256 manifest."""

    def __init__(
        self,
        out_dir: PathLike,
        *,
        code_paths: Optional[Iterable[PathLike]] = None,
        repo_root: Optional[PathLike] = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.seeds_dir = self.out_dir / "seeds"
        self.manifest_path = self.out_dir / "manifest.json"
        self._code_paths = list(code_paths) if code_paths is not None else None
        self._repo_root = Path(repo_root) if repo_root is not None else None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.seeds_dir.mkdir(parents=True, exist_ok=True)
        self._manifest = self._load_or_init_manifest()

    def _default_manifest(self) -> Dict[str, Any]:
        now = utc_now_iso()
        return {
            "schema_version": SCHEMA_VERSION,
            "created_utc": now,
            "updated_utc": now,
            "code_hash": compute_code_hash(self._code_paths, self._repo_root),
            "versions": collect_versions(),
            "hardware": collect_hardware_info(),
            "entries": {},
        }

    def _load_or_init_manifest(self) -> Dict[str, Any]:
        if self.manifest_path.exists():
            data = load_json_strict(self.manifest_path)
            if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
                raise ValueError(f"Corrupted manifest schema at {self.manifest_path}")
            return data
        manifest = self._default_manifest()
        dump_json_strict(self.manifest_path, manifest)
        return manifest

    def _reload_manifest(self) -> Dict[str, Any]:
        if self.manifest_path.exists():
            data = load_json_strict(self.manifest_path)
            if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
                raise ValueError(f"Corrupted manifest schema at {self.manifest_path}")
            self._manifest = data
        return self._manifest

    def _persist_manifest(self) -> str:
        self._manifest["updated_utc"] = utc_now_iso()
        self._manifest["code_hash"] = compute_code_hash(self._code_paths, self._repo_root)
        return dump_json_strict(self.manifest_path, self._manifest)

    def seed_path(self, exp_id: str, seed: int) -> Path:
        """Return the canonical filesystem path for ``(exp_id, seed)``."""
        eid = _validate_exp_id(exp_id)
        sd = _validate_seed(seed)
        return self.seeds_dir / eid / f"seed_{sd}.json"

    def _verify_entry(self, entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Verify one manifest entry; return an error dict if invalid/missing, else None."""
        rel_path = entry.get("rel_path")
        exp_id = entry.get("exp_id")
        seed = entry.get("seed")
        expected_sha = entry.get("sha256")
        expected_size = entry.get("size_bytes")
        status = entry.get("status")

        if status != "complete":
            return {"kind": "incomplete", "exp_id": exp_id, "seed": seed, "rel_path": rel_path, "reason": f"status={status!r}"}
        if not isinstance(rel_path, str) or not rel_path:
            return {"kind": "corrupted", "exp_id": exp_id, "seed": seed, "rel_path": rel_path, "reason": "missing rel_path"}

        path = (self.out_dir / rel_path).resolve()
        try:
            path.relative_to(self.out_dir.resolve())
        except ValueError:
            return {"kind": "corrupted", "exp_id": exp_id, "seed": seed, "rel_path": rel_path, "reason": "path escapes out_dir"}

        if not path.is_file():
            return {"kind": "missing", "exp_id": exp_id, "seed": seed, "rel_path": rel_path, "reason": "file not found"}

        actual_size = path.stat().st_size
        if expected_size is not None and actual_size != expected_size:
            return {
                "kind": "corrupted",
                "exp_id": exp_id,
                "seed": seed,
                "rel_path": rel_path,
                "reason": f"size mismatch: expected {expected_size}, got {actual_size}",
            }

        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            return {
                "kind": "corrupted",
                "exp_id": exp_id,
                "seed": seed,
                "rel_path": rel_path,
                "reason": f"sha256 mismatch: expected {expected_sha}, got {actual_sha}",
            }

        try:
            record = load_json_strict(path)
        except Exception as exc:
            return {
                "kind": "corrupted",
                "exp_id": exp_id,
                "seed": seed,
                "rel_path": rel_path,
                "reason": f"invalid strict JSON: {type(exc).__name__}: {exc}",
            }

        if (
            not isinstance(record, dict)
            or record.get("exp_id") != exp_id
            or record.get("seed") != seed
            or "payload" not in record
        ):
            return {
                "kind": "corrupted",
                "exp_id": exp_id,
                "seed": seed,
                "rel_path": rel_path,
                "reason": "envelope exp_id/seed/payload mismatch",
            }
        return None

    def save_result(
        self,
        exp_id: str,
        seed: int,
        payload: Dict[str, Any],
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically persist a validated seed result and update ``manifest.json``."""
        eid = _validate_exp_id(exp_id)
        sd = _validate_seed(seed)
        if not isinstance(payload, dict):
            raise ValueError(f"payload must be a dict, got {type(payload).__name__}")
        clean_payload = sanitize_and_validate_json(payload)
        clean_meta = sanitize_and_validate_json(metadata) if metadata is not None else {}
        if not isinstance(clean_meta, dict):
            raise ValueError(f"metadata must be a dict, got {type(metadata).__name__}")

        saved_utc = utc_now_iso()
        record = {
            "schema_version": SCHEMA_VERSION,
            "exp_id": eid,
            "seed": sd,
            "saved_utc": saved_utc,
            "payload": clean_payload,
        }
        path = self.seed_path(eid, sd)
        digest = dump_json_strict(path, record)
        size_bytes = path.stat().st_size
        rel_path = path.relative_to(self.out_dir).as_posix()

        entry = {
            "exp_id": eid,
            "seed": sd,
            "rel_path": rel_path,
            "sha256": digest,
            "size_bytes": size_bytes,
            "saved_utc": saved_utc,
            "status": "complete",
            "metadata": clean_meta,
        }
        lock_path = self.out_dir / ".manifest.lock"
        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                self._reload_manifest()
                self._manifest["entries"][_entry_key(eid, sd)] = entry
                self._persist_manifest()
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        return dict(entry)

    def is_complete(self, exp_id: str, seed: int, *, verify_hash: bool = True) -> bool:
        """Return True iff ``(exp_id, seed)`` is recorded complete and passes integrity checks."""
        eid = _validate_exp_id(exp_id)
        sd = _validate_seed(seed)
        self._reload_manifest()
        entry = self._manifest["entries"].get(_entry_key(eid, sd))
        if not isinstance(entry, dict):
            return False
        if not verify_hash:
            path = self.seed_path(eid, sd)
            return entry.get("status") == "complete" and path.is_file()
        return self._verify_entry(entry) is None

    def load_record(self, exp_id: str, seed: int, *, verify_hash: bool = True) -> Dict[str, Any]:
        """Load the full envelope record for ``(exp_id, seed)`` after integrity verification."""
        eid = _validate_exp_id(exp_id)
        sd = _validate_seed(seed)
        self._reload_manifest()
        key = _entry_key(eid, sd)
        entry = self._manifest["entries"].get(key)
        if not isinstance(entry, dict):
            raise FileNotFoundError(f"No manifest entry for {key} in {self.manifest_path}")
        if verify_hash:
            err = self._verify_entry(entry)
            if err is not None:
                if err["kind"] == "missing":
                    raise FileNotFoundError(f"Checkpoint file missing for {key}: {err['reason']}")
                raise ValueError(f"Checkpoint integrity failure for {key}: {err['reason']}")
        path = self.out_dir / str(entry["rel_path"])
        return load_json_strict(path)

    def load_result(self, exp_id: str, seed: int, *, verify_hash: bool = True) -> Dict[str, Any]:
        """Load the saved ``payload`` dict for ``(exp_id, seed)`` after integrity verification."""
        record = self.load_record(exp_id, seed, verify_hash=verify_hash)
        payload = record.get("payload")
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid payload type for {exp_id} seed {seed}")
        return payload

    def verify_manifest(self) -> Dict[str, Any]:
        """Re-hash every manifest entry and flag missing, corrupted, or orphaned files."""
        self._reload_manifest()
        entries: Dict[str, Any] = self._manifest.get("entries", {})
        recorded_rel_paths = set()
        missing: List[Dict[str, Any]] = []
        corrupted: List[Dict[str, Any]] = []
        valid = 0

        for key in sorted(entries.keys()):
            entry = entries[key]
            if not isinstance(entry, dict):
                corrupted.append({"key": key, "reason": "entry is not a dict"})
                continue
            rel = entry.get("rel_path")
            if isinstance(rel, str):
                recorded_rel_paths.add(rel)
            err = self._verify_entry(entry)
            if err is None:
                valid += 1
            elif err["kind"] == "missing":
                missing.append(err)
            else:
                corrupted.append(err)

        orphaned: List[str] = []
        if self.seeds_dir.is_dir():
            for p in sorted(self.seeds_dir.rglob("*.json")):
                rel = p.relative_to(self.out_dir).as_posix()
                if rel not in recorded_rel_paths:
                    orphaned.append(rel)

        ok = not missing and not corrupted and not orphaned
        return sanitize_and_validate_json(
            {
                "ok": ok,
                "checked": len(entries),
                "valid": valid,
                "missing": missing,
                "corrupted": corrupted,
                "orphaned": orphaned,
                "manifest_path": str(self.manifest_path),
                "manifest_sha256": sha256_file(self.manifest_path) if self.manifest_path.is_file() else None,
                "verified_utc": utc_now_iso(),
            }
        )

    def get_manifest(self) -> Dict[str, Any]:
        """Return a fresh copy of the current manifest."""
        return self._reload_manifest()
