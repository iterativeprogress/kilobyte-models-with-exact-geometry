"""Cryptographic sample fingerprinting and zero-leakage split manifests."""

from __future__ import annotations

import array
import dataclasses
import datetime as _dt
import enum
import hashlib
import json
import math
import os
import re
import struct
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

_SAMPLE_FP_DOMAIN_TAG = b"deducing.sample_fp.v1\x00"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_SPLIT_KINDS = frozenset({"id", "ood"})
STANDARD_SPLITS: Tuple[str, ...] = ("train", "val", "id_test")


class DataLeakageError(RuntimeError):
    """Raised when split disjointness or OOD regime separation is violated."""


def _utc_now_iso() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _assert_json_finite(obj: Any, path: str = "$") -> None:
    """Recursively reject NaN, +/-Inf, or unsupported values before strict JSON export."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object key at {path} must be str, got {type(k).__qualname__}")
            _assert_json_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_json_finite(item, f"{path}[{idx}]")
        return
    raise TypeError(f"Unsupported JSON value type at {path}: {type(obj).__qualname__}")


def _canonical_json_bytes(obj: Any) -> bytes:
    _assert_json_finite(obj)
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json_strict_atomic(path: Union[str, Path], payload: Any) -> str:
    """Validate finiteness and atomically write strict ``allow_nan=False`` JSON."""
    _assert_json_finite(payload)
    encoded = (json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return _sha256_bytes(encoded)


def _lp(tag: bytes, payload: bytes) -> bytes:
    return tag + struct.pack(">Q", len(payload)) + payload


def _encode_float64_bytes(val: float) -> bytes:
    if math.isnan(val):
        return b"NAN"
    if math.isinf(val):
        return b"+INF" if val > 0 else b"-INF"
    # Normalize -0.0 and +0.0 to the same canonical representation.
    if val == 0.0:
        val = 0.0
    return struct.pack(">d", val)


def _get_loaded_module(name: str) -> Any:
    return sys.modules.get(name)


def _encode_numpy_array(arr: Any, np: Any) -> bytes:
    if arr.dtype == np.dtype("O"):
        shape_bytes = _canonical_bytes_for_object(tuple(int(d) for d in arr.shape))
        items = b"".join(_canonical_bytes_for_object(item) for item in arr.ravel().tolist())
        return _lp(b"NP_OBJ", shape_bytes + items)

    c_arr = np.ascontiguousarray(arr)
    kind = c_arr.dtype.kind
    itemsize = c_arr.dtype.itemsize

    if kind in ("f", "c"):
        c_arr = c_arr.copy()
        if kind == "f":
            c_arr[np.isnan(c_arr)] = np.nan
            c_arr[c_arr == 0.0] = 0.0
        else:
            real = c_arr.real.copy()
            imag = c_arr.imag.copy()
            real[np.isnan(real)] = np.nan
            imag[np.isnan(imag)] = np.nan
            real[real == 0.0] = 0.0
            imag[imag == 0.0] = 0.0
            c_arr = real + 1j * imag

    if itemsize > 1 and c_arr.dtype.byteorder not in ("<", "|"):
        c_arr = c_arr.astype(c_arr.dtype.newbyteorder("<"), copy=False)
    elif c_arr.dtype.byteorder == "=" and sys.byteorder != "little" and itemsize > 1:
        c_arr = c_arr.astype(c_arr.dtype.newbyteorder("<"), copy=False)

    canonical_dtype = f"{kind}{itemsize}"
    shape_bytes = struct.pack(">Q", c_arr.ndim) + b"".join(struct.pack(">Q", int(d)) for d in c_arr.shape)
    raw = c_arr.tobytes(order="C")
    return _lp(b"NP", _lp(b"D", canonical_dtype.encode("ascii")) + _lp(b"SH", shape_bytes) + _lp(b"R", raw))


def _encode_torch_tensor(tensor: Any, torch: Any) -> bytes:
    cpu_t = tensor.detach().cpu().contiguous()
    dtype_str = str(cpu_t.dtype)
    shape_bytes = struct.pack(">Q", cpu_t.ndim) + b"".join(struct.pack(">Q", int(d)) for d in cpu_t.shape)

    np = _get_loaded_module("numpy")
    if np is not None and dtype_str not in ("torch.bfloat16", "torch.complex32"):
        try:
            arr = cpu_t.numpy()
            return _lp(
                b"PT",
                _lp(b"D", dtype_str.encode("ascii"))
                + _lp(b"SH", shape_bytes)
                + _encode_numpy_array(arr, np),
            )
        except Exception:
            pass

    # Fallback without NumPy (or for bfloat16/complex32): normalize floating zero/NaN via tensor ops.
    if cpu_t.is_floating_point():
        work = cpu_t.clone()
        work = torch.where(torch.isnan(work), torch.full_like(work, float("nan")), work)
        work = torch.where(work == 0, torch.zeros_like(work), work)
        if dtype_str == "torch.bfloat16":
            raw = work.view(torch.uint16).reshape(-1).tolist()
            raw_bytes = b"".join(struct.pack("<H", int(x)) for x in raw)
        elif dtype_str == "torch.float16":
            raw = work.view(torch.uint16).reshape(-1).tolist()
            raw_bytes = b"".join(struct.pack("<H", int(x)) for x in raw)
        else:
            vals = work.to(torch.float64).reshape(-1).tolist()
            raw_bytes = b"".join(_encode_float64_bytes(float(x)) for x in vals)
    elif cpu_t.is_complex():
        real = cpu_t.real.to(torch.float64).reshape(-1).tolist()
        imag = cpu_t.imag.to(torch.float64).reshape(-1).tolist()
        raw_bytes = b"".join(
            _encode_float64_bytes(float(r)) + _encode_float64_bytes(float(i))
            for r, i in zip(real, imag)
        )
    else:
        raw_bytes = _canonical_bytes_for_object(cpu_t.reshape(-1).tolist())

    return _lp(b"PT", _lp(b"D", dtype_str.encode("ascii")) + _lp(b"SH", shape_bytes) + _lp(b"R", raw_bytes))


def _canonical_bytes_for_object(obj: Any) -> bytes:
    if obj is None:
        return _lp(b"N", b"")
    if isinstance(obj, bool):
        return _lp(b"B", b"\x01" if obj else b"\x00")
    if isinstance(obj, int):
        return _lp(b"I", str(obj).encode("ascii"))
    if isinstance(obj, float):
        return _lp(b"F", _encode_float64_bytes(obj))
    if isinstance(obj, complex):
        return _lp(b"C", _encode_float64_bytes(obj.real) + _encode_float64_bytes(obj.imag))
    if isinstance(obj, str):
        return _lp(b"S", obj.encode("utf-8"))
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return _lp(b"Y", bytes(obj))
    if isinstance(obj, enum.Enum):
        cls_name = f"{type(obj).__module__}.{type(obj).__qualname__}".encode("utf-8")
        return _lp(b"EN", _lp(b"K", cls_name) + _canonical_bytes_for_object(obj.value))
    if isinstance(obj, Path):
        return _lp(b"P", obj.as_posix().encode("utf-8"))

    np = _get_loaded_module("numpy")
    if np is not None:
        if isinstance(obj, np.bool_):
            return _canonical_bytes_for_object(bool(obj))
        if isinstance(obj, np.integer):
            return _canonical_bytes_for_object(int(obj))
        if isinstance(obj, np.floating):
            return _canonical_bytes_for_object(float(obj))
        if isinstance(obj, np.complexfloating):
            return _canonical_bytes_for_object(complex(obj))
        if isinstance(obj, np.ndarray):
            return _encode_numpy_array(obj, np)

    torch = _get_loaded_module("torch")
    if torch is not None and isinstance(obj, torch.Tensor):
        return _encode_torch_tensor(obj, torch)

    if isinstance(obj, array.array):
        if obj.typecode in ("f", "d"):
            raw = b"".join(_encode_float64_bytes(float(x)) for x in obj)
            return _lp(b"A", _lp(b"TC", obj.typecode.encode("ascii")) + _lp(b"R", raw))
        copy_arr = array.array(obj.typecode, obj)
        if copy_arr.itemsize > 1 and sys.byteorder != "little":
            copy_arr.byteswap()
        return _lp(b"A", _lp(b"TC", obj.typecode.encode("ascii")) + _lp(b"R", copy_arr.tobytes()))

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        cls_name = f"{type(obj).__module__}.{type(obj).__qualname__}".encode("utf-8")
        field_items = []
        for f in dataclasses.fields(obj):
            field_items.append((f.name, getattr(obj, f.name)))
        field_items.sort(key=lambda kv: kv[0])
        body = b"".join(_lp(b"K", k.encode("utf-8")) + _canonical_bytes_for_object(v) for k, v in field_items)
        return _lp(b"DC", _lp(b"TP", cls_name) + body)

    if isinstance(obj, Mapping):
        encoded_pairs = []
        for k, v in obj.items():
            kb = _canonical_bytes_for_object(k)
            vb = _canonical_bytes_for_object(v)
            encoded_pairs.append((kb, vb))
        encoded_pairs.sort(key=lambda kv: (hashlib.sha256(kv[0]).digest(), kv[0]))
        body = struct.pack(">Q", len(encoded_pairs)) + b"".join(kb + vb for kb, vb in encoded_pairs)
        return _lp(b"M", body)

    if isinstance(obj, list):
        body = struct.pack(">Q", len(obj)) + b"".join(_canonical_bytes_for_object(x) for x in obj)
        return _lp(b"L", body)

    if isinstance(obj, tuple):
        body = struct.pack(">Q", len(obj)) + b"".join(_canonical_bytes_for_object(x) for x in obj)
        return _lp(b"T", body)

    if isinstance(obj, (set, frozenset)):
        elems = sorted(_canonical_bytes_for_object(x) for x in obj)
        body = struct.pack(">Q", len(elems)) + b"".join(elems)
        return _lp(b"E", body)

    raise TypeError(f"Unsupported sample type for canonical fingerprinting: {type(obj).__qualname__}")


def fingerprint_sample(sample: Any) -> str:
    """Compute a canonical SHA-256 hex fingerprint for a sample object.

    Normalizes exact binary representations (float ``-0.0`` -> ``+0.0``, canonical
    NaN marker, little-endian contiguous arrays/tensors, detached CPU tensors,
    sorted mapping keys, and length-prefixed framing) so duplicates across splits
    are reliably detected.
    """
    hasher = hashlib.sha256()
    hasher.update(_SAMPLE_FP_DOMAIN_TAG)
    hasher.update(_canonical_bytes_for_object(sample))
    return hasher.hexdigest()


def _infer_split_kind(name: str, split_kind: Optional[str]) -> str:
    if split_kind is None:
        inferred = "ood" if name.startswith("ood_") else "id"
    else:
        inferred = split_kind.lower().strip()
    if inferred not in _VALID_SPLIT_KINDS:
        raise ValueError(f"split_kind must be one of {sorted(_VALID_SPLIT_KINDS)}, got {split_kind!r}")
    return inferred


def _validate_hex64(fp: Any, context: str) -> str:
    if not isinstance(fp, str) or not _HEX64_RE.match(fp):
        raise ValueError(f"Invalid SHA-256 hex fingerprint in {context}: {fp!r}")
    return fp


def _parse_numeric_interval(val: Any) -> Optional[Tuple[float, float]]:
    if isinstance(val, Mapping) and set(val.keys()) >= {"min", "max"}:
        lo, hi = val["min"], val["max"]
    elif isinstance(val, (list, tuple)) and len(val) == 2:
        lo, hi = val[0], val[1]
    else:
        return None
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in (lo, hi)):
        return None
    flo, fhi = float(lo), float(hi)
    if not (math.isfinite(flo) and math.isfinite(fhi)) or flo > fhi:
        return None
    return (flo, fhi)


def _intervals_disjoint(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    return a[1] < b[0] or b[1] < a[0]


def _normalize_regime_dict(regime: Any) -> Dict[str, Any]:
    if isinstance(regime, RegimeSpec):
        raw = regime.to_dict()
    elif isinstance(regime, Mapping):
        raw = dict(regime)
    else:
        raise TypeError(f"regime must be a Mapping or RegimeSpec, got {type(regime).__qualname__}")
    _assert_json_finite(raw, path="regime")
    return json.loads(json.dumps(raw, allow_nan=False, sort_keys=True))


@dataclasses.dataclass
class RegimeSpec:
    """JSON-serializable specification of an ID or OOD data generation regime."""

    name: str
    split_kind: str
    parameters: Dict[str, Any] = dataclasses.field(default_factory=dict)
    description: str = ""
    ood_axes: List[str] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("RegimeSpec.name must be a non-empty string")
        self.split_kind = _infer_split_kind(self.name, self.split_kind)
        _assert_json_finite(self.parameters, path="RegimeSpec.parameters")
        _assert_json_finite(self.ood_axes, path="RegimeSpec.ood_axes")

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "split_kind": self.split_kind,
            "parameters": json.loads(json.dumps(self.parameters, allow_nan=False, sort_keys=True)),
        }
        if self.description:
            out["description"] = self.description
        if self.ood_axes:
            out["ood_axes"] = list(self.ood_axes)
        return out


@dataclasses.dataclass
class SplitRecord:
    """Metadata and sample SHA-256 fingerprints for one dataset split."""

    name: str
    split_kind: str
    master_seed: int
    derived_seed: int
    size: int
    regime: Dict[str, Any]
    fingerprints: List[str]
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def split_sha256(self) -> str:
        payload = {
            "name": self.name,
            "split_kind": self.split_kind,
            "master_seed": self.master_seed,
            "derived_seed": self.derived_seed,
            "size": self.size,
            "regime": self.regime,
            "fingerprints": self.fingerprints,
        }
        return _sha256_bytes(_canonical_json_bytes(payload))

    def to_dict(self, include_fingerprints: bool = True) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "name": self.name,
            "split_kind": self.split_kind,
            "master_seed": self.master_seed,
            "derived_seed": self.derived_seed,
            "size": self.size,
            "unique_count": len(set(self.fingerprints)),
            "regime": self.regime,
            "metadata": self.metadata,
            "split_sha256": self.split_sha256(),
        }
        if include_fingerprints:
            data["fingerprints"] = list(self.fingerprints)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SplitRecord":
        name = str(data["name"])
        split_kind = _infer_split_kind(name, data.get("split_kind"))
        fps = [_validate_hex64(fp, f"split {name}[{i}]") for i, fp in enumerate(data["fingerprints"])]
        master_seed = data["master_seed"]
        derived_seed = data["derived_seed"]
        size = data["size"]
        if isinstance(master_seed, bool) or not isinstance(master_seed, int):
            raise ValueError(f"Invalid master_seed for split {name!r}")
        if isinstance(derived_seed, bool) or not isinstance(derived_seed, int):
            raise ValueError(f"Invalid derived_seed for split {name!r}")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"Invalid size for split {name!r}: {size!r}")
        regime = _normalize_regime_dict(data.get("regime", {}))
        metadata = dict(data.get("metadata", {}))
        _assert_json_finite(metadata, path=f"split.{name}.metadata")
        return cls(
            name=name,
            split_kind=split_kind,
            master_seed=master_seed,
            derived_seed=derived_seed,
            size=size,
            regime=regime,
            fingerprints=fps,
            metadata=metadata,
        )


class DisjointSplitManifest:
    """Manifest tracking split seeds, sizes, regimes, and SHA-256 sample fingerprints."""

    SCHEMA_VERSION = "1.0"

    def __init__(
        self,
        name: str,
        master_seed: int,
        *,
        created_utc: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("manifest name must be a non-empty string")
        if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
            raise ValueError(f"master_seed must be a non-negative int, got {master_seed!r}")
        self.name = name
        self.master_seed = master_seed
        self.created_utc = created_utc or _utc_now_iso()
        self.metadata: Dict[str, Any] = dict(metadata) if metadata is not None else {}
        _assert_json_finite(self.metadata, path="manifest.metadata")
        self.splits: Dict[str, SplitRecord] = {}

    @property
    def split_names(self) -> List[str]:
        return list(self.splits.keys())

    def add_split(
        self,
        name: str,
        samples: Sequence[Any],
        derived_seed: int,
        regime: Union[Mapping[str, Any], RegimeSpec],
        *,
        split_kind: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> SplitRecord:
        fps = [fingerprint_sample(sample) for sample in samples]
        return self.add_split_fingerprints(
            name=name,
            fingerprints=fps,
            derived_seed=derived_seed,
            regime=regime,
            split_kind=split_kind,
            metadata=metadata,
        )

    def add_split_fingerprints(
        self,
        name: str,
        fingerprints: Sequence[str],
        derived_seed: int,
        regime: Union[Mapping[str, Any], RegimeSpec],
        *,
        split_kind: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> SplitRecord:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("split name must be a non-empty string")
        if name in self.splits:
            raise ValueError(f"Split {name!r} is already registered in manifest {self.name!r}")
        if isinstance(derived_seed, bool) or not isinstance(derived_seed, int) or derived_seed < 0:
            raise ValueError(f"derived_seed must be a non-negative int, got {derived_seed!r}")

        kind = _infer_split_kind(name, split_kind)
        validated_fps = [_validate_hex64(fp, f"split {name}[{i}]") for i, fp in enumerate(fingerprints)]
        norm_regime = _normalize_regime_dict(regime)
        meta = dict(metadata) if metadata is not None else {}
        _assert_json_finite(meta, path=f"split.{name}.metadata")

        record = SplitRecord(
            name=name,
            split_kind=kind,
            master_seed=self.master_seed,
            derived_seed=derived_seed,
            size=len(validated_fps),
            regime=norm_regime,
            fingerprints=validated_fps,
            metadata=meta,
        )
        self.splits[name] = record
        return record

    def to_dict(self, include_fingerprints: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "name": self.name,
            "master_seed": self.master_seed,
            "created_utc": self.created_utc,
            "metadata": self.metadata,
            "splits": {
                k: v.to_dict(include_fingerprints=include_fingerprints)
                for k, v in sorted(self.splits.items())
            },
        }
        _assert_json_finite(payload)
        return payload

    def save_json(self, path: Union[str, Path], include_fingerprints: bool = True) -> str:
        return _write_json_strict_atomic(path, self.to_dict(include_fingerprints=include_fingerprints))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DisjointSplitManifest":
        manifest = cls(
            name=str(data["name"]),
            master_seed=data["master_seed"],
            created_utc=data.get("created_utc"),
            metadata=data.get("metadata", {}),
        )
        splits_map = data.get("splits", {})
        if not isinstance(splits_map, Mapping):
            raise ValueError("manifest.splits must be a mapping")
        for split_name, rec_data in splits_map.items():
            rec = SplitRecord.from_dict(rec_data)
            if rec.name != split_name:
                raise ValueError(f"Split key mismatch: key={split_name!r}, record.name={rec.name!r}")
            manifest.splits[split_name] = rec
        return manifest

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "DisjointSplitManifest":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh, parse_constant=_reject_json_constant)
        return cls.from_dict(data)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token!r}")


def _extract_regime_params(regime: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract parameter map from either a flat regime dict or a serialized RegimeSpec."""
    if isinstance(regime.get("parameters"), Mapping):
        return dict(regime["parameters"])
    ignore = {"name", "split_kind", "description", "ood_axes"}
    return {k: v for k, v in regime.items() if k not in ignore}


def _check_ood_pair(id_rec: SplitRecord, ood_rec: SplitRecord) -> Dict[str, Any]:
    if not ood_rec.regime:
        raise DataLeakageError(
            f"OOD split {ood_rec.name!r} is missing regime separation metadata"
        )
    id_params = _extract_regime_params(id_rec.regime)
    ood_params = _extract_regime_params(ood_rec.regime)
    if not ood_params:
        raise DataLeakageError(
            f"OOD split {ood_rec.name!r} has empty regime parameters"
        )

    if _canonical_json_bytes(id_params) == _canonical_json_bytes(ood_params):
        raise DataLeakageError(
            f"OOD split {ood_rec.name!r} has identical regime parameters to ID split {id_rec.name!r}"
        )

    all_keys = sorted(set(id_params.keys()) | set(ood_params.keys()))
    differing_keys: List[str] = []
    disjoint_range_keys: List[str] = []
    overlapping_range_keys: List[str] = []

    for key in all_keys:
        in_id = key in id_params
        in_ood = key in ood_params
        if in_id != in_ood or _canonical_json_bytes(id_params[key]) != _canonical_json_bytes(ood_params[key]):
            differing_keys.append(key)
        if in_id and in_ood:
            id_iv = _parse_numeric_interval(id_params[key])
            ood_iv = _parse_numeric_interval(ood_params[key])
            if id_iv is not None and ood_iv is not None:
                if _intervals_disjoint(id_iv, ood_iv):
                    disjoint_range_keys.append(key)
                else:
                    overlapping_range_keys.append(key)

    declared_axes = ood_rec.regime.get("ood_axes")
    if isinstance(declared_axes, list) and declared_axes:
        for axis in declared_axes:
            if not isinstance(axis, str) or axis not in ood_params:
                raise DataLeakageError(
                    f"OOD split {ood_rec.name!r} declares invalid ood_axes entry {axis!r}"
                )
            if axis in id_params:
                id_iv = _parse_numeric_interval(id_params[axis])
                ood_iv = _parse_numeric_interval(ood_params[axis])
                if id_iv is not None and ood_iv is not None:
                    if not _intervals_disjoint(id_iv, ood_iv):
                        raise DataLeakageError(
                            f"OOD split {ood_rec.name!r} axis {axis!r} range {ood_iv} overlaps "
                            f"ID split {id_rec.name!r} range {id_iv}"
                        )
                elif _canonical_json_bytes(id_params[axis]) == _canonical_json_bytes(ood_params[axis]):
                    raise DataLeakageError(
                        f"OOD split {ood_rec.name!r} axis {axis!r} matches ID split {id_rec.name!r}"
                    )
    else:
        shared_range_keys = [
            k for k in all_keys
            if k in id_params
            and k in ood_params
            and _parse_numeric_interval(id_params[k]) is not None
            and _parse_numeric_interval(ood_params[k]) is not None
        ]
        # If the differing keys are strictly overlapping numeric ranges, reject.
        if shared_range_keys and set(differing_keys).issubset(set(overlapping_range_keys)):
            raise DataLeakageError(
                f"OOD split {ood_rec.name!r} overlaps ID split {id_rec.name!r} on all differing "
                f"numeric range keys: {sorted(overlapping_range_keys)}"
            )

    return {
        "id_split": id_rec.name,
        "ood_split": ood_rec.name,
        "differing_keys": differing_keys,
        "disjoint_range_keys": disjoint_range_keys,
        "passed": True,
    }


def export_leakage_certificate(certificate: Mapping[str, Any], path: Union[str, Path]) -> str:
    """Atomically write a leakage verification certificate as strict JSON."""
    return _write_json_strict_atomic(path, dict(certificate))


def assert_zero_leakage(
    manifest: DisjointSplitManifest,
    *,
    require_ood_regime_separation: bool = True,
    check_intra_split_duplicates: bool = True,
    require_standard_splits: bool = False,
    certificate_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Verify strict pairwise disjointness and OOD regime separation across all splits.

    Raises ``DataLeakageError`` immediately if any overlap, intra-split duplicate
    (when enabled), or invalid OOD regime separation is detected. Returns a strict
    ``allow_nan=False`` JSON-compatible certificate dict and optionally writes it.
    """
    if not manifest.splits:
        raise DataLeakageError(f"Manifest {manifest.name!r} contains no splits")

    if require_standard_splits:
        missing = [s for s in STANDARD_SPLITS if s not in manifest.splits]
        if missing:
            raise DataLeakageError(
                f"Manifest {manifest.name!r} is missing required standard splits: {missing}"
            )

    split_names = sorted(manifest.splits.keys())
    fp_sets: Dict[str, set[str]] = {}

    for name in split_names:
        rec = manifest.splits[name]
        if rec.size != len(rec.fingerprints):
            raise DataLeakageError(
                f"Split {name!r} size mismatch: size={rec.size}, fingerprints={len(rec.fingerprints)}"
            )
        seen: set[str] = set()
        dup_fps: List[str] = []
        for i, fp in enumerate(rec.fingerprints):
            try:
                _validate_hex64(fp, f"split {name}[{i}]")
            except ValueError as exc:
                raise DataLeakageError(str(exc)) from exc
            if check_intra_split_duplicates and fp in seen:
                dup_fps.append(fp)
            seen.add(fp)
        if dup_fps:
            raise DataLeakageError(
                f"Intra-split duplicate samples detected in {name!r}: "
                f"count={len(dup_fps)}, sample_fp={dup_fps[0]}"
            )
        fp_sets[name] = seen

    pairwise_checks: List[Dict[str, Any]] = []
    overlaps: List[str] = []
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            common = sorted(fp_sets[a] & fp_sets[b])
            if common:
                overlaps.append(
                    f"({a}, {b}): {len(common)} overlapping sample(s), first_fp={common[0]}"
                )
            else:
                pairwise_checks.append(
                    {
                        "split_a": a,
                        "split_b": b,
                        "overlap_count": 0,
                        "passed": True,
                    }
                )

    if overlaps:
        raise DataLeakageError(
            f"Data leakage detected in manifest {manifest.name!r}: " + "; ".join(overlaps)
        )

    ood_regime_checks: List[Dict[str, Any]] = []
    if require_ood_regime_separation:
        id_splits = [manifest.splits[n] for n in split_names if manifest.splits[n].split_kind == "id"]
        ood_splits = [manifest.splits[n] for n in split_names if manifest.splits[n].split_kind == "ood"]
        for ood_rec in ood_splits:
            if not ood_rec.regime or not _extract_regime_params(ood_rec.regime):
                raise DataLeakageError(
                    f"OOD split {ood_rec.name!r} is missing regime separation metadata"
                )
            for id_rec in id_splits:
                ood_regime_checks.append(_check_ood_pair(id_rec, ood_rec))

    splits_summary: Dict[str, Any] = {}
    total_samples = 0
    for name in split_names:
        rec = manifest.splits[name]
        total_samples += rec.size
        splits_summary[name] = {
            "split_kind": rec.split_kind,
            "size": rec.size,
            "unique_count": len(fp_sets[name]),
            "derived_seed": rec.derived_seed,
            "regime": rec.regime,
            "split_sha256": rec.split_sha256(),
        }

    core_certificate: Dict[str, Any] = {
        "schema_version": "1.0",
        "status": "PASS",
        "zero_leakage_verified": True,
        "manifest_name": manifest.name,
        "master_seed": manifest.master_seed,
        "verified_utc": _utc_now_iso(),
        "split_count": len(split_names),
        "total_samples": total_samples,
        "check_intra_split_duplicates": bool(check_intra_split_duplicates),
        "require_ood_regime_separation": bool(require_ood_regime_separation),
        "splits": splits_summary,
        "pairwise_checks": pairwise_checks,
        "ood_regime_checks": ood_regime_checks,
    }
    _assert_json_finite(core_certificate)
    core_certificate["certificate_sha256"] = _sha256_bytes(_canonical_json_bytes(core_certificate))

    if certificate_path is not None:
        file_sha = export_leakage_certificate(core_certificate, certificate_path)
        core_certificate["certificate_file_sha256"] = file_sha

    return core_certificate
