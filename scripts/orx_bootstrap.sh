#!/usr/bin/env bash
# Idempotent remote bootstrap & hardware/toolchain fingerprinting script
# for ORX GPU instances (default workdir: /root/frontier_exp).
#
# Usage:
#   ./orx_bootstrap.sh [--domain generic|qec|plasma|quantum|all] [--workdir /root/frontier_exp] [--skip-pip] [--help]

set -euo pipefail

DOMAIN="generic"
WORKDIR="/root/frontier_exp"
SKIP_PIP=0

usage() {
  cat <<'EOF'
Usage: orx_bootstrap.sh [OPTIONS]

Idempotent remote setup and hardware/toolchain fingerprint generator for ORX GPU boxes.

Options:
  --domain <name>   Domain package profile: generic | qec | plasma | quantum | all (default: generic)
  --workdir <path>  Experiment root directory on remote host (default: /root/frontier_exp)
  --skip-pip        Skip pip installation (still verifies packages and writes env_fingerprint.json)
  -h, --help        Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --domain)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --domain requires a value" >&2
        exit 2
      fi
      DOMAIN="$2"
      shift 2
      ;;
    --domain=*)
      DOMAIN="${1#*=}"
      shift
      ;;
    --workdir)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --workdir requires a value" >&2
        exit 2
      fi
      WORKDIR="$2"
      shift 2
      ;;
    --workdir=*)
      WORKDIR="${1#*=}"
      shift
      ;;
    --skip-pip)
      SKIP_PIP=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${DOMAIN}" in
  generic|qec|plasma|quantum|all) ;;
  *)
    echo "ERROR: Invalid --domain '${DOMAIN}'. Expected one of: generic, qec, plasma, quantum, all" >&2
    exit 2
    ;;
esac

echo "[orx_bootstrap] Starting bootstrap (domain=${DOMAIN}, workdir=${WORKDIR}, skip_pip=${SKIP_PIP})"

# 1. Create workspace directories (idempotent; preserves any existing files)
# Storage split (R2-B01):
#   datasets/ = large regenerable DNS arrays (stay remote; excluded from local Mac pull)
#   raw/      = < 2 GB results, logs, headers, ELF & SHA-256 dataset manifest (pulled locally)
mkdir -p "${WORKDIR}/code" "${WORKDIR}/raw" "${WORKDIR}/logs" "${WORKDIR}/checkpoints" "${WORKDIR}/datasets"
echo "[orx_bootstrap] Storage layout:"
echo "  - ${WORKDIR}/datasets  (large regenerable DNS arrays; excluded from local Mac pull)"
echo "  - ${WORKDIR}/raw       (< 2 GB results + SHA-256 dataset manifest; pulled locally)"

# 2. Ensure common CUDA paths are visible in non-interactive SSH shells
for cuda_bin in /usr/local/cuda/bin /usr/local/cuda-*/bin; do
  if [[ -d "${cuda_bin}" && ":${PATH}:" != *":${cuda_bin}:"* ]]; then
    export PATH="${cuda_bin}:${PATH}"
  fi
done

# 3. Verify/install essential system CLI tools (gcc/g++, binutils size/objdump, rsync)
MISSING_APT=()
command -v gcc >/dev/null 2>&1 || MISSING_APT+=("build-essential")
command -v g++ >/dev/null 2>&1 || [[ " ${MISSING_APT[*]} " == *" build-essential "* ]] || MISSING_APT+=("build-essential")
command -v size >/dev/null 2>&1 || MISSING_APT+=("binutils")
command -v objdump >/dev/null 2>&1 || [[ " ${MISSING_APT[*]} " == *" binutils "* ]] || MISSING_APT+=("binutils")
command -v rsync >/dev/null 2>&1 || MISSING_APT+=("rsync")

if [[ ${#MISSING_APT[@]} -gt 0 ]]; then
  echo "[orx_bootstrap] Missing system tools, attempting apt install: ${MISSING_APT[*]}"
  if command -v apt-get >/dev/null 2>&1 && [[ "$(id -u)" -eq 0 ]]; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${MISSING_APT[@]}"
  else
    echo "[orx_bootstrap] WARNING: Cannot auto-install (${MISSING_APT[*]}); continuing with tool audit." >&2
  fi
fi

# 4. Select Python executable
PYTHON_BIN="$(command -v python3 || command -v python || true)"
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "ERROR: python3 not found on remote host." >&2
  exit 1
fi
echo "[orx_bootstrap] Python: ${PYTHON_BIN} ($(${PYTHON_BIN} --version 2>&1))"

# 5. Hardware & toolchain quick terminal diagnostics
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found on remote host." >&2
  exit 1
fi
echo "[orx_bootstrap] --- nvidia-smi ---"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap,ecc.mode.current --format=csv

echo "[orx_bootstrap] --- nvcc / sm_90 ---"
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | tail -n 2
  if nvcc --list-gpu-arch 2>/dev/null | grep -Eq 'compute_90|sm_90'; then
    echo "[orx_bootstrap] sm_90 supported by nvcc: YES"
  else
    echo "[orx_bootstrap] WARNING: sm_90 NOT listed by nvcc --list-gpu-arch" >&2
  fi
else
  echo "[orx_bootstrap] WARNING: nvcc not found on PATH." >&2
fi

echo "[orx_bootstrap] --- CPU / AVX-512 ---"
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E 'Model name|CPU\(s\):|Thread\(s\) per core|Core\(s\) per socket|L1d|L2|L3' || true
fi
if grep -q -i 'avx512f' /proc/cpuinfo 2>/dev/null; then
  echo "[orx_bootstrap] AVX-512F detected: YES"
else
  echo "[orx_bootstrap] AVX-512F detected: NO"
fi

echo "[orx_bootstrap] --- gcc / g++ / size / objdump / rsync ---"
for tool in gcc g++ size objdump rsync; do
  if command -v "${tool}" >/dev/null 2>&1; then
    echo "  ${tool}: $(command -v "${tool}") ($("${tool}" --version 2>&1 | head -n 1))"
  else
    echo "  ${tool}: MISSING"
  fi
done

# 6. Snapshot pre-install PyTorch & CUDA wheel versions for pin-safe pip installs
CONSTRAINTS_FILE="$(mktemp "${TMPDIR:-/tmp}/orx_torch_constraints.XXXXXX.txt")"
trap 'rm -f "${CONSTRAINTS_FILE}"' EXIT

PRE_TORCH_VERSION="$(
  "${PYTHON_BIN}" - <<'PY'
import importlib.metadata as md
for name in ("torch", "torchvision", "torchaudio", "triton"):
    try:
        print(f"{name}=={md.version(name)}")
    except md.PackageNotFoundError:
        pass
try:
    for dist in md.distributions():
        dname = dist.metadata.get("Name", "")
        if dname.lower().startswith("nvidia-"):
            print(f"{dname}=={dist.version}")
except Exception:
    pass
PY
)"
printf "%s\n" "${PRE_TORCH_VERSION}" | sed '/^$/d' | sort -u > "${CONSTRAINTS_FILE}"
PRE_TORCH_VER="$(grep -E '^torch==' "${CONSTRAINTS_FILE}" | head -n 1 | cut -d= -f3 || true)"
echo "[orx_bootstrap] Pre-existing torch pin: ${PRE_TORCH_VER:-none}"

# 7. Core & domain Python packages (install ONLY missing ones with torch constraints)
CORE_PKGS=(numpy scipy matplotlib tqdm numba einops)
DOMAIN_PKGS=()
case "${DOMAIN}" in
  generic) ;;
  qec)
    DOMAIN_PKGS=(stim pymatching ldpc)
    ;;
  plasma)
    DOMAIN_PKGS=(h5py pandas)
    ;;
  quantum)
    DOMAIN_PKGS=(opt_einsum h5py networkx)
    ;;
  all)
    DOMAIN_PKGS=(stim pymatching ldpc h5py pandas opt_einsum networkx)
    ;;
esac

# Deduplicate target package list preserving order
TARGET_PKGS=()
for pkg in "${CORE_PKGS[@]}" "${DOMAIN_PKGS[@]}"; do
  seen=0
  for existing in "${TARGET_PKGS[@]:-}"; do
    if [[ "${existing}" == "${pkg}" ]]; then
      seen=1
      break
    fi
  done
  if [[ ${seen} -eq 0 ]]; then
    TARGET_PKGS+=("${pkg}")
  fi
done

MISSING_PKGS=()
while IFS= read -r line; do
  [[ -n "${line}" ]] && MISSING_PKGS+=("${line}")
done < <(
  "${PYTHON_BIN}" - "${TARGET_PKGS[@]}" <<'PY'
import importlib.metadata as md
import sys
for pkg in sys.argv[1:]:
    try:
        md.version(pkg)
    except md.PackageNotFoundError:
        print(pkg)
PY
)

if [[ ${#MISSING_PKGS[@]} -eq 0 ]]; then
  echo "[orx_bootstrap] All requested Python packages already installed: ${TARGET_PKGS[*]}"
elif [[ ${SKIP_PIP} -eq 1 ]]; then
  echo "[orx_bootstrap] --skip-pip set; skipping install of missing packages: ${MISSING_PKGS[*]}"
else
  echo "[orx_bootstrap] Installing missing Python packages (preserving torch/CUDA pins): ${MISSING_PKGS[*]}"
  PIP_EXTRA_ARGS=(--quiet --no-input)
  if "${PYTHON_BIN}" -m pip install --help 2>/dev/null | grep -q -- '--break-system-packages'; then
    PIP_EXTRA_ARGS+=(--break-system-packages)
  fi
  if [[ -s "${CONSTRAINTS_FILE}" ]]; then
    PIP_EXTRA_ARGS+=(-c "${CONSTRAINTS_FILE}")
  fi
  "${PYTHON_BIN}" -m pip install "${PIP_EXTRA_ARGS[@]}" "${MISSING_PKGS[@]}"
fi

# 8. Verify PyTorch CUDA + bf16/fp32/tf32 and write atomic env_fingerprint.json
RAW_FP="${WORKDIR}/raw/env_fingerprint.json"
ROOT_FP="${WORKDIR}/env_fingerprint.json"
TMP_FP="${WORKDIR}/raw/.env_fingerprint.json.tmp.$$"

"${PYTHON_BIN}" - "${DOMAIN}" "${WORKDIR}" "${PRE_TORCH_VER}" "${TMP_FP}" "${TARGET_PKGS[@]}" <<'PY'
import datetime
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
import sys

domain = sys.argv[1]
workdir = sys.argv[2]
pre_torch_ver = sys.argv[3] or None
out_path = sys.argv[4]
target_pkgs = sys.argv[5:]

def run_cmd(cmd, timeout=15):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)

def first_line(text):
    return text.splitlines()[0].strip() if text else None

# GPU info via nvidia-smi
gpu_fields = [
    "index",
    "name",
    "uuid",
    "memory.total",
    "memory.free",
    "driver_version",
    "compute_cap",
    "power.limit",
    "clocks.max.sm",
    "clocks.max.mem",
    "ecc.mode.current",
]
rc, gpu_csv, gpu_err = run_cmd([
    "nvidia-smi",
    f"--query-gpu={','.join(gpu_fields)}",
    "--format=csv,noheader,nounits",
])
gpus = []
if rc == 0 and gpu_csv:
    for line in gpu_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == len(gpu_fields):
            row = dict(zip(gpu_fields, parts))
            gpus.append(row)

# CUDA / nvcc info
nvcc_path = shutil.which("nvcc")
nvcc_version = None
nvcc_release = None
gpu_arches = []
sm_90_supported = False
if nvcc_path:
    rc_v, out_v, _ = run_cmd([nvcc_path, "--version"])
    if rc_v == 0:
        nvcc_version = out_v
        m = re.search(r"release\s+([0-9]+\.[0-9]+)", out_v)
        if m:
            nvcc_release = m.group(1)
    rc_a, out_a, _ = run_cmd([nvcc_path, "--list-gpu-arch"])
    if rc_a == 0 and out_a:
        gpu_arches = [ln.strip() for ln in out_a.splitlines() if ln.strip()]
        sm_90_supported = any(("compute_90" in a or "sm_90" in a) for a in gpu_arches)

# CPU & AVX-512 flags
cpu_flags = set()
cpu_model = None
if os.path.exists("/proc/cpuinfo"):
    with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if cpu_model is None and line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
            if line.lower().startswith("flags"):
                cpu_flags.update(line.split(":", 1)[1].strip().split())

avx512_flags = sorted(fl for fl in cpu_flags if fl.startswith("avx512"))
lscpu_summary = None
if shutil.which("lscpu"):
    _, lscpu_out, _ = run_cmd(["lscpu"])
    keep = ("Architecture", "Model name", "CPU(s):", "Thread(s) per core", "Core(s) per socket", "Socket(s)", "L1d cache", "L1i cache", "L2 cache", "L3 cache")
    lscpu_summary = [ln.strip() for ln in lscpu_out.splitlines() if any(ln.strip().startswith(k) for k in keep)]

# Memory info
meminfo = {}
if os.path.exists("/proc/meminfo"):
    with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                val = parts[1].strip().split()[0]
                if val.isdigit():
                    meminfo[key] = int(val)
mem_total_gb = round(meminfo["MemTotal"] / (1024 * 1024), 2) if "MemTotal" in meminfo else None
mem_avail_gb = round(meminfo["MemAvailable"] / (1024 * 1024), 2) if "MemAvailable" in meminfo else None

# Disk info
disk_usage = shutil.disk_usage(workdir)
disk_info = {
    "path": workdir,
    "total_gb": round(disk_usage.total / (1024 ** 3), 2),
    "used_gb": round(disk_usage.used / (1024 ** 3), 2),
    "free_gb": round(disk_usage.free / (1024 ** 3), 2),
}

# Toolchains
def tool_info(binary, flag="--version"):
    p = shutil.which(binary)
    if not p:
        return {"present": False, "path": None, "version": None}
    _, out, err = run_cmd([p, flag])
    return {"present": True, "path": p, "version": first_line(out or err)}

toolchains = {
    "gcc": tool_info("gcc"),
    "gxx": tool_info("g++"),
    "size": tool_info("size"),
    "objdump": tool_info("objdump"),
    "rsync": tool_info("rsync"),
    "python3": {"present": True, "path": sys.executable, "version": platform.python_version()},
}

# Package versions
pkg_versions = {}
for pkg in list(dict.fromkeys(target_pkgs + ["torch", "triton"])):
    try:
        pkg_versions[pkg] = md.version(pkg)
    except md.PackageNotFoundError:
        pkg_versions[pkg] = None

# PyTorch CUDA probe (fp32 / tf32 / bf16)
pt = {
    "installed": False,
    "version": None,
    "cuda_version": None,
    "cudnn_version": None,
    "cuda_available": False,
    "device_count": 0,
    "devices": [],
    "bf16_supported": False,
    "fp32_matmul_ok": False,
    "tf32_matmul_ok": False,
    "bf16_matmul_ok": False,
    "cuda_matmul_allow_tf32": None,
    "cudnn_allow_tf32": None,
    "error": None,
}
try:
    import torch
    pt["installed"] = True
    pt["version"] = torch.__version__
    pt["cuda_version"] = torch.version.cuda
    pt["cudnn_version"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    pt["cuda_available"] = bool(torch.cuda.is_available())
    pt["device_count"] = int(torch.cuda.device_count()) if pt["cuda_available"] else 0
    pt["cuda_matmul_allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    pt["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
    if pt["cuda_available"]:
        for i in range(pt["device_count"]):
            props = torch.cuda.get_device_properties(i)
            pt["devices"].append({
                "index": i,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
                "multi_processor_count": int(props.multi_processor_count),
            })
        pt["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        # Tiny smoke matmuls for fp32, tf32, bf16
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            a32 = torch.randn((64, 64), device="cuda", dtype=torch.float32)
            c32 = a32 @ a32
            torch.cuda.synchronize()
            pt["fp32_matmul_ok"] = bool(torch.isfinite(c32).all().item())

            torch.backends.cuda.matmul.allow_tf32 = True
            ctf = a32 @ a32
            torch.cuda.synchronize()
            pt["tf32_matmul_ok"] = bool(torch.isfinite(ctf).all().item())
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        if pt["bf16_supported"]:
            abf = torch.randn((64, 64), device="cuda", dtype=torch.bfloat16)
            cbf = abf @ abf
            torch.cuda.synchronize()
            pt["bf16_matmul_ok"] = bool(torch.isfinite(cbf).all().item())
except Exception as exc:
    pt["error"] = str(exc)

post_torch_ver = pkg_versions.get("torch")
torch_pin_preserved = (pre_torch_ver is None) or (pre_torch_ver == post_torch_ver and pt["cuda_available"])

# OS release
os_pretty = None
if os.path.exists("/etc/os-release"):
    with open("/etc/os-release", "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("PRETTY_NAME="):
                os_pretty = ln.split("=", 1)[1].strip().strip('"')
                break

dirs_ready = {d: os.path.isdir(os.path.join(workdir, d)) for d in ("code", "raw", "logs", "checkpoints", "datasets")}
storage_layout = {
    "datasets_dir": os.path.join(workdir, "datasets"),
    "datasets_policy": "large regenerable DNS arrays; kept remote and excluded from local Mac pull",
    "datasets_default_local_pull": False,
    "raw_dir": os.path.join(workdir, "raw"),
    "raw_policy": "< 2 GB JSON/CSV/headers/ELF/logs and SHA-256 dataset manifest; pulled locally",
    "raw_default_local_pull": True,
}

fp = {
    "captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "domain": domain,
    "workdir": workdir,
    "hostname": platform.node(),
    "os_release": os_pretty,
    "kernel": platform.release(),
    "arch": platform.machine(),
    "gpus": gpus,
    "nvidia_smi_error": gpu_err if rc != 0 else None,
    "cuda": {
        "nvcc_path": nvcc_path,
        "nvcc_release": nvcc_release,
        "nvcc_version": nvcc_version,
        "listed_gpu_arches": gpu_arches,
        "sm_90_supported": sm_90_supported,
    },
    "pytorch": pt,
    "torch_pre_install_version": pre_torch_ver,
    "torch_pin_preserved": torch_pin_preserved,
    "cpu": {
        "model_name": cpu_model,
        "logical_cpus": os.cpu_count(),
        "avx2": "avx2" in cpu_flags,
        "avx512f": "avx512f" in cpu_flags,
        "avx512_vnni": "avx512_vnni" in cpu_flags,
        "avx512_bf16": "avx512_bf16" in cpu_flags,
        "avx512_flags": avx512_flags,
        "lscpu_summary": lscpu_summary,
    },
    "memory_gb": {"total": mem_total_gb, "available": mem_avail_gb},
    "disk": disk_info,
    "toolchains": toolchains,
    "packages": pkg_versions,
    "directories_ready": dirs_ready,
    "storage_layout": storage_layout,
}

os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(fp, f, indent=2, allow_nan=False)
    f.write("\n")

print(f"[orx_bootstrap] Fingerprint written: torch={pt['version']} cuda_avail={pt['cuda_available']} "
      f"fp32={pt['fp32_matmul_ok']} tf32={pt['tf32_matmul_ok']} bf16={pt['bf16_matmul_ok']} "
      f"sm_90={sm_90_supported} avx512f={fp['cpu']['avx512f']} torch_pin_preserved={torch_pin_preserved}")

if not pt["cuda_available"]:
    print("ERROR: PyTorch CUDA is NOT available on this host!", file=sys.stderr)
    sys.exit(3)
if not torch_pin_preserved:
    print(f"ERROR: Pre-installed torch version changed ({pre_torch_ver} -> {post_torch_ver})!", file=sys.stderr)
    sys.exit(4)
if rc != 0 or len(gpus) == 0:
    print("ERROR: nvidia-smi failed or returned zero GPUs!", file=sys.stderr)
    sys.exit(5)
PY

# Atomic placement at both required paths
cp "${TMP_FP}" "${ROOT_FP}.tmp.$$"
mv -f "${TMP_FP}" "${RAW_FP}"
mv -f "${ROOT_FP}.tmp.$$" "${ROOT_FP}"

echo "[orx_bootstrap] COMPLETE. Fingerprints written to:"
echo "  - ${RAW_FP}"
echo "  - ${ROOT_FP}"
echo "[orx_bootstrap] Storage split active: ${WORKDIR}/datasets (remote-only) | ${WORKDIR}/raw (< 2 GB, pulled locally)"
