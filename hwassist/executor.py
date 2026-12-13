"""Safe execution engine.

The LLM never writes commands. It can only name a tool from ALLOWED_TOOLS.
Each tool maps to a fixed command (or a fixed file to read). The only thing
that can vary is a small, strictly validated argument.

Safety rules enforced here:
  1. Unknown tool names are rejected before anything runs.
  2. Arguments must be expected names, strings, and match a strict pattern.
  3. Commands run with shell=False (no /bin/sh, so ; && | $( ) mean nothing).
  4. Binaries are looked up only in fixed system folders, not the user's PATH.
  5. Every command has a 5 second timeout and a minimal environment.
  6. Output is capped so a runaway command can't flood memory.
  7. Root-only tools (dmidecode) run as `sudo -n <full path> <fixed args>`:
     no password prompt, and only if a sudoers rule allows exactly that
     command. The assistant itself never runs as root.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any

TIMEOUT_SECONDS = 5
MAX_OUTPUT_CHARS = 200_000
SAFE_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
SAFE_ENV = {"PATH": SAFE_PATH, "LC_ALL": "C"}  # LC_ALL=C: predictable English output


@dataclass(frozen=True)
class ArgSpec:
    """One allowed argument: must fully match `pattern`."""

    pattern: str
    description: str


@dataclass(frozen=True)
class ToolSpec:
    """A tool is a command (argv), a fixed file to read (path), or a fixed
    set of small files inside fixed folders (sysfs_glob + sysfs_files)."""

    description: str
    argv: tuple[str, ...] = ()
    path: str | None = None
    sysfs_glob: str | None = None  # fixed pattern, never from the LLM
    sysfs_dir_pattern: str = ""  # each matched folder name must fully match this
    sysfs_files: tuple[str, ...] = ()
    args: dict[str, ArgSpec] = field(default_factory=dict)
    # Allowed argument -> extra argv items, e.g. device="sda" -> ("/dev/sda",)
    arg_to_argv: dict[str, str] = field(default_factory=dict)
    # Extra FIXED folders to look for the program in (e.g. WSL's nvidia-smi).
    extra_path: str = ""
    # Run through `sudo -n` (never asks for a password; fails unless a
    # sudoers rule allows exactly this command).
    sudo: bool = False
    # Only offer the tool if this path exists (e.g. DMI tables for dmidecode).
    requires_path: str | None = None


# Device names like sda, sdb1, nvme0n1, nvme0n1p2, mmcblk0. Nothing else.
DEVICE_PATTERN = r"[a-z][a-z0-9]{1,15}"

WSL_GPU_PATH = "/usr/lib/wsl/lib"
DMI_TABLES_PATH = "/sys/firmware/dmi/tables"  # missing in WSL and many VMs

ALLOWED_TOOLS: dict[str, ToolSpec] = {
    "get_cpu_info": ToolSpec(
        description="CPU model, cores, threads, speeds, caches.",
        argv=("lscpu",),
    ),
    "get_block_devices": ToolSpec(
        description="Disks and partitions with size, type, model.",
        argv=("lsblk", "-J", "-b", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA,TRAN"),
        args={"device": ArgSpec(DEVICE_PATTERN, "Optional disk name, e.g. sda or nvme0n1.")},
        arg_to_argv={"device": "/dev/{}"},
    ),
    "get_memory_summary": ToolSpec(
        description="Total, used and free RAM and swap, in bytes.",
        argv=("free", "-b"),
    ),
    "read_meminfo": ToolSpec(
        description="Detailed kernel memory counters from /proc/meminfo.",
        path="/proc/meminfo",
    ),
    "read_cpu_freq": ToolSpec(
        description="CPU max, min, base and current speed from the kernel (sysfs).",
        sysfs_glob="/sys/devices/system/cpu/cpufreq/policy*",
        sysfs_dir_pattern=r"policy\d{1,4}",
        sysfs_files=("cpuinfo_max_freq", "cpuinfo_min_freq", "base_frequency", "scaling_cur_freq"),
    ),
    # ---- Phase 7 ----
    "get_gpu_info": ToolSpec(
        description="NVIDIA graphics card (GPU) name, video memory, driver, temperature.",
        argv=("nvidia-smi",
              "--query-gpu=name,memory.total,memory.used,driver_version,temperature.gpu,utilization.gpu",
              "--format=csv,noheader,nounits"),
        extra_path=WSL_GPU_PATH,  # WSL puts nvidia-smi here (root-owned)
    ),
    "get_pci_devices": ToolSpec(
        description="Hardware chips on the PCI bus, including graphics controllers, from lspci.",
        argv=("lspci", "-vmm", "-nn"),
    ),
    "get_memory_slots": ToolSpec(
        description="RAM slots (used and empty), each RAM stick's size and speed, and the "
                    "maximum RAM supported, from dmidecode.",
        argv=("dmidecode", "-t", "memory"),
        sudo=True,
        requires_path=DMI_TABLES_PATH,
    ),
    "read_dmi_id": ToolSpec(
        description="Computer maker, model, motherboard and BIOS version (no serial numbers).",
        sysfs_glob="/sys/class/dmi/id",
        sysfs_dir_pattern="id",
        # Only non-root, non-private files. Serial numbers and UUID are left out.
        sysfs_files=("sys_vendor", "product_name", "product_version", "product_family",
                     "board_vendor", "board_name", "board_version",
                     "bios_vendor", "bios_version", "bios_date", "chassis_type"),
    ),
}

MAX_SYSFS_DIRS = 256
MAX_SYSFS_FILE_CHARS = 64


def _read_sysfs(tool: str, spec: ToolSpec) -> dict[str, Any]:
    """Read fixed small files from fixed folders.

    Output: one line per file that could be read, e.g. "policy0 cpuinfo_max_freq 4100000".
    Missing or unreadable files are skipped; no folders at all gives empty output
    (normal in WSL and many VMs), which the parser reports as unavailable.
    """
    lines = []
    for folder in sorted(glob.glob(spec.sysfs_glob))[:MAX_SYSFS_DIRS]:
        name = os.path.basename(folder)
        if not re.fullmatch(spec.sysfs_dir_pattern, name):
            continue
        for filename in spec.sysfs_files:
            try:
                with open(os.path.join(folder, filename), encoding="ascii", errors="replace") as f:
                    value = f.read(MAX_SYSFS_FILE_CHARS).strip()
            except OSError:
                continue  # missing or root-only: skip, never guess
            lines.append(f"{name} {filename} {value}")
    return {"ok": True, "tool": tool, "output": "\n".join(lines)}


def _error(tool: str, message: str) -> dict[str, Any]:
    return {"ok": False, "tool": tool, "error": message}


def _validate_args(tool: str, spec: ToolSpec, kwargs: Any) -> str | None:
    """Return an error message, or None if the arguments are safe."""
    if kwargs is None:
        return None
    if not isinstance(kwargs, dict):
        return "Arguments must be a dictionary."
    for name, value in kwargs.items():
        if name not in spec.args:
            return f"Unexpected argument '{name}' for tool '{tool}'."
        if not isinstance(value, str):
            return f"Argument '{name}' must be text."
        if not re.fullmatch(spec.args[name].pattern, value):
            return f"Argument '{name}' has an invalid value."
    return None


def find_binary(spec: ToolSpec) -> str | None:
    """Full path of the tool's program, searched only in fixed system folders."""
    path = SAFE_PATH + (f":{spec.extra_path}" if spec.extra_path else "")
    return shutil.which(spec.argv[0], path=path)


def find_sudo() -> str | None:
    return shutil.which("sudo", path=SAFE_PATH)


def sudo_allowed(spec: ToolSpec) -> bool:
    """Ask sudo, without running the tool and without a password prompt,
    whether a sudoers rule lets us run exactly this command.
    `sudo -n -l CMD ARGS` exits 0 only if it is allowed with no password."""
    binary, sudo = find_binary(spec), find_sudo()
    if binary is None or sudo is None:
        return False
    try:
        result = subprocess.run(
            [sudo, "-n", "-l", binary, *spec.argv[1:]],
            shell=False, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
            env=SAFE_ENV, stdin=subprocess.DEVNULL,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return result.returncode == 0


def _build_argv(spec: ToolSpec, kwargs: dict[str, str]) -> list[str] | None:
    """Fixed argv + validated extras, with the binary resolved to a full path."""
    binary = find_binary(spec)
    if binary is None:
        return None
    argv = [binary, *spec.argv[1:]]
    if spec.sudo:
        sudo = find_sudo()
        if sudo is None:
            return None
        argv = [sudo, "-n", *argv]  # -n: never prompt for a password
    for name, template in spec.arg_to_argv.items():
        if name in kwargs:
            argv.append(template.format(kwargs[name]))
    return argv


def execute_tool(tool_name: Any, kwargs: Any = None) -> dict[str, Any]:
    """Run an allow-listed tool safely.

    Returns {"ok": True, "tool", "output"} or {"ok": False, "tool", "error"}.
    Never raises for bad input, so the LLM loop always gets an answer back.
    """
    if not isinstance(tool_name, str) or tool_name not in ALLOWED_TOOLS:
        return _error(str(tool_name)[:100], "Unknown tool. Request rejected.")

    spec = ALLOWED_TOOLS[tool_name]
    problem = _validate_args(tool_name, spec, kwargs)
    if problem:
        return _error(tool_name, problem)
    kwargs = kwargs or {}

    if spec.path is not None:
        try:
            with open(spec.path, encoding="utf-8", errors="replace") as f:
                return {"ok": True, "tool": tool_name, "output": f.read(MAX_OUTPUT_CHARS)}
        except OSError as e:
            return _error(tool_name, f"Could not read {spec.path}: {e.strerror}")

    if spec.sysfs_glob is not None:
        return _read_sysfs(tool_name, spec)

    argv = _build_argv(spec, kwargs)
    if argv is None:
        missing = "sudo" if spec.sudo and find_binary(spec) else spec.argv[0]
        return _error(tool_name, f"Command '{missing}' is not installed.")

    try:
        result = subprocess.run(
            argv,
            shell=False,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            env=SAFE_ENV,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return _error(tool_name, f"Timed out after {TIMEOUT_SECONDS} seconds.")
    except OSError as e:
        return _error(tool_name, f"Could not start command: {e.strerror}")

    if result.returncode != 0:
        detail = (result.stderr or "").strip()[:300]
        return _error(tool_name, f"Command failed (exit {result.returncode}): {detail}")

    return {"ok": True, "tool": tool_name, "output": result.stdout[:MAX_OUTPUT_CHARS]}
