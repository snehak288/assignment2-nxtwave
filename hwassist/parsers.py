"""Parsers and normalizer.

Turn the messy text that commands print into clean, predictable dictionaries
(JSON-ready), so the LLM gets facts in a fixed shape instead of raw text.

Rules:
  * Every field we promise is always present.
  * If a value is missing or unreadable, it is the string UNAVAILABLE,
    never a guess.
  * Sizes are given twice: exact bytes (int) and a human string ("2.84 GiB").
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

UNAVAILABLE = "Data unavailable"


# ---------- small helpers ----------

def format_bytes(n: Any) -> str:
    """1073741824 -> '1.00 GiB'. Non-numbers -> UNAVAILABLE."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        return UNAVAILABLE
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{n} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024
    return UNAVAILABLE  # unreachable, keeps type checkers happy


def _to_int(value: Any) -> int | None:
    """'8' -> 8, 8 -> 8, anything else -> None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _to_float(value: Any) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _or_unavailable(value: Any) -> Any:
    if value is None or (isinstance(value, str) and not value.strip()):
        return UNAVAILABLE
    return value.strip() if isinstance(value, str) else value


def _size_fields(prefix: str, n: int | None) -> dict[str, Any]:
    """('total', 1024) -> {'total_bytes': 1024, 'total': '1.00 KiB'}"""
    return {
        f"{prefix}_bytes": n if n is not None else UNAVAILABLE,
        prefix: format_bytes(n),
    }


# ---------- lscpu ----------

def parse_lscpu(text: str) -> dict[str, Any]:
    """Parse `lscpu` 'Key: value' lines into a fixed set of CPU facts."""
    raw: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() and key.strip() not in raw:
            raw[key.strip()] = value.strip()
    if "Architecture" not in raw and "Model name" not in raw and "CPU(s)" not in raw:
        raise ValueError("This does not look like lscpu output.")

    sockets = _to_int(raw.get("Socket(s)"))
    cores_per_socket = _to_int(raw.get("Core(s) per socket"))
    threads_per_core = _to_int(raw.get("Thread(s) per core"))
    physical_cores = (
        sockets * cores_per_socket if sockets is not None and cores_per_socket is not None else None
    )

    def mhz(key: str) -> Any:
        value = _to_float(raw.get(key))
        return round(value) if value is not None else UNAVAILABLE

    return {
        "model_name": _or_unavailable(raw.get("Model name")),
        "vendor": _or_unavailable(raw.get("Vendor ID")),
        "architecture": _or_unavailable(raw.get("Architecture")),
        "logical_cpus": _or_unavailable(_to_int(raw.get("CPU(s)"))),
        "physical_cores": _or_unavailable(physical_cores),
        "sockets": _or_unavailable(sockets),
        "cores_per_socket": _or_unavailable(cores_per_socket),
        "threads_per_core": _or_unavailable(threads_per_core),
        "max_mhz": mhz("CPU max MHz"),
        "min_mhz": mhz("CPU min MHz"),
        # Older lscpu says "L2 cache:", newer says "L2:" under "Caches (sum of all):"
        "l1d_cache": _or_unavailable(raw.get("L1d cache") or raw.get("L1d")),
        "l1i_cache": _or_unavailable(raw.get("L1i cache") or raw.get("L1i")),
        "l2_cache": _or_unavailable(raw.get("L2 cache") or raw.get("L2")),
        "l3_cache": _or_unavailable(raw.get("L3 cache") or raw.get("L3")),
        "hypervisor": _or_unavailable(raw.get("Hypervisor vendor")),
        "virtualized": "Hypervisor vendor" in raw,
    }


# ---------- lsblk -J ----------

def _to_bool(value: Any) -> Any:
    """lsblk gives rota as true/false, or "0"/"1" on older versions."""
    if isinstance(value, bool):
        return value
    if value in ("1", 1, "true"):
        return True
    if value in ("0", 0, "false"):
        return False
    return UNAVAILABLE


def _parse_block_device(dev: dict[str, Any]) -> dict[str, Any]:
    size = _to_int(dev.get("size"))
    rota = _to_bool(dev.get("rota"))
    mount = dev.get("mountpoint")
    if mount is None and isinstance(dev.get("mountpoints"), list):  # newer lsblk
        mount = next((m for m in dev["mountpoints"] if m), None)
    model = dev.get("model")
    if isinstance(model, str) and "virtual" in model.lower():
        kind = "Virtual disk"  # WSL/VM: rota is meaningless, don't claim HDD
    else:
        kind = "HDD" if rota is True else "SSD" if rota is False else UNAVAILABLE
    out = {
        "name": _or_unavailable(dev.get("name")),
        "type": _or_unavailable(dev.get("type")),
        **_size_fields("size", size),
        "model": _or_unavailable(dev.get("model")),
        "mountpoint": mount if mount else "not mounted",
        "rotational": rota,
        "kind": kind,
        "transport": _or_unavailable(dev.get("tran")),
    }
    children = dev.get("children")
    if isinstance(children, list):
        out["children"] = [_parse_block_device(c) for c in children if isinstance(c, dict)]
    return out


def parse_lsblk(text: str) -> dict[str, Any]:
    """Parse `lsblk -J -b ...` JSON into a clean device list."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"lsblk output is not valid JSON: {e.msg}") from None
    devices = data.get("blockdevices") if isinstance(data, dict) else None
    if not isinstance(devices, list):
        raise ValueError("lsblk output has no 'blockdevices' list.")
    parsed = [_parse_block_device(d) for d in devices if isinstance(d, dict)]
    return {"device_count": len(parsed), "devices": parsed}


# ---------- free -b ----------

FREE_COLUMNS = ("total", "used", "free", "shared", "buff/cache", "available")


def parse_free(text: str) -> dict[str, Any]:
    """Parse `free -b`. Columns are matched by the header, not by position."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("free output is empty.")
    header = lines[0].split()
    rows: dict[str, dict[str, int]] = {}
    for line in lines[1:]:
        label, sep, rest = line.partition(":")
        if not sep or label.strip() not in ("Mem", "Swap"):
            continue  # skips old "-/+ buffers/cache" line
        values = rest.split()
        rows[label.strip()] = {
            col: n for col, v in zip(header, values) if (n := _to_int(v)) is not None
        }
    if "Mem" not in rows:
        raise ValueError("free output has no 'Mem:' line.")

    mem = rows["Mem"]
    buff_cache = mem.get("buff/cache")
    if buff_cache is None and "buffers" in mem and "cached" in mem:  # older free
        buff_cache = mem["buffers"] + mem["cached"]

    memory: dict[str, Any] = {}
    for col in FREE_COLUMNS:
        value = buff_cache if col == "buff/cache" else mem.get(col)
        memory.update(_size_fields(col.replace("/", "_"), value))

    swap_row = rows.get("Swap", {})
    swap: dict[str, Any] = {}
    for col in ("total", "used", "free"):
        swap.update(_size_fields(col, swap_row.get(col)))

    return {"memory": memory, "swap": swap}


# ---------- /proc/meminfo ----------

MEMINFO_FIELDS = {
    "MemTotal": "total",
    "MemFree": "free",
    "MemAvailable": "available",
    "Buffers": "buffers",
    "Cached": "cached",
    "SwapTotal": "swap_total",
    "SwapFree": "swap_free",
}


def parse_meminfo(text: str) -> dict[str, Any]:
    """Parse /proc/meminfo. Values marked 'kB' are KiB, converted to bytes."""
    values: dict[str, int] = {}
    for line in text.splitlines():
        m = re.fullmatch(r"\s*([\w()]+):\s+(\d+)(?:\s+kB)?\s*", line)
        if m:
            number = int(m.group(2))
            values[m.group(1)] = number * 1024 if line.rstrip().endswith("kB") else number
    if "MemTotal" not in values:
        raise ValueError("meminfo output has no MemTotal line.")

    out: dict[str, Any] = {}
    for key, name in MEMINFO_FIELDS.items():
        out.update(_size_fields(name, values.get(key)))
    return out


# ---------- sysfs cpufreq ----------

def parse_cpu_freq(text: str) -> dict[str, Any]:
    """Parse read_cpu_freq lines: "policy0 cpuinfo_max_freq 4100000" (kHz).

    Empty text means the kernel has no cpufreq folders (WSL, many VMs).
    """
    values: dict[str, dict[str, int]] = {}  # file -> {policy: kHz}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        policy, filename, raw = parts
        n = _to_int(raw)
        if n is not None and n > 0:
            values.setdefault(filename, {})[policy] = n
    policies = {p for per_file in values.values() for p in per_file}

    def mhz(filename: str, pick: Callable[[list[int]], float]) -> Any:
        found = list(values.get(filename, {}).values())
        return round(pick(found) / 1000) if found else UNAVAILABLE

    max_by_policy = set(values.get("cpuinfo_max_freq", {}).values())
    result = {
        "available": bool(policies),
        "policy_count": len(policies),
        # cpuinfo_max_freq includes turbo on intel_pstate (kernel docs).
        "max_mhz": mhz("cpuinfo_max_freq", max),
        "min_mhz": mhz("cpuinfo_min_freq", min),
        # Intel-only, needs HWP. Unit not documented; kHz in practice.
        "base_mhz": mhz("base_frequency", max),
        # Driver's recent average/last request, not an exact live reading.
        "current_mhz_average": mhz("scaling_cur_freq", lambda v: sum(v) / len(v)),
        "cores_have_different_max": len(max_by_policy) > 1,  # e.g. Intel P/E cores
    }
    if not policies:
        result["note"] = (
            "The kernel exposes no CPU speed files here. This is normal in WSL "
            "and many virtual machines."
        )
    return result


# ---------- nvidia-smi (GPU) ----------

NVIDIA_FIELDS = ("name", "memory_total_mib", "memory_used_mib", "driver_version",
                 "temperature_c", "utilization_percent")  # same order as the query


def _nvidia_value(raw: str) -> str | None:
    """nvidia-smi writes '[N/A]' or '[Not Supported]' for missing values."""
    raw = raw.strip()
    return None if not raw or raw.startswith("[") else raw


def parse_nvidia_smi(text: str) -> dict[str, Any]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`.
    One line per GPU; memory is in MiB."""
    gpus = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(NVIDIA_FIELDS):
            raise ValueError("Unexpected nvidia-smi line format.")
        raw = dict(zip(NVIDIA_FIELDS, map(_nvidia_value, parts)))
        total, used = _to_int(raw["memory_total_mib"]), _to_int(raw["memory_used_mib"])
        temp, util = _to_int(raw["temperature_c"]), _to_int(raw["utilization_percent"])
        gpus.append({
            "name": _or_unavailable(raw["name"]),
            **_size_fields("memory_total", total * 1024 * 1024 if total is not None else None),
            **_size_fields("memory_used", used * 1024 * 1024 if used is not None else None),
            "driver_version": _or_unavailable(raw["driver_version"]),
            "temperature_c": _or_unavailable(temp),
            "utilization_percent": _or_unavailable(util),
        })
    if not gpus:
        raise ValueError("nvidia-smi listed no GPUs.")
    return {"gpu_count": len(gpus), "gpus": gpus}


# ---------- lspci -vmm -nn ----------

# PCI vendor 1414 = Microsoft: in WSL/Hyper-V its "display" devices are
# virtual adapters, not the real graphics card.
VIRTUAL_PCI_VENDORS = {"1414": "Microsoft"}


def _name_and_id(value: str) -> tuple[str, str | None]:
    """'Intel Corporation [8086]' -> ('Intel Corporation', '8086')."""
    m = re.fullmatch(r"(.*?)\s*\[([0-9a-fA-F]{4})\]", value.strip())
    return (m.group(1), m.group(2).lower()) if m else (value.strip(), None)


def parse_lspci(text: str) -> dict[str, Any]:
    """Parse `lspci -vmm -nn`: blocks of 'Key:<tab>Value' lines, blank line between devices."""
    devices = []
    for block in re.split(r"\n\s*\n", text.strip()):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                fields[key.strip()] = value.strip()
        if "Slot" not in fields or "Class" not in fields:
            continue
        cls, class_id = _name_and_id(fields["Class"])
        vendor, vendor_id = _name_and_id(fields.get("Vendor", ""))
        device, device_id = _name_and_id(fields.get("Device", ""))
        devices.append({
            "slot": fields["Slot"],
            "class": _or_unavailable(cls),
            "class_id": class_id,
            "vendor": _or_unavailable(vendor),
            "vendor_id": vendor_id,
            "device": _or_unavailable(device),
            "device_id": device_id,
        })
    if not devices and text.strip():
        raise ValueError("This does not look like lspci -vmm output.")

    # PCI class 03xx = display controller (VGA, 3D, other display).
    display = []
    for d in devices:
        if not (d["class_id"] or "").startswith("03"):
            continue
        entry = {"vendor": d["vendor"], "device": d["device"], "class": d["class"],
                 "virtual": d["vendor_id"] in VIRTUAL_PCI_VENDORS}
        display.append(entry)
    result: dict[str, Any] = {
        "device_count": len(devices),
        "display_controllers": display,
        # Short one-line list keeps the small model's context small.
        "devices": [f"{d['class']}: {d['vendor']} {d['device']}" for d in devices],
    }
    if any(d["virtual"] for d in display):
        result["note"] = (
            "The display controllers marked virtual are Microsoft virtual adapters "
            "(WSL/Hyper-V), not the real graphics card."
        )
    return result


# ---------- dmidecode -t memory ----------

_DMI_UNITS = {"bytes": 1, "kb": 1024, "mb": 1024**2, "gb": 1024**3, "tb": 1024**4}


def _dmi_size(value: str | None) -> int | None:
    """'8 GB' -> bytes. dmidecode's KB/MB/GB are binary (1024-based)."""
    if not value:
        return None
    m = re.fullmatch(r"\s*(\d+)\s*(bytes|kB|KB|MB|GB|TB)\s*", value)
    return int(m.group(1)) * _DMI_UNITS[m.group(2).lower()] if m else None


def _dmi_clean(value: str | None) -> Any:
    """dmidecode placeholders mean 'no real value'."""
    if value is None or value.strip() in ("", "Unknown", "Not Specified", "Not Provided",
                                          "None", "<OUT OF SPEC>", "To Be Filled By O.E.M."):
        return UNAVAILABLE
    return value.strip()


def _dmi_sections(text: str) -> list[tuple[str, dict[str, str]]]:
    """Split dmidecode output into (title, {key: value}) sections.
    A title is a non-indented line right after a 'Handle ...' line."""
    sections: list[tuple[str, dict[str, str]]] = []
    current: dict[str, str] | None = None
    after_handle = False
    for line in text.splitlines():
        if line.startswith("Handle "):
            after_handle, current = True, None
            continue
        if after_handle and line.strip() and not line[0].isspace():
            current = {}
            sections.append((line.strip(), current))
            after_handle = False
            continue
        if current is not None and line[:1] == "\t" and line[1:2] != "\t":
            key, sep, value = line.strip().partition(":")
            if sep:
                current[key.strip()] = value.strip()
    return sections


def parse_dmidecode_memory(text: str) -> dict[str, Any]:
    """Parse `dmidecode -t memory`: RAM slots, sticks, maximum capacity.

    If dmidecode found nothing (WSL, VMs, no root), returns available: false
    with the reason. Serial numbers are deliberately not included.
    """
    sections = _dmi_sections(text)
    arrays = [f for title, f in sections if title == "Physical Memory Array"]
    sticks = [f for title, f in sections if title == "Memory Device"]

    if not arrays and not sticks:
        if "No SMBIOS nor DMI entry point found" in text:
            why = ("This machine has no DMI/SMBIOS tables, so RAM slot details cannot be "
                   "read. This is normal in WSL and many virtual machines.")
        elif "Permission denied" in text or "Can't read memory" in text:
            why = "dmidecode needs admin (root) rights to read RAM slot details."
        else:
            why = "dmidecode returned no memory information."
        return {"available": False, "note": why}

    modules, empty, unknown = [], 0, 0
    for f in sticks:
        size_text = f.get("Size", "")
        size = _dmi_size(size_text)
        if size_text in ("No Module Installed", "Not Installed") or size == 0:
            empty += 1
            continue
        if size is None:
            unknown += 1
            continue
        modules.append({
            "slot": _dmi_clean(f.get("Locator")),
            "bank": _dmi_clean(f.get("Bank Locator")),
            **_size_fields("size", size),
            "type": _dmi_clean(f.get("Type")),
            "form_factor": _dmi_clean(f.get("Form Factor")),
            "speed": _dmi_clean(f.get("Speed")),
            # Newer dmidecode: "Configured Memory Speed"; older: "Configured Clock Speed".
            "configured_speed": _dmi_clean(f.get("Configured Memory Speed")
                                           or f.get("Configured Clock Speed")),
            "manufacturer": _dmi_clean(f.get("Manufacturer")),
            "part_number": _dmi_clean(f.get("Part Number")),
        })

    max_capacity = sum(s for a in arrays if (s := _dmi_size(a.get("Maximum Capacity")))) or None
    declared_slots = sum(n for a in arrays if (n := _to_int(a.get("Number Of Devices")))) or None
    total_slots = len(sticks) or declared_slots
    installed = sum(m["size_bytes"] for m in modules) if modules else None
    result = {
        "available": True,
        "total_slots": _or_unavailable(total_slots),
        "used_slots": len(modules),
        "empty_slots": empty,
        "slots_with_unknown_state": unknown,
        **_size_fields("installed_total", installed),
        **_size_fields("max_capacity", max_capacity),
        "modules": modules,
        "note": ("max_capacity is what the motherboard firmware (BIOS) reports. "
                 "The maker's official limit can differ."),
    }
    if max_capacity is not None and installed is not None:
        result.update(_size_fields("upgrade_room", max(max_capacity - installed, 0)))
    return result


# ---------- /sys/class/dmi/id ----------

# SMBIOS chassis type numbers (from the SMBIOS spec), most common ones.
CHASSIS_TYPES = {
    3: "Desktop", 4: "Low Profile Desktop", 6: "Mini Tower", 7: "Tower",
    8: "Portable", 9: "Laptop", 10: "Notebook", 11: "Hand Held", 13: "All in One",
    14: "Sub Notebook", 30: "Tablet", 31: "Convertible", 32: "Detachable",
    35: "Mini PC", 36: "Stick PC",
}
DMI_PLACEHOLDERS = {"to be filled by o.e.m.", "default string", "system product name",
                    "system manufacturer", "not applicable", "none", "0", "o.e.m."}


def parse_dmi_id(text: str) -> dict[str, Any]:
    """Parse read_dmi_id lines: "id sys_vendor Dell Inc." (value may have spaces).
    Empty text means /sys/class/dmi/id has none of the files (WSL, many VMs)."""
    raw: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.split(" ", 2)
        if len(parts) >= 2 and parts[0] == "id":
            value = parts[2].strip() if len(parts) == 3 else ""
            if value and value.lower() not in DMI_PLACEHOLDERS:
                raw[parts[1]] = value

    chassis_num = _to_int(raw.get("chassis_type"))
    names = ("sys_vendor", "product_name", "product_version", "product_family",
             "board_vendor", "board_name", "board_version",
             "bios_vendor", "bios_version", "bios_date")
    result: dict[str, Any] = {"available": bool(raw)}
    result.update({n: _or_unavailable(raw.get(n)) for n in names})
    result["chassis_type"] = (CHASSIS_TYPES.get(chassis_num, f"Other (type {chassis_num})")
                              if chassis_num is not None else UNAVAILABLE)
    if not raw:
        result["note"] = ("The kernel exposes no DMI files here. This is normal in WSL and "
                          "many virtual machines.")
    return result


# ---------- normalizer ----------

PARSERS: dict[str, Callable[[str], dict[str, Any]]] = {
    "get_cpu_info": parse_lscpu,
    "get_block_devices": parse_lsblk,
    "get_memory_summary": parse_free,
    "read_meminfo": parse_meminfo,
    "read_cpu_freq": parse_cpu_freq,
    "get_gpu_info": parse_nvidia_smi,
    "get_pci_devices": parse_lspci,
    "get_memory_slots": parse_dmidecode_memory,
    "read_dmi_id": parse_dmi_id,
}


def normalize(result: dict[str, Any]) -> dict[str, Any]:
    """Turn an executor result into {"ok", "tool", "data"} or {"ok", "tool", "error"}.

    Never raises, so the LLM loop always gets a clean answer back.
    """
    tool = result.get("tool", "unknown")
    if not result.get("ok"):
        return {"ok": False, "tool": tool, "error": result.get("error", UNAVAILABLE)}
    parser = PARSERS.get(tool)
    if parser is None:
        return {"ok": False, "tool": tool, "error": "No parser for this tool."}
    try:
        return {"ok": True, "tool": tool, "data": parser(result.get("output", ""))}
    except (ValueError, AttributeError, TypeError) as e:
        return {"ok": False, "tool": tool, "error": f"Could not understand the output: {e}"}
