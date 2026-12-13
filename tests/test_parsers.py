"""Tests for the parsers and normalizer (hwassist/parsers.py)."""

import json
import sys
from pathlib import Path

import pytest

from hwassist.executor import execute_tool
from hwassist.parsers import (
    UNAVAILABLE,
    format_bytes,
    normalize,
    parse_cpu_freq,
    parse_free,
    parse_lsblk,
    parse_lscpu,
    parse_meminfo,
)

SAMPLES = Path(__file__).parent / "samples"


def sample(name: str) -> str:
    return (SAMPLES / name).read_text(encoding="utf-8")


def walk(value):
    """Yield every value inside nested dicts/lists."""
    if isinstance(value, dict):
        for v in value.values():
            yield from walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk(v)
    else:
        yield value


# ---------- format_bytes ----------

@pytest.mark.parametrize(
    "n, expected",
    [(0, "0 B"), (512, "512 B"), (1024, "1.00 KiB"), (1073741824, "1.00 GiB"),
     (1099511627776, "1.00 TiB"), (None, UNAVAILABLE), (-1, UNAVAILABLE),
     ("5", UNAVAILABLE), (True, UNAVAILABLE)],
)
def test_format_bytes(n, expected):
    assert format_bytes(n) == expected


# ---------- lscpu ----------

def test_lscpu_wsl_sample():
    cpu = parse_lscpu(sample("lscpu_wsl.txt"))
    assert cpu["model_name"] == "Intel(R) Core(TM) i5-9300H CPU @ 2.40GHz"
    assert cpu["vendor"] == "GenuineIntel"
    assert cpu["logical_cpus"] == 8
    assert cpu["physical_cores"] == 4
    assert cpu["threads_per_core"] == 2
    assert cpu["l3_cache"] == "8 MiB (1 instance)"
    assert cpu["virtualized"] is True
    assert cpu["hypervisor"] == "Microsoft"
    # WSL hides clock speeds: must say unavailable, not guess.
    assert cpu["max_mhz"] == UNAVAILABLE
    assert cpu["min_mhz"] == UNAVAILABLE


def test_lscpu_baremetal_sample_new_format():
    cpu = parse_lscpu(sample("lscpu_baremetal.txt"))
    assert cpu["model_name"].startswith("Intel(R) Core(TM) i7-10750H")
    assert cpu["logical_cpus"] == 12
    assert cpu["physical_cores"] == 6
    assert cpu["max_mhz"] == 5000
    assert cpu["min_mhz"] == 800
    assert cpu["l2_cache"] == "1.5 MiB (6 instances)"
    assert cpu["virtualized"] is False
    assert cpu["hypervisor"] == UNAVAILABLE


def test_lscpu_missing_fields_are_unavailable():
    cpu = parse_lscpu("Architecture: x86_64\n")
    assert cpu["architecture"] == "x86_64"
    for key in ("model_name", "logical_cpus", "physical_cores", "l3_cache"):
        assert cpu[key] == UNAVAILABLE


def test_lscpu_garbage_rejected():
    with pytest.raises(ValueError):
        parse_lscpu("hello world")


# ---------- lsblk ----------

def test_lsblk_wsl_sample():
    data = parse_lsblk(sample("lsblk_wsl.json"))
    assert data["device_count"] == 4
    sda = data["devices"][0]
    assert sda["name"] == "sda"
    assert sda["size_bytes"] == 758038528
    assert sda["mountpoint"] == "not mounted"
    assert sda["kind"] == "Virtual disk"  # not "HDD", even though rota is true
    assert sda["transport"] == UNAVAILABLE
    assert data["devices"][2]["mountpoint"] == "[SWAP]"
    assert data["devices"][3]["size"] == "1.00 TiB"


def test_lsblk_old_format_strings_and_children():
    data = parse_lsblk(sample("lsblk_baremetal_old.json"))
    nvme, hdd = data["devices"]
    assert nvme["size_bytes"] == 512110190592
    assert nvme["kind"] == "SSD"
    assert nvme["transport"] == "nvme"
    assert [c["mountpoint"] for c in nvme["children"]] == ["/boot/efi", "/"]
    assert hdd["kind"] == "HDD"
    assert hdd["children"][0]["model"] == UNAVAILABLE


def test_lsblk_newer_mountpoints_list():
    text = json.dumps({"blockdevices": [
        {"name": "sda", "size": 1, "type": "disk", "mountpoints": [None, "/home"], "rota": False}
    ]})
    assert parse_lsblk(text)["devices"][0]["mountpoint"] == "/home"


@pytest.mark.parametrize("bad", ["", "not json", "[]", '{"other": []}'])
def test_lsblk_garbage_rejected(bad):
    with pytest.raises(ValueError):
        parse_lsblk(bad)


# ---------- free ----------

def test_free_wsl_sample():
    data = parse_free(sample("free_wsl.txt"))
    mem = data["memory"]
    assert mem["total_bytes"] == 3051745280
    assert mem["available_bytes"] == 2545057792
    assert mem["buff_cache_bytes"] == 564248576
    assert mem["total"] == "2.84 GiB"
    assert data["swap"]["total_bytes"] == 1073741824
    assert data["swap"]["used_bytes"] == 0


def test_free_old_format():
    data = parse_free(sample("free_old.txt"))
    mem = data["memory"]
    assert mem["total_bytes"] == 8254115840
    assert mem["buff_cache_bytes"] == 301948928 + 3012067328  # buffers + cached
    assert mem["available_bytes"] == UNAVAILABLE  # old free has no column
    assert mem["available"] == UNAVAILABLE
    assert data["swap"]["free_bytes"] == 2147479552


def test_free_without_swap_line():
    data = parse_free("  total used free\nMem: 100 40 60\n")
    assert data["memory"]["free_bytes"] == 60
    assert data["swap"]["total"] == UNAVAILABLE


@pytest.mark.parametrize("bad", ["", "total used\n", "nonsense"])
def test_free_garbage_rejected(bad):
    with pytest.raises(ValueError):
        parse_free(bad)


# ---------- /proc/meminfo ----------

def test_meminfo_wsl_sample():
    data = parse_meminfo(sample("meminfo_wsl.txt"))
    assert data["total_bytes"] == 2980220 * 1024
    assert data["available_bytes"] == 2484820 * 1024
    assert data["swap_total_bytes"] == 1048576 * 1024
    assert data["total"] == "2.84 GiB"


def test_meminfo_partial_missing_fields():
    data = parse_meminfo(sample("meminfo_partial.txt"))
    assert data["total_bytes"] == 8060660 * 1024
    assert data["available"] == UNAVAILABLE
    assert data["swap_total_bytes"] == UNAVAILABLE


def test_meminfo_garbage_rejected():
    with pytest.raises(ValueError):
        parse_meminfo("Buffers: 1 kB\n")


# ---------- sysfs cpufreq ----------

def test_cpu_freq_intel_hybrid_sample():
    data = parse_cpu_freq(sample("cpufreq_intel_hybrid.txt"))
    assert data["available"] is True
    assert data["policy_count"] == 3
    assert data["max_mhz"] == 4700  # turbo ceiling, highest core type
    assert data["min_mhz"] == 400
    assert data["base_mhz"] == 2100
    assert data["current_mhz_average"] == round((1200 + 2000 + 900) / 3)
    assert data["cores_have_different_max"] is True
    assert "note" not in data


def test_cpu_freq_amd_partial_sample():
    data = parse_cpu_freq(sample("cpufreq_amd_partial.txt"))
    assert data["max_mhz"] == 4463
    assert data["min_mhz"] == 1400
    assert data["base_mhz"] == UNAVAILABLE  # no base_frequency on AMD
    assert data["current_mhz_average"] == UNAVAILABLE  # e.g. not readable
    assert data["cores_have_different_max"] is False


def test_cpu_freq_empty_means_unavailable_with_note():
    data = parse_cpu_freq("")
    assert data["available"] is False
    assert data["max_mhz"] == UNAVAILABLE
    assert "WSL" in data["note"]


def test_cpu_freq_ignores_junk_lines():
    data = parse_cpu_freq("policy0 cpuinfo_max_freq abc\nhello\npolicy0 cpuinfo_min_freq 0\n")
    assert data["available"] is False


# ---------- normalize ----------

def test_normalize_success():
    out = normalize({"ok": True, "tool": "get_memory_summary", "output": sample("free_wsl.txt")})
    assert out["ok"] is True
    assert out["data"]["memory"]["total_bytes"] == 3051745280
    json.dumps(out)  # must be JSON-ready


def test_normalize_passes_errors_through():
    out = normalize({"ok": False, "tool": "x", "error": "Unknown tool. Request rejected."})
    assert out == {"ok": False, "tool": "x", "error": "Unknown tool. Request rejected."}


def test_normalize_bad_output_does_not_raise():
    out = normalize({"ok": True, "tool": "get_block_devices", "output": "garbage"})
    assert out["ok"] is False
    assert "Could not understand" in out["error"]


def test_normalize_unknown_tool():
    assert normalize({"ok": True, "tool": "nope", "output": ""})["ok"] is False


def test_no_none_values_in_output():
    """Missing data must say UNAVAILABLE, never null."""
    for name, parser in [("lscpu_wsl.txt", parse_lscpu), ("lsblk_wsl.json", parse_lsblk),
                         ("free_old.txt", parse_free), ("meminfo_partial.txt", parse_meminfo),
                         ("cpufreq_amd_partial.txt", parse_cpu_freq)]:
        assert None not in list(walk(parser(sample(name)))), name


# ---------- live output from this machine ----------

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux")


@linux_only
@pytest.mark.parametrize(
    "tool",
    ["get_cpu_info", "get_block_devices", "get_memory_summary", "read_meminfo", "read_cpu_freq"],
)
def test_live_output_parses(tool):
    out = normalize(execute_tool(tool))
    assert out["ok"], out
    json.dumps(out)
    assert None not in list(walk(out["data"]))


@linux_only
def test_live_free_and_meminfo_agree():
    free = normalize(execute_tool("get_memory_summary"))["data"]["memory"]["total_bytes"]
    meminfo = normalize(execute_tool("read_meminfo"))["data"]["total_bytes"]
    assert free == meminfo
