"""Tests for tool definitions + capability discovery (hwassist/tools.py)."""

import json
import subprocess
import sys

import pytest

from hwassist import executor, tools
from hwassist.executor import ALLOWED_TOOLS, ToolSpec
from hwassist.tools import TOOL_ARGS, ToolRegistry, check_available, tool_schema

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux")


def offered_names(registry):
    return [t["function"]["name"] for t in registry.ollama_tools()]


@pytest.fixture
def no_subprocess(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("subprocess.run must not be called")

    monkeypatch.setattr(executor.subprocess, "run", boom)


# ---------- schemas ----------

def test_every_executor_tool_has_an_argument_model():
    assert set(TOOL_ARGS) == set(ALLOWED_TOOLS)


def test_argument_models_match_executor_args():
    """Pydantic fields and executor ArgSpecs must name the same arguments."""
    for name, model in TOOL_ARGS.items():
        assert set(model.model_fields) == set(ALLOWED_TOOLS[name].args), name


@pytest.mark.parametrize("name", list(ALLOWED_TOOLS))
def test_schema_shape(name):
    schema = tool_schema(name)
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == name
    assert fn["description"]
    assert fn["parameters"]["type"] == "object"
    text = json.dumps(schema)
    assert "anyOf" not in text and "title" not in text  # kept simple for a small model


def test_block_device_schema_is_optional_string_with_pattern():
    params = tool_schema("get_block_devices")["function"]["parameters"]
    device = params["properties"]["device"]
    assert device["type"] == "string"
    assert device["pattern"] == f"^{executor.DEVICE_PATTERN}$"
    assert "sda" in device["description"]
    assert params["required"] == []


def test_no_arg_tool_schema_is_empty():
    params = tool_schema("get_cpu_info")["function"]["parameters"]
    assert params == {"type": "object", "properties": {}, "required": []}


# ---------- capability discovery ----------

def test_missing_program_is_not_offered(monkeypatch):
    real_which = tools.shutil.which
    monkeypatch.setattr(
        tools.shutil, "which",
        lambda cmd, path=None: None if cmd == "lscpu" else real_which(cmd, path=path),
    )
    registry = ToolRegistry.discover()
    assert "get_cpu_info" not in offered_names(registry)
    assert "not installed" in registry.unavailable["get_cpu_info"]


def test_unreadable_file_is_not_offered(monkeypatch, tmp_path):
    monkeypatch.setitem(
        ALLOWED_TOOLS, "read_meminfo",
        ToolSpec(description="x", path=str(tmp_path / "does_not_exist")),
    )
    registry = ToolRegistry.discover()
    assert "read_meminfo" not in offered_names(registry)
    assert "not readable" in registry.unavailable["read_meminfo"]


def test_missing_sysfs_folder_is_not_offered(monkeypatch, tmp_path):
    monkeypatch.setitem(
        ALLOWED_TOOLS, "read_cpu_freq",
        ToolSpec(description="x", sysfs_glob=str(tmp_path / "policy*"),
                 sysfs_dir_pattern=r"policy\d+", sysfs_files=("cpuinfo_max_freq",)),
    )
    assert "read_cpu_freq" not in offered_names(ToolRegistry.discover())
    (tmp_path / "policy0").mkdir()
    assert "read_cpu_freq" in offered_names(ToolRegistry.discover())


def test_tool_with_nothing_to_run_is_not_offered():
    assert check_available(ToolSpec(description="empty")) is not None


def test_nothing_installed_offers_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(tools.shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(tools.os, "access", lambda *a, **k: False)
    monkeypatch.setattr(tools.glob, "glob", lambda *a, **k: [])
    registry = ToolRegistry.discover()
    assert registry.ollama_tools() == []
    assert set(registry.unavailable) == set(ALLOWED_TOOLS)
    assert "none" in registry.summary()


# ---------- the registry refuses what it doesn't offer ----------

def test_unavailable_tool_cannot_be_run(monkeypatch, no_subprocess):
    monkeypatch.setattr(tools.shutil, "which", lambda *a, **k: None)
    registry = ToolRegistry.discover()
    result = registry.run("get_cpu_info")
    assert result["ok"] is False
    assert "Not available on this machine" in result["error"]


@pytest.mark.parametrize("bad", ["rm", "dmidecode; rm -rf /", None, 5, ["get_cpu_info"]])
def test_unknown_tool_rejected(bad, no_subprocess):
    result = ToolRegistry.discover().run(bad)
    assert result["ok"] is False
    assert "Unknown tool" in result["error"]


# ---------- argument validation through Pydantic ----------

@pytest.mark.parametrize(
    "args",
    [
        {"device": "sda; rm -rf /"},
        {"device": "/dev/sda"},
        {"device": "sda\n"},
        {"device": 5},
        {"device": ["sda"]},
        {"device": "sda", "extra": "x"},
        {"path": "/etc/shadow"},
    ],
)
def test_bad_block_device_args_rejected(args, no_subprocess):
    result = ToolRegistry.discover().run("get_block_devices", args)
    assert result["ok"] is False
    assert "Invalid arguments" in result["error"]


def test_no_arg_tool_rejects_extra_args(no_subprocess):
    result = ToolRegistry.discover().run("get_cpu_info", {"flags": "-x"})
    assert result["ok"] is False
    assert "Invalid arguments" in result["error"]


def test_non_dict_args_rejected(no_subprocess):
    assert ToolRegistry.discover().run("get_cpu_info", "rm -rf /")["ok"] is False


def test_valid_device_reaches_executor(monkeypatch):
    calls = []

    def fake(argv, **k):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, '{"blockdevices": []}', "")

    monkeypatch.setattr(executor.subprocess, "run", fake)
    result = ToolRegistry.discover().run("get_block_devices", {"device": "nvme0n1"})
    assert result == {"ok": True, "tool": "get_block_devices",
                      "data": {"device_count": 0, "devices": []}}
    assert calls[0][-1] == "/dev/nvme0n1"


def test_device_none_means_all_disks(monkeypatch):
    calls = []

    def fake(argv, **k):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, '{"blockdevices": []}', "")

    monkeypatch.setattr(executor.subprocess, "run", fake)
    ToolRegistry.discover().run("get_block_devices", {"device": None})
    assert not calls[0][-1].startswith("/dev/")


# ---------- live, on this machine ----------

@linux_only
def test_live_registry_runs_every_offered_tool():
    registry = ToolRegistry.discover()
    assert "get_cpu_info" in offered_names(registry)
    for name in offered_names(registry):
        result = registry.run(name)
        assert result["ok"], result
        json.dumps(result)


@linux_only
def test_live_wsl_does_not_offer_cpu_freq():
    import glob

    if glob.glob("/sys/devices/system/cpu/cpufreq/policy*"):
        pytest.skip("this machine has cpufreq files")
    registry = ToolRegistry.discover()
    assert "read_cpu_freq" not in offered_names(registry)
    assert "WSL" in registry.unavailable["read_cpu_freq"]
