"""Tests for the safe execution engine (hwassist/executor.py)."""

import subprocess

import pytest

from hwassist import executor
from hwassist.executor import execute_tool


@pytest.fixture
def no_subprocess(monkeypatch):
    """Fail the test if anything tries to run a command."""

    def boom(*a, **k):
        raise AssertionError("subprocess.run must not be called")

    monkeypatch.setattr(executor.subprocess, "run", boom)


@pytest.fixture
def fake_run(monkeypatch):
    """Record subprocess.run calls instead of running anything."""
    calls = []

    def fake(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout="fake output", stderr="")

    monkeypatch.setattr(executor.subprocess, "run", fake)
    return calls


# ---------- valid tools really run ----------

@pytest.mark.parametrize("tool", ["get_cpu_info", "get_block_devices", "get_memory_summary"])
def test_valid_command_tools_run(tool):
    result = execute_tool(tool)
    assert result["ok"], result
    assert result["output"].strip()


def test_meminfo_file_tool_reads_file():
    result = execute_tool("read_meminfo")
    assert result["ok"], result
    assert "MemTotal" in result["output"]


def test_lscpu_output_looks_right():
    assert "Architecture" in execute_tool("get_cpu_info")["output"]


# ---------- unknown / malicious tool names are rejected ----------

@pytest.mark.parametrize(
    "bad_name",
    [
        "dmidecode; rm -rf /",
        "rm",
        "run_command",
        "get_cpu_info; rm -rf /",
        "get_cpu_info && reboot",
        "get_cpu_info | sh",
        "$(reboot)",
        "GET_CPU_INFO",
        " get_cpu_info",
        "",
        None,
        123,
        ["get_cpu_info"],
    ],
)
def test_unknown_tools_rejected(bad_name, no_subprocess):
    result = execute_tool(bad_name)
    assert result["ok"] is False
    assert "Unknown tool" in result["error"]


# ---------- arguments are strictly validated ----------

@pytest.mark.parametrize(
    "device",
    [
        "sda; rm -rf /",
        "sda && reboot",
        "sda | sh",
        "$(reboot)",
        "`reboot`",
        "../etc/shadow",
        "/dev/sda",
        "-o",
        "--help",
        "sda\n",
        "sda ",
        "SDA",
        "a",
        "x" * 50,
        "",
    ],
)
def test_bad_device_values_rejected(device, no_subprocess):
    result = execute_tool("get_block_devices", {"device": device})
    assert result["ok"] is False
    assert "invalid value" in result["error"]


@pytest.mark.parametrize("value", [123, None, ["sda"], {"x": 1}])
def test_non_text_argument_rejected(value, no_subprocess):
    result = execute_tool("get_block_devices", {"device": value})
    assert result["ok"] is False


def test_unexpected_argument_rejected(no_subprocess):
    result = execute_tool("get_cpu_info", {"flags": "-x"})
    assert result["ok"] is False
    assert "Unexpected argument" in result["error"]


def test_non_dict_arguments_rejected(no_subprocess):
    assert execute_tool("get_cpu_info", "rm -rf /")["ok"] is False


# ---------- how commands are run ----------

def test_runs_without_shell_with_timeout(fake_run):
    execute_tool("get_cpu_info")
    argv, kwargs = fake_run[0]
    assert kwargs["shell"] is False
    assert kwargs["timeout"] == 5
    assert isinstance(argv, list)
    assert argv[0].startswith("/")  # full path, not PATH lookup
    assert kwargs["env"]["PATH"] == executor.SAFE_PATH


def test_valid_device_appended_as_dev_path(fake_run):
    result = execute_tool("get_block_devices", {"device": "nvme0n1"})
    assert result["ok"]
    argv, _ = fake_run[0]
    assert argv[-1] == "/dev/nvme0n1"


def test_timeout_returns_error(monkeypatch):
    def slow(argv, **k):
        raise subprocess.TimeoutExpired(argv, 5)

    monkeypatch.setattr(executor.subprocess, "run", slow)
    result = execute_tool("get_cpu_info")
    assert result["ok"] is False
    assert "Timed out" in result["error"]


def test_failed_command_returns_error(monkeypatch):
    monkeypatch.setattr(
        executor.subprocess,
        "run",
        lambda argv, **k: subprocess.CompletedProcess(argv, 1, "", "boom"),
    )
    result = execute_tool("get_cpu_info")
    assert result["ok"] is False
    assert "exit 1" in result["error"]


def test_missing_binary_returns_error(monkeypatch, no_subprocess):
    monkeypatch.setattr(executor.shutil, "which", lambda *a, **k: None)
    result = execute_tool("get_cpu_info")
    assert result["ok"] is False
    assert "not installed" in result["error"]


def test_huge_output_is_capped(monkeypatch):
    monkeypatch.setattr(
        executor.subprocess,
        "run",
        lambda argv, **k: subprocess.CompletedProcess(argv, 0, "x" * 10**6, ""),
    )
    assert len(execute_tool("get_cpu_info")["output"]) == executor.MAX_OUTPUT_CHARS


# ---------- sysfs CPU speed tool ----------

@pytest.fixture
def fake_sysfs(tmp_path, monkeypatch):
    """Point read_cpu_freq at a fake cpufreq folder instead of /sys."""
    real = executor.ALLOWED_TOOLS["read_cpu_freq"]
    fake = executor.ToolSpec(
        description=real.description,
        sysfs_glob=str(tmp_path / "policy*"),
        sysfs_dir_pattern=real.sysfs_dir_pattern,
        sysfs_files=real.sysfs_files,
    )
    monkeypatch.setitem(executor.ALLOWED_TOOLS, "read_cpu_freq", fake)
    return tmp_path


def test_cpu_freq_reads_only_listed_files(fake_sysfs, no_subprocess):
    p0 = fake_sysfs / "policy0"
    p0.mkdir()
    (p0 / "cpuinfo_max_freq").write_text("4100000\n")
    (p0 / "scaling_cur_freq").write_text("2400000\n")
    (p0 / "secret_file").write_text("do not read")
    out = execute_tool("read_cpu_freq")["output"]
    assert "policy0 cpuinfo_max_freq 4100000" in out
    assert "policy0 scaling_cur_freq 2400000" in out
    assert "secret" not in out  # only allow-listed file names
    assert "base_frequency" not in out  # missing file is skipped


def test_cpu_freq_skips_unexpected_folder_names(fake_sysfs):
    bad = fake_sysfs / "policy0evil"
    bad.mkdir()
    (bad / "cpuinfo_max_freq").write_text("1")
    assert execute_tool("read_cpu_freq")["output"] == ""


def test_cpu_freq_no_folders_gives_empty_ok(fake_sysfs):
    result = execute_tool("read_cpu_freq")
    assert result == {"ok": True, "tool": "read_cpu_freq", "output": ""}


def test_cpu_freq_rejects_arguments(no_subprocess):
    assert execute_tool("read_cpu_freq", {"path": "/etc/shadow"})["ok"] is False


def test_real_device_query_works():
    # sda exists in WSL2 (virtual disk). Skip on machines without it.
    import os

    if not os.path.exists("/dev/sda"):
        pytest.skip("no /dev/sda here")
    result = execute_tool("get_block_devices", {"device": "sda"})
    assert result["ok"], result
    assert '"name": "sda"' in result["output"]
