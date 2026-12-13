"""Phase 7: privileged data + fallbacks.

GPU (nvidia-smi), PCI devices (lspci), RAM slots (sudo -n dmidecode) and
computer model/BIOS (/sys/class/dmi/id). Tests use saved samples, so they
pass on any machine; live tests only check what this machine really offers.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hwassist import agent as agent_mod
from hwassist import executor, tools
from hwassist.executor import ALLOWED_TOOLS, ToolSpec, execute_tool
from hwassist.parsers import (
    UNAVAILABLE,
    normalize,
    parse_dmi_id,
    parse_dmidecode_memory,
    parse_lspci,
    parse_nvidia_smi,
)
from hwassist.tools import ToolRegistry, check_available
from tests.test_agent import CANNOT_DETERMINE, FakeRegistry, make_agent, text, tool_call

SAMPLES = Path(__file__).parent / "samples"
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux")
GiB = 1024**3


def sample(name):
    return (SAMPLES / name).read_text(encoding="utf-8")


# ---------- nvidia-smi ----------

def test_nvidia_smi_wsl_sample():
    data = parse_nvidia_smi(sample("nvidia_smi_wsl.txt"))
    assert data["gpu_count"] == 1
    gpu = data["gpus"][0]
    assert gpu["name"] == "NVIDIA GeForce GTX 1050"
    assert gpu["memory_total_bytes"] == 4096 * 1024 * 1024
    assert gpu["memory_total"] == "4.00 GiB"
    assert gpu["driver_version"] == "581.83"


def test_nvidia_smi_two_gpus_with_missing_values():
    data = parse_nvidia_smi(sample("nvidia_smi_two_gpus_na.txt"))
    assert data["gpu_count"] == 2
    tesla = data["gpus"][1]
    assert tesla["temperature_c"] == UNAVAILABLE  # "[N/A]"
    assert tesla["utilization_percent"] == UNAVAILABLE  # "[Not Supported]"
    assert data["gpus"][0]["temperature_c"] == 61


@pytest.mark.parametrize("bad", ["", "NVIDIA-SMI has failed", "a, b"])
def test_nvidia_smi_garbage_rejected(bad):
    result = normalize({"ok": True, "tool": "get_gpu_info", "output": bad})
    assert result["ok"] is False


# ---------- lspci ----------

def test_lspci_wsl_sample_marks_virtual_gpu():
    data = parse_lspci(sample("lspci_wsl.txt"))
    assert data["device_count"] == 4
    assert len(data["display_controllers"]) == 2
    assert all(d["virtual"] for d in data["display_controllers"])
    assert data["display_controllers"][0]["device"] == "Basic Render Driver"
    assert "not the real graphics card" in data["note"]


def test_lspci_laptop_sample_finds_both_gpus():
    data = parse_lspci(sample("lspci_laptop.txt"))
    names = [d["device"] for d in data["display_controllers"]]
    assert names == ["CoffeeLake-H GT2 [UHD Graphics 630]", "GP107M [GeForce GTX 1050 Mobile]"]
    assert not any(d["virtual"] for d in data["display_controllers"])
    assert "note" not in data
    assert "Network controller: Intel Corporation Wireless-AC 9560 [Jefferson Peak]" in data["devices"]
    sub = data["display_controllers"][1]
    assert sub["vendor"] == "NVIDIA Corporation"


def test_lspci_garbage_rejected():
    assert normalize({"ok": True, "tool": "get_pci_devices", "output": "hello\nworld"})["ok"] is False


# ---------- dmidecode ----------

def test_dmidecode_laptop_sample():
    data = parse_dmidecode_memory(sample("dmidecode_laptop.txt"))
    assert data["available"] is True
    assert data["total_slots"] == 2
    assert data["used_slots"] == 1
    assert data["empty_slots"] == 1
    assert data["installed_total_bytes"] == 8 * GiB
    assert data["max_capacity_bytes"] == 32 * GiB
    assert data["upgrade_room_bytes"] == 24 * GiB
    stick = data["modules"][0]
    assert stick["slot"] == "ChannelA-DIMM0"
    assert stick["type"] == "DDR4"
    assert stick["speed"] == "2667 MT/s"
    assert stick["form_factor"] == "SODIMM"
    assert stick["manufacturer"] == "Samsung"
    assert "BIOS" in data["note"]


def test_dmidecode_never_includes_serial_numbers():
    text_out = json.dumps(parse_dmidecode_memory(sample("dmidecode_laptop.txt")))
    assert "12345678" not in text_out and "9876543210" not in text_out


def test_dmidecode_old_format_mb_and_clock_speed():
    data = parse_dmidecode_memory(sample("dmidecode_old_desktop.txt"))
    assert (data["total_slots"], data["used_slots"], data["empty_slots"]) == (4, 2, 2)
    assert data["installed_total"] == "8.00 GiB"
    assert data["max_capacity"] == "16.00 GiB"
    assert data["modules"][0]["configured_speed"] == "1333 MHz"


@pytest.mark.parametrize("name, reason", [
    ("dmidecode_wsl_nosmbios.txt", "no DMI/SMBIOS tables"),
    ("dmidecode_wsl_noroot.txt", "admin (root) rights"),
])
def test_dmidecode_nothing_found_is_honest(name, reason):
    data = parse_dmidecode_memory(sample(name))
    assert data["available"] is False
    assert reason in data["note"]
    assert "total_slots" not in data  # no numbers to guess from


# ---------- /sys/class/dmi/id ----------

def test_dmi_id_laptop_sample():
    data = parse_dmi_id(sample("dmi_id_laptop.txt"))
    assert data["available"] is True
    assert data["sys_vendor"] == "Acer"
    assert data["product_name"] == "Aspire A715-72G"
    assert data["bios_version"] == "V1.10"
    assert data["chassis_type"] == "Notebook"


def test_dmi_id_placeholders_and_empty():
    data = parse_dmi_id("id sys_vendor To Be Filled By O.E.M.\nid product_name \nid chassis_type 99")
    assert data["sys_vendor"] == UNAVAILABLE
    assert data["product_name"] == UNAVAILABLE
    assert data["chassis_type"] == "Other (type 99)"


def test_dmi_id_missing_in_wsl():
    data = parse_dmi_id("")
    assert data["available"] is False
    assert "WSL" in data["note"]


def test_dmi_id_reader_skips_private_files():
    files = ALLOWED_TOOLS["read_dmi_id"].sysfs_files
    for private in ("product_serial", "board_serial", "chassis_serial", "product_uuid"):
        assert private not in files


def test_dmi_id_reader_reads_fixed_files(monkeypatch, tmp_path):
    folder = tmp_path / "id"
    folder.mkdir()
    (folder / "sys_vendor").write_text("Acer\n")
    (folder / "product_serial").write_text("SECRET\n")
    monkeypatch.setitem(ALLOWED_TOOLS, "read_dmi_id", ToolSpec(
        description="x", sysfs_glob=str(folder), sysfs_dir_pattern="id",
        sysfs_files=ALLOWED_TOOLS["read_dmi_id"].sysfs_files))
    result = execute_tool("read_dmi_id")
    assert result["output"] == "id sys_vendor Acer"
    assert normalize(result)["data"]["sys_vendor"] == "Acer"


# ---------- privileged execution: sudo -n, fixed argv ----------

@pytest.fixture
def fake_paths(monkeypatch):
    """Pretend sudo, dmidecode and nvidia-smi are installed."""
    found = {"sudo": "/usr/bin/sudo", "dmidecode": "/usr/sbin/dmidecode",
             "nvidia-smi": "/usr/lib/wsl/lib/nvidia-smi", "lspci": "/usr/bin/lspci"}
    paths_seen = []

    def which(cmd, path=None):
        paths_seen.append(path)
        return found.get(cmd)

    monkeypatch.setattr(executor.shutil, "which", which)
    return paths_seen


def test_dmidecode_runs_through_sudo_n_with_fixed_args(monkeypatch, fake_paths):
    calls = []

    def fake(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, sample("dmidecode_laptop.txt"), "")

    monkeypatch.setattr(executor.subprocess, "run", fake)
    result = normalize(execute_tool("get_memory_slots"))
    argv, kwargs = calls[0]
    assert argv == ["/usr/bin/sudo", "-n", "/usr/sbin/dmidecode", "-t", "memory"]
    assert kwargs["shell"] is False
    assert kwargs["stdin"] == subprocess.DEVNULL  # can never wait for a password
    assert result["data"]["used_slots"] == 1


@pytest.mark.parametrize("args", [{"type": "17"}, {"t": "bios"}, {"device": "sda"}])
def test_dmidecode_takes_no_arguments(args, monkeypatch):
    monkeypatch.setattr(executor.subprocess, "run",
                        lambda *a, **k: pytest.fail("must not run"))
    assert execute_tool("get_memory_slots", args)["ok"] is False


def test_sudo_password_required_is_reported(monkeypatch, fake_paths):
    monkeypatch.setattr(executor.subprocess, "run", lambda argv, **k: subprocess.CompletedProcess(
        argv, 1, "", "sudo: a password is required"))
    result = execute_tool("get_memory_slots")
    assert result["ok"] is False
    assert "password is required" in result["error"]


def test_missing_sudo_is_reported(monkeypatch):
    monkeypatch.setattr(executor.shutil, "which",
                        lambda cmd, path=None: "/usr/sbin/dmidecode" if cmd == "dmidecode" else None)
    result = execute_tool("get_memory_slots")
    assert result == {"ok": False, "tool": "get_memory_slots",
                      "error": "Command 'sudo' is not installed."}


def test_sudo_allowed_asks_sudo_list_only(monkeypatch, fake_paths):
    calls = []

    def fake(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "/usr/sbin/dmidecode -t memory\n", "")

    monkeypatch.setattr(executor.subprocess, "run", fake)
    assert executor.sudo_allowed(ALLOWED_TOOLS["get_memory_slots"]) is True
    assert calls == [["/usr/bin/sudo", "-n", "-l", "/usr/sbin/dmidecode", "-t", "memory"]]


def test_sudo_not_allowed(monkeypatch, fake_paths):
    monkeypatch.setattr(executor.subprocess, "run", lambda argv, **k: subprocess.CompletedProcess(
        argv, 1, "", "sudo: interactive authentication is required"))
    assert executor.sudo_allowed(ALLOWED_TOOLS["get_memory_slots"]) is False


def test_nvidia_smi_found_only_in_fixed_folders(fake_paths, monkeypatch):
    monkeypatch.setattr(executor.subprocess, "run",
                        lambda argv, **k: subprocess.CompletedProcess(argv, 0, "x", ""))
    execute_tool("get_gpu_info")
    assert fake_paths[-1] == executor.SAFE_PATH + ":/usr/lib/wsl/lib"


# ---------- discovery ----------

def test_memory_slots_not_offered_without_dmi_tables(monkeypatch, fake_paths, tmp_path):
    spec = ToolSpec(description="x", argv=("dmidecode", "-t", "memory"), sudo=True,
                    requires_path=str(tmp_path / "missing"))
    assert "no DMI/SMBIOS" in check_available(spec)


def test_memory_slots_not_offered_without_sudoers_rule(monkeypatch, fake_paths, tmp_path):
    spec = ToolSpec(description="x", argv=("dmidecode", "-t", "memory"), sudo=True,
                    requires_path=str(tmp_path))
    monkeypatch.setattr(executor, "sudo_allowed", lambda s: False)
    reason = check_available(spec)
    assert "sudoers" in reason and "/usr/sbin/dmidecode -t memory" in reason


def test_memory_slots_offered_with_tables_and_rule(monkeypatch, fake_paths, tmp_path):
    spec = ToolSpec(description="x", argv=("dmidecode", "-t", "memory"), sudo=True,
                    requires_path=str(tmp_path))
    monkeypatch.setattr(executor, "sudo_allowed", lambda s: True)
    assert check_available(spec) is None


# ---------- agent ----------

@pytest.mark.parametrize("question", [
    "How many RAM slots do I have?",
    "Can I upgrade my RAM?",
    "What is the maximum memory my laptop supports?",
    "How many DIMMs are installed?",
    "Can I add more RAM?",
    "What speed are my RAM sticks?",
])
def test_ram_slot_question_answered_honestly_without_tool(question):
    reg = FakeRegistry(unavailable={"get_memory_slots": "no DMI tables (WSL)"})
    agent, client, reg = make_agent(registry=reg)
    reply = agent.ask(question)
    assert reply.answer.startswith(CANNOT_DETERMINE)
    assert "no DMI tables (WSL)" in reply.answer
    assert client.requests == [] and reg.runs == []


@pytest.mark.parametrize("question", [
    "How much RAM do I have?",
    "How much memory is free?",
    "What is the max GPU memory?",
    "Do I have a free M.2 slot?",
])
def test_non_slot_questions_are_not_caught(question):
    assert agent_mod.ram_slot_question(question) is False


def test_ram_slot_question_goes_to_model_when_tool_works():
    reg = FakeRegistry()
    reg.available["get_memory_slots"] = tools.tool_schema("get_memory_slots")
    agent, client, reg = make_agent(tool_call("get_memory_slots"), text("2 slots"), registry=reg)
    assert agent.ask("How many RAM slots do I have?").answer == "2 slots"
    assert reg.runs == [("get_memory_slots", {})]


def test_gpu_questions_reach_the_model_once_gpu_tool_is_offered():
    reg = FakeRegistry()
    reg.available["get_gpu_info"] = tools.tool_schema("get_gpu_info")
    agent, client, _ = make_agent(text("GTX 1050"), registry=reg)
    assert agent.ask("What GPU do I have?").answer == "GTX 1050"
    assert agent_mod.uncovered_topic("How much GPU memory do I have?", reg) is None
    prompt = agent_mod.build_system_prompt(reg)
    assert "NVIDIA GPU" in prompt
    assert "(for example GPU" not in prompt  # no longer listed as uncovered


def test_motherboard_covered_only_when_dmi_tool_offered():
    reg = FakeRegistry()
    assert agent_mod.uncovered_topic("What is my BIOS version?", reg) == "motherboard"
    reg.available["read_dmi_id"] = tools.tool_schema("read_dmi_id")
    assert agent_mod.uncovered_topic("What is my BIOS version?", reg) is None


class VirtualGpuRegistry(FakeRegistry):
    def __init__(self):
        super().__init__()
        self.available["get_gpu_info"] = tools.tool_schema("get_gpu_info")

    def run(self, name, args=None):
        self.runs.append((name, args))
        return {"ok": True, "tool": name, "data": {"virtualized": True, "hypervisor": "Microsoft"}}


def test_wsl_gpu_result_says_real_card_not_vm():
    agent, client, _ = make_agent(tool_call("get_gpu_info"), tool_call("get_memory_summary"),
                                  text("ok"), registry=VirtualGpuRegistry())
    agent.ask("gpu?")
    # requests share one messages list, so look the tool messages up by name
    notes = {m["tool_name"]: json.loads(m["content"])["note"]
             for m in client.requests[-1]["messages"]
             if isinstance(m, dict) and m.get("role") == "tool"}
    gpu_note, ram_note = notes["get_gpu_info"], notes["get_memory_summary"]
    assert gpu_note == agent_mod.GPU_WSL_NOTE
    assert ram_note == agent_mod.vm_note("get_memory_summary")
    assert "RAM data" in ram_note and "GPU" not in ram_note
    assert "NOT from the virtual machine" in gpu_note
    system = client.requests[0]["messages"][0]["content"]
    assert "exception" in system and "only the non-GPU part" in system


@pytest.mark.parametrize("tool, label", [
    ("get_cpu_info", "This CPU data"), ("read_meminfo", "This RAM data"),
    ("get_block_devices", "This disk data"), ("unknown_tool", "This hardware data"),
])
def test_vm_note_names_the_tool_topic(tool, label):
    note = agent_mod.vm_note(tool)
    assert note.startswith(label)
    assert "WSL virtual disks" in note  # disk-type sentence kept for every tool


def test_every_tool_except_gpu_has_a_vm_label():
    assert set(agent_mod.VM_NOTE_LABELS) | set(agent_mod.VM_NOTE_OVERRIDES) == set(ALLOWED_TOOLS)


# ---------- live, on this machine ----------

@linux_only
def test_live_phase7_tools_are_honest():
    registry = ToolRegistry.discover()
    for name in ("get_gpu_info", "get_pci_devices", "get_memory_slots", "read_dmi_id"):
        assert name in registry.available or registry.unavailable[name]
    if "get_gpu_info" in registry.available:
        data = registry.run("get_gpu_info")["data"]
        assert data["gpu_count"] >= 1
    if agent_mod.is_wsl():
        assert "get_memory_slots" not in registry.available
        assert "read_dmi_id" not in registry.available
