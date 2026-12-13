"""Phase 8: missing-tool tests.

What happens when hardware programs are missing, break, hang, or print
nonsense? The assistant must never crash and never invent an answer: it
should say what is missing and why.
"""

import subprocess

import pytest

from hwassist import cli, executor, tools
from hwassist.agent import CANNOT_DETERMINE, Agent
from hwassist.executor import ALLOWED_TOOLS
from hwassist.memory import SessionMemory
from hwassist.tools import ToolRegistry, tool_schema
from tests.test_agent import FakeClient, text, tool_call


@pytest.fixture
def nothing_installed(monkeypatch):
    """A machine where no program is installed and no kernel file is readable.
    Nothing may run."""
    monkeypatch.setattr(tools.shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(tools.os, "access", lambda *a, **k: False)
    monkeypatch.setattr(tools.glob, "glob", lambda *a, **k: [])

    def boom(*a, **k):
        raise AssertionError("nothing should run")

    monkeypatch.setattr(executor.subprocess, "run", boom)


def tool_messages(client, request_index=1):
    return [m for m in client.requests[request_index]["messages"]
            if isinstance(m, dict) and m.get("role") == "tool"]


# ---------- a machine with nothing installed ----------

def test_nothing_installed_agent_still_starts(nothing_installed):
    registry = ToolRegistry.discover()
    agent = Agent(registry, client=FakeClient(), model="m")
    assert registry.ollama_tools() == []
    assert "Tools NOT available" in agent.system_prompt
    for name in ALLOWED_TOOLS:
        assert f"- {name}:" in agent.system_prompt  # each one listed with its reason
    assert "The tools ONLY cover: nothing" in agent.system_prompt


def test_nothing_installed_model_gets_no_tools_and_refusals(nothing_installed):
    client = FakeClient(tool_call("get_cpu_info"), text(CANNOT_DETERMINE))
    agent = Agent(ToolRegistry.discover(), client=client, model="m")
    reply = agent.ask("How many CPU cores do I have?")
    assert client.requests[0]["tools"] == []
    result = reply.tool_calls[0].result
    assert result["ok"] is False
    assert "Not available on this machine" in result["error"]
    assert "lscpu" in result["error"]  # the real reason, so the user can fix it
    assert "lscpu" in tool_messages(client)[0]["content"]  # ...and the model sees it


@pytest.mark.parametrize("question", [
    "What GPU do I have?",
    "What is my BIOS version?",
    "How many RAM slots do I have?",
    "Can I upgrade my RAM?",
])
def test_nothing_installed_gated_questions_need_no_model(question, nothing_installed):
    client = FakeClient()  # no scripted replies: the model must not be asked
    agent = Agent(ToolRegistry.discover(), client=client, model="m")
    reply = agent.ask(question)
    assert reply.answer.startswith(CANNOT_DETERMINE)
    assert client.requests == []


def test_nothing_installed_tools_command_explains(nothing_installed, capsys):
    memory = SessionMemory()
    agent = Agent(ToolRegistry.discover(), client=FakeClient(), model="m", memory=memory)
    cli.handle_command("/tools", agent, memory)
    out = capsys.readouterr().out
    assert "Tools available: none" in out
    assert "not offered: get_cpu_info (Program 'lscpu' is not installed.)" in out


# ---------- a tool that breaks after startup ----------

def single_tool_agent(*replies, tool="get_cpu_info"):
    registry = ToolRegistry({tool: tool_schema(tool)}, {})
    client = FakeClient(*replies)
    return Agent(registry, client=client, model="m"), client


def test_program_removed_after_startup(monkeypatch):
    agent, client = single_tool_agent(tool_call("get_cpu_info"), text("It failed."))
    monkeypatch.setattr(executor.shutil, "which", lambda *a, **k: None)  # uninstalled
    reply = agent.ask("How many cores?")
    assert reply.answer == "It failed."
    assert "Command 'lscpu' is not installed" in reply.tool_calls[0].result["error"]
    assert "not installed" in tool_messages(client)[0]["content"]


def fake_run(monkeypatch, behaviour):
    monkeypatch.setattr(executor, "find_binary", lambda spec: f"/usr/bin/{spec.argv[0]}")
    monkeypatch.setattr(executor.subprocess, "run", behaviour)


def test_hanging_program_times_out(monkeypatch):
    def hang(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    agent, client = single_tool_agent(tool_call("get_cpu_info"), text("Timed out."))
    fake_run(monkeypatch, hang)
    reply = agent.ask("cores?")
    assert "Timed out after 5 seconds" in reply.tool_calls[0].result["error"]
    assert "Timed out" in tool_messages(client)[0]["content"]


def test_failing_program_reports_its_error(monkeypatch):
    def fail(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="lscpu: permission denied")

    agent, _ = single_tool_agent(tool_call("get_cpu_info"), text("It failed."))
    fake_run(monkeypatch, fail)
    reply = agent.ask("cores?")
    error = reply.tool_calls[0].result["error"]
    assert "exit 1" in error and "permission denied" in error


@pytest.mark.parametrize("tool", ["get_cpu_info", "get_memory_summary", "get_block_devices",
                                  "get_gpu_info", "get_pci_devices", "get_memory_slots"])
@pytest.mark.parametrize("garbage", ["", "garbage", "{not json", "\x00\x01\x02", "Error: 42\n" * 50])
def test_nonsense_output_never_crashes(tool, garbage, monkeypatch):
    """Whatever a program prints, the registry returns a dict and never raises."""
    fake_run(monkeypatch, lambda argv, **k: subprocess.CompletedProcess(argv, 0, garbage, ""))
    monkeypatch.setattr(executor, "find_sudo", lambda: "/usr/bin/sudo")
    result = ToolRegistry({tool: tool_schema(tool)}, {}).run(tool)
    assert isinstance(result, dict) and isinstance(result["ok"], bool)
    if result["ok"]:
        assert "None" not in str(result["data"])  # honest "Data unavailable", not None


def test_failed_tool_is_retried_next_question(monkeypatch):
    """A failure is not remembered: once the program works, the next question
    gets real data."""
    outputs = iter([subprocess.TimeoutExpired(["lscpu"], 5), None])

    def flaky(argv, **kwargs):
        problem = next(outputs)
        if problem:
            raise problem
        return subprocess.CompletedProcess(argv, 0, "CPU(s): 4\n", "")

    registry = ToolRegistry({"get_memory_summary": tool_schema("get_memory_summary")}, {})
    fake_run(monkeypatch, flaky)
    memory = SessionMemory()
    agent = Agent(registry, client=FakeClient(tool_call("get_memory_summary"), text("failed"),
                                              tool_call("get_memory_summary"), text("ok")),
                  model="m", memory=memory)
    first = agent.ask("ram?")
    second = agent.ask("ram again?")
    assert first.tool_calls[0].result["ok"] is False
    assert second.tool_calls[0].cached is False  # really ran again
