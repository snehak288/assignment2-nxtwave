"""Tests for the LLM loop (hwassist/agent.py), using a scripted fake model.

The real model is tried separately (by hand, with Ollama running); these tests
check the loop's logic and safety without needing Ollama.
"""

import json

import pytest
from ollama import ChatResponse, Message

from hwassist import agent as agent_mod
from hwassist.agent import CANNOT_DETERMINE, Agent, build_system_prompt
from hwassist.tools import ToolRegistry, tool_schema


def tool_call(name, args=None):
    return ChatResponse(message=Message(role="assistant", content="", tool_calls=[
        Message.ToolCall(function=Message.ToolCall.Function(name=name, arguments=args or {}))
    ]))


def text(content):
    return ChatResponse(message=Message(role="assistant", content=content))


class FakeClient:
    """Returns scripted replies in order and records every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, **kwargs):
        self.requests.append(kwargs)
        return self.replies.pop(0)


class FakeRegistry(ToolRegistry):
    """Real validation logic, fake results: no commands run."""

    # Fixed tool set (Phases 2-3), independent of what this machine has, so
    # e.g. the GPU gate tests mean the same thing with or without nvidia-smi.
    BASE_TOOLS = ("get_cpu_info", "get_block_devices", "get_memory_summary",
                  "read_meminfo", "read_cpu_freq")

    def __init__(self, unavailable=None):
        super().__init__({n: tool_schema(n) for n in self.BASE_TOOLS}, unavailable or {})
        self.runs = []

    def run(self, name, args=None):
        self.runs.append((name, args))
        if name not in self.available:
            return {"ok": False, "tool": str(name), "error": "Unknown tool. Request rejected."}
        return {"ok": True, "tool": name, "data": {"physical_cores": 4, "logical_cpus": 8}}


def make_agent(*replies, registry=None):
    client = FakeClient(*replies)
    reg = registry or FakeRegistry()
    agent = Agent(reg, client=client, model="test-model")
    if hasattr(reg, "runs"):
        reg.runs.clear()  # ignore the startup environment check
    return agent, client, reg


# ---------- the normal loop ----------

def test_tool_then_answer():
    agent, client, reg = make_agent(tool_call("get_cpu_info"), text("You have 4 cores."))
    reply = agent.ask("How many cores?")
    assert reply.answer == "You have 4 cores."
    assert [c.name for c in reply.tool_calls] == ["get_cpu_info"]
    assert reg.runs == [("get_cpu_info", {})]
    # 2nd request must contain the tool result as a "tool" message
    second = client.requests[1]["messages"]
    tool_msgs = [m for m in second if isinstance(m, dict) and m.get("role") == "tool"]
    assert json.loads(tool_msgs[0]["content"])["data"]["physical_cores"] == 4
    assert tool_msgs[0]["tool_name"] == "get_cpu_info"


def test_answer_without_tool():
    agent, _, reg = make_agent(text("Hello! Ask me about your hardware."))
    assert agent.ask("hi").answer.startswith("Hello")
    assert reg.runs == []


def test_multiple_tools_in_one_turn():
    reply = ChatResponse(message=Message(role="assistant", content="", tool_calls=[
        Message.ToolCall(function=Message.ToolCall.Function(name="get_cpu_info", arguments={})),
        Message.ToolCall(function=Message.ToolCall.Function(name="get_memory_summary", arguments={})),
    ]))
    agent, _, reg = make_agent(reply, text("done"))
    agent.ask("cpu and ram?")
    assert [r[0] for r in reg.runs] == ["get_cpu_info", "get_memory_summary"]


def test_request_settings():
    agent, client, _ = make_agent(text("ok"))
    agent.ask("x")
    req = client.requests[0]
    assert req["model"] == "test-model"
    assert req["options"]["num_gpu"] == 0
    assert req["options"]["temperature"] == 0
    names = [t["function"]["name"] for t in req["tools"]]
    assert "get_cpu_info" in names
    assert req["messages"][0]["role"] == "system"
    assert req["messages"][-1] == {"role": "user", "content": "x"}


def test_history_is_included():
    agent, client, _ = make_agent(text("ok"))
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
    agent.ask("now", history=history)
    msgs = client.requests[0]["messages"]
    assert msgs[1:3] == history


# ---------- safety ----------

def test_unknown_tool_from_model_is_refused_and_reported():
    agent, client, reg = make_agent(tool_call("run_shell", {"cmd": "rm -rf /"}),
                                    text("I could not do that."))
    reply = agent.ask("delete everything")
    assert reply.tool_calls[0].result["ok"] is False
    tool_msg = client.requests[1]["messages"][-1]
    assert "Unknown tool" in tool_msg["content"]


def test_real_registry_refuses_bad_args_from_model(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not run")

    agent, _, _ = make_agent(tool_call("get_block_devices", {"device": "sda; rm -rf /"}),
                             text("bad disk name"), registry=ToolRegistry.discover())
    monkeypatch.setattr("hwassist.executor.subprocess.run", boom)  # after startup check
    reply = agent.ask("disk?")
    assert "Invalid arguments" in reply.tool_calls[0].result["error"]


def test_stops_after_max_rounds():
    agent, client, _ = make_agent(*[tool_call("get_cpu_info")] * 10)
    reply = agent.ask("loop forever")
    assert len(client.requests) == agent_mod.MAX_ROUNDS
    assert CANNOT_DETERMINE in reply.answer


def test_empty_answer_becomes_cannot_determine():
    agent, _, _ = make_agent(text("   "))
    assert agent.ask("?").answer == CANNOT_DETERMINE


def test_tool_result_is_capped(monkeypatch):
    class BigRegistry(FakeRegistry):
        def run(self, name, args=None):
            return {"ok": True, "tool": name, "data": "x" * 100_000}

    agent, client, _ = make_agent(tool_call("get_cpu_info"), text("ok"), registry=BigRegistry())
    agent.ask("?")
    assert len(client.requests[1]["messages"][-1]["content"]) == agent_mod.MAX_TOOL_RESULT_CHARS


# ---------- tool call written as text (small-model quirk) ----------

@pytest.mark.parametrize("content", [
    '{"name": "get_cpu_info", "parameters": {}}',
    '```json\n{"name": "get_cpu_info", "arguments": {}}\n```',
])
def test_text_tool_call_is_accepted(content):
    agent, _, reg = make_agent(text(content), text("4 cores"))
    reply = agent.ask("cores?")
    assert reg.runs == [("get_cpu_info", {})]
    assert reply.answer == "4 cores"


@pytest.mark.parametrize("content", [
    '{"name": "rm", "parameters": {}}',  # not an offered tool: treated as plain text
    'Sure, I will call {"name": "get_cpu_info"} now',  # not pure JSON
    '{"cores": 4}',
])
def test_text_that_is_not_a_valid_tool_call_is_the_answer(content):
    agent, _, reg = make_agent(text(content))
    assert agent.ask("?").answer == content
    assert reg.runs == []


# ---------- system prompt ----------

def test_system_prompt_rules():
    prompt = build_system_prompt(FakeRegistry())
    assert CANNOT_DETERMINE in prompt
    assert "Data unavailable" in prompt
    assert "virtual machine" in prompt
    assert "NOT available" not in prompt


def test_system_prompt_lists_covered_topics_of_offered_tools_only():
    reg = FakeRegistry()
    reg.available.pop("read_cpu_freq", None)
    prompt = build_system_prompt(reg)
    assert "CPU model, cores and threads, caches" in prompt
    assert "RAM and swap" in prompt
    assert prompt.count("RAM and swap") == 1  # listed once though two tools cover it
    assert "CPU speeds" not in prompt
    assert "GPU" in prompt  # told that GPU is not covered


def test_every_tool_has_a_topic():
    from hwassist.executor import ALLOWED_TOOLS

    assert set(agent_mod.TOOL_TOPICS) == set(ALLOWED_TOOLS)


def test_system_prompt_lists_unavailable_tools():
    prompt = build_system_prompt(FakeRegistry(unavailable={"read_cpu_freq": "no files in WSL"}))
    assert "read_cpu_freq: no files in WSL" in prompt


class VirtualRegistry(FakeRegistry):
    def run(self, name, args=None):
        self.runs.append((name, args))
        return {"ok": True, "tool": name, "data": {"virtualized": True, "hypervisor": "Microsoft"}}


def test_virtual_machine_noted_in_system_prompt():
    agent, client, _ = make_agent(text("ok"), registry=VirtualRegistry())
    agent.ask("ram?")
    system = client.requests[0]["messages"][0]["content"]
    assert "virtual machine (hypervisor: Microsoft)" in system
    assert "WSL" in system


def test_vm_note_added_to_tool_results():
    agent, client, _ = make_agent(tool_call("get_memory_summary"), text("ok"),
                                  registry=VirtualRegistry())
    reply = agent.ask("ram?")
    sent = json.loads(client.requests[1]["messages"][-1]["content"])
    assert sent["note"] == agent_mod.vm_note("get_memory_summary")
    assert sent["note"].startswith("This RAM data comes from a virtual machine")
    assert "note" not in reply.tool_calls[0].result  # the record keeps the pure data


def test_no_vm_note_on_physical_machine_results():
    agent, client, _ = make_agent(tool_call("get_cpu_info"), text("ok"))
    agent.ask("?")
    assert "note" not in json.loads(client.requests[1]["messages"][-1]["content"])


def test_physical_machine_has_no_vm_note():
    reg = FakeRegistry()
    client = FakeClient(text("ok"))
    agent = Agent(reg, client=client, model="m")
    assert reg.runs == [("get_cpu_info", None)]  # the startup check ran once
    agent.ask("ram?")
    assert "IMPORTANT" not in client.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize("question", [
    "Is my disk an SSD?",
    "Do I have an SSD or a hard drive?",
    "is my storage hdd",
    "Are my disks SSDs?",
])
def test_vm_disk_type_answered_in_code(question):
    """Phase 7 known issue: the model gave rule 8's generic reply. Now exact, 0 s."""
    agent, client, _ = make_agent(registry=VirtualRegistry())
    assert agent.ask(question).answer == agent_mod.VM_DISK_TYPE_ANSWER
    assert client.requests == []


def test_disk_type_goes_to_model_on_a_real_machine():
    agent, client, _ = make_agent(tool_call("get_block_devices"), text("It is an SSD."))
    assert agent.ask("Is my disk an SSD?").answer == "It is an SSD."


@pytest.mark.parametrize("question", ["How big is my disk?", "What disks do I have?",
                                      "How much free space on my hard disk?"])
def test_other_disk_questions_not_caught_in_vm(question):
    agent, _, _ = make_agent(text("answer"), registry=VirtualRegistry())
    assert agent.ask(question).answer == "answer"


def test_env_check_skipped_if_cpu_tool_missing():
    reg = FakeRegistry()
    del reg.available["get_cpu_info"]
    assert agent_mod.detect_environment(reg) == ""
    assert reg.runs == []


# ---------- topic gate ----------

@pytest.mark.parametrize("question, topic", [
    ("What GPU do I have?", "GPU"),
    ("Which graphics card is in this laptop?", "GPU"),
    ("Do I have an NVIDIA card?", "GPU"),
    ("How much battery is left?", "battery"),
    ("What motherboard do I have?", "motherboard"),
    ("What is my BIOS version?", "motherboard"),
    ("What's my Wi-Fi card?", "network"),
    ("What is my screen resolution?", "screen"),
    ("How much GPU memory do I have?", "GPU"),  # must not be answered with RAM
    ("What's my graphics card clock speed?", "GPU"),
    ("How much space does my battery have?", "battery"),
])
def test_gate_answers_uncovered_topics_without_model(question, topic):
    agent, client, reg = make_agent()  # no scripted replies: model must not be called
    reply = agent.ask(question)
    assert reply.answer.startswith(CANNOT_DETERMINE)
    assert topic in reply.answer
    assert client.requests == [] and reg.runs == [] and reply.tool_calls == []


@pytest.mark.parametrize("question", [
    "How many CPU cores do I have?",
    "How much RAM do I have?",
    "Compare my GPU and CPU",  # names covered hardware -> model decides
    "Is my disk an SSD?",
    "What's my CPU clock speed?",
    "Hi there",
    "Tell me about my computer",
    "Is the display of disk space correct?",
])
def test_gate_lets_other_questions_through(question):
    agent, client, _ = make_agent(text("ok"))
    assert agent.ask(question).answer == "ok"
    assert len(client.requests) == 1


def test_gate_matches_whole_words_only():
    reg = FakeRegistry()
    # "recharge" contains "charge"; "monitoring" contains "monitor"
    assert agent_mod.uncovered_topic("recharged", reg) is None
    assert agent_mod.uncovered_topic("monitoring", reg) is None


def test_gate_skips_topic_once_a_tool_covers_it(monkeypatch):
    reg = FakeRegistry()
    assert agent_mod.uncovered_topic("What GPU do I have?", reg) == "GPU"
    monkeypatch.setitem(agent_mod.TOOL_TOPICS, "get_gpu_info", "GPU model and memory")
    reg.available["get_gpu_info"] = {}
    assert agent_mod.uncovered_topic("What GPU do I have?", reg) is None


# ---------- finding Ollama ----------

def test_ollama_url_env_wins(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://example:1")
    monkeypatch.setattr(agent_mod, "is_wsl", lambda: True)
    assert agent_mod.find_ollama_host() == "http://example:1"


def fake_route(monkeypatch, output):
    import subprocess as sp

    monkeypatch.setattr(agent_mod.subprocess, "run",
                        lambda *a, **k: sp.CompletedProcess(a, 0, output, ""))


def test_normal_linux_uses_localhost_not_router(monkeypatch):
    """The bug: on normal Linux the default gateway is the Wi-Fi router."""
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.setattr(agent_mod, "is_wsl", lambda: False)
    fake_route(monkeypatch, "default via 192.168.1.1 dev wlan0\n")
    assert agent_mod.find_ollama_host() == "http://localhost:11434"


def test_wsl_uses_windows_host_gateway(monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.setattr(agent_mod, "is_wsl", lambda: True)
    fake_route(monkeypatch, "default via 172.29.32.1 dev eth0 proto kernel\n")
    assert agent_mod.find_ollama_host() == "http://172.29.32.1:11434"


def test_wsl_without_default_route_falls_back_to_localhost(monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.setattr(agent_mod, "is_wsl", lambda: True)
    fake_route(monkeypatch, "172.29.32.0/20 dev eth0\n")
    assert agent_mod.find_ollama_host() == "http://localhost:11434"


@pytest.mark.parametrize("text, expected", [
    ("Linux version 6.6.87.2-microsoft-standard-WSL2 (gcc ...)", True),
    ("Linux version 4.4.0-19041-Microsoft (Microsoft@Microsoft.com)", True),  # WSL1
    ("Linux version 6.8.0-49-generic (buildd@lcy02) Ubuntu", False),
])
def test_is_wsl(tmp_path, text, expected):
    f = tmp_path / "version"
    f.write_text(text)
    assert agent_mod.is_wsl(str(f)) is expected


def test_is_wsl_missing_file(tmp_path):
    assert agent_mod.is_wsl(str(tmp_path / "nope")) is False
