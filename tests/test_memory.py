"""Tests for session memory (hwassist/memory.py) and how the agent uses it."""

import json

from hwassist.agent import CANNOT_DETERMINE, Agent
from hwassist.memory import SessionMemory, cache_key
from tests.test_agent import FakeClient, FakeRegistry, text, tool_call


# ---------- SessionMemory on its own ----------

def counting_runner(result):
    calls = []

    def run(name, args):
        calls.append((name, args))
        return result
    return run, calls


def test_second_call_comes_from_cache():
    mem = SessionMemory()
    run, calls = counting_runner({"ok": True, "data": 1})
    assert mem.run_tool("get_cpu_info", {}, run) == ({"ok": True, "data": 1}, False)
    assert mem.run_tool("get_cpu_info", {}, run) == ({"ok": True, "data": 1}, True)
    assert len(calls) == 1 and mem.hits == 1


def test_none_and_empty_args_share_a_key():
    assert cache_key("x", None) == cache_key("x", {})


def test_different_args_are_cached_separately():
    mem = SessionMemory()
    run, calls = counting_runner({"ok": True})
    mem.run_tool("get_block_devices", {"device": "sda"}, run)
    mem.run_tool("get_block_devices", {"device": "sdb"}, run)
    mem.run_tool("get_block_devices", {}, run)
    assert len(calls) == 3


def test_failed_results_are_not_cached():
    mem = SessionMemory()
    run, calls = counting_runner({"ok": False, "error": "boom"})
    mem.run_tool("get_cpu_info", {}, run)
    _, cached = mem.run_tool("get_cpu_info", {}, run)
    assert cached is False and len(calls) == 2 and mem.cache == {}


def test_history_format_and_limit():
    mem = SessionMemory(max_turns=2)
    for i in range(3):
        mem.add_turn(f"q{i}", f"a{i}")
    assert mem.history() == [
        {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"},
    ]


def test_clear():
    mem = SessionMemory()
    mem.add_turn("q", "a")
    mem.run_tool("t", {}, lambda n, a: {"ok": True})
    mem.run_tool("t", {}, lambda n, a: {"ok": True})
    mem.clear()
    assert mem.turns == [] and mem.cache == {} and mem.hits == 0


# ---------- the agent with memory ----------

def make(*replies):
    mem = SessionMemory()
    reg = FakeRegistry()
    client = FakeClient(*replies)
    agent = Agent(reg, client=client, model="m", memory=mem)
    reg.runs.clear()  # ignore the startup environment check
    return agent, client, reg, mem


def test_multi_turn_conversation_reuses_cached_data():
    agent, client, reg, mem = make(
        tool_call("get_cpu_info"), text("You have 4 cores."),
        tool_call("get_cpu_info"), text("And 8 threads."),
    )
    first = agent.ask("How many CPU cores do I have?")
    second = agent.ask("and threads?")

    assert first.tool_calls[0].cached is False
    assert second.tool_calls[0].cached is True
    assert reg.runs == [("get_cpu_info", {})]  # the command ran only once
    assert mem.hits == 1

    # the follow-up request carries the earlier turn, so "and threads?" makes sense
    msgs = client.requests[2]["messages"]
    assert msgs[1] == {"role": "user", "content": "How many CPU cores do I have?"}
    assert msgs[2] == {"role": "assistant", "content": "You have 4 cores."}
    assert msgs[3]["role"] == "user"
    assert msgs[3]["content"].startswith("and threads?")
    assert '"How many CPU cores do I have?"' in msgs[3]["content"]  # follow-up hint
    assert mem.turns[-1][0] == "and threads?"  # memory keeps the plain question

    # and the model still gets the real data for the cached call
    tool_msg = client.requests[3]["messages"][-1]
    assert json.loads(tool_msg["content"])["data"]["logical_cpus"] == 8


def test_history_has_no_raw_tool_json():
    agent, client, _, _ = make(tool_call("get_cpu_info"), text("4 cores"), text("ok"))
    agent.ask("cores?")
    agent.ask("thanks")
    roles = [m["role"] for m in client.requests[2]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_gate_answers_are_remembered_too():
    agent, client, _, mem = make(text("ok"))
    agent.ask("How much RAM do I have?")
    reply = agent.ask("and the GPU?")  # follow-up caught by the topic gate
    assert reply.answer.startswith(CANNOT_DETERMINE) and "GPU" in reply.answer
    assert len(client.requests) == 1  # model not called for the GPU question
    assert [q for q, _ in mem.turns] == ["How much RAM do I have?", "and the GPU?"]


def test_explicit_history_overrides_memory():
    agent, client, _, mem = make(text("ok"))
    mem.add_turn("old", "old answer")
    agent.ask("now", history=[])
    assert [m["role"] for m in client.requests[0]["messages"]] == ["system", "user"]


def test_unknown_tool_still_refused_with_memory():
    agent, _, reg, mem = make(tool_call("run_shell", {"cmd": "rm -rf /"}), text("no"))
    reply = agent.ask("x")
    assert reply.tool_calls[0].result["ok"] is False
    assert mem.cache == {}


def test_followup_hint():
    from hwassist.agent import with_followup_hint

    assert with_followup_hint("cores?", None) == "cores?"
    assert with_followup_hint("cores?", []) == "cores?"
    hist = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]
    hinted = with_followup_hint("and threads?", hist)
    assert hinted.startswith("and threads?")
    assert '"q2"' in hinted and '"q1"' not in hinted  # only the newest earlier question
    assert "Do not repeat your earlier answer" in hinted


def test_agent_without_memory_keeps_phase5_behaviour():
    reg = FakeRegistry()
    client = FakeClient(tool_call("get_cpu_info"), text("a"), tool_call("get_cpu_info"), text("b"))
    agent = Agent(reg, client=client, model="m")
    reg.runs.clear()
    agent.ask("q1")
    agent.ask("q2")
    assert len(reg.runs) == 2
    msgs = client.requests[2]["messages"]  # q2's request: no q1 in it
    assert msgs[1] == {"role": "user", "content": "q2"}
