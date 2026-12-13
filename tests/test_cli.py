"""Tests for the terminal chat (hwassist/cli.py), with a fake AI."""

from typer.testing import CliRunner

from hwassist import cli
from hwassist.agent import Agent
from hwassist.memory import SessionMemory
from tests.test_agent import FakeClient, FakeRegistry, text, tool_call


def scripted_input(*lines):
    items = list(lines)

    def read(_prompt):
        if not items:
            raise EOFError
        return items.pop(0)
    return read


def make(*replies):
    mem = SessionMemory()
    reg = FakeRegistry()
    agent = Agent(reg, client=FakeClient(*replies), model="m", memory=mem)
    reg.runs.clear()
    return agent, mem, reg


def test_chat_multi_turn_shows_cached_tool(capsys):
    agent, mem, reg = make(tool_call("get_cpu_info"), text("4 cores"),
                           tool_call("get_cpu_info"), text("8 threads"))
    cli.chat_loop(agent, mem, scripted_input("cores?", "and threads?", "/exit"))
    out = capsys.readouterr().out
    assert "4 cores" in out and "8 threads" in out
    assert "[tool] get_cpu_info (ok)" in out
    assert "[tool] get_cpu_info (from memory)" in out
    assert len(reg.runs) == 1
    assert out.rstrip().endswith("Bye!")


def test_commands(capsys):
    agent, mem, _ = make()
    mem.add_turn("q", "a")
    cli.chat_loop(agent, mem, scripted_input("/help", "/tools", "/memory", "/forget",
                                             "/bogus", "", "/quit", "never read"))
    out = capsys.readouterr().out
    assert "/forget" in out  # help text
    assert "Tools available" in out
    assert "Remembered questions: 1" in out
    assert "Memory cleared." in out and mem.turns == []
    assert "Unknown command '/bogus'" in out


def test_ctrl_d_and_ctrl_c_end_the_chat(capsys):
    agent, mem, _ = make()

    def ctrl_c(_):
        raise KeyboardInterrupt
    cli.chat_loop(agent, mem, ctrl_c)
    cli.chat_loop(agent, mem, scripted_input())  # EOF straight away
    assert capsys.readouterr().out.count("Bye!") == 2


def test_model_unreachable_does_not_crash(capsys):
    class DownClient:
        def chat(self, **kw):
            raise ConnectionError("Failed to connect to Ollama")

    mem = SessionMemory()
    agent = Agent(FakeRegistry(), client=DownClient(), model="m", memory=mem)
    cli.chat_loop(agent, mem, scripted_input("cores?", "/exit"))
    out = capsys.readouterr().out
    assert "Could not reach the AI model" in out and "Bye!" in out


def test_hide_tools(capsys):
    agent, mem, _ = make(tool_call("get_cpu_info"), text("4 cores"))
    cli.chat_loop(agent, mem, scripted_input("cores?"), show_tools=False)
    out = capsys.readouterr().out
    assert "4 cores" in out and "[tool]" not in out


def test_ask_command(monkeypatch):
    def fake_make_agent(memory):
        return Agent(FakeRegistry(), client=FakeClient(text("You have 4 cores.")),
                     model="m", memory=memory)
    monkeypatch.setattr(cli, "make_agent", fake_make_agent)
    result = CliRunner().invoke(cli.app, ["ask", "How many cores?"])
    assert result.exit_code == 0
    assert "You have 4 cores." in result.output


def test_help_lists_both_commands():
    result = CliRunner().invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "chat" in result.output and "ask" in result.output
