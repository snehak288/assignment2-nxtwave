"""Terminal chat for the hardware assistant.

    python -m hwassist.cli chat                 # interactive chat
    python -m hwassist.cli ask "How much RAM?"  # one question, then exit

Inside the chat, lines starting with "/" are commands for this program
(not questions for the AI): /help, /tools, /memory, /forget, /exit.
"""

from __future__ import annotations

import time
from typing import Callable

import httpx
import ollama
import typer

from hwassist.agent import Agent, AgentReply
from hwassist.memory import SessionMemory
from hwassist.tools import ToolRegistry

app = typer.Typer(add_completion=False, help="Ask questions about this computer's hardware.")

HELP_TEXT = """Ask a question about this computer's hardware, for example:
  How many CPU cores do I have?
  How much RAM do I have?   ...then: and how much swap?
  What GPU do I have?
  How many RAM slots do I have?
Commands:
  /tools   which tools work on this machine
  /memory  what this chat remembers
  /forget  clear the memory (re-read the hardware next time)
  /exit    leave (or press Ctrl+D)"""

# Errors when the AI can't be reached or fails. The chat reports them and
# keeps going instead of crashing.
MODEL_ERRORS = (ConnectionError, ollama.ResponseError, httpx.HTTPError)


def print_reply(reply: AgentReply, seconds: float, show_tools: bool = True) -> None:
    if show_tools:
        for c in reply.tool_calls:
            if c.cached:
                status = "from memory"
            else:
                status = "ok" if c.result.get("ok") else f"failed: {c.result.get('error')}"
            typer.secho(f"  [tool] {c.name} ({status})", fg=typer.colors.BRIGHT_BLACK)
    typer.secho(reply.answer, fg=typer.colors.GREEN)
    typer.secho(f"  ({seconds:.0f}s)", fg=typer.colors.BRIGHT_BLACK)


def memory_summary(memory: SessionMemory) -> str:
    tools = sorted({key.split(":", 1)[0] for key in memory.cache}) or ["none"]
    return (f"Remembered tool data: {', '.join(tools)}\n"
            f"Remembered questions: {len(memory.turns)} (newest {memory.max_turns} kept)\n"
            f"Times memory saved running a tool: {memory.hits}")


def handle_command(line: str, agent: Agent, memory: SessionMemory) -> bool:
    """Run a /command. Returns False when the chat should end."""
    cmd = line.strip().lower()
    if cmd in ("/exit", "/quit", "/q"):
        return False
    if cmd == "/help":
        typer.echo(HELP_TEXT)
    elif cmd == "/tools":
        typer.echo(agent.registry.summary())
    elif cmd == "/memory":
        typer.echo(memory_summary(memory))
    elif cmd == "/forget":
        memory.clear()
        typer.echo("Memory cleared.")
    else:
        typer.echo(f"Unknown command {line.strip()!r}. Type /help.")
    return True


def chat_loop(agent: Agent, memory: SessionMemory,
              read_line: Callable[[str], str] = input, show_tools: bool = True) -> None:
    """The read-answer loop. `read_line` is swappable so tests can script it."""
    while True:
        try:
            line = read_line("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            break
        if not line:
            continue
        if line.startswith("/"):
            if not handle_command(line, agent, memory):
                break
            continue
        typer.secho("Thinking...", fg=typer.colors.BRIGHT_BLACK)
        start = time.monotonic()
        try:
            reply = agent.ask(line)
        except MODEL_ERRORS as e:
            typer.secho(f"Could not reach the AI model: {e}\n"
                        "Is Ollama running? (see reference.md, Phase 5 'Common errors')",
                        fg=typer.colors.RED)
            continue
        print_reply(reply, time.monotonic() - start, show_tools)
    typer.echo("Bye!")


def make_agent(memory: SessionMemory) -> Agent:
    typer.secho("Checking which hardware tools work here...", fg=typer.colors.BRIGHT_BLACK)
    registry = ToolRegistry.discover()
    return Agent(registry, memory=memory)


@app.command()
def chat(show_tools: bool = typer.Option(True, help="Show which tools each answer used.")) -> None:
    """Start an interactive chat."""
    memory = SessionMemory()
    agent = make_agent(memory)
    typer.secho("Hardware assistant ready. Type /help for tips, /exit to leave.",
                fg=typer.colors.CYAN)
    chat_loop(agent, memory, show_tools=show_tools)


@app.command()
def ask(question: str) -> None:
    """Ask one question and exit."""
    memory = SessionMemory()
    agent = make_agent(memory)
    start = time.monotonic()
    try:
        reply = agent.ask(question)
    except MODEL_ERRORS as e:
        typer.secho(f"Could not reach the AI model: {e}", fg=typer.colors.RED)
        raise typer.Exit(1)
    print_reply(reply, time.monotonic() - start)


if __name__ == "__main__":
    app()
