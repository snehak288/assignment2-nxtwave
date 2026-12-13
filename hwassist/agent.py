"""LLM orchestration loop.

question -> model picks a tool -> we run it safely -> model gets clean JSON
-> model answers from that data only.

The model never runs anything itself. It can only *name* a tool; the
ToolRegistry (Phase 4) decides whether that name is allowed and runs it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

import ollama

from hwassist.executor import SAFE_ENV, SAFE_PATH
from hwassist.memory import SessionMemory
from hwassist.tools import ToolRegistry

MODEL = os.environ.get("HWASSIST_MODEL", "llama3.2:3b")
MAX_ROUNDS = 4  # model turns per question; stops endless tool-calling
MAX_TOOL_RESULT_CHARS = 6000  # keep the small model's context small
# Abuse limits: a confused (or tricked) model can't run tools in a flood, and
# a giant pasted question can't overflow the small model's context.
MAX_TOOL_CALLS = 8  # tool runs per question; extra calls are refused, not run
MAX_QUESTION_CHARS = 2000
# num_gpu=0: CPU only (the GTX 1050 runs out of video memory).
# temperature=0: same question -> same answer, less "creativity".
MODEL_OPTIONS = {"num_gpu": 0, "temperature": 0, "num_ctx": 4096}

CANNOT_DETERMINE = "I cannot determine that from the available data."

VM_RESULT_NOTE = (
    "This {label} data comes from a virtual machine (WSL), not the physical laptop. "
    "Tell the user this about the {label} only. If asked whether a disk is an SSD or HDD, answer: "
    "'These are WSL virtual disks, so the real disk type (SSD or HDD) cannot be determined.'"
)
# What each tool's data is about, so the VM warning names it. When an answer
# mixes GPU (real) and CPU (virtual) data, a nameless warning sounded like it
# covered the GPU too.
VM_NOTE_LABELS = {
    "get_cpu_info": "CPU", "read_cpu_freq": "CPU speed",
    "get_memory_summary": "RAM", "read_meminfo": "RAM",
    "get_block_devices": "disk", "get_pci_devices": "PCI device",
    "get_memory_slots": "RAM slot", "read_dmi_id": "computer model",
}


def vm_note(tool: str) -> str:
    """The VM warning for one tool's result (the GPU gets its own note)."""
    if tool in VM_NOTE_OVERRIDES:
        return VM_NOTE_OVERRIDES[tool]
    return VM_RESULT_NOTE.format(label=VM_NOTE_LABELS.get(tool, "hardware"))

SYSTEM_PROMPT = """You are a hardware assistant for this Linux computer.

Rules:
1. For any question about this computer's hardware, call a tool first. Never answer hardware questions from memory or general knowledge.
2. Use ONLY the numbers and names in the tool results. Do not guess, estimate, or add facts from general knowledge (for example, do not quote a CPU's turbo speed from its spec sheet).
3. If a value is "Data unavailable", missing, or no tool covers the question, say exactly: "{cannot}" and then briefly say why.
4. If a tool result has "ok": false, tell the user it failed and give the error. Do not invent a result.
5. If the CPU data shows "virtualized": true, this is a virtual machine (for example WSL). Then memory size, disks and speeds describe the virtual machine, not the physical laptop. Say so when it matters.
6. Answer in plain, short English. Prefer the human-readable sizes (like "2.84 GiB").
7. You cannot run commands. You can only call the tools listed.
8. The tools ONLY cover: {covered}. If the question is about none of these (for example {examples}), do NOT call a tool. Reply exactly: "{cannot} None of the available tools can read that." Do not add any explanation from general knowledge. Never use this reply for questions about the covered topics.
{unavailable}"""

# Topics each tool covers, used in rule 8 (only for tools offered on this machine).
TOOL_TOPICS = {
    "get_cpu_info": "CPU model, cores and threads, caches",
    "get_block_devices": "disks and partitions",
    "get_memory_summary": "RAM and swap",
    "read_meminfo": "RAM and swap",
    "read_cpu_freq": "CPU speeds",
    "get_gpu_info": "NVIDIA GPU (graphics card) name and video memory",
    "get_pci_devices": "GPU and other chips on the PCI bus",
    "get_memory_slots": "RAM slots, RAM sticks and maximum RAM supported",
    "read_dmi_id": "computer model, motherboard and BIOS version",
}

# In WSL, nvidia-smi talks to the REAL graphics card through the Windows
# driver, so the general "this is a virtual machine" note would be wrong for it.
GPU_WSL_NOTE = (
    "This GPU data comes from the real graphics card (through the Windows driver), "
    "NOT from the virtual machine. Do not call the GPU virtual. "
    "memory_used includes other programs."
)
VM_NOTE_OVERRIDES = {"get_gpu_info": GPU_WSL_NOTE}

# RAM-slot questions mention "ram", so the topic gate would send them to the
# model, which may answer with total RAM instead. If no slot tool works here,
# answer them directly with the real reason.
RAM_ONLY_WORDS = ("dimm", "dimms", "sodimm", "so-dimm")
RAM_WORDS = ("ram", "memory")
SLOT_WORDS = ("slot", "slots", "stick", "sticks", "module", "modules", "upgrade",
              "upgradable", "upgradeable", "maximum", "max", "add", "expand", "expandable")
GPU_WORDS = ("gpu", "gpus", "vram", "graphics", "video")

# "Is my disk an SSD?" in a virtual machine: the 3B model kept giving rule 8's
# generic reply (Phase 7 known issue), so the exact answer is given in code.
DISK_TYPE_WORDS = ("ssd", "ssds", "hdd", "hdds", "solid state", "hard drive",
                   "hard drives", "spinning", "rotational")
VM_DISK_TYPE_ANSWER = ("These are virtual disks (this computer is a virtual machine, "
                       "such as WSL), so the real disk type (SSD or HDD) cannot be determined.")

# Topic gate: words that clearly point at hardware NO tool covers yet.
# A topic is skipped automatically once an offered tool's TOOL_TOPICS text
# mentions its name (e.g. a Phase 7 GPU tool with topic "GPU ...").
UNCOVERED_TOPICS: dict[str, tuple[str, ...]] = {
    "GPU": ("gpu", "gpus", "graphics", "video card", "nvidia", "geforce", "radeon", "vram"),
    "battery": ("battery", "batteries", "charge", "charging"),
    "motherboard": ("motherboard", "mainboard", "bios", "uefi"),
    "network": ("wifi", "wi-fi", "ethernet", "network", "bluetooth", "ip address"),
    "screen": ("screen", "display", "monitor", "resolution"),
    "sound": ("sound", "audio", "speaker", "speakers", "microphone"),
    "keyboard and camera": ("keyboard", "webcam", "camera", "touchpad"),
}
# Words that SPECIFICALLY name covered hardware. If any appear, the question
# goes to the model. Generic words ("memory", "speed", "space") are left out on
# purpose: "GPU memory" must NOT be answered with system RAM.
COVERED_WORDS = (
    "cpu", "cpus", "processor", "processors", "ram", "swap",
    "disk", "disks", "ssd", "ssds", "hdd", "hdds", "nvme", "partition", "partitions",
)


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def uncovered_topic(question: str, registry: ToolRegistry) -> str | None:
    """Return the topic name if the question is clearly ONLY about hardware no
    offered tool covers, else None (meaning: let the model handle it)."""
    text = question.lower()
    if _has_word(text, COVERED_WORDS):
        return None
    covered_text = " ".join(TOOL_TOPICS.get(n, "") for n in registry.available).lower()
    for topic, words in UNCOVERED_TOPICS.items():
        if topic.lower() in covered_text:
            continue  # a tool covers it now
        if _has_word(text, words):
            return topic
    return None


def ram_slot_question(question: str) -> bool:
    """True for questions like 'How many RAM slots?' or 'Can I upgrade my memory?'
    ('GPU memory max' and 'M.2 slot' are not RAM-slot questions)."""
    text = question.lower()
    if _has_word(text, GPU_WORDS):
        return False
    if _has_word(text, RAM_ONLY_WORDS):
        return True
    return _has_word(text, RAM_WORDS) and _has_word(text, SLOT_WORDS)


def disk_type_question(question: str) -> bool:
    """True for 'Is my disk an SSD?', 'Do I have a hard drive or SSD?' etc."""
    return _has_word(question.lower(), DISK_TYPE_WORDS)


LOCAL_OLLAMA = "http://localhost:11434"


def is_wsl(version_file: str = "/proc/version") -> bool:
    """True inside WSL: its kernel version text mentions 'microsoft'."""
    try:
        with open(version_file, encoding="utf-8", errors="replace") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False


def find_ollama_host() -> str:
    """Where Ollama is:
    1. OLLAMA_URL, if set (manual override, always wins).
    2. Normal Linux: Ollama runs on this same machine -> localhost.
    3. WSL2: Ollama runs on Windows, reached via the default gateway IP.
       (On normal Linux the default gateway is the router, so this must
       only be used inside WSL.)
    """
    url = os.environ.get("OLLAMA_URL")
    if url:
        return url
    if not is_wsl():
        return LOCAL_OLLAMA
    ip = shutil.which("ip", path=SAFE_PATH)  # system folders only, like the tools
    try:
        out = subprocess.run([ip, "route"], shell=False, capture_output=True, text=True,
                             timeout=5, env=SAFE_ENV, stdin=subprocess.DEVNULL).stdout if ip else ""
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    for line in out.splitlines():
        parts = line.split()
        if parts[:1] == ["default"] and "via" in parts:
            return f"http://{parts[parts.index('via') + 1]}:11434"
    return LOCAL_OLLAMA  # WSL with mirrored networking, or no route found


def detect_environment(registry: ToolRegistry) -> str:
    """Check once, from real tool data, whether we're in a virtual machine.

    The model only sees "virtualized" if it happens to call the CPU tool, so
    for RAM or disk questions it would forget. Putting it in the system
    prompt makes it always known. Returns "" if not virtual or unknown.
    """
    if "get_cpu_info" not in registry.available:
        return ""
    result = registry.run("get_cpu_info")
    data = result.get("data") if isinstance(result, dict) and result.get("ok") else None
    if not isinstance(data, dict) or data.get("virtualized") is not True:
        return ""
    hypervisor = data.get("hypervisor", "unknown")
    wsl = " On Windows this means WSL." if hypervisor == "Microsoft" else ""
    gpu = (" GPU data from get_gpu_info is the exception: it comes from the real "
           "graphics card. If an answer mixes GPU data with other data, say that only "
           "the non-GPU part (for example the CPU) comes from the virtual machine."
           if "get_gpu_info" in registry.available else "")
    return (
        f"\nIMPORTANT: this computer is a virtual machine (hypervisor: {hypervisor}).{wsl} "
        "RAM size, disks and CPU speeds describe the virtual machine, not the physical "
        f"laptop. Always mention this when answering about RAM, disks or speeds.{gpu}"
    )


def build_system_prompt(registry: ToolRegistry, environment: str = "") -> str:
    if registry.unavailable:
        lines = "\n".join(f"- {name}: {why}" for name, why in registry.unavailable.items())
        unavailable = f"\nTools NOT available on this machine (so that data cannot be determined):\n{lines}"
    else:
        unavailable = ""
    topics = list(dict.fromkeys(TOOL_TOPICS[n] for n in registry.available if n in TOOL_TOPICS))
    covered = "; ".join(topics) or "nothing"
    covered_text = covered.lower()
    examples = ", ".join(t for t in UNCOVERED_TOPICS if t.lower() not in covered_text)
    return SYSTEM_PROMPT.format(
        cannot=CANNOT_DETERMINE, unavailable=unavailable, covered=covered,
        examples=examples or "anything else",
    ) + environment


@dataclass
class ToolCallRecord:
    name: str
    arguments: Any
    result: dict[str, Any]
    cached: bool = False  # True: reused from session memory, nothing was run


@dataclass
class AgentReply:
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


def _text_tool_call(content: str, known: set[str]) -> tuple[str, dict] | None:
    """Small models sometimes write the tool call as JSON text instead of
    using the tool-call field, e.g. {"name": "get_cpu_info", "parameters": {}}.
    Accept that ONLY if the whole reply is such JSON and the name is offered.
    It still goes through the registry like any other call."""
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("name") not in known:
        return None
    args = data.get("parameters", data.get("arguments", {}))
    return data["name"], args if isinstance(args, dict) else {}


def with_followup_hint(question: str, history: list[dict] | None) -> str:
    """Small models tend to repeat their previous answer for short follow-ups
    like "and how many threads?". Restating the earlier question and asking
    for an answer to the NEW one fixes that. No history -> question unchanged."""
    earlier = [m.get("content") for m in history or []
               if isinstance(m, dict) and m.get("role") == "user"]
    if not earlier:
        return question
    return (f"{question}\n\n(Earlier question, for context only: \"{earlier[-1]}\". "
            "Answer only the new question above, using tool data. "
            "Do not repeat your earlier answer.)")


class Agent:
    def __init__(self, registry: ToolRegistry, client: Any = None, model: str = MODEL,
                 max_rounds: int = MAX_ROUNDS, memory: SessionMemory | None = None):
        self.registry = registry
        self.memory = memory  # None: every question stands alone (Phase 5 behaviour)
        self.client = client if client is not None else ollama.Client(host=find_ollama_host())
        self.model = model
        self.max_rounds = max_rounds
        environment = detect_environment(registry)
        self.system_prompt = build_system_prompt(registry, environment)
        # Small models read tool results more carefully than the system prompt,
        # so the VM warning is repeated inside every successful tool result.
        self.in_vm = bool(environment)

    def _run_tool(self, name: Any, args: Any, record: list[ToolCallRecord]) -> str:
        if len(record) >= MAX_TOOL_CALLS:
            result = {"ok": False, "tool": str(name)[:100],
                      "error": f"Too many tool calls for one question (limit {MAX_TOOL_CALLS}). "
                               "Not run. Answer with the data you already have."}
            record.append(ToolCallRecord(str(name)[:100], args, result))
            return json.dumps(result)
        if self.memory is not None and isinstance(name, str):
            result, cached = self.memory.run_tool(name, args, self.registry.run)
        else:
            result, cached = self.registry.run(name, args), False
        record.append(ToolCallRecord(str(name), args, result, cached))
        note = vm_note(str(name)) if self.in_vm else ""
        for_model = {**result, "note": note} if note and result.get("ok") else result
        return json.dumps(for_model)[:MAX_TOOL_RESULT_CHARS]

    def ask(self, question: str, history: list[dict] | None = None) -> AgentReply:
        """Answer one question. `history` = earlier messages; if not given and
        the agent has session memory, the remembered turns are used, and this
        turn is remembered afterwards."""
        if history is None and self.memory is not None:
            history = self.memory.history()
        reply = self._answer(question, history)
        if self.memory is not None:
            self.memory.add_turn(question, reply.answer)
        return reply

    def _answer(self, question: str, history: list[dict] | None) -> AgentReply:
        if len(question) > MAX_QUESTION_CHARS:
            return AgentReply(f"That question is too long ({len(question)} characters). "
                              f"Please keep it under {MAX_QUESTION_CHARS} characters.")
        if self.in_vm and disk_type_question(question):
            return AgentReply(VM_DISK_TYPE_ANSWER)
        if "get_memory_slots" not in self.registry.available and ram_slot_question(question):
            reason = self.registry.unavailable.get("get_memory_slots",
                                                   "No tool can read RAM slots here.")
            return AgentReply(f"{CANNOT_DETERMINE} RAM slot and maximum-RAM details are not "
                              f"available on this machine. Reason: {reason}")
        topic = uncovered_topic(question, self.registry)
        if topic:
            # Clearly outside what any tool can read: answer instantly, no model,
            # no tool. Saves time and stops the model calling unrelated tools.
            return AgentReply(f"{CANNOT_DETERMINE} None of the available tools can read "
                              f"{topic} information on this machine.")

        messages: list[Any] = [{"role": "system", "content": self.system_prompt}]
        messages += history or []
        messages.append({"role": "user", "content": with_followup_hint(question, history)})
        calls: list[ToolCallRecord] = []
        tools = self.registry.ollama_tools()
        known = set(self.registry.available)

        for _ in range(self.max_rounds):
            response = self.client.chat(
                model=self.model, messages=messages, tools=tools, options=MODEL_OPTIONS
            )
            msg = response.message
            content = msg.content or ""

            if msg.tool_calls:
                messages.append(msg)
                for call in msg.tool_calls:
                    output = self._run_tool(call.function.name, call.function.arguments, calls)
                    messages.append({"role": "tool", "content": output,
                                     "tool_name": str(call.function.name)})
                continue

            text_call = _text_tool_call(content, known)
            if text_call:
                name, args = text_call
                messages.append({"role": "assistant", "content": content})
                output = self._run_tool(name, args, calls)
                messages.append({"role": "tool", "content": output, "tool_name": name})
                continue

            return AgentReply(content.strip() or CANNOT_DETERMINE, calls)

        return AgentReply(
            "Sorry, I couldn't finish looking that up (too many tool steps). "
            + CANNOT_DETERMINE, calls,
        )


def main() -> None:
    """Quick manual test: python -m hwassist.agent "How many CPU cores do I have?" """
    question = " ".join(sys.argv[1:]) or "How many CPU cores do I have?"
    registry = ToolRegistry.discover()
    agent = Agent(registry)
    reply = agent.ask(question)
    print(f"Q: {question}")
    for c in reply.tool_calls:
        print(f"  [tool] {c.name}({c.arguments}) -> ok={c.result.get('ok')}")
    print(f"A: {reply.answer}")


if __name__ == "__main__":
    main()
