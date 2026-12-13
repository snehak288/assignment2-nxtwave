# hwassist: a local Linux hardware Q&A assistant

Ask plain-English questions about your computer's hardware ("How many CPU cores do I have?", "What GPU do I have?") and get answers built from **real data read from this machine**. It uses a small AI model that runs on your own computer (through Ollama), so nothing leaves your laptop.

```
You: How much RAM do I have?
  [tool] get_memory_summary (ok)
You have 2.84 GiB of RAM. This is a virtual machine (WSL), so the RAM data comes from the virtual machine, not the physical laptop.

You: How many RAM slots do I have?
I cannot determine that from the available data. RAM slot and maximum-RAM details are not available on this machine. Reason: This machine exposes no DMI/SMBIOS hardware tables (normal in WSL and many virtual machines), so this cannot be read.
```

## How it works

1. **You ask** a question in the terminal.
2. **The AI picks a tool by name** from a short, fixed list, such as `get_cpu_info`. It never writes commands.
3. **The program checks the name and arguments**, then runs that tool's fixed command (`lscpu`, `lsblk`, `free`, `nvidia-smi`, `lspci`, `dmidecode`) or reads a fixed file under `/proc` or `/sys`.
4. **Parsers turn the output into clean JSON.** Missing values become `"Data unavailable"`, never a guess.
5. **The AI answers from that JSON only.** If the data isn't there, it says "I cannot determine that from the available data" and explains why.

## Requirements

- Linux, or Windows with WSL2 (Ubuntu). See `setup.md`.
- Python 3.11+
- [Ollama](https://ollama.com) with the model `llama3.2:3b` (`ollama pull llama3.2:3b`)
- The usual Linux tools: `lscpu`, `lsblk` and `free` are normally already installed. Optional: `sudo apt install -y pciutils dmidecode` for GPU and RAM-slot questions.

## Install

In Ubuntu (WSL) or Linux, from the project folder:

```bash
python3 -m venv ~/hwassist-venv
~/hwassist-venv/bin/pip install -r requirements.txt
```

## Run

```bash
~/hwassist-venv/bin/python -m hwassist.cli chat                       # interactive chat
~/hwassist-venv/bin/python -m hwassist.cli ask "How many CPU cores?"  # one question
```

Chat commands: `/help`, `/tools` (which tools work here, and why the others don't), `/memory`, `/forget`, `/exit`.

Settings (environment variables):

| Variable | Default | What it does |
|---|---|---|
| `HWASSIST_MODEL` | `llama3.2:3b` | Which Ollama model to use (for example `qwen2.5:3b`) |
| `OLLAMA_URL` | found automatically | Where Ollama is, for example `http://172.29.32.1:11434` |

## What it can answer

| Topic | Tool | Program or file | Needs root? |
|---|---|---|---|
| CPU model, cores, threads, caches | `get_cpu_info` | `lscpu` | no |
| CPU speeds | `read_cpu_freq` | `/sys/devices/system/cpu/cpufreq/` | no |
| Disks and partitions | `get_block_devices` | `lsblk -J` | no |
| RAM and swap | `get_memory_summary`, `read_meminfo` | `free -b`, `/proc/meminfo` | no |
| NVIDIA GPU | `get_gpu_info` | `nvidia-smi` | no |
| Chips on the PCI bus (any GPU) | `get_pci_devices` | `lspci` | no |
| RAM slots, sticks, max RAM | `get_memory_slots` | `dmidecode -t memory` | **yes**, via one sudoers rule (see `reference.md`, Phase 7) |
| Computer model, BIOS | `read_dmi_id` | `/sys/class/dmi/id/` | no |

At startup it checks which tools actually work on this machine and offers **only those** to the AI. In WSL, CPU speeds, RAM slots and BIOS data are not available, and the assistant says so.

## Safety design

- **The AI never writes commands.** It can only name a tool from a fixed allow-list. Unknown names are rejected before anything runs.
- **No shell, ever.** Commands run with `shell=False`, so `;`, `&&`, `|` and `$( )` are just text.
- **Arguments are strictly checked.** The only argument any tool takes is a disk name, which must match `[a-z][a-z0-9]{1,15}`. It is checked twice (Pydantic, then the executor).
- **Programs are found only in system folders** (`/usr/sbin`, `/usr/bin`, `/sbin`, `/bin`), not in your `PATH`, so a planted fake `lscpu` is ignored.
- **A clean environment**: commands get only `PATH` and `LC_ALL`, never your secrets or `LD_PRELOAD`.
- **Limits**: a 5-second timeout per command, output capped at 200,000 characters, at most 8 tool runs and 4 AI rounds per question, and questions up to 2,000 characters.
- **Root for one command only.** `dmidecode -t memory` runs as `sudo -n` (it never asks for a password), and only if you add a sudoers rule for exactly that command. The assistant itself never runs as root.
- **Privacy**: serial numbers and UUIDs are never read or shown.
- **Honesty**: gaps are reported as "cannot determine" with the reason. Virtual-machine data is labelled as such.

## Tests

```bash
~/hwassist-venv/bin/python -m pytest tests/ -q
```

395 tests, about 3 seconds, no AI model needed. Among them:

- `tests/test_safety.py`: injection and abuse. Evil tool names, poisoned arguments, prompt injection from the user and hidden in hardware data, tool-call floods, oversized questions, a fake program on `PATH`, environment leaks, and a scan of the source for shells, `eval` and friends.
- `tests/test_missing_tools.py`: nothing installed, a program removed mid-chat, hangs, crashes and nonsense output.
- The other files test each part: executor, parsers, tools, agent, memory, CLI, Phase 7 tools.

Run them inside Linux/WSL. On Windows, the live tests are skipped.

## Project layout

```
hwassist/
  executor.py   allow-list + safe command runner
  parsers.py    command output -> clean JSON
  tools.py      tool schemas + startup discovery (registry)
  agent.py      the AI loop, honesty rules, topic gates
  memory.py     per-chat cache and conversation history
  cli.py        terminal chat (Typer)
tests/          automated tests + saved sample outputs
reference.md    beginner notes for every build phase
setup.md        installing WSL2 and Ollama
```

## Known limits

- **WSL is a virtual machine.** CPU, RAM and disk numbers describe WSL, not the physical laptop, and the assistant says so. The GPU is the exception: `nvidia-smi` sees the real card.
- **A 3-billion-parameter model is small.** Answers take about 20 to 40 seconds on a CPU, and follow-ups can repeat a sentence from the earlier answer. The facts come from tools, so they stay correct.
- **Questions outside the tools** (battery, Wi-Fi, screen, sound and so on) get an instant "cannot determine". Covering them would need new tools.
