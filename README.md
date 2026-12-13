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

- Linux, or Windows 10/11 with WSL2 (Ubuntu)
- Python 3.11+
- [Ollama](https://ollama.com) with the model `llama3.2:3b` (about 2 GB)
- About 8 GB of RAM. No graphics card is needed: the model runs on the CPU.

## Setup

### On Linux

```bash
# 1. Ollama and the model
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b

# 2. Python and the hardware tools (lscpu, lsblk and free are usually already there)
sudo apt update
sudo apt install -y python3-pip python3-venv pciutils dmidecode

# 3. The project
git clone https://github.com/snehak288/assignment2-nxtwave.git
cd assignment2-nxtwave
python3 -m venv ~/hwassist-venv
~/hwassist-venv/bin/pip install -r requirements.txt
```

### On Windows (WSL2)

The Linux commands run inside Ubuntu (WSL), and Ollama runs on Windows.

1. **Install WSL2 with Ubuntu.** In PowerShell *as Administrator*, run `wsl --install -d Ubuntu`, restart the PC, then open Ubuntu and create a user. Check with `wsl -l -v`: the VERSION column must say `2`. If it says `1`, run `wsl --set-version Ubuntu 2`.
2. **Optional: limit WSL's memory** so Windows and the model have room. Create `C:\Users\<you>\.wslconfig` containing these two lines, then run `wsl --shutdown`:
   ```
   [wsl2]
   memory=3GB
   ```
3. **Install Ollama on Windows** from [ollama.com/download](https://ollama.com/download), then in PowerShell run `ollama pull llama3.2:3b`.
4. **Let Ubuntu reach Ollama.** By default Ollama only listens to Windows itself. Add a Windows *user* environment variable `OLLAMA_HOST` with the value `0.0.0.0:11434` (Start → "Edit environment variables for your account"), then quit Ollama from the system tray and start it again. If the Windows Firewall asks, allow **Private** networks only. (On Windows 11 with WSL "mirrored networking", this step isn't needed.)
5. **In Ubuntu**, install Python and the hardware tools, and set up the project:
   ```bash
   sudo apt update
   sudo apt install -y python3-pip python3-venv pciutils dmidecode
   git clone https://github.com/snehak288/assignment2-nxtwave.git
   cd assignment2-nxtwave
   python3 -m venv ~/hwassist-venv
   ~/hwassist-venv/bin/pip install -r requirements.txt
   ```
6. **Check the connection.** In Ubuntu, `~/hwassist-venv/bin/python hello_ollama.py` should print a short greeting from the model.

The assistant finds Ollama by itself: `localhost` on Linux, and the Windows host address (from `ip route`) inside WSL. To point it somewhere else, set `OLLAMA_URL`.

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
| RAM slots, sticks, max RAM | `get_memory_slots` | `dmidecode -t memory` | **yes**, via one sudoers rule (see [RAM-slot questions](#optional-ram-slot-questions-real-linux-only)) |
| Computer model, BIOS | `read_dmi_id` | `/sys/class/dmi/id/` | no |

At startup it checks which tools actually work on this machine and offers **only those** to the AI. In WSL, CPU speeds, RAM slots and BIOS data are not available, and the assistant says so.

### Optional: RAM-slot questions (real Linux only)

RAM-slot data needs root (admin) rights. The assistant never runs as root. Instead, you can allow **one exact command** to run as root without a password:

1. `sudo apt install -y dmidecode`
2. `sudo visudo -f /etc/sudoers.d/hwassist` and type this one line, with `YOURNAME` replaced by the output of `whoami`:
   ```
   YOURNAME ALL=(root) NOPASSWD: /usr/sbin/dmidecode -t memory
   ```
   This allows only `dmidecode -t memory`. `dmidecode` with any other arguments still asks for a password. Always use `visudo`: it checks the file before saving, and a broken sudoers file can lock you out of `sudo`.
3. Check it: `sudo -n -l /usr/sbin/dmidecode -t memory` should print the command, not "a password is required".
4. Restart the assistant. `/tools` should now list `get_memory_slots`.
5. To undo: `sudo rm /etc/sudoers.d/hwassist`

The assistant runs it as `sudo -n`, which never prompts for a password. In WSL and most virtual machines this can't work: there are no DMI/SMBIOS tables to read, even as root, and the assistant tells you so.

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
- The other files test each part: executor, parsers, tools, agent, memory, CLI, and the GPU, PCI, RAM-slot and BIOS tools.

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
hello_ollama.py quick check that Python can reach the model
```

## Troubleshooting

| Problem | Fix |
|---|---|
| "Could not reach the AI model" / connection refused | Ollama isn't running, or (WSL) it only listens to Windows. Check `ollama list`, set `OLLAMA_HOST=0.0.0.0:11434` on Windows, and restart Ollama. |
| HTTP 500 "out of memory" | Close other apps. The assistant already runs the model on the CPU only (`num_gpu=0`), because small graphics cards run out of video memory. |
| The first answer is very slow | The model is loading into RAM. Later answers are faster. |
| `ModuleNotFoundError: hwassist` or `tests` | Run commands from the project folder, using `python -m ...`. |
| `No module named pytest` | `~/hwassist-venv/bin/pip install -r requirements.txt` |
| A tool shows as "not offered" in `/tools` | The reason is printed next to it, such as a program not being installed (`sudo apt install -y pciutils dmidecode`) or a WSL limit. |
| "Too many tool calls" or "too many tool steps" | The model got confused. Ask again more simply, or type `/forget`. |
| `get_gpu_info` not offered | No NVIDIA driver. `get_pci_devices` (lspci) still names Intel or AMD graphics. |

## Known limits

- **WSL is a virtual machine.** CPU, RAM and disk numbers describe WSL, not the physical laptop, and the assistant says so. The GPU is the exception: `nvidia-smi` sees the real card.
- **A 3-billion-parameter model is small.** Answers take about 20 to 40 seconds on a CPU, and follow-ups can repeat a sentence from the earlier answer. The facts come from tools, so they stay correct.
- **Questions outside the tools** (battery, Wi-Fi, screen, sound and so on) get an instant "cannot determine". Covering them would need new tools.
