"""Phase 1 hello-world: prove Python can talk to Ollama.

Works in WSL2 (Ollama on Windows) and on normal Linux (Ollama on this machine).
The address lookup lives in hwassist/agent.py so there is only one copy of it.
"""

import os

import ollama

from hwassist.agent import find_ollama_host

MODEL = os.environ.get("HWASSIST_MODEL", "llama3.2:3b")


def main() -> None:
    host = find_ollama_host()
    print(f"Ollama at {host}, model {MODEL}")
    client = ollama.Client(host=host)
    reply = client.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "Say hi"}],
        # num_gpu=0 -> CPU only. The GTX 1050 runs out of video memory.
        options={"num_gpu": 0},
    )
    print("Model says:", reply["message"]["content"])


if __name__ == "__main__":
    main()
