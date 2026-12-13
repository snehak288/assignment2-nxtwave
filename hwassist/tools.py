"""Tool definitions + capability discovery.

Three jobs:
  1. Describe each tool's arguments with a Pydantic model (the "schema").
  2. At startup, check which tools actually work on THIS machine
     (program installed? file readable? kernel folder present?).
  3. Keep a registry: only working tools are offered to the LLM, and only
     offered tools can be run.

Flow for one tool call from the LLM:
  registry.run(name, args)
    -> is the name offered?            (no -> error)
    -> do the args fit the Pydantic model? (no -> error)
    -> executor.execute_tool()          (its own checks again: defense in depth)
    -> parsers.normalize()              (clean JSON)
"""

from __future__ import annotations

import glob
import os
import shutil
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hwassist import executor
from hwassist.executor import ALLOWED_TOOLS, DEVICE_PATTERN, ToolSpec, execute_tool
from hwassist.parsers import normalize


# ---------- 1. argument schemas ----------

class NoArgs(BaseModel):
    """For tools that take no arguments."""

    model_config = ConfigDict(extra="forbid")


class BlockDeviceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    device: str | None = Field(
        default=None,
        pattern=f"^{DEVICE_PATTERN}$",
        description="Optional disk name such as sda or nvme0n1. Leave out to list all disks.",
    )


# Tool name -> its argument model. Every tool in the executor must appear here.
TOOL_ARGS: dict[str, type[BaseModel]] = {
    "get_cpu_info": NoArgs,
    "get_block_devices": BlockDeviceArgs,
    "get_memory_summary": NoArgs,
    "read_meminfo": NoArgs,
    "read_cpu_freq": NoArgs,
    "get_gpu_info": NoArgs,
    "get_pci_devices": NoArgs,
    "get_memory_slots": NoArgs,
    "read_dmi_id": NoArgs,
}


def _clean_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic's JSON schema, simplified for a small LLM.

    `str | None` becomes plain {"type": "string"} (not required), and
    noise like "title" and "default": null is removed.
    """
    raw = model.model_json_schema()
    properties = {}
    for name, prop in raw.get("properties", {}).items():
        variants = [v for v in prop.get("anyOf", [prop]) if v.get("type") != "null"]
        clean = dict(variants[0])
        clean.pop("title", None)
        if "description" in prop:
            clean["description"] = prop["description"]
        properties[name] = clean
    return {
        "type": "object",
        "properties": properties,
        "required": list(raw.get("required", [])),
    }


def tool_schema(name: str) -> dict[str, Any]:
    """The tool in the format Ollama's `tools=` parameter expects."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": ALLOWED_TOOLS[name].description,
            "parameters": _clean_schema(TOOL_ARGS[name]),
        },
    }


# ---------- 2. capability discovery ----------

def check_available(spec: ToolSpec) -> str | None:
    """Return None if the tool can work here, else a plain-English reason."""
    if spec.path is not None:
        return None if os.access(spec.path, os.R_OK) else f"File {spec.path} is not readable."
    if spec.sysfs_glob is not None:
        return None if glob.glob(spec.sysfs_glob) else (
            "The kernel exposes no files for this here (normal in WSL and many VMs)."
        )
    if spec.argv:
        if executor.find_binary(spec) is None:
            return f"Program '{spec.argv[0]}' is not installed."
        if spec.requires_path is not None and not os.path.exists(spec.requires_path):
            return ("This machine exposes no DMI/SMBIOS hardware tables "
                    "(normal in WSL and many virtual machines), so this cannot be read.")
        if spec.sudo and not executor.sudo_allowed(spec):
            command = " ".join((executor.find_binary(spec) or spec.argv[0], *spec.argv[1:]))
            return (f"Needs admin rights: no sudoers rule allows '{command}' without a "
                    "password (see README.md, 'RAM-slot questions').")
        return None
    return "Tool has nothing to run."


# ---------- 3. the registry ----------

@dataclass
class ToolRegistry:
    available: dict[str, dict[str, Any]]  # name -> Ollama schema
    unavailable: dict[str, str]  # name -> reason

    @classmethod
    def discover(cls) -> "ToolRegistry":
        """Check every allow-listed tool once, at startup."""
        available, unavailable = {}, {}
        for name, spec in ALLOWED_TOOLS.items():
            reason = check_available(spec)
            if reason is None:
                available[name] = tool_schema(name)
            else:
                unavailable[name] = reason
        return cls(available, unavailable)

    def ollama_tools(self) -> list[dict[str, Any]]:
        """The list to pass to ollama.chat(tools=...). Only working tools."""
        return list(self.available.values())

    def run(self, name: Any, args: Any = None) -> dict[str, Any]:
        """Validate, execute and normalize one tool call. Never raises."""
        if not isinstance(name, str) or name not in self.available:
            if isinstance(name, str) and name in self.unavailable:
                return {"ok": False, "tool": name,
                        "error": f"Not available on this machine: {self.unavailable[name]}"}
            return {"ok": False, "tool": str(name)[:100], "error": "Unknown tool. Request rejected."}

        if args is None:
            args = {}
        if not isinstance(args, dict):
            return {"ok": False, "tool": name, "error": "Arguments must be a dictionary."}
        try:
            parsed = TOOL_ARGS[name].model_validate(args)
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'args'}: {err['msg']}"
                                 for err in e.errors())
            return {"ok": False, "tool": name, "error": f"Invalid arguments: {problems}"}

        clean_args = parsed.model_dump(exclude_none=True)
        return normalize(execute_tool(name, clean_args or None))

    def summary(self) -> str:
        """Short text for startup logs."""
        lines = [f"Tools available: {', '.join(self.available) or 'none'}"]
        for name, reason in self.unavailable.items():
            lines.append(f"  not offered: {name} ({reason})")
        return "\n".join(lines)
