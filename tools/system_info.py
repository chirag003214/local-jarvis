"""System information tools: current time and live system stats.

Both tools follow the registry contract: they accept an arguments ``dict``
(unused here) and return a human-readable ``str``. Errors are caught and
returned as strings — these functions never raise.
"""

from __future__ import annotations

import platform
from datetime import datetime

import psutil


def get_time(args: dict | None = None) -> str:
    """Return the current date, time, and day of the week.

    Args:
        args: Unused; present to satisfy the tool calling convention.

    Returns:
        A formatted date/time string, or an error message.
    """
    try:
        now = datetime.now()
        return now.strftime("%A, %B %d, %Y - %I:%M:%S %p")
    except Exception as exc:  # extremely unlikely, but keep the contract
        return f"Error getting time: {exc}"


def get_system_stats(args: dict | None = None) -> str:
    """Return OS, CPU usage, and memory usage via psutil.

    Args:
        args: Unused; present to satisfy the tool calling convention.

    Returns:
        A one-line system summary, or an error message.
    """
    try:
        os_name = f"{platform.system()} {platform.release()}"
        # Brief sampling window so the CPU reading reflects current load.
        cpu_pct = psutil.cpu_percent(interval=0.5)
        mem = psutil.virtual_memory()
        used_gb = mem.used / (1024 ** 3)
        total_gb = mem.total / (1024 ** 3)
        return (
            f"OS: {os_name} | CPU: {cpu_pct:.0f}% | "
            f"Memory: {mem.percent:.0f}% ({used_gb:.1f}/{total_gb:.1f} GB)"
        )
    except Exception as exc:
        return f"Error getting system stats: {exc}"


# --- Tool schemas (OpenAI function-calling format) --------------------------
GET_TIME_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current date, time, and day of the week.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

GET_SYSTEM_STATS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_system_stats",
        "description": "Get the operating system, CPU usage, and memory usage.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

# Registered by main.py at startup: (name, func, schema).
TOOLS = [
    {"name": "get_time", "func": get_time, "schema": GET_TIME_SCHEMA},
    {
        "name": "get_system_stats",
        "func": get_system_stats,
        "schema": GET_SYSTEM_STATS_SCHEMA,
    },
]
