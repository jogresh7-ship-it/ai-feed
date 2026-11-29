"""Tools you can run from the chat with a leading '!'.

The model itself does not call these yet. They run only when you type them,
so they are a safe, simple starting point for adding real tool use later.
"""

import os
import webbrowser


def ls(path="."):
    path = os.path.expanduser(path)
    if not os.path.isdir(path):
        return f"Not a folder: {path}"
    entries = sorted(os.listdir(path))
    lines = []
    for name in entries[:200]:
        full = os.path.join(path, name)
        lines.append(name + ("/" if os.path.isdir(full) else f"  ({os.path.getsize(full):,} bytes)"))
    more = f"\n... and {len(entries) - 200} more" if len(entries) > 200 else ""
    return f"{path}:\n" + "\n".join(lines) + more if lines else f"{path} is empty"


def read(path, limit=2000):
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        return f"Not a file: {path}"
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read(limit)


def open_url(url):
    if not url.startswith(("http://", "https://")):
        return "Use a full address starting with https://"
    ok = webbrowser.open(url)
    return f"Opened {url}" if ok else f"Could not open a browser. Visit {url} yourself."


def run(command):
    """Run one '!' command. Input is the text after the '!'."""
    parts = command.strip().split(maxsplit=1)
    if not parts:
        return "Commands: !ls [folder], !read <file>, !open <url>"
    name, arg = parts[0], (parts[1] if len(parts) > 1 else "")
    if name == "ls":
        return ls(arg or ".")
    if name == "read":
        return read(arg) if arg else "Usage: !read <file>"
    if name == "open":
        return open_url(arg) if arg else "Usage: !open <url>"
    return f"Unknown tool '{name}'. Try !ls, !read, or !open."
