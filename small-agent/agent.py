#!/usr/bin/env python3
"""A small, customizable AI agent built on the Anthropic Messages API.

You customize it with:
  - a system prompt        agents/<name>/system.md
  - reference knowledge    agents/<name>/knowledge/  (any .md/.txt/.csv/.json/.py files)
  - long-term memory       agents/<name>/memory.jsonl (added with /remember or `remember`)
  - settings               config.json

Uses only the Python standard library. Set your key first:
  export ANTHROPIC_API_KEY=sk-ant-...
"""

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

import agent_tools

ROOT = Path(__file__).resolve().parent
AGENTS_DIR = ROOT / "agents"
CONFIG_PATH = ROOT / "config.json"
API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
KNOWLEDGE_EXTENSIONS = {".md", ".txt", ".csv", ".json", ".py"}

DEFAULT_CONFIG = {
    "model": "claude-haiku-5-5",
    "max_tokens": 2048,
    "max_knowledge_chars": 60000,
    "memory_items_in_prompt": 50,
    "history_turns_sent": 20,
}

DEFAULT_SYSTEM_PROMPT = """You are a helpful, honest assistant. Answer clearly and concisely.
If you do not know something, say so instead of guessing.
"""


def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    return cfg


def agent_dir(name):
    d = AGENTS_DIR / name
    if not d.is_dir():
        sys.exit(f"No agent named '{name}'. Create it with: python3 agent.py new-agent {name}")
    return d


def read_knowledge(kdir, limit):
    if not kdir.is_dir():
        return ""
    blocks, used = [], 0
    for path in sorted(kdir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in KNOWLEDGE_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        block = f"## {path.relative_to(kdir)}\n\n{text}"
        if used + len(block) > limit:
            blocks.append(f"(Skipped {path.name}: knowledge size limit reached. Raise max_knowledge_chars in config.json.)")
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def read_memories(path):
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entries.append(json.loads(line))
    return entries


def add_memory(adir, text):
    entry = {"time": now_iso(), "text": text.strip()}
    with (adir / "memory.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def build_system_prompt(adir, cfg):
    prompt_file = adir / "system.md"
    base = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else DEFAULT_SYSTEM_PROMPT
    parts = [base.strip()]

    knowledge = read_knowledge(adir / "knowledge", cfg["max_knowledge_chars"])
    if knowledge:
        parts.append("# Reference knowledge\n\nUse this material when it is relevant.\n\n" + knowledge)

    memories = read_memories(adir / "memory.jsonl")[-cfg["memory_items_in_prompt"]:]
    if memories:
        lines = "\n".join(f"- {m['text']}" for m in memories)
        parts.append("# Things to remember\n\n" + lines)

    return "\n\n".join(parts)


def trim_history(history, cfg):
    recent = history[-cfg["history_turns_sent"]:]
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    return recent


def call_api(system, messages, cfg):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("ANTHROPIC_API_KEY is not set. Run: export ANTHROPIC_API_KEY=sk-ant-...")

    body = json.dumps({
        "model": cfg["model"],
        "max_tokens": cfg["max_tokens"],
        "system": system,
        "messages": messages,
        "tools": agent_tools.TOOLS if cfg.get("tools_enabled", True) else [],
    }).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=body,
        method="POST",
        headers={
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": API_VERSION,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        sys.exit(f"API error {e.code}: {e.read().decode('utf-8', errors='replace')}")
    except urllib.error.URLError as e:
        sys.exit(f"Network error: {e.reason}")
    return data


def run_turn(system, messages, cfg, max_steps=8):
    """Call Claude, run any tools it asks for, and repeat until it gives a final answer.

    `messages` is extended in place with the tool calls and results. Returns the final text.
    """
    for _ in range(max_steps):
        data = call_api(system, messages, cfg)
        content = data.get("content", [])
        if data.get("stop_reason") != "tool_use":
            return "".join(b.get("text", "") for b in content if b.get("type") == "text")

        messages.append({"role": "assistant", "content": content})
        results = []
        for block in content:
            if block.get("type") == "tool_use":
                print(f"  [tool] {block['name']} {json.dumps(block.get('input', {}), ensure_ascii=False)}")
                output = agent_tools.run_tool(block["name"], block.get("input", {}))
                results.append({"type": "tool_result", "tool_use_id": block["id"], "content": output})
        messages.append({"role": "user", "content": results})
    return "(Stopped after too many tool steps. Ask again with a narrower question.)"


def save_log(adir, history):
    if not history:
        return
    log_dir = adir / "history"
    log_dir.mkdir(exist_ok=True)
    name = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + ".json"
    (log_dir / name).write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Conversation saved to agents/{adir.name}/history/{name}")


def chat(adir, cfg):
    history = []
    print(f"Chatting with '{adir.name}' using {cfg['model']}.")
    print("Commands: /remember <text>   /reset   /exit\n")
    try:
        while True:
            try:
                user = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user:
                continue
            if user == "/exit":
                break
            if user == "/reset":
                history = []
                print("History cleared.\n")
                continue
            if user.startswith("/remember "):
                add_memory(adir, user[len("/remember "):])
                print("Saved to memory.\n")
                continue

            working = trim_history(history, cfg) + [{"role": "user", "content": user}]
            reply = run_turn(build_system_prompt(adir, cfg), working, cfg)
            history.append({"role": "user", "content": user})
            history.append({"role": "assistant", "content": reply})
            print(f"agent> {reply}\n")
    finally:
        save_log(adir, history)


def ask(adir, cfg, text):
    reply = run_turn(build_system_prompt(adir, cfg), [{"role": "user", "content": text}], cfg)
    print(reply)


def new_agent(name):
    d = AGENTS_DIR / name
    if d.exists():
        sys.exit(f"Agent '{name}' already exists.")
    (d / "knowledge").mkdir(parents=True)
    (d / "system.md").write_text(DEFAULT_SYSTEM_PROMPT, encoding="utf-8")
    print(f"Created agents/{name}/. Edit system.md and add files to knowledge/.")


def teach(adir, file_path):
    src = Path(file_path).expanduser()
    if not src.is_file():
        sys.exit(f"File not found: {src}")
    if src.suffix.lower() not in KNOWLEDGE_EXTENSIONS:
        sys.exit(f"Unsupported type {src.suffix}. Use one of: {', '.join(sorted(KNOWLEDGE_EXTENSIONS))}")
    dest = adir / "knowledge"
    dest.mkdir(exist_ok=True)
    shutil.copy(src, dest / src.name)
    print(f"Added {src.name} to agents/{adir.name}/knowledge/")


def main():
    parser = argparse.ArgumentParser(description="A small customizable AI agent.")
    parser.add_argument("--agent", default="default", help="agent folder name under agents/")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("chat", help="interactive chat")
    p_ask = sub.add_parser("ask", help="send one message and print the reply")
    p_ask.add_argument("text", nargs="+")
    p_new = sub.add_parser("new-agent", help="create a new agent folder")
    p_new.add_argument("name")
    p_rem = sub.add_parser("remember", help="store a fact in the agent's memory")
    p_rem.add_argument("text", nargs="+")
    p_teach = sub.add_parser("teach", help="copy a file into the agent's knowledge folder")
    p_teach.add_argument("file")
    sub.add_parser("show-prompt", help="print the full system prompt without calling the API")
    sub.add_parser("list", help="list agents")

    args = parser.parse_args()
    cfg = load_config()

    if args.cmd == "list":
        for d in sorted(AGENTS_DIR.iterdir()) if AGENTS_DIR.is_dir() else []:
            if d.is_dir():
                print(d.name)
    elif args.cmd == "new-agent":
        new_agent(args.name)
    elif args.cmd == "chat":
        chat(agent_dir(args.agent), cfg)
    elif args.cmd == "ask":
        ask(agent_dir(args.agent), cfg, " ".join(args.text))
    elif args.cmd == "remember":
        add_memory(agent_dir(args.agent), " ".join(args.text))
        print("Saved to memory.")
    elif args.cmd == "teach":
        teach(agent_dir(args.agent), args.file)
    elif args.cmd == "show-prompt":
        print(build_system_prompt(agent_dir(args.agent), cfg))


if __name__ == "__main__":
    main()
