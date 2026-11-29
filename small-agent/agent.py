#!/usr/bin/env python3
"""A small, customizable AI agent that runs on your own computer.

It talks to a local model served by Ollama (https://ollama.com). No account or API key.
Setup is one time: install Ollama, then run `ollama pull <model>` (see config.json).

You customize it with:
  - a system prompt        agents/<name>/system.md
  - reference knowledge    agents/<name>/knowledge/  (any .md/.txt/.csv/.json/.py files)
  - long-term memory       agents/<name>/memory.jsonl (added with /remember or `remember`)
  - settings               config.json

Uses only the Python standard library.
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
KNOWLEDGE_EXTENSIONS = {".md", ".txt", ".csv", ".json", ".py"}

DEFAULT_CONFIG = {
    "backend": "feed",               # "feed" = our own model in ../feed-ai, "ollama" = local Ollama
    "feed_model": "model.npz",
    "feed_reply_chars": 120,
    "feed_temperature": 0.6,
    "model": "qwen2.5:3b",
    "ollama_url": "http://localhost:11434",
    "tools_enabled": True,
    "max_tokens": 1024,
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


def local_tool_specs():
    """Convert the tool list into the format Ollama expects."""
    return [
        {
            "type": "function",
            "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]},
        }
        for t in agent_tools.TOOLS
    ]


def call_local(system, messages, cfg):
    """Ask the local model (served by Ollama on this computer). No account or API key needed."""
    body = {
        "model": cfg["model"],
        "messages": [{"role": "system", "content": system}] + messages,
        "stream": False,
        "options": {"num_predict": cfg["max_tokens"]},
    }
    if cfg.get("tools_enabled", True):
        body["tools"] = local_tool_specs()
    req = urllib.request.Request(
        cfg["ollama_url"].rstrip("/") + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        sys.exit(f"Ollama error {e.code}: {e.read().decode('utf-8', errors='replace')}\n"
                 f"Check the model name in config.json, and run: ollama pull {cfg['model']}")
    except urllib.error.URLError:
        sys.exit("Could not reach Ollama. Install it from https://ollama.com, start it, "
                 f"then run: ollama pull {cfg['model']}")


FEED_DIR = ROOT.parent / "feed-ai"


def feed_reply(messages, cfg):
    """Reply with Feed AI, the transformer trained from scratch in this repo. No outside model."""
    sys.path.insert(0, str(FEED_DIR))
    import feed_lm  # noqa: E402  (imported here so the Ollama path does not need NumPy)

    model_file = FEED_DIR / cfg.get("feed_model", "model.npz")
    if not model_file.exists():
        sys.exit(f"No trained model at {model_file}. Train one with: python3 feed_lm.py train data/*.txt")
    model = feed_lm.FeedLM.load(str(model_file))

    transcript = "".join(
        ("User: " if m["role"] == "user" else "Assistant: ") + m["content"] + "\n"
        for m in messages[-6:]
    )
    prompt = transcript + "Assistant: "
    text = feed_lm.sample_text(model, prompt, cfg["feed_reply_chars"], cfg["feed_temperature"], 8)[len(prompt):]
    reply = text.split("\n")[0].strip()
    return reply or "(no reply)"


def run_turn(system, messages, cfg, max_steps=8):
    """Ask the model, run any tools it requests, and repeat until it gives a final answer.

    `messages` is extended in place with the tool calls and results. Returns the final text.
    """
    if cfg.get("backend") == "feed":
        reply = feed_reply(messages, cfg)
        messages.append({"role": "assistant", "content": reply})
        return reply

    for _ in range(max_steps):
        msg = call_local(system, messages, cfg)["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content", "")

        messages.append({"role": "assistant", "content": msg.get("content", ""), "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            args = call["function"].get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            print(f"  [tool] {name} {json.dumps(args, ensure_ascii=False)}")
            messages.append({"role": "tool", "tool_name": name,
                             "content": agent_tools.run_tool(name, args)})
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
    engine = "Feed AI (our own model)" if cfg.get("backend") == "feed" else f"Ollama model {cfg['model']}"
    print(f"Chatting with '{adir.name}' using {engine}.")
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
