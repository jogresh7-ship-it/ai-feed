# small-agent

A small, customizable AI agent that runs on your own computer. It uses a local language model through [Ollama](https://ollama.com), so there is **no account, no API key, and no data sent to a company's servers** after the one-time model download.

It can:

- search the web and read web pages
- open pages in your browser
- list folders and read text files on your computer
- remember things you tell it, and use the knowledge files you give it

You customize it with a system prompt, knowledge files, and memory.

## Setup (once)

1. Install Ollama from https://ollama.com and start it.
2. Download a model. The default in `config.json` is a small one that runs on most laptops:

   ```bash
   ollama pull qwen2.5:3b
   ```

   If your computer is slow, the agent still works with a smaller model. If it has more memory, try `qwen2.5:7b` and change `"model"` in `config.json` to match.

3. Download this project (or clone it) and go to the folder:

   ```bash
   cd small-agent
   ```

## Use

```bash
python3 agent.py chat                 # chat with the default agent
python3 agent.py ask "What is new in the Python 3.13 release?"
python3 agent.py list                 # list agents
python3 agent.py new-agent tutor      # create an agent
python3 agent.py --agent tutor chat
python3 agent.py --agent tutor teach notes.md          # add a knowledge file
python3 agent.py --agent tutor remember "Student is preparing for the SAT"
python3 agent.py --agent tutor show-prompt             # see exactly what the model receives
```

Inside `chat`: `/remember <text>` saves a memory, `/reset` clears the conversation, and `/exit` quits. When the model uses a tool, you see a line like `[tool] search_web {...}`.

## What it can do, and what it can't

- **Search and read the web:** `search_web` and `fetch_url`. Results depend on the search page's layout, which can change.
- **Open tabs:** `open_tab` opens a page in your browser.
- **Check folders and files:** `list_folder` and `read_file`. The agent can only read what you can read.
- **Not included yet:** making images, videos, games, or 3D models. These need separate local tools. Tell me which ones you want and I can add them.

Quality depends on the model. Small models make more mistakes and sometimes skip tools. Larger models do better if your computer can run them.

## Customize

- **Model and settings:** `config.json`. `tools_enabled` turns tools on or off.
- **Personality and rules:** `agents/<name>/system.md`.
- **Knowledge:** add files to `agents/<name>/knowledge/`.
- **Tools:** add a function to `agent_tools.py`, then add it to `TOOLS` and `RUNNERS`.

## Project layout

```
agent.py                 the agent loop and commands
agent_tools.py           the tools the model can call
config.json              model and settings
agents/default/system.md the default system prompt
agents/<name>/memory.jsonl, history/   created at runtime, not committed
```
