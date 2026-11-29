# small-agent

A small, customizable AI agent you can run from your own computer. It talks to Claude through the Anthropic API and lets you shape it with:

- **System prompts**: each agent has a `system.md` file with its instructions.
- **Reference knowledge**: drop `.md`, `.txt`, `.csv`, `.json`, or `.py` files into an agent's `knowledge/` folder and they are included in its context.
- **Memory**: facts you save with `/remember` persist between sessions.
- **Multiple agents**: each agent is its own folder, so you can have a tutor, a coder, a writing helper, and so on.

It uses only the Python standard library, so there is nothing to install beyond Python 3.9 or newer.

> Note on "training": this agent does not change the model's weights. It learns through the system prompt, the knowledge files, and memory, which is how most practical "custom" assistants work. Real fine-tuning is a separate process that needs model-provider access.

## Setup

1. Get an API key at the Anthropic Console and set it in your terminal:

   ```bash
   export ANTHROPIC_API_KEY=sk-ant-...
   ```

   On Windows PowerShell use `$env:ANTHROPIC_API_KEY="sk-ant-..."`.

2. Download the project from GitHub (the green **Code** button, then **Download ZIP**), or clone it:

   ```bash
   git clone https://github.com/YOUR-USERNAME/small-agent.git
   cd small-agent
   ```

## Use

```bash
python3 agent.py chat                 # talk to the default agent
python3 agent.py ask "Summarize X"    # one-off question
python3 agent.py list                 # list agents
python3 agent.py new-agent tutor      # create an agent
python3 agent.py --agent tutor chat   # chat with a specific agent
python3 agent.py --agent tutor teach notes.md   # add a knowledge file
python3 agent.py --agent tutor remember "Student is preparing for the SAT"
python3 agent.py --agent tutor show-prompt      # see exactly what the model receives
```

Inside `chat`: `/remember <text>` saves a memory, `/reset` clears the current conversation, and `/exit` quits. Each conversation is saved to `agents/<name>/history/`.

## Customize

- **Model and limits**: edit `config.json`. The default is `claude-haiku-5-5`. Change it to a larger model for harder tasks.
- **Personality and rules**: edit `agents/<name>/system.md`.
- **Knowledge**: add files to `agents/<name>/knowledge/`. Keep the total under `max_knowledge_chars`.

## Project layout

```
agent.py                 the agent (single file)
config.json              model and limits
agents/default/system.md the default system prompt
agents/default/knowledge/ reference files
agents/<name>/memory.jsonl, history/   created at runtime, not committed
```

## Ideas for next steps

- Add tools (for example, reading files or fetching web pages) by extending `call_claude` with tool-use blocks.
- Add a `knowledge/` search step so only relevant files are sent.
- Keep one agent per project folder and commit its `system.md` and `knowledge/` to Git.
