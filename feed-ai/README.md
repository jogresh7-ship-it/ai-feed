# Feed AI

Feed AI answers from the lessons it was taught. It runs in your browser or from the agent in `small-agent/`, with no outside model and no account.

## How it answers

It compares your message with the questions in `data/dialogue.txt` and `data/lessons.txt`, and gives the answer written for the closest question. Simple sums such as `2 plus 2` are calculated directly. If nothing is close enough, it says it does not know yet.

This is honest and predictable: it answers only what it was taught. It does not write new sentences. A text-generating model (`feed_lm.py`, a small transformer trained from scratch) is still in the repo, but its replies are not good enough to use yet.

## Use the app

Open `app/feed-ai.html` in any browser (double-click it). Type a message and press Send.

- `teach: your question => your answer` adds a new answer. It is saved in that browser.
- `forget all` removes the answers you taught.

## Use the agent

```bash
cd small-agent
python3 agent.py chat
```

## Teach it more (files)

Add lines to `data/lessons.txt` in this format, then rebuild the app:

```
User: how do I say goodbye in spanish
Assistant: Adios.
```

Rebuild the app with:

```bash
python3 build_app.py   # writes app/feed-ai.html with all lessons
```

Check matching from the command line:

```bash
python3 retrieval.py "say hello in french"
```

## Files

- `retrieval.py`: the matching logic (Python)
- `app/retrieval.js`: the same logic in JavaScript; both give identical answers
- `build_app.py`: builds the one-file app
- `data/`: the lessons
- `feed_lm.py`, `test_gradients.py`, `export_web.py`: the text-generating transformer and its checks

## Limits

It only knows what it was taught. It cannot learn from images or video yet.
