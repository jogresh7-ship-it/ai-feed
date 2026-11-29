# tiny-ai

A small language model that you train yourself, from nothing, on your own computer. It is written in pure NumPy with hand-written gradients, so it needs no PyTorch and no GPU.

## What it is, honestly

- It is a **character-level** model: it learns to predict the next character from the last 12 characters. It has about 97,000 parameters, which is tiny. Large assistants like Claude have billions.
- It **continues text**. It does not follow instructions, answer questions, or hold a conversation. Teaching it to be an assistant would need far more text and compute than this project has.
- It **does not** do games, 3D models, or code generation. Those need much larger models and training data.
- The `!` tools (`!ls`, `!read`, `!open`) are run **by you**, from the chat. The model does not call them yet.

What you do get: a real neural network you can train, retrain, teach with `/learn`, and inspect, plus a base to grow from.

## Setup

Requires Python 3.9+ and NumPy (`pip install numpy`).

## Use

```bash
python3 tiny_lm.py info                                   # model size and training progress
python3 tiny_lm.py generate --prompt "Once upon a time " # continue a piece of text
python3 tiny_lm.py chat                                   # chat, teach, and run tools
```

Inside `chat`:

| Command | What it does |
|---|---|
| any text | the model continues it |
| `/learn <text>` | adds the text to `data/learned.txt` and trains on it now |
| `/temp 0.5` | lower = more predictable, higher = more random |
| `!ls [folder]` | list a folder |
| `!read <file>` | show the start of a text file |
| `!open <url>` | open a web page in your browser |
| `/exit` | quit (the model is saved after every `/learn`) |

## Train it on your own text

Put plain-text files anywhere (stories, notes, public-domain books from Project Gutenberg, your own writing) and train:

```bash
python3 tiny_lm.py train data/*.txt --steps 60000 --save-every 2000
```

- Training watches a held-out slice of the text. It only saves a checkpoint when the validation loss improves, and it stops when that loss stops improving. This prevents memorizing.
- To keep training an existing model on new text, add `--resume`. Characters the model has never seen are dropped.
- More text is the biggest improvement you can make. The included demo uses about 300 KB of license text, so it produces legal-sounding output.

To train a larger model, raise `--hidden`, `--embed`, or `--context`. Bigger models need more text or they memorize.

## Files

```
tiny_lm.py      the model, training, generation, and chat
tools.py        the ! tools (folder listing, reading files, opening tabs)
model.npz       the trained model (created by training)
data/           your training text (learned.txt is added by /learn)
```

## Next steps

- Feed it much more text (tens of MB) and use a larger model. Quality improves with data.
- Add a word-level or subword tokenizer so it learns words instead of letters.
- Let the model choose tools: have it output a command such as `!open <url>` and have `chat` run it, after you approve.
- For real instruction-following, move to a transformer and a larger dataset, or use a pretrained model with your own fine-tuning.
