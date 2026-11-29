# Feed AI

A small AI trained from scratch: a character-level transformer written in NumPy, with the training code and a browser version.

## Use the app

Open `app/feed-ai.html` in any browser (double-click it). It is one file with the model, the logo, and the chat included. No install and no internet needed.

## Train it yourself

```bash
python3 feed_lm.py train data/pretrain/* data/dialogue.txt data/lessons.txt --steps 4000   # first stage
python3 feed_lm.py train data/dialogue.txt data/lessons.txt --resume --steps 4000 --lr 1e-3  # fine-tune
python3 feed_lm.py generate --prompt "User: say hello\nAssistant: "
```

Training stops by itself when the held-out loss stops improving, and it keeps the best checkpoint.

## Rebuild the app after training

```bash
python3 export_web.py   # writes app/model.json
python3 build_app.py    # writes app/feed-ai.html
```

## Check the math

```bash
python3 test_gradients.py   # compares every hand-written gradient with a numerical estimate
```

## Files

- `feed_lm.py`: the model, training, and sampling
- `test_gradients.py`: gradient check
- `export_web.py`, `build_app.py`: build the browser app
- `app/feed.js`: the same model in JavaScript
- `app/logo.svg`: the logo
- `data/`: training text (general English in `pretrain/`, dialogue and lessons in the other files)

## Limits

It learns from text only. It cannot learn from images or video yet. Its replies are short and often wrong, because the training data is small. More and better examples are the biggest improvement you can make.
