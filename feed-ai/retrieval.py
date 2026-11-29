#!/usr/bin/env python3
"""Answer by matching the user's message to the question/answer pairs Feed AI was taught.

This is not a language model writing new sentences. It finds the closest question it knows
and gives the answer written for it. If nothing is close enough, it says so.
The JavaScript version (app/retrieval.js) uses the same rules.

  python3 retrieval.py "hi"                      # try one message
  python3 retrieval.py --pairs data/lessons.txt  # use specific lesson files
"""

import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILES = [os.path.join(HERE, "data", "dialogue.txt"), os.path.join(HERE, "data", "lessons.txt")]
THRESHOLD = 0.4
STOP_WORDS = {"a", "an", "the", "is", "are", "am", "do", "does", "i", "you", "me", "my", "your", "to", "in",
              "it", "how", "what", "can", "be", "of", "for", "on", "so", "please", "tell", "give", "show",
              "that", "this", "with", "and", "or", "about", "there", "was", "will", "would", "should"}
ARITH = re.compile(r"^(?:what is |what's |how much is |calculate )?(-?\d+)\s*(\+|plus|-|minus|times|x|\*|divided by|/)\s*(-?\d+)\s*\??$")
NOT_SURE = "I do not know that yet. You can teach me: type  teach: your question => your answer"


def norm(text):
    text = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def trigrams(text):
    padded = f"  {text} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


def content_words(text):
    words = set(w for w in text.split() if w not in STOP_WORDS)
    return words or set(text.split())


def similarity(a, b):
    """Mix of content-word overlap and character trigram overlap. Robust to small typos."""
    ta, tb = content_words(a), content_words(b)
    if not ta or not tb:
        return 0.0
    word = len(ta & tb) / len(ta | tb)
    ga, gb = trigrams(a), trigrams(b)
    char = len(ga & gb) / len(ga | gb)
    return 0.6 * word + 0.4 * char


def parse_pairs(paths):
    pairs = []
    for path in paths:
        question = None
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line.startswith("User: "):
                    question = line[len("User: "):]
                elif line.startswith("Assistant: ") and question is not None:
                    pairs.append((question, line[len("Assistant: "):]))
                    question = None
    return pairs


def arithmetic(message):
    """Handle simple sums such as '2 plus 2' or '7 - 3' with a direct calculation."""
    m = ARITH.match(message.strip().lower())
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    if op in ("+", "plus"):
        result, sign = a + b, "plus"
    elif op in ("-", "minus"):
        result, sign = a - b, "minus"
    elif op in ("*", "x", "times"):
        result, sign = a * b, "times"
    else:
        if b == 0:
            return "You cannot divide by zero."
        result, sign = a / b, "divided by"
        if result == int(result):
            result = int(result)
    return f"{a} {sign} {b} is {result}."


def respond(pairs, message, threshold=THRESHOLD):
    """Return (answer, score). The answer is NOT_SURE when nothing is close enough."""
    arith = arithmetic(message)
    if arith is not None:
        return arith, 1.0
    query = norm(message)
    if not query:
        return "Please type something.", 0.0
    best, best_score = None, 0.0
    for question, answer in pairs:
        score = 1.0 if norm(question) == query else similarity(query, norm(question))
        if score > best_score:
            best, best_score = answer, score
    if best is None or best_score < threshold:
        return NOT_SURE, best_score
    return best, best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("message", nargs="*")
    parser.add_argument("--pairs", nargs="*", default=DEFAULT_FILES)
    args = parser.parse_args()
    pairs = parse_pairs(args.pairs)
    if not args.message:
        print(f"{len(pairs)} pairs loaded. Type a message (Ctrl+C to quit).")
        try:
            while True:
                reply, score = respond(pairs, input("you> "))
                print(f"agent> {reply}  [{score:.2f}]")
        except (EOFError, KeyboardInterrupt):
            print()
        return
    reply, score = respond(pairs, " ".join(args.message))
    print(f"{reply}  [{score:.2f}]")


if __name__ == "__main__":
    sys.exit(main())
