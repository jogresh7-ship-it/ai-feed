#!/usr/bin/env python3
"""Build app/feed-ai.html: one self-contained file with the model, the logo, and the chat app.

Double-click the result to open it in any browser. No install, no internet needed.
Run after training and export_web.py:  python3 build_app.py
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "app")


def read(name):
    with open(os.path.join(APP, name), encoding="utf-8") as f:
        return f.read()


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Feed AI</title>
<style>
  :root { --bg:#0f1115; --panel:#171a21; --text:#e8eaf0; --muted:#8a90a0; --accent:#7c3aed; --user:#2563eb; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; }
  header { display:flex; align-items:center; gap:12px; padding:12px 16px; border-bottom:1px solid #242833; }
  header svg { width:40px; height:40px; }
  header h1 { font-size:18px; margin:0; }
  header small { color:var(--muted); display:block; font-size:12px; }
  #log { flex:1; overflow-y:auto; padding:16px; display:flex; flex-direction:column; gap:10px; }
  .msg { max-width:80%; padding:10px 14px; border-radius:14px; line-height:1.4; white-space:pre-wrap; word-wrap:break-word; }
  .user { align-self:flex-end; background:var(--user); }
  .bot { align-self:flex-start; background:var(--panel); border:1px solid #242833; }
  form { display:flex; gap:8px; padding:12px; border-top:1px solid #242833; }
  input { flex:1; padding:12px; border-radius:10px; border:1px solid #2c3140; background:var(--panel); color:var(--text); font-size:16px; }
  button { padding:12px 18px; border:0; border-radius:10px; background:var(--accent); color:white; font-size:16px; cursor:pointer; }
  button:disabled { opacity:.5; }
  .note { color:var(--muted); font-size:12px; text-align:center; padding:0 12px 10px; }
</style>
</head>
<body>
<header>
  __LOGO__
  <div>
    <h1>Feed AI</h1>
    <small>Answers from what it was taught. Runs in your browser.</small>
  </div>
</header>
<div id="log"></div>
<form id="form">
  <input id="input" autocomplete="off" placeholder="Say hi, ask for the alphabet, or ask about code..." autofocus>
  <button id="send">Send</button>
</form>
<div class="note">Type <b>teach: your question =&gt; your answer</b> to add something new. Type <b>forget all</b> to remove what you taught.</div>
<script>
__RETRIEVAL_JS__
</script>
<script>
const BASE_PAIRS = __PAIRS_JSON__;
const TAUGHT_KEY = "feedai.taught";
function taught() {
  try { return JSON.parse(localStorage.getItem(TAUGHT_KEY) || "[]"); } catch (e) { return []; }
}
function saveTaught(list) {
  try { localStorage.setItem(TAUGHT_KEY, JSON.stringify(list)); } catch (e) { /* storage not available */ }
}
const history = [];
const log = document.getElementById("log");
const form = document.getElementById("form");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");

function add(text, who) {
  const div = document.createElement("div");
  div.className = "msg " + who;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

add("Hi, I am Feed AI. Try: say hello, teach me the alphabet, count to five, or write hello world in python.", "bot");

function answer(text) {
  const teach = /^teach:\s*(.+?)\s*=>\s*(.+)$/i.exec(text.trim());
  if (teach) {
    const list = taught();
    list.push({ q: teach[1], a: teach[2] });
    saveTaught(list);
    return "Got it. When you say \"" + teach[1] + "\", I will answer \"" + teach[2] + "\".";
  }
  if (/^forget all$/i.test(text.trim())) {
    saveTaught([]);
    return "I forgot what you taught me. My built-in lessons are still here.";
  }
  // Taught answers come first, so they win ties with built-in lessons.
  return FeedRetrieval.respond(taught().concat(BASE_PAIRS), text).answer;
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  add(text, "user");
  history.push({ role: "user", content: text });
  sendBtn.disabled = true;
  // Let the page paint before the (short) computation starts.
  setTimeout(() => {
    const reply = answer(text);
    history.push({ role: "assistant", content: reply });
    add(reply, "bot");
    sendBtn.disabled = false;
    input.focus();
  }, 20);
});
</script>
</body>
</html>
"""


def main():
    import json
    import sys

    sys.path.insert(0, HERE)
    import retrieval  # noqa: E402

    logo = read("logo.svg").replace('<?xml version="1.0"?>', "").strip()
    logo = logo.replace("<svg ", '<svg width="40" height="40" ', 1)
    retrieval_js = read("retrieval.js")
    pairs = retrieval.parse_pairs(retrieval.DEFAULT_FILES)
    pairs_json = json.dumps([{"q": q, "a": a} for q, a in pairs], ensure_ascii=False)
    html = (PAGE.replace("__LOGO__", logo)
                .replace("__RETRIEVAL_JS__", retrieval_js)
                .replace("__PAIRS_JSON__", pairs_json))
    print(f"embedded {len(pairs)} lessons")
    out = os.path.join(APP, "feed-ai.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {out} ({os.path.getsize(out):,} bytes)")


if __name__ == "__main__":
    main()
