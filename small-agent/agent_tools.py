"""Tools that Claude can call from small-agent.

Each tool has a JSON schema (sent to Claude) and a Python function (run on your computer).
Add a tool by adding an entry to TOOLS and a function to RUNNERS.
"""

import html
import os
import re
import urllib.parse
import urllib.request
import webbrowser

MAX_CHARS = 8000
USER_AGENT = "Mozilla/5.0 (small-agent)"

TOOLS = [
    {
        "name": "search_web",
        "description": "Search the web. Returns the top result titles and links. Use it for recent or factual questions.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search terms"}},
            "required": ["query"],
        },
    },
    {
        "name": "fetch_url",
        "description": "Download a web page and return its readable text.",
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "Full https:// address"}},
            "required": ["url"],
        },
    },
    {
        "name": "open_tab",
        "description": "Open a web page in the user's browser so they can see it.",
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "Full https:// address"}},
            "required": ["url"],
        },
    },
    {
        "name": "list_folder",
        "description": "List the files and subfolders in a folder on the user's computer.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Folder path, e.g. ~/Documents"}},
            "required": ["path"],
        },
    },
    {
        "name": "read_file",
        "description": "Read the start of a text file on the user's computer.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "File path"}},
            "required": ["path"],
        },
    },
]


def _get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _strip_html(raw):
    raw = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
    text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))
    return re.sub(r"\s+", " ", text).strip()


def search_web(query):
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    page = _get(url)
    results = []
    for match in re.finditer(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', page, re.S):
        link = html.unescape(match.group(1))
        if "uddg=" in link:
            link = urllib.parse.unquote(urllib.parse.parse_qs(urllib.parse.urlparse(link).query).get("uddg", [link])[0])
        title = _strip_html(match.group(2))
        results.append(f"- {title}\n  {link}")
        if len(results) == 8:
            break
    return "\n".join(results) if results else "No results found."


def fetch_url(url):
    if not url.startswith(("http://", "https://")):
        return "Error: use a full address starting with https://"
    text = _strip_html(_get(url))
    return text[:MAX_CHARS] + (" ...[truncated]" if len(text) > MAX_CHARS else "")


def open_tab(url):
    if not url.startswith(("http://", "https://")):
        return "Error: use a full address starting with https://"
    return f"Opened {url}" if webbrowser.open(url) else f"Could not open a browser. Visit {url} yourself."


def list_folder(path):
    path = os.path.expanduser(path)
    if not os.path.isdir(path):
        return f"Error: not a folder: {path}"
    entries = sorted(os.listdir(path))[:200]
    return "\n".join(name + ("/" if os.path.isdir(os.path.join(path, name)) else "") for name in entries) or "(empty)"


def read_file(path):
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        return f"Error: not a file: {path}"
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read(MAX_CHARS)


RUNNERS = {
    "search_web": lambda a: search_web(a["query"]),
    "fetch_url": lambda a: fetch_url(a["url"]),
    "open_tab": lambda a: open_tab(a["url"]),
    "list_folder": lambda a: list_folder(a["path"]),
    "read_file": lambda a: read_file(a["path"]),
}


def run_tool(name, args):
    if name not in RUNNERS:
        return f"Error: unknown tool {name}"
    try:
        return RUNNERS[name](args)
    except Exception as exc:  # report the failure to Claude instead of crashing
        return f"Error: {exc}"
