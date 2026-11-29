// Feed AI answer matching. Same rules as retrieval.py, so both give the same answers.
(function (root) {
  var THRESHOLD = 0.4;
  var STOP = new Set(["a", "an", "the", "is", "are", "am", "do", "does", "i", "you", "me", "my", "your", "to", "in",
    "it", "how", "what", "can", "be", "of", "for", "on", "so", "please", "tell", "give", "show",
    "that", "this", "with", "and", "or", "about", "there", "was", "will", "would", "should"]);
  var ARITH = /^(?:what is |what's |how much is |calculate )?(-?\d+)\s*(\+|plus|-|minus|times|x|\*|divided by|\/)\s*(-?\d+)\s*\??$/;
  var NOT_SURE = "I do not know that yet. You can teach me: type  teach: your question => your answer";

  function norm(text) {
    return text.toLowerCase().replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();
  }

  function trigrams(text) {
    var padded = "  " + text + " ";
    var set = new Set();
    for (var i = 0; i + 3 <= padded.length; i++) set.add(padded.substr(i, 3));
    return set;
  }

  function jaccard(a, b) {
    var inter = 0;
    a.forEach(function (x) { if (b.has(x)) inter++; });
    var union = a.size + b.size - inter;
    return union === 0 ? 0 : inter / union;
  }

  // Python's str.split() splits on runs of whitespace and drops empties; norm() output has single spaces.
  function words(text) { return text.split(" ").filter(function (w) { return w.length > 0; }); }

  function contentWords(text) {
    var all = words(text);
    var kept = new Set(all.filter(function (w) { return !STOP.has(w); }));
    return kept.size ? kept : new Set(all);
  }

  function similarity(a, b) {
    var ta = contentWords(a), tb = contentWords(b);
    if (ta.size === 0 || tb.size === 0) return 0;
    return 0.6 * jaccard(ta, tb) + 0.4 * jaccard(trigrams(a), trigrams(b));
  }

  function arithmetic(message) {
    var m = ARITH.exec(message.trim().toLowerCase());
    if (!m) return null;
    var a = parseInt(m[1], 10), op = m[2], b = parseInt(m[3], 10), result, sign;
    if (op === "+" || op === "plus") { result = a + b; sign = "plus"; }
    else if (op === "-" || op === "minus") { result = a - b; sign = "minus"; }
    else if (op === "*" || op === "x" || op === "times") { result = a * b; sign = "times"; }
    else {
      if (b === 0) return "You cannot divide by zero.";
      result = a / b; sign = "divided by";
      if (Number.isInteger(result)) result = result;
    }
    return a + " " + sign + " " + b + " is " + result + ".";
  }

  // pairs: array of {q, a}. Returns {answer, score}.
  function respond(pairs, message, threshold) {
    if (threshold === undefined) threshold = THRESHOLD;
    var arith = arithmetic(message);
    if (arith !== null) return { answer: arith, score: 1.0 };
    var query = norm(message);
    if (!query) return { answer: "Please type something.", score: 0.0 };
    var best = null, bestScore = 0.0;
    for (var i = 0; i < pairs.length; i++) {
      var qn = norm(pairs[i].q);
      var score = qn === query ? 1.0 : similarity(query, qn);
      if (score > bestScore) { best = pairs[i].a; bestScore = score; }
    }
    if (best === null || bestScore < threshold) return { answer: NOT_SURE, score: bestScore };
    return { answer: best, score: bestScore };
  }

  // Parse "User: ..." / "Assistant: ..." text into pairs.
  function parsePairs(text) {
    var pairs = [], question = null;
    text.split("\n").forEach(function (raw) {
      var line = raw.trim();
      if (line.indexOf("User: ") === 0) question = line.slice(6);
      else if (line.indexOf("Assistant: ") === 0 && question !== null) {
        pairs.push({ q: question, a: line.slice(11) });
        question = null;
      }
    });
    return pairs;
  }

  var api = { respond: respond, parsePairs: parsePairs, arithmetic: arithmetic, norm: norm, NOT_SURE: NOT_SURE };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.FeedRetrieval = api;
})(typeof window !== "undefined" ? window : globalThis);
