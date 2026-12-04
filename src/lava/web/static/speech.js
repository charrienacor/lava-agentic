/* LavaSpeech — the text a voice should SAY, not the markup it draws.
 *
 * The browser's fallback voice gets the same treatment as the server's
 * Piper voice: the chat's formatting rules are DATA (config/markup.yaml,
 * served as /markup.json), so this module applies them backwards —
 * render() wraps the first capture in a tag, speakable() keeps that
 * capture and drops the delimiters. Add a rule to markup.yaml and the
 * spoken text follows it; no Markdown delimiter list lives here.
 *
 * Math is the one thing the rules do not cover. format_answer ships
 * \(...\) / \[...\] segments for KaTeX; mathToSpeech() reads the same
 * generic LaTeX — fractions, roots, scripts, operators, Greek,
 * functions and accents — as words instead of backslashes.
 *
 * This file is also loadable under node (module.exports) so the python
 * tests can exercise it with the same rules the page receives.
 */
"use strict";

(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) {
    module.exports = api;                 // node: the test harness
  } else {
    root.LavaSpeech = api;                // the browser page
  }
})(typeof self !== "undefined" ? self : globalThis, function (root) {

  const GREEK = {
    alpha: "alpha", beta: "beta", gamma: "gamma", delta: "delta",
    epsilon: "epsilon", varepsilon: "epsilon", zeta: "zeta", eta: "eta",
    theta: "theta", vartheta: "theta", iota: "iota", kappa: "kappa",
    lambda: "lambda", mu: "mu", nu: "nu", xi: "xi", pi: "pi",
    varpi: "pi", rho: "rho", sigma: "sigma", tau: "tau",
    upsilon: "upsilon", phi: "phi", varphi: "phi", chi: "chi",
    psi: "psi", omega: "omega", Gamma: "Gamma", Delta: "Delta",
    Theta: "Theta", Lambda: "Lambda", Xi: "Xi", Pi: "Pi",
    Sigma: "Sigma", Upsilon: "Upsilon", Phi: "Phi", Psi: "Psi",
    Omega: "Omega",
  };

  const COMMANDS = {
    sin: "sine", cos: "cosine", tan: "tangent", cot: "cotangent",
    sec: "secant", csc: "cosecant", arcsin: "arc sine",
    arccos: "arc cosine", arctan: "arc tangent", log: "log",
    ln: "natural log", exp: "exponential", lim: "limit",
    max: "maximum", min: "minimum", det: "determinant", gcd: "G C D",
    mod: "modulo", bmod: "modulo",
    times: "times", cdot: "times", div: "divided by",
    pm: "plus or minus", mp: "minus or plus",
    leq: "less than or equal to", le: "less than or equal to",
    geq: "greater than or equal to", ge: "greater than or equal to",
    neq: "not equal to", ne: "not equal to", approx: "approximately",
    sim: "similar to", simeq: "approximately", equiv: "equivalent to",
    propto: "proportional to", infty: "infinity", partial: "partial",
    nabla: "nabla", to: "approaches", rightarrow: "approaches",
    leftarrow: "left arrow", leftrightarrow: "left and right arrow",
    Rightarrow: "implies", Leftarrow: "is implied by",
    Leftrightarrow: "if and only if", mapsto: "maps to",
    in: "in", notin: "not in", ni: "contains", subset: "subset of",
    subseteq: "subset of or equal to", supset: "superset of",
    supseteq: "superset of or equal to", cup: "union",
    cap: "intersection", emptyset: "empty set", varnothing: "empty set",
    forall: "for all", exists: "there exists", angle: "angle",
    perp: "perpendicular to", parallel: "parallel to",
    degree: "degrees", circ: "degrees", ldots: "ellipsis",
    cdots: "ellipsis", dots: "ellipsis", vdots: "ellipsis",
    ddots: "ellipsis", quad: " ", qquad: " ", left: "", right: "",
    big: "", Big: "", bigg: "", Bigg: "", bigl: "", bigr: "",
    Bigl: "", Bigr: "", textstyle: "", displaystyle: "",
    scriptstyle: "", limits: "", nolimits: "",
  };

  const UNICODE = {
    "≤": " less than or equal to ", "≥": " greater than or equal to ",
    "≈": " approximately ", "≠": " not equal to ",
    "±": " plus or minus ", "∓": " minus or plus ", "×": " times ",
    "·": " times ", "⋅": " times ", "÷": " divided by ",
    "−": " minus ", "∞": " infinity ", "√": " square root of ",
    "∂": " partial ", "∇": " nabla ", "∑": " sum of ",
    "∏": " product of ", "∫": " integral of ",
    "∮": " contour integral of ", "∈": " in ", "∉": " not in ",
    "⊆": " subset of ", "⊂": " subset of ", "⊇": " superset of ",
    "⊃": " superset of ", "∩": " intersection ", "∪": " union ",
    "∅": " empty set ", "→": " approaches ", "←": " left arrow ",
    "↔": " left and right arrow ", "⇒": " implies ",
    "⇐": " is implied by ", "⇔": " if and only if ", "π": " pi ",
  };

  const OPERATORS = {
    "=": " equals ", "<": " less than ", ">": " greater than ",
    "+": " plus ", "-": " minus ", "*": " times ", "/": " divided by ",
    "%": " percent ", "!": " factorial ", "&": ", ",
  };

  /* ------------------------------------------------------------------ */
  /* markup rules -> plain text (the inverse of markup.js render)      */
  /* ------------------------------------------------------------------ */

  function engine() {
    if (typeof module === "object" && module.exports) {
      try { return require("./markup.js"); } catch (e) { /* browser */ }
    }
    return root.LavaMarkup;
  }

  function stripRules(text, rules) {
    const M = engine();
    if (!M || !Array.isArray(rules) || !rules.length) return text;
    let built;
    try { built = M.compile(rules); } catch (e) { return text; }
    if (!built || !built.re || !built.slots.length) return text;
    try {
      return text.replace(built.re, function () {
        const args = arguments;
        for (let s = 0; s < built.slots.length; s++) {
          const slot = built.slots[s];
          if (args[slot.base] === undefined) continue;
          for (let g = slot.base + 1; g <= slot.base + slot.caps; g++) {
            if (args[g] !== undefined) return args[g];
          }
        }
        return args[0];                // unreachable; safety
      });
    } catch (e) {
      return text;                     // speech must never break a turn
    }
  }

  /* ------------------------------------------------------------------ */
  /* a small generic LaTeX reader                                       */
  /* ------------------------------------------------------------------ */

  function group(text, start) {
    if (start >= text.length || text[start] !== "{") return [null, start];
    let depth = 0;
    for (let i = start; i < text.length; i++) {
      if (text[i] === "{") depth++;
      else if (text[i] === "}") {
        depth--;
        if (depth === 0) return [text.slice(start + 1, i), i + 1];
      }
    }
    return [null, text.length];
  }

  function commandName(match) {
    return match.slice(1).split("{")[0].trim();
  }

  function replaceBraced(text, names, fn) {
    const re = new RegExp("\\\\(?:" + names.join("|") + ")\\s*\\{", "g");
    let out = "", pos = 0, m;
    while ((m = re.exec(text)) !== null) {
      out += text.slice(pos, m.index);
      const at = m.index + m[0].length - 1;
      const [body, end] = group(text, at);
      if (body === null) {
        out += text.slice(m.index, m.index + m[0].length);
        pos = m.index + m[0].length;
      } else {
        out += fn(commandName(m[0]), body);
        pos = end;
      }
      re.lastIndex = pos;
    }
    out += text.slice(pos);
    return out;
  }

  function replaceFrac(text) {
    let out = "", pos = 0;
    for (;;) {
      const at = text.indexOf("\\frac", pos);
      if (at < 0) { out += text.slice(pos); break; }
      out += text.slice(pos, at);
      let i = at + 5;
      while (i < text.length && /\s/.test(text[i])) i++;
      const [num, afterNum] = group(text, i);
      if (num === null) { out += "\\frac"; pos = i; continue; }
      let j = afterNum;
      while (j < text.length && /\s/.test(text[j])) j++;
      const [den, end] = group(text, j);
      if (den === null) { out += num; pos = afterNum; continue; }
      out += num + " over " + den;
      pos = end;
    }
    return out;
  }

  function replaceSqrt(text) {
    let out = "", pos = 0;
    for (;;) {
      const at = text.indexOf("\\sqrt", pos);
      if (at < 0) { out += text.slice(pos); break; }
      out += text.slice(pos, at);
      let i = at + 5;
      while (i < text.length && /\s/.test(text[i])) i++;
      let index = "";
      if (text[i] === "[") {
        const close = text.indexOf("]", i + 1);
        if (close > i) { index = text.slice(i + 1, close).trim(); i = close + 1; }
      }
      while (i < text.length && /\s/.test(text[i])) i++;
      let body = null, end = i;
      if (text[i] === "{") {
        [body, end] = group(text, i);
      } else if (i < text.length && /[A-Za-z0-9]/.test(text[i])) {
        body = text[i];
        end = i + 1;
      }
      if (body === null) { out += "square root of "; pos = end; continue; }
      out += (index ? index + "th root of " : "square root of ") + body;
      pos = end;
    }
    return out;
  }

  const ACCENTS = {
    bar: "{0} bar", overline: "{0} bar", hat: "{0} hat",
    widehat: "{0} hat", tilde: "{0} tilde", widetilde: "{0} tilde",
    vec: "vector {0}", dot: "{0} dot", ddot: "{0} double dot",
  };

  function replaceAccents(text) {
    text = replaceBraced(text, Object.keys(ACCENTS),
      (name, arg) => ACCENTS[name].replace("{0}", arg));
    return text.replace(/\\(bar|overline|hat|widehat|tilde|widetilde|vec|dot|ddot)\s+([A-Za-z0-9])/g,
      (m, name, arg) => ACCENTS[name].replace("{0}", arg));
  }

  function replaceWrappers(text) {
    return replaceBraced(text,
      ["text", "textrm", "textnormal", "mbox", "mathrm", "mathbf",
       "mathit", "mathsf", "mathtt", "mathbb", "mathcal", "operatorname"],
      (name, arg) => arg);
  }

  const BIG_OPS = { sum: "sum", prod: "product", int: "integral",
                    oint: "contour integral" };

  function replaceBigOps(text) {
    const re = /\\(sum|prod|int|oint)(?![A-Za-z])/g;
    let out = "", pos = 0, m;
    while ((m = re.exec(text)) !== null) {
      out += text.slice(pos, m.index);
      const name = BIG_OPS[m[1]];
      let i = re.lastIndex, sub = "", sup = "";
      for (;;) {
        while (i < text.length && /\s/.test(text[i])) i++;
        if (text[i] === "_" && !sub) {
          i++;
          while (i < text.length && /\s/.test(text[i])) i++;
          if (text[i] === "{") {
            const [body, end] = group(text, i);
            sub = body === null ? "" : body; i = end;
          } else { sub = text[i] || ""; i++; }
          continue;
        }
        if (text[i] === "^" && !sup) {
          i++;
          while (i < text.length && /\s/.test(text[i])) i++;
          if (text[i] === "{") {
            const [body, end] = group(text, i);
            sup = body === null ? "" : body; i = end;
          } else { sup = text[i] || ""; i++; }
          continue;
        }
        break;
      }
      let phrase = "the " + name;
      if (sub && sup) phrase += " from " + sub + " to " + sup;
      else if (sub) phrase += " over " + sub;
      else if (sup) phrase += " up to " + sup;
      out += phrase + " of ";
      pos = i;
      re.lastIndex = i;
    }
    out += text.slice(pos);
    return out;
  }

  function power(body) {
    body = String(body == null ? "" : body).trim();
    if (body === "2" || body === "²") return " squared";
    if (body === "3" || body === "³") return " cubed";
    if (!body) return "";
    if (body === "\\circ" || body === "circ") return " degrees";
    return " to the power of " + body;
  }

  function mathToSpeech(expr) {
    let text = String(expr == null ? "" : expr);
    if (!text.trim()) return "";
    text = text.replace(/\\(?:begin|end)\s*\{[^{}]*\}/g, " ");
    text = text.replace(/\\\\/g, ". ").replace(/&/g, ", ");
    for (let pass = 0; pass < 4; pass++) {
      const before = text;
      text = replaceFrac(text);
      text = replaceSqrt(text);
      text = replaceWrappers(text);
      text = replaceAccents(text);
      if (text === before) break;
    }
    text = replaceBigOps(text);
    text = text.replace(/\^\s*\{([^{}]*)\}/g,
      (m, body) => power(body));
    text = text.replace(/\^\s*([A-Za-z0-9+\-])/g,
      (m, body) => power(body));
    text = text.replace(/_\s*\{([^{}]*)\}/g, (m, body) => " sub " + body);
    text = text.replace(/_\s*([A-Za-z0-9+\-])/g, (m, body) => " sub " + body);
    text = text.replace(/\\([A-Za-z]+)/g, (m, name) => {
      if (Object.prototype.hasOwnProperty.call(GREEK, name)) return GREEK[name];
      if (Object.prototype.hasOwnProperty.call(COMMANDS, name)) return COMMANDS[name];
      return " ";
    });
    text = text.replace(/\\[,;:!]/g, " ");
    text = text.replace(/[{}]/g, "");
    for (const ch of Object.keys(UNICODE)) text = text.split(ch).join(UNICODE[ch]);
    for (const ch of Object.keys(OPERATORS)) {
      text = text.split(ch).join(OPERATORS[ch]);
    }
    text = text.replace(/\|/g, " ").replace(/'/g, " prime ");
    text = text.replace(/\s+/g, " ");
    text = text.replace(/\s+([,.;:!?])/g, "$1");
    text = text.replace(/\bof\s+of\b/g, "of");
    return text.trim();
  }

  /* ------------------------------------------------------------------ */
  /* the whole answer                                                   */
  /* ------------------------------------------------------------------ */

  const MATH_RE = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)/g;

  function stash(saved, body) {
    saved.push(body);
    return "\u0000S" + (saved.length - 1) + "\u0000";
  }

  function restore(text, saved) {
    return text.replace(/\u0000S(\d+)\u0000/g,
      (m, i) => saved[Number(i)] == null ? "" : saved[Number(i)]);
  }

  function speakable(text, rules) {
    try {
      let source = String(text == null ? "" : text);
      source = source.replace(/\s*\[\d{1,2}\]/g, "");
      const saved = [];

      /* code first: its content is not emphasis, and math inside it is
         a string, not an equation */
      source = source.replace(/```[^\n`]*\n?([\s\S]*?)\n?```|~~~[^\n~]*\n?([\s\S]*?)\n?~~~/g,
        (m, a, b) => stash(saved,
          String(a === undefined ? b : a).replace(/\s+/g, " ").trim()));
      source = source.replace(/`([^`\n]+?)`/g,
        (m, code) => stash(saved, code.replace(/\s+/g, " ").trim()));

      /* math before markup too: paired * or _ are operators there */
      source = source.replace(MATH_RE, (m, display, bracket, paren) => {
        const body = display !== undefined ? display
          : bracket !== undefined ? bracket : paren;
        return stash(saved, mathToSpeech(body));
      });

      source = stripRules(source, rules);

      /* structural markdown the emphasis rules do not cover: the page
         shows headings and list text, never the markers */
      source = source.replace(/^[ \t]{0,3}#{1,6}[ \t]+/gm, "");
      source = source.replace(/^[ \t]{0,3}>[ \t]?/gm, "");
      source = source.replace(/^[ \t]{0,3}(?:[-*+•])[ \t]+/gm, "");
      source = source.replace(/^[ \t]{0,3}\d{1,3}[.)][ \t]+/gm, "");
      source = source.replace(/^[ \t]{0,3}(?:[-*_][ \t]*){3,}$/gm, "");
      source = source.replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1");
      source = source.replace(/\[([^\]]+)\]\([^)]*\)/g, "$1");
      source = source.replace(/<\/?[A-Za-z][^>]*>/g, " ");

      source = restore(source, saved);
      source = source.replace(/[ \t]+/g, " ");
      source = source.replace(/ *\n */g, "\n");
      source = source.replace(/\n{2,}/g, ". ");
      source = source.replace(/\n/g, ". ");
      source = source.replace(/([.!?;:,])\s*\.(?:\s|$)/g, "$1 ");
      source = source.replace(/\.\s*\./g, ".");
      source = source.replace(/\s+([,.;:!?])/g, "$1");
      return source.trim();
    } catch (e) {
      return String(text == null ? "" : text).replace(/\s*\[\d{1,2}\]/g, "").trim();
    }
  }

  return { speakable: speakable, stripRules: stripRules,
           mathToSpeech: mathToSpeech };
});
