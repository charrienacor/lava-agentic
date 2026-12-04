/* LavaMarkup — the chat's rich-text ENGINE. The RULES are data:
 * config/markup.yaml (served to this page as /markup.json) decides
 * which delimiters render as which emphasis — **bold**, *italic*,
 * `code`, ~~strike~~, ==highlight==, fenced blocks, anything the
 * operator adds. This file knows no rule of its own: hand it rules
 * and it renders them; hand it none and it renders plain text.
 *
 * The contract with the caller (lava.js):
 *   render(escapedText, rules) -> html string
 *     the input is ALREADY html-escaped — the page escapes before it
 *     renders, so a rule can only WRAP spans, never inject markup:
 *     every tag below is generated from validated names and tags,
 *     and the content is the caller's escaped text, verbatim.
 *   stylesheet(rules) -> css string
 *     one class per rule (.mk-<name>), its declarations assembled
 *     from the rule's style tokens.
 *
 * Safety, on both layers (the server validates markup.yaml the same
 * way — this is defense in depth, the page never trusting what it
 * fetched):
 *   - a rule's tag must be on the TAGS allowlist: a rule can never
 *     smuggle script/iframe/onerror-shaped elements into the page;
 *   - a rule's name must be a slug (it becomes the CSS class), so no
 *     quotes or spaces can ride an attribute;
 *   - a pattern that does not compile, or has no capturing group
 *     (the first group that matched is the rendered content), is
 *     SKIPPED — one bad rule must never take the chat's rendering
 *     down, and a message without emphasis is still a message.
 *
 * The mechanism: every rule's pattern becomes one alternative of ONE
 * combined regex, applied in ONE pass over the text — at each
 * position the FIRST rule (file order = precedence) wins and the
 * whole match is consumed. That is what makes composed rendering
 * safe: an earlier rule's inserted tags are never re-scanned, so no
 * later rule's delimiters can pair across a tag boundary, and an
 * inline rule cannot eat a fenced block's backticks (the block rule
 * is listed first and consumes them whole).
 *
 * Loadable in the browser (window.LavaMarkup) and under node
 * (module.exports) — the node side is how the tests exercise this
 * engine directly with rules the shipped file does not even ship.
 */
"use strict";

(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;                 // node: the test harness
  } else {
    root.LavaMarkup = api;                // the browser page
  }
})(typeof self !== "undefined" ? self : globalThis, function () {

  /* the ONLY elements a rule may render as — a safety allowlist, not
     a rendering choice: whatever a crafted markup.yaml says, an
     unknown element never reaches the DOM */
  const TAGS = {
    strong: 1, em: 1, b: 1, i: 1, u: 1, s: 1, del: 1, ins: 1,
    code: 1, pre: 1, mark: 1, span: 1,
  };

  /* style tokens — the vocabulary a rule's "styles" list draws from.
     The vocabulary is the engine's fixed grammar (like the tag
     list); which rule uses which tokens, and how many, is the data
     file's business. A token not in here is ignored, loudly enough
     in the tests, silently in a chat (a style is not worth a broken
     bubble). */
  const STYLE_TOKENS = {
    "bold": "font-weight: 700",
    "italic": "font-style: italic",
    "mono": "font-family: var(--font-mono, monospace)",
    "strike": "text-decoration: line-through",
    "underline": "text-decoration: underline",
    "highlight": "background: rgba(255, 90, 31, 0.16); " +
                 "border-radius: 3px; padding: 0 2px",
    "code-chip": "background: rgba(255, 255, 255, 0.07); " +
                 "border-radius: 4px; padding: 1px 5px",
    "block": "display: block; white-space: pre-wrap; " +
             "margin: 8px 0 4px; padding: 8px 10px; " +
             "background: rgba(255, 255, 255, 0.05); " +
             "border-radius: 6px; overflow-x: auto",
  };

  /* a rule is usable only with a known tag and a slug name (the
     class name), a pattern string that compiles and captures */
  function usable(rule) {
    return rule && typeof rule === "object"
      && typeof rule.name === "string"
      && /^[A-Za-z0-9_-]{1,32}$/.test(rule.name)
      && typeof rule.tag === "string" && TAGS[rule.tag]
      && typeof rule.pattern === "string" && rule.pattern;
  }

  /* how many capturing groups a pattern has. "(" is a capture UNLESS
     it opens a non-capturing form — (?: (?= (?! (?<= (?<! — so a
     lookbehind is not a named group and the wrapper slots stay true
     to the regex engine's own numbering */
  function countCaptures(src) {
    const NON_CAPTURE = ["(?:", "(?=", "(?!", "(?<=", "(?<!"];
    let n = 0;
    for (let i = 0; i < src.length; i++) {
      if (src[i] === "\\") { i++; continue; }        // an escaped "("
      if (src[i] === "("
          && !NON_CAPTURE.some(p => src.startsWith(p, i))) n++;
    }
    return n;
  }

  /* rules -> one combined matcher. Each rule's pattern is wrapped in
     an extra group (the wrapper tells WHICH rule matched); the rule's
     own groups follow it, so slot.base..base+caps-1 are the rule's
     captures and slot.base itself is the wrapper. A payload that is
     not a list is no rules (the page checks too — this is the same
     defense on the second layer). */
  function compile(rules) {
    const parts = [];
    const slots = [];
    let group = 0;                       // groups used so far (1-based)
    for (const rule of (Array.isArray(rules) ? rules : [])) {
      if (!usable(rule)) continue;
      let caps = 0;
      try {
        caps = countCaptures(rule.pattern);
        if (caps < 1) continue;          // no capture: nothing to render
        new RegExp(rule.pattern);        // must compile at all
      } catch (e) {
        continue;                        // skip, never break the chat
      }
      parts.push("(" + rule.pattern + ")");
      slots.push({ rule: rule, base: ++group, caps: caps });
      group += caps;
    }
    let re = null;
    if (parts.length) {
      try { re = new RegExp(parts.join("|"), "gm"); }
      catch (e) { re = null; }
    }
    return { re: re, slots: slots };
  }

  function render(escapedText, rules) {
    const text = String(escapedText == null ? "" : escapedText);
    const built = compile(rules);
    if (!built.re || !built.slots.length) return text;
    return text.replace(built.re, function () {
      const args = arguments;            // match, captures..., offset, string
      for (let s = 0; s < built.slots.length; s++) {
        const slot = built.slots[s];
        if (args[slot.base] === undefined) continue;  // not this rule
        let content = null;
        for (let g = slot.base + 1; g <= slot.base + slot.caps; g++) {
          if (args[g] !== undefined) { content = args[g]; break; }
        }
        if (content === null) continue;  // impossible: caps >= 1 checked
        const tag = slot.rule.tag;
        return "<" + tag + ' class="mk-' + slot.rule.name + '">'
          + content + "</" + tag + ">";
      }
      return args[0];                    // unreachable; safety, not silence
    });
  }

  function stylesheet(rules) {
    const out = [];
    for (const rule of (Array.isArray(rules) ? rules : [])) {
      if (!usable(rule)) continue;
      const styles = (Array.isArray(rule.styles) ? rule.styles : [])
        .map(function (t) { return STYLE_TOKENS[t] || ""; })
        .filter(Boolean);
      if (!styles.length) continue;
      out.push(".mk-" + rule.name + " { " + styles.join("; ") + " }");
    }
    return out.join("\n");
  }

  return {
    render: render,
    stylesheet: stylesheet,
    compile: compile,                    // for the tests' introspection
    TAGS: TAGS,
    STYLE_TOKENS: STYLE_TOKENS,
  };
});
