/* LavaMarkup engine tests — run under node, fed the RULES as JSON on
 * argv (the python harness passes whatever lava.config.load_markup()
 * loaded — normally the shipped config/markup.yaml, so these exact
 * shapes are the product's contract). Extra blocks below exercise the
 * engine with rules the shipped file does NOT ship (the data-driven
 * proof) and the safety skips. Exit code 1 + a report on any failure.
 *
 *   node tests/markup_engine_test.js '<rules json>'
 */
"use strict";

const M = require("../src/lava/web/static/markup.js");

if (!process.argv[2]) {
  console.error("usage: node tests/markup_engine_test.js '<rules json>'");
  process.exit(2);
}
/* the harness passes the rules LIST; an object {"rules": [...]} is
   accepted too and unwrapped (same tolerance the page has) */
const payload = JSON.parse(process.argv[2]);
const shipped = Array.isArray(payload) ? payload
  : (payload && Array.isArray(payload.rules) ? payload.rules : []);

let pass = 0;
const failures = [];

function eq(input, want, rules, label) {
  const got = M.render(input, rules);
  if (got === want) { pass++; return; }
  failures.push(`${label || "case"}: ${JSON.stringify(input)}\n` +
    `  got:  ${JSON.stringify(got)}\n` +
    `  want: ${JSON.stringify(want)}`);
}

/* ---- the shipped rules render the classic shapes ----------------- */
/* (only asserted when the payload actually ships them — the engine is
   also run with payloads it does not, to prove it runs on any data) */

if (shipped.some(r => r.name === "bold")) {
  eq("**bold**", '<strong class="mk-bold">bold</strong>', shipped);
  eq("*it*", '<em class="mk-italic">it</em>', shipped);
  eq("***bi***", '<em class="mk-bolditalic">bi</em>', shipped);
  eq("__b__", '<strong class="mk-bold">b</strong>', shipped);   // 2nd branch
  eq("_it_", '<em class="mk-italic">it</em>', shipped);         // 2nd branch
  eq("`code`", '<code class="mk-code">code</code>', shipped);
  eq("~~s~~", '<del class="mk-strike">s</del>', shipped);
  eq("==h==", '<mark class="mk-highlight">h</mark>', shipped);
  eq("```\nint x = 1;\n```", '<pre class="mk-codeblock">int x = 1;</pre>',
     shipped);
  eq("```py\ndef f():\n    return 42\n```",
     '<pre class="mk-codeblock">def f():\n    return 42</pre>', shipped);
  eq("x **b** y `c` z *i* w",
     'x <strong class="mk-bold">b</strong> y <code class="mk-code">c</code>' +
     ' z <em class="mk-italic">i</em> w', shipped);
  eq("*a* and *b* pair locally, never across",
     '<em class="mk-italic">a</em> and <em class="mk-italic">b</em>' +
     " pair locally, never across", shipped);
  eq("**a &amp; &lt;b&gt;** wraps the escaped content verbatim",
     '<strong class="mk-bold">a &amp; &lt;b&gt;</strong>' +
     " wraps the escaped content verbatim", shipped);
}

/* ---- shapes that must NOT match, on any sane rule set ------------- */

eq("plain text stays plain", "plain text stays plain", shipped);
eq("snake_case_names never italicize",
   "snake_case_names never italicize", shipped);
eq("a * b is multiplication, not emphasis",
   "a * b is multiplication, not emphasis", shipped);
eq("[3] citations are not the engine's business",
   "[3] citations are not the engine's business", shipped);
eq("math \\(S = 1\\) passes through untouched",
   "math \\(S = 1\\) passes through untouched", shipped);

/* ---- rules the shipped file does not ship: the engine is generic - */

const custom = [
  { name: "shout", tag: "u", pattern: "@@(.+?)@@", styles: ["underline"] },
  { name: "warn", tag: "span", pattern: "!!(.+?)!!",
    styles: ["bold", "underline"] },
];
eq("@@x@@", '<u class="mk-shout">x</u>', custom, "custom rule");
eq("!!y!!", '<span class="mk-warn">y</span>', custom, "two tokens");

/* one rule, several styles, in the stylesheet ---------------------- */

const css = M.stylesheet(custom);
if (css === ".mk-shout { text-decoration: underline }\n" +
           ".mk-warn { font-weight: 700; text-decoration: underline }") {
  pass++;
} else {
  failures.push("stylesheet: " + JSON.stringify(css));
}
if (M.stylesheet([{ name: "x", tag: "em", pattern: "(a)",
                    styles: ["not-a-token"] }]) === "") {
  pass++;                     // unknown tokens style nothing
} else {
  failures.push("unknown token must style nothing");
}

/* ---- safety: what a crafted rules payload must never do ---------- */

const evil = [
  { name: "x", tag: "script", pattern: "\\*(.+)\\*", styles: ["bold"] },
  { name: "a b", tag: "em", pattern: "\\*(.+)\\*", styles: ["italic"] },
  { name: "q\"uote", tag: "em", pattern: "\\*(.+)\\*", styles: ["italic"] },
  { name: "ok", tag: "em", pattern: "\\*.+\\*", styles: ["italic"] },  // no capture
  { name: "ok", tag: "em", pattern: "*(", styles: ["italic"] },        // no compile
  { tag: "em", pattern: "(a)", styles: ["bold"] },                     // no name
];
eq("*x*", "*x*", evil, "every unusable rule is skipped");
eq("*x*", "*x*", [], "no rules is the identity");
eq("*x*", "*x*", null, "null rules is the identity");
eq(undefined, "", null, "undefined input renders empty");

if (failures.length) {
  console.error(failures.join("\n"));
  console.error(`${failures.length} failure(s), ${pass} passed`);
  process.exit(1);
}
console.log(`ok ${pass} engine tests`);
