/* LavaSpeech engine tests — run under node, fed the rules as JSON on
 * argv (the python harness passes whatever lava.config.load_markup()
 * loaded, normally the shipped config/markup.yaml). The custom-rule
 * block proves the sanitizer follows the DATA, not a hardcoded list.
 *
 *   node tests/speech_engine_test.js '<rules json>'
 */
"use strict";

const S = require("../src/lava/web/static/speech.js");

if (!process.argv[2]) {
  console.error("usage: node tests/speech_engine_test.js '<rules json>'");
  process.exit(2);
}
const payload = JSON.parse(process.argv[2]);
const shipped = Array.isArray(payload) ? payload
  : (payload && Array.isArray(payload.rules) ? payload.rules : []);

let pass = 0;
const failures = [];

function eq(input, want, rules, label) {
  const got = S.speakable(input, rules);
  if (got === want) { pass++; return; }
  failures.push(`${label || "case"}: ${JSON.stringify(input)}\n` +
    `  got:  ${JSON.stringify(got)}\n` +
    `  want: ${JSON.stringify(want)}`);
}

/* ---- the shipped rules say the words, not the delimiters --------- */

if (shipped.some(r => r.name === "bold")) {
  eq("**bold**", "bold", shipped);
  eq("*italic*", "italic", shipped);
  eq("***both***", "both", shipped);
  eq("~~gone~~", "gone", shipped);
  eq("==marked==", "marked", shipped);
  eq("`code`", "code", shipped);
  eq("```\nfenced\n```", "fenced", shipped);
  eq("```py\nx = **kwargs\n```\nDone.",
     "x = **kwargs. Done.", shipped);
  eq("Revenue **rose** [1].", "Revenue rose.", shipped);
}

/* ---- math: generic LaTeX -> words ------------------------------- */

eq("\\(E = mc^2\\)", "E equals mc squared", shipped);
eq("\\(\\frac{a+b}{c}\\)", "a plus b over c", shipped);
eq("\\(\\sqrt{x^2 + y^2}\\)",
   "square root of x squared plus y squared", shipped);
eq("\\[SST = \\sum_{i=1}^{n} (y_i - \\bar{y})^2\\]",
   "SST equals the sum from i equals 1 to n of (y sub i minus y bar) squared",
   shipped);
eq("\\(\\alpha \\leq \\beta \\times 2\\)",
   "alpha less than or equal to beta times 2", shipped);
eq("It costs $5 to $10.", "It costs $5 to $10.", shipped);

/* ---- structural markdown ---------------------------------------- */

if (shipped.some(r => r.name === "bold")) {
  eq("## Heading\n- first **item**\n- second item",
     "Heading. first item. second item", shipped);
  eq("A [link](https://example.com) and ![alt](img.png)",
     "A link and alt", shipped);
}

/* ---- rules the shipped file does not ship: data-driven ---------- */

const custom = [
  { name: "shout", tag: "u", pattern: "@@(.+?)@@",
    styles: ["underline"] },
  { name: "aside", tag: "em", pattern: "%%(.+?)%%",
    styles: ["italic"] },
];
eq("@@loud@@", "loud", custom, "custom rule");
eq("%%quiet%%", "quiet", custom, "second custom rule");
eq("**not special here**", "**not special here**", custom,
   "no hardcoded delimiters");
eq("plain text stays plain", "plain text stays plain", shipped);

if (failures.length) {
  console.error(failures.join("\n"));
  process.exit(1);
}
console.log(`ok ${pass} speech tests`);
