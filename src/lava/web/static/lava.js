/* lava chat console — one WebSocket, no build step.
 *
 * Layout: sidebar (chat sessions) + main column (greeting, conversation
 * log, composer pill). The host device keeps the voice loop's mic and
 * speaker; this page mirrors the conversation, sends text questions
 * (WS "ask"), uploads sources (POST /upload + WS "ingest") and can
 * interrupt the agent.
 *
 * New in this build:
 *  - chat sessions ("New Chat" + sidebar switching, localStorage);
 *  - a collapsible sidebar: desktop slides it out (collapse button in
 *    the brand row, hamburger to bring it back, choice remembered);
 *    narrow screens keep the slide-over + scrim;
 *  - a collapsible sources panel (mirrors the sidebar pattern: collapse
 *    button in the panel header, floating restore button when out of the
 *    way, choice remembered) — and sources are PER CHAT: a new chat
 *    starts empty, only uploads made in a chat are listed, and each
 *    source has a delete button that removes it from the chat list AND
 *    the retrieval corpus (WS "delete_source"; the running engine
 *    hot-reloads the pruned index);
 *  - Google Sign-In, done properly: an OAuth 2.0 authorization-code
 *    flow with PKCE (S256) and real server-side ID-token verification
 *    (the RS256 signature is checked against Google's published
 *    signing keys — no unverified fallback, and no fabricated demo
 *    session: an unconfigured server refuses the flow with setup
 *    instructions instead of signing into a fake account). "Sign in
 *    with Google" -> /auth/google -> consent -> /auth/google/callback
 *    -> lava_sid session cookie; /auth/me drives the avatar +
 *    personalised hello, /auth/logout signs out. The sign-in row only
 *    appears when the server reports Google configured (?demo=1
 *    still previews the signed-in UI client-side);
 *  - add files, straight from the chatbox: the + button opens the OS
 *    file picker directly (documents, photos and images, ZIP
 *    archives — no dialog, no tabs). A single Document uploads AS
 *    ITSELF (the pipeline indexes loose files directly — a pdf stays
 *    mydoc.pdf, never a renamed .zip); several selected files are
 *    bundled into one archive client-side (STORE method, no
 *    compression) because a single ingest replaces the corpus; a
 *    whole ZIP archive uploads as-is; window-level drag & drop feeds
 *    the same path;
 *  - duplex voice input in the browser, Full-Duplex only, on the
 *    fullduplex three-state button: IDLE shows a bare outline mic;
 *    clicking it starts full-duplex recognition directly (no mode
 *    popover, no panel) and the button fills orange with a live
 *    seven-bar waveform; clicking it again switches the glyph back
 *    to the bare mic ON THE CLICK — Full-Duplex mode is off, whatever
 *    the engines report afterwards; while LAVA speaks the waveform
 *    STAYS (still listening — a barge-in is the point) and only the
 *    tooltip names the state. The mic stays hot; the live ASR
 *    transcript is typed into the chatbox as it is recognized, and
 *    every finalized utterance is sent as it finalizes. A phrase
 *    spoken while LAVA is answering barge-ins: the interrupting
 *    speech becomes the next question. Web Speech API only — no
 *    audio leaves the page except as transcribed text;
 *  - the full-duplex chatbox is a live mirror, not a stacking draft:
 *    a finalized utterance is cleared from the chatbox the moment it
 *    is sent, and a barge-in clears it too — the next phrase starts
 *    from a clean slate (the clear only removes recognized text: a
 *    draft the USER typed survives it, and the not-sent "still
 *    answering" case keeps its text for a manual send);
 *  - mic chirps: switching voice input on plays a short rising
 *    two-tone, switching it off a falling one (Web Audio synthesis,
 *    no assets, no network) — activation and deactivation sound
 *    distinctly different, like a broadcast console's on-air light;
 *  - log/panel polish: the sources panel header carries no + of its
 *    own (the chatbox's + is the single entry to add files), spoken
 *    prompts render like typed ones (a bare transcript, no voice
 *    tag), and switching voice on prints no announcement line — the
 *    orange mic button and its chirp already say it;
 *  - one Stop for everything: a sent message — typed, spoken into the
 *    browser's mic, or spoken to the host's mic (the "user" event) —
 *    turns Send into Stop, and Stop stays up through the answer being
 *    read aloud. Clicking it halts all ongoing processes at once: the
 *    queued barge-in is dropped, the browser's audio playback and
 *    speech synthesis fall silent on the click, the WS interrupt cuts
 *    the server's answer generation and the host agent's TTS, and the
 *    busy state clears immediately (no round-trip wait). A stopped
 *    turn's late answer renders in the log but never speaks, and a
 *    Stop click never re-submits the chatbox draft;
 *  - the full-duplex mic is deaf to the console's own voice: an echo
 *    gate drops every ASR result while the browser speaks — and for
 *    a short tail after the voice ends (recognizers finalize the
 *    echo's last utterance a beat late) — so lava never hears its own
 *    answers and never resubmits them as questions. The Web Speech
 *    API offers no acoustic echo cancellation against
 *    speechSynthesis; interrupting a spoken answer is the Stop
 *    button's (or the chatbox's) job, and generating turns keep the
 *    mic hot for real barge-ins;
 *  - formulas render as math, not as raw LaTeX: the server rewrites a
 *    model's $...$ / $$...$$ pairs to \( ... \) / \[ ... \] segments
 *    (a currency "$5 to $10" never matches), and KaTeX typesets them
 *    in the bubble (vendored locally under vendor/katex — no CDN, the
 *    offline story holds). The demo answer carries one formula so the
 *    rendering is exercisable with ?demo=1 alone;
 *  - web answers open with the fact, no announcement: the dated
 *    web-search label is gone (what matters is that the results are
 *    current — the freshness machinery stays server-side), and the
 *    sources actually used are hygiene-filtered there too: social
 *    posts, forum/Q&A threads and content farms are never primary
 *    evidence (web.exclude_domains).
 *  - the web search leans real-time: news-event questions query the
 *    news index; other time-sensitive asks (prices, versions,
 *    releases, launches, announcements) carry a freshness window AND
 *    age out of the result cache within seconds (only evergreen
 *    questions keep the long cache); the answer prompt cross-checks
 *    important time-sensitive values across independent excerpts and
 *    never confuses the date an event happened with the date the
 *    article reporting it was published.
 *
 * ?demo=1 previews everything without a server. No canvas, no rAF
 * loops; the waveform bars animate with CSS transforms only.
 */

"use strict";

(() => {

  /* tiny DOM helpers (no framework, no build step) */
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const escapeHtml = (s) => String(s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  const params = new URLSearchParams(location.search);
  const DEMO = params.has("demo");

  /* ------------------------------------------------------------------ */
  /* chat sessions — the sidebar list, persisted in localStorage          */
  /* ------------------------------------------------------------------ */

  const LS_CHATS = "lava.chats.v2";
  const LS_ACTIVE = "lava.active.v2";
  // v5: the mode selector is gone — the mic button is a full-duplex
  // toggle now. The key stays (nothing reads it anymore) so a browser
  // with an old stored choice doesn't resurrect the removed UI.
  const LS_VOICE = "lava.voice.v5";

  function newSession(title) {
    return {
      id: "c" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
      title: title,
      titled: false,          // auto-title after the first question
      created: Date.now(),
      messages: [],
      sources: [],            // sources added in THIS chat (empty start)
    };
  }

  function loadChats() {
    try {
      const v = JSON.parse(localStorage.getItem(LS_CHATS));
      if (Array.isArray(v) && v.length && v.every((c) => c && c.id && Array.isArray(c.messages))) {
        return v;
      }
    } catch (e) { /* private mode / corrupt blob — fall through */ }
    return null;
  }

  function saveChats() {
    try {
      const trimmed = chats.map((c) => ({
        ...c, messages: c.messages.slice(-200),
      }));
      localStorage.setItem(LS_CHATS, JSON.stringify(trimmed.slice(0, 60)));
      localStorage.setItem(LS_ACTIVE, activeId);
    } catch (e) { /* storage full / private mode — keep going in memory */ }
  }

  let chats = loadChats();
  if (!chats) chats = [newSession("Chat 1")];
  let activeId = localStorage.getItem(LS_ACTIVE);
  if (!chats.some((c) => c.id === activeId)) activeId = chats[0].id;

  // a fresh open starts a NEW chat: previous conversations stay in the
  // sidebar (click one to reopen it), we just don't land back inside the
  // last one. Same no-stacking rule as the New Chat button: an empty
  // restored chat is reused rather than piling up another blank.
  {
    const restored = chats.find((c) => c.id === activeId);
    if (restored && restored.messages.length) {
      const fresh = newSession(nextDefaultTitle());
      chats.unshift(fresh);
      activeId = fresh.id;
      saveChats();
    }
  }

  function activeSession() {
    let s = chats.find((c) => c.id === activeId);
    if (!s) {                            // storage drifted — self-heal
      s = newSession(nextDefaultTitle());
      chats.unshift(s);
      activeId = s.id;
    }
    return s;
  }

  function nextDefaultTitle() {
    let max = 0;
    for (const c of chats) {
      const m = /^Chat (\d+)$/.exec(c.title);
      if (m) max = Math.max(max, parseInt(m[1], 10));
    }
    return "Chat " + (max + 1);
  }

  function makeTitle(q) {
    const t = String(q).replace(/\s+/g, " ").trim();
    if (t.length <= 26) return t;
    const cut = t.slice(0, 26);
    const sp = cut.lastIndexOf(" ");
    return (sp > 12 ? cut.slice(0, sp) : cut) + "…";
  }

  /* ------------------------------------------------------------------ */
  /* chat log                                                            */
  /* ------------------------------------------------------------------ */

  const app = document.querySelector(".app");
  const logWrap = $("log-wrap");
  const logEl = $("log");
  const chatList = $("chat-list");

  function nearBottom() {
    return logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 80;
  }
  function scrollDown(force) {
    if (force || nearBottom()) logEl.scrollTop = logEl.scrollHeight;
  }
  function showLog() {
    logWrap.hidden = false;
    app.classList.add("chatting");
  }
  function hideLog() {
    logWrap.hidden = true;
    app.classList.remove("chatting");
  }

  /* citation rows can carry real urls (web sources): render them as
     clickable links, display-truncated but full in href + tooltip */
  function linkifyCitations(text) {
    const span = el("span", "cite-src");
    const re = /(https?:\/\/[^\s,]+)/g;
    let last = 0, m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) span.appendChild(document.createTextNode(text.slice(last, m.index)));
      const a = el("a", "cite-link");
      a.href = m[1];
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.title = m[1];
      a.textContent = m[1].length > 56 ? m[1].slice(0, 54) + "…" : m[1];
      span.appendChild(a);
      last = m.index + m[1].length;
    }
    if (last < text.length) span.appendChild(document.createTextNode(text.slice(last)));
    return span;
  }

  /* ------------------------------------------------------------------ */
  /* math: KaTeX typesets the answer's formulas                        */
  /* ------------------------------------------------------------------ */

  /* The server ships answers with \( ... \) / \[ ... \] math segments
     (models write $...$; format_answer rewrites math-y dollar pairs,
     and currency like "$5 to $10" never matches). renderMath typesets
     the segments in a bubble with the vendored KaTeX — single $ is
     NOT a render delimiter, prices are dollars too. */

  const MATH_HINT_RE = /\\\[|\\\(|\$\$/;

  function renderMath(bubble) {
    if (!MATH_HINT_RE.test(bubble.textContent)) return;
    if (typeof window.renderMathInElement !== "function") return;
    try {
      window.renderMathInElement(bubble, {
        delimiters: [
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
          { left: "$$", right: "$$", display: true },
        ],
        throwOnError: false,
      });
    } catch (e) { /* math must never break a message */ }
  }

  function messageNode(m) {
    if (m.role === "sys") return el("p", "sys-line", m.text);
    /* send_file's download card: a file the agent shipped to THIS
       browser (GET /files/<token>). Rendered in the log and persisted
       with the session's messages like any message. */
    if (m.role === "file" && m.offer) {
      const card = el("div", "file-offer");
      const ic = el("span", "fo-ic");
      ic.innerHTML = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">' +
        '<path d="M12 3v12m0 0l-4.5-4.5M12 15l4.5-4.5" fill="none" stroke="currentColor"' +
        ' stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>' +
        '<path d="M4.5 15.5v3a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-3" fill="none" stroke="currentColor"' +
        ' stroke-width="2" stroke-linecap="round"/></svg>';
      card.appendChild(ic);
      const main = el("div", "fo-main");
      main.appendChild(el("div", "fo-name", m.offer.name || "file"));
      main.appendChild(el("div", "fo-size",
        humanSize(m.offer.size || 0) + " — from lava"));
      card.appendChild(main);
      const dl = el("a", "fo-dl", "Download");
      dl.href = m.offer.url || "#";
      dl.setAttribute("download", m.offer.name || "file");
      card.appendChild(dl);
      return card;
    }
    const wrap = el("div", "msg " + (m.role === "you" ? "you" : "lava"));
    const bubble = el("div", "bubble");
    bubble.innerHTML = escapeHtml(m.text).replace(/\[(\d+)\]/g,
      '<span class="cite">[$1]</span>');
    renderMath(bubble);
    wrap.appendChild(bubble);

    const meta = m.meta;
    if (meta) {
      const mrow = el("div", "msg-meta");
      if (meta.verdict) {
        const cls = { SUPPORTED: "ok", PARTIAL: "partial",
                      UNSUPPORTED: "bad", UNSAFE: "bad" }[meta.verdict]
            || "partial";
        mrow.appendChild(el("span", "badge " + cls, meta.verdict));
      }
      if (meta.outcome === "WEB_ANSWERED") mrow.appendChild(el("span", "badge web", "WEB"));
      if (meta.outcome === "REFUSED") mrow.appendChild(el("span", "badge bad", "REFUSED"));
      if (Array.isArray(meta.citations) && meta.citations.length) {
        mrow.appendChild(linkifyCitations(meta.citations.join(", ")));
      }
      if (mrow.children.length) wrap.appendChild(mrow);
    }
    return wrap;
  }

  function appendMessage(m) {
    showLog();
    const stick = nearBottom();
    logEl.appendChild(messageNode(m));
    while (logEl.children.length > 200) logEl.removeChild(logEl.firstChild);
    scrollDown(stick);
  }

  function addMsg(role, text, meta) {
    const s = activeSession();
    /* consecutive identical system lines collapse (e.g. repeated mic
       errors) — one notice is enough */
    const last = s.messages[s.messages.length - 1];
    if (role === "sys" && last && last.role === "sys" && last.text === text) {
      return;
    }
    const m = { role, text, meta: meta || undefined };
    s.messages.push(m);
    if (s.messages.length > 200) s.messages.shift();
    if (role === "you" && !s.titled) {
      s.title = makeTitle(text);
      s.titled = true;
      renderChatList();
    }
    saveChats();
    appendMessage(m);
  }

  function addSysLine(text) { addMsg("sys", text); }

  /* a file the agent shipped to this browser: an offer card message
     (persisted like any message, so it survives reloads; the download
     itself is valid only while the server's offer token lives) */
  function addOfferMessage(offer) {
    const s = activeSession();
    const m = { role: "file",
                offer: { name: offer.name, size: offer.size, url: offer.url } };
    s.messages.push(m);
    if (s.messages.length > 200) s.messages.shift();
    saveChats();
    showLog();
    const stick = nearBottom();
    logEl.appendChild(messageNode(m));
    scrollDown(stick);
  }

  function renderSession() {
    logEl.textContent = "";
    const s = activeSession();
    for (const m of s.messages) logEl.appendChild(messageNode(m));
    if (s.messages.length) showLog(); else hideLog();
    scrollDown(true);
  }

  /* typing indicator while a chat turn is in flight */
  function setTyping(visible) {
    const old = $("typing-row");
    if (old) old.remove();
    if (!visible) return;
    const row = el("div", "msg lava");
    row.id = "typing-row";
    const dots = el("div", "typing");
    dots.appendChild(el("i"));
    dots.appendChild(el("i"));
    dots.appendChild(el("i"));
    row.appendChild(dots);
    logEl.appendChild(row);
    scrollDown(true);
  }

  /* ------------------------------------------------------------------ */
  /* the agentic loop's narration line                                   */
  /* ------------------------------------------------------------------ */

  /* Tool calls are NOT rendered in the UI — the user asked for the work,
     not the plumbing, so the log shows the agent's narration (below) and
     the finished answer, never the "tool" WS events. The server still
     publishes them (other consumers may listen; the tests assert them);
     this client simply ignores them (see the "tool" case in the WS
     switch). */

  /* the agentic loop's live narration — "Checking the indexed
     documents for the revenue figures." One quiet line above the typing
     dots, updated in place per event, cleared when the answer (or the
     interrupt) lands. The duplex voice session speaks the same line
     while the turn runs; this is its written twin. */
  function ensureProgressLine() {
    let line = $("progress-line");
    if (!line) {
      line = el("div", "agent-progress");
      line.id = "progress-line";
      line.appendChild(el("i", "ap-dot"));
      line.appendChild(el("span", "ap-text", ""));
      /* the narration reads top-down: above the dots */
      const anchor = $("typing-row");
      if (anchor) logEl.insertBefore(line, anchor);
      else logEl.appendChild(line);
      scrollDown(false);
    }
    return line;
  }

  function setProgressLine(text) {
    if (!text) return;
    const line = ensureProgressLine();
    const t = line.querySelector(".ap-text");
    if (t) t.textContent = text;
    scrollDown(false);
  }

  function clearProgressLine() {
    const line = $("progress-line");
    if (line) line.remove();
  }

  /* ------------------------------------------------------------------ */
  /* sidebar: render, switch, rename, delete                             */
  /* ------------------------------------------------------------------ */

  const CHAT_BUBBLE_SVG =
    '<svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true">' +
    '<path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5c-1.6 0-3.1-.4-4.4-1.2L3 20l1.2-5.1A8.5 8.5 0 1 1 21 11.5z"' +
    ' fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  const DOTS_SVG =
    '<svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true">' +
    '<circle cx="5" cy="12" r="1.7" fill="currentColor"/>' +
    '<circle cx="12" cy="12" r="1.7" fill="currentColor"/>' +
    '<circle cx="19" cy="12" r="1.7" fill="currentColor"/></svg>';

  let editingId = null;

  function renderChatList() {
    chatList.textContent = "";
    if (!chats.length) {
      chatList.appendChild(el("p", "chats-empty", "no chats yet"));
      return;
    }
    for (const c of chats) {
      const item = el("div", "chat-item" + (c.id === activeId ? " is-active" : ""));
      item.setAttribute("role", "button");
      item.setAttribute("tabindex", "0");
      item.setAttribute("aria-current", c.id === activeId ? "true" : "false");
      item.dataset.id = c.id;

      const ic = el("span", "ci-ic");
      ic.innerHTML = CHAT_BUBBLE_SVG;
      item.appendChild(ic);

      if (editingId === c.id) {
        const inp = el("input", "ci-rename");
        inp.value = c.title;
        inp.maxLength = 40;
        inp.setAttribute("aria-label", "Chat name");
        const commit = () => {
          const v = inp.value.trim();
          if (v) c.title = v;
          editingId = null;
          saveChats();
          renderChatList();
        };
        inp.addEventListener("keydown", (e) => {
          if (e.key === "Enter") { e.preventDefault(); inp.blur(); }
          if (e.key === "Escape") { editingId = null; renderChatList(); }
          e.stopPropagation();
        });
        inp.addEventListener("blur", commit);
        inp.addEventListener("click", (e) => e.stopPropagation());
        item.appendChild(inp);
        requestAnimationFrame(() => { inp.focus(); inp.select(); });
      } else {
        item.appendChild(el("span", "ci-title", c.title));
      }

      const more = el("span", "chat-more");
      more.setAttribute("role", "button");
      more.setAttribute("aria-label", "Chat options");
      more.tabIndex = 0;
      more.innerHTML = DOTS_SVG;
      more.addEventListener("click", (e) => {
        e.stopPropagation();
        openChatMenu(c.id, e);
      });
      more.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          e.stopPropagation();
          openChatMenu(c.id, e);
        }
      });
      item.appendChild(more);

      const activate = () => {
        if (editingId) return;
        activateChat(c.id);
      };
      item.addEventListener("click", activate);
      item.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); activate(); }
      });
      chatList.appendChild(item);
    }
  }

  function activateChat(id) {
    if (id === activeId) { closeSidebar(); return; }
    activeId = id;
    saveChats();
    renderChatList();
    renderSession();
    renderChatSources();   // the panel follows the chat being opened
    refreshSources();      // its server-side truth is fetched per chat
    closeSidebar();
  }

  /* --- chat item menu (rename / delete) ------------------------------- */

  const chatMenu = $("chat-menu");
  let menuId = null;

  function openChatMenu(id, evt) {
    menuId = id;
    chatMenu.hidden = false;
    const r = chatMenu.getBoundingClientRect();
    const x = Math.max(8, Math.min(evt.clientX, window.innerWidth - r.width - 8));
    const y = Math.max(8, Math.min(evt.clientY, window.innerHeight - r.height - 8));
    chatMenu.style.left = x + "px";
    chatMenu.style.top = y + "px";
  }
  function closeChatMenu() {
    chatMenu.hidden = true;
    menuId = null;
  }
  document.addEventListener("mousedown", (e) => {
    if (!chatMenu.hidden && !chatMenu.contains(e.target)) closeChatMenu();
  });

  $("cm-rename").addEventListener("click", () => {
    editingId = menuId;
    closeChatMenu();
    renderChatList();
  });
  $("cm-delete").addEventListener("click", () => {
    const id = menuId;
    closeChatMenu();
    const gone = chats.find((c) => c.id === id);
    chats = chats.filter((c) => c.id !== id);
    if (!chats.length) chats = [newSession("Chat 1")];
    if (id === activeId) activeId = chats[0].id;
    saveChats();
    renderChatList();
    renderSession();
    /* the deleted chat's sources go with it: server-side flush removes
       its documents, extracted content, embeddings, indexes and uploads
       (demo mode has no server, so its per-chat lists simply stop
       existing) */
    if (gone && gone.sources && gone.sources.length && !DEMO && wsOpen()) {
      try {
        ws.send(JSON.stringify({ type: "flush_chat", chat_id: id }));
      } catch (e) { /* offline: the subtree stays, unused */ }
    } else if (gone && gone.sources && gone.sources.length && DEMO) {
      demoFlushChat(id);
    }
    refreshSources();
  });

  /* --- new chat -------------------------------------------------------- */

  function newChat() {
    const s = activeSession();
    if (s.messages.length === 0) {     // don't stack empty chats
      closeSidebar();
      input.focus();
      return;
    }
    const c = newSession(nextDefaultTitle());
    chats.unshift(c);
    activeId = c.id;
    saveChats();
    renderChatList();
    renderSession();
    renderChatSources();   // a new chat's panel starts empty, always
    refreshSources();      // ...and its server-side truth is empty too
    closeSidebar();
    input.focus();
  }
  $("new-chat").addEventListener("click", newChat);

  /* --- sidebar: slide-over on narrow screens, collapse on desktop ------ */

  const sbScrim = $("sb-scrim");
  const sbToggle = $("sb-toggle");
  const sbCollapse = $("sb-collapse");
  const mqMobile = window.matchMedia("(max-width: 900px)");
  const LS_SB = "lava.sb.collapsed";

  function closeSidebar() {
    app.classList.remove("sb-open");
    sbScrim.hidden = true;
  }

  function setSidebarCollapsed(collapsed) {
    /* desktop only — narrow screens use the slide-over (sb-open) */
    if (mqMobile.matches) return;
    app.classList.toggle("sb-collapsed", collapsed);
    sbCollapse.setAttribute("aria-label", collapsed ? "Open sidebar" : "Close sidebar");
    sbCollapse.setAttribute("title", collapsed ? "Open sidebar" : "Close sidebar");
    try { localStorage.setItem(LS_SB, collapsed ? "1" : "0"); } catch (e) { }
  }

  sbToggle.addEventListener("click", () => {
    if (mqMobile.matches) {
      const open = app.classList.toggle("sb-open");
      sbScrim.hidden = !open;
    } else {
      setSidebarCollapsed(false);
    }
  });
  sbCollapse.addEventListener("click", () => setSidebarCollapsed(true));
  sbScrim.addEventListener("click", closeSidebar);

  /* restore the desktop collapse choice (before first paint of chats) */
  if (!mqMobile.matches) {
    try {
      if (localStorage.getItem(LS_SB) === "1") setSidebarCollapsed(true);
    } catch (e) { }
  }

  /* --- settings: a live status report through the ask pipeline --------- */

  /* Connected, the button asks the agent for its status: the
     context_status tool answers with the context fill, the surviving
     notes, this chat's corpus and the toolkit. Offline/demo keeps the
     pointer to the config files. */
  $("settings-btn").addEventListener("click", () => {
    if (!DEMO && wsOpen() && !askBusy) {
      submitQuestion("status");
      return;
    }
    addSysLine("configuration lives in lava.toml and .env — no in-app settings yet");
  });

  /* ------------------------------------------------------------------ */
  /* Google Sign-In: /auth/google -> Google consent ->                    */
  /* /auth/google/callback?code&state -> lava_sid cookie -> /auth/me.     */
  /* The server runs the real OAuth code + PKCE flow and verifies the    */
  /* id_token signature; it never fakes a session, so the row only        */
  /* appears when /auth/me says Google is configured. ?demo=1 (no        */
  /* server at all) keeps a client-side preview of the signed-in UI.      */
  /* ------------------------------------------------------------------ */

  const LS_DEMO_USER = "lava.demo.user";
  const sbSignin = $("sb-signin");
  const sbUser = $("sb-user");
  const userMenu = $("user-menu");
  let authUser = null;                 // {name, email, picture} | null
  let authCfg = { google_configured: false };

  function initialsOf(name) {
    const parts = (name || "?").trim().split(/\s+/);
    return ((parts[0] || "?").charAt(0) +
            (parts[1] ? parts[1].charAt(0) : "")).toUpperCase();
  }

  function renderGreeting() {
    const h = $("hero-title");
    if (!h) return;
    if (authUser && authUser.name) {
      h.textContent = "Hello, " + authUser.name.trim().split(/\s+/)[0] + "!";
    } else {
      h.textContent = "Hello!";
    }
  }

  function renderUser() {
    if (authUser) {
      sbSignin.hidden = true;
      sbUser.hidden = false;
      sbUser.setAttribute("aria-expanded", "false");
      $("sb-name").textContent = authUser.name || authUser.email || "Google user";
      const avatar = $("sb-avatar");
      if (authUser.picture) {
        avatar.textContent = "";
        const img = el("img", "sb-avatar-img");
        img.src = authUser.picture;
        img.alt = "";
        img.referrerPolicy = "no-referrer";
        avatar.appendChild(img);
      } else {
        avatar.textContent = initialsOf(authUser.name || authUser.email);
      }
      $("um-name").textContent = authUser.name || "";
      $("um-email").textContent =
        (authUser.email || "") + (authUser.demo ? "  —  demo preview" : "");
    } else {
      /* the sign-in row appears only when the server has Google
         credentials — a server without them must never offer a fake
         sign-in (the DEMO preview below stays available offline) */
      sbSignin.hidden = !(DEMO || authCfg.google_configured);
      sbUser.hidden = true;
      closeUserMenu();
    }
    renderGreeting();
  }

  function openUserMenu() {
    userMenu.hidden = false;
    const row = sbUser.getBoundingClientRect();
    const w = userMenu.offsetWidth, h = userMenu.offsetHeight;
    userMenu.style.left = Math.max(8, Math.min(row.left, window.innerWidth - w - 8)) + "px";
    userMenu.style.top = Math.max(8, row.top - h - 6) + "px";
    sbUser.setAttribute("aria-expanded", "true");
  }
  function closeUserMenu() {
    userMenu.hidden = true;
    sbUser.setAttribute("aria-expanded", "false");
  }

  sbUser.addEventListener("click", (e) => {
    e.stopPropagation();
    userMenu.hidden ? openUserMenu() : closeUserMenu();
  });
  document.addEventListener("mousedown", (e) => {
    if (!userMenu.hidden && !userMenu.contains(e.target) &&
        !sbUser.contains(e.target)) closeUserMenu();
  });

  async function signOut() {
    closeUserMenu();
    if (DEMO) {
      authUser = null;
      try { localStorage.removeItem(LS_DEMO_USER); } catch (e) { }
      renderUser();
      addSysLine("signed out");
      return;
    }
    try { await fetch("/auth/logout", { method: "POST" }); } catch (e) { /* offline */ }
    authUser = null;
    renderUser();
    addSysLine("signed out");
  }
  $("um-signout").addEventListener("click", signOut);

  function signIn() {
    if (DEMO) {
      /* no server behind the page: preview the signed-in UI with a
         clearly-fake local persona (never a real-looking Google
         account — the real thing requires the real server flow) */
      addSysLine("previewing the signed-in UI…");
      setTimeout(() => {
        authUser = {
          name: "Demo User",
          email: "demo@lava.local",
          picture: null,
          sub: "demo",
          demo: true,
        };
        try { localStorage.setItem(LS_DEMO_USER, JSON.stringify(authUser)); } catch (e) { }
        renderUser();
        addSysLine("signed in (offline preview — connect with Google " +
                    "credentials for the real flow)");
      }, 600);
      return;
    }
    location.href = "/auth/google";
  }
  sbSignin.addEventListener("click", signIn);

  async function bootAuth() {
    if (DEMO) {
      try {
        const v = JSON.parse(localStorage.getItem(LS_DEMO_USER));
        if (v && v.name) authUser = v;
      } catch (e) { }
      renderUser();
      return;
    }
    try {
      const r = await fetch("/auth/me");
      if (r.ok) {
        const d = await r.json();
        authUser = d.user || null;
        authCfg = { google_configured: !!d.google_configured };
      }
    } catch (e) { /* offline — stay signed out */ }
    renderUser();
    const note = params.get("auth");
    if (note) {
      history.replaceState(null, "", location.pathname);
      if (note === "error") addSysLine("Google sign-in failed — try again");
      if (note === "cancelled") addSysLine("sign-in cancelled");
    }
  }
  bootAuth();

  /* ------------------------------------------------------------------ */
  /* send <-> stop: one button that flips while LAVA is generating         */
  /* ------------------------------------------------------------------ */

  let askBusy = false;      // a turn is generating (typed or spoken)
  let speaking = false;     // the browser is reading an answer aloud
  /* ECHO GATE — full duplex must not listen to itself. The console's
     TTS plays through the speakers into the same room the mic listens
     to, and the Web Speech API has no acoustic echo cancellation
     against speechSynthesis: unguarded, the recognizer transcribes
     LAVA'S OWN ANSWER and submits it as the next question — a feedback
     loop. While the console speaks (and through a short tail after the
     voice ends: recognizers finalize the echo's last utterance a beat
     after the audio stops) every ASR result is an echo and is dropped.
     Interrupting a spoken answer is the Stop button's (or the chatbox's)
     job; the mic comes back the moment the voice — plus its tail —
     ends. Generating turns keep the mic hot for real barge-ins: the
     gate only covers speech. */
  const ECHO_TAIL_MS = 800;   // recognizer tail after the voice stops
  let echoTailUntil = 0;      // speech just ended: the tail is echo too

  const sendBtn = $("send");
  const input = $("input");
  const composer = $("composer");

  /* Send is a Stop whenever ANYTHING is ongoing: askBusy covers answer
     generation, speaking covers the answer being read aloud (audio
     playback + speech generation). One icon, one label, derived from
     both flags so they never fight over the button */
  function syncSendBtn() {
    app.classList.toggle("busy", askBusy);
    app.classList.toggle("speaking", speaking && !askBusy);
    sendBtn.setAttribute("aria-label",
      askBusy ? "Stop generating" : speaking ? "Stop speaking" : "Send");
  }

  /* the console's own voice is in the room (or its tail is): the mic
     hears LAVA, not the user */
  function consoleSpeaking() {
    return speaking || Date.now() < echoTailUntil;
  }

  function setSpeaking(on) {
    if (speaking === on) return;
    speaking = on;
    /* Web Speech mode: both transitions forget any partial transcript —
       once the console talks, what the recognizer holds is either echo
       already or a superseded partial, and the mirror must not show it
       (a typed draft survives; clearVoiceTranscript only touches
       mirrored text). SERVER duplex mode keeps the transcript: full
       duplex means partials keep mirroring WHILE LAVA speaks — the
       clear comes on the barge-in, not on every spoken answer */
    if (duplexMode !== "server") clearVoiceTranscript();
    if (!on) echoTailUntil = Date.now() + ECHO_TAIL_MS;
    syncSendBtn();
    syncMicTitle();   // LAVA's voice in the air: the mic tooltip says so
  }

  function setAskBusy(busy) {
    askBusy = busy;
    syncSendBtn();
    setTyping(busy);
    if (!busy) input.focus();
  }

  /* Stop means STOP, everywhere at once: the queued barge-in is dropped,
     the browser's audio playback and speech synthesis fall silent on the
     click itself (not on the server's confirmation), the WS interrupt
     cuts the in-flight answer generation AND the host agent's own TTS,
     and the busy state clears immediately — the button snaps back to
     Send without waiting for the round-trip. A late answer for the
     stopped turn still renders in the log but never speaks */
  let turnStopped = false;   // the user stopped this turn: keep it mute

  function stopGenerating() {
    pendingBargein = "";      // stop means stop: no queued barge-in fires
    turnStopped = true;       // ...and the stopped turn's answer stays mute
    stopBrowserSpeech();      // audio playback + speech generation, NOW
    clearProgressLine();      // the narration dies with the turn
    if (wsOpen()) {
      try { ws.send(JSON.stringify({ type: "interrupt" })); } catch (e) { }
    } else if (DEMO) {
      demoToken++;
      clearTimeout(demoTimer);
      addSysLine("interrupted");
    }
    setAskBusy(false);        // immediate: no round-trip wait
  }

  function submitQuestion(q, viaVoice) {
    if (!q || askBusy) return;
    turnStopped = false;     // a fresh turn: its answer may speak
    if (DEMO) {
      demoChatTurn(q, viaVoice);
      clearVoiceTranscript();   // sent in demo too: the mirror resets
      return;
    }
    if (!wsOpen()) {
      addSysLine(DEMO ? "demo mode — connect to a running lava instance for real answers"
                      : "not connected — is 'lava serve --web' running?");
      return;                   // NOT sent: keep the chatbox text for a retry
    }
    /* the log shows the prompt verbatim: spoken or typed, no voice
       tag trails it — the mic's orange state already says how it came */
    addMsg("you", q);
    if (!viaVoice) pendingBargein = "";   // typed input supersedes the queue
    clearVoiceTranscript();   // sent (typed or spoken): chatbox starts clean
    clearProgressLine();      // a fresh turn: the narration starts clean too
    setAskBusy(true);
    stopBrowserSpeech();   // a new question barge-ins over the spoken answer
    /* retrieval is chat-scoped server-side: the chat id tells the
       engine which conversation's documents to search */
    ws.send(JSON.stringify({ type: "ask", question: q, chat_id: activeSession().id }));
  }

  composer.addEventListener("submit", (e) => {
    e.preventDefault();
    if (askBusy) return;
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    submitQuestion(q);
  });

  /* the button is a submit control: a Stop click must not ALSO submit
     whatever draft is sitting in the chatbox (stop clears busy first,
     and the submit event that follows would then send the draft) —
     preventDefault keeps a Stop click a pure stop. Speaking, not
     generating: the click silences the answer being read aloud */
  sendBtn.addEventListener("click", (e) => {
    if (askBusy) { e.preventDefault(); stopGenerating(); return; }
    if (speaking) { e.preventDefault(); stopBrowserSpeech(); }
  });

  /* --- capability pills (empty-state shortcuts) ------------------------- */

  document.querySelectorAll(".cap").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (askBusy) return;
      submitQuestion(btn.dataset.cap || btn.textContent.trim());
    });
  });

  /* ------------------------------------------------------------------ */
  /* voice input — full duplex only, straight from the mic button         */
  /* ------------------------------------------------------------------ */
  /* One voice mode: Full-Duplex. Clicking the mic starts it directly —
     no mode popover, no waveform panel. The button's own color change
     (orange fill + breathing ring) is the active indicator. The mic
     stays hot: the interim ASR transcript is typed into the chatbox in
     real time, and each finalized utterance is submitted as the next
     question — the chatbox CLEARS when that utterance is sent (and
     when it barge-ins: the interrupting speech becomes the question,
     the box comes back empty for the next phrase). Mic on/off chirp:
     a rising two-tone when the mic goes live, a falling one when it
     stops, so activation and deactivation are audibly distinct. */

  const micBtn = $("mic");
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  let rec = null;
  let fullActive = false;    // full-duplex keep-alive flag
  let restartTimer = null;

  /* the mic button's tooltip tracks the fullduplex design's three
     states. The LOOK has two (bare mic; orange waveform) — listening
     and LAVA-speaking share the waveform, because the mic stays hot
     either way — so the third state lives in the words alone: whose
     voice is in the air, and that a barge-in is still heard */
  let hostSpeaking = false;   // the HOST's speaker carries LAVA's voice

  function syncMicTitle() {
    const active = fullActive;
    const lavaVoice = speaking || hostSpeaking;
    micBtn.setAttribute("aria-pressed", active ? "true" : "false");
    micBtn.setAttribute("aria-label", !active ? "Voice input"
      : lavaVoice ? "LAVA is speaking — still listening; click to stop voice input"
      : "Stop full-duplex voice input");
    micBtn.title = !active
      ? "Full-duplex voice input — click to talk, click again to stop"
      : lavaVoice ? "LAVA speaking — still listening"
      : "Full-duplex listening — click to stop";
  }

  function setMicActive(active) {
    micBtn.classList.toggle("listening", active);
    syncMicTitle();
  }

  function setupRec() {
    rec = new SR();
    rec.lang = navigator.language || "en-US";
    rec.interimResults = true;
    rec.continuous = true;
    rec.maxAlternatives = 1;

    rec.onresult = (ev) => {
      /* ECHO GATE, first of all: while the console is speaking (plus the
         tail), the mic is hearing LAVA'S OWN VOICE — drop the whole
         event so the echo never reaches the mirror, never becomes a
         question, never loops. The recognizer's own utterance state is
         forgotten too (see setSpeaking); its next event after the gate
         opens starts from the user's real speech */
      if (consoleSpeaking()) return;
      let interimText = "";
      let finalText = "";
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        const t = ev.results[i][0].transcript;
        if (ev.results[i].isFinal) {
          finalText += t;
        } else {
          interimText += t;
        }
      }
      /* the ASR transcript is typed into the chatbox in real time:
         the chatbox mirrors what the recognizer hears — the interim
         tail follows live and is replaced by the next, better guess.
         A finalized utterance is SENT the moment it finalizes, and the
         mirror resets with it (see clearVoiceTranscript): the next
         phrase starts from an empty box, never stacked on sent text */
      if (finalText) {
        asrFinal += (asrFinal && !asrFinal.endsWith(" ") ? " " : "") + finalText.trim();
        asrInterim = "";
        reflectASR();
        const q = finalText.trim();
        if (q) sendVoice(q);
      } else if (interimText.trim()) {
        asrInterim = interimText.trim();
        reflectASR();
      } else {
        asrInterim = "";
        reflectASR();
      }
    };

    rec.onerror = (ev) => {
      if (ev.error === "not-allowed" || ev.error === "service-not-allowed") {
        addSysLine("microphone blocked — allow mic access in the browser to talk to lava");
        hardStopVoice();
      } else if (ev.error === "network") {
        addSysLine("speech service unreachable — try again");
        hardStopVoice();
      }
      /* "no-speech" / "aborted" are normal endings, not errors */
    };

    rec.onend = () => {
      if (fullActive) {
        /* keep the mic hot: restart, retry once if the engine needs a beat */
        try { rec.start(); } catch (e) {
          restartTimer = setTimeout(() => {
            if (fullActive) {
              try { rec.start(); } catch (e2) { /* give up silently */ }
            }
          }, 400);
        }
        return;
      }
      hideMicState();
    };
  }

  /* the chatbox mirrors the live transcript: finalized pieces + the
     current interim hypothesis, capped like typed input */
  let asrFinal = "";
  let asrInterim = "";
  let asrMirror = false;   // the chatbox currently mirrors ASR text
  function reflectASR() {
    let text = asrFinal;
    if (asrInterim) text += (text ? " " : "") + asrInterim;
    text = text.trim();
    input.value = text.length > 4000 ? text.slice(0, 4000) : text;
    asrMirror = true;
  }

  /* the full-duplex chatbox is a LIVE transcript, not a draft: once an
     utterance is sent (or queued as a barge-in) it has left the box —
     reset the mirror so the next phrase starts from a clean slate. A
     draft the USER typed is left untouched (typing breaks the mirror);
     the conversation log, not the composer, keeps the history */
  function clearVoiceTranscript() {
    asrFinal = "";
    asrInterim = "";
    if (asrMirror) {
      input.value = "";
      asrMirror = false;
    }
  }

  /* typing in the chatbox breaks the ASR mirror: a user draft must
     survive the clears that follow sent utterances and barge-ins */
  input.addEventListener("input", () => { asrMirror = false; });

  /* ------------------------------------------------------------------ */
  /* mic chirps — activation and deactivation sound different            */
  /* ------------------------------------------------------------------ */
  /* Two synthesized tones each, Web Audio, no assets and no network: a
     RISING pair when the mic goes live (C5 -> G5, the on-air chirp) and
     a FALLING pair when it stops (E5 -> G4, off-air) — the direction is
     the distinction, like a broadcast console. Best-effort by design:
     a blocked autoplay policy or a missing AudioContext costs only the
     sound, never the toggle (the button's color still tells the state). */
  let audioCtx = null;

  function micChime(on) {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!audioCtx) audioCtx = new AC();
      if (audioCtx.state === "suspended") audioCtx.resume();
      const t0 = audioCtx.currentTime;
      /* [frequency Hz, offset s, duration s] — on rises, off falls */
      const tones = on
        ? [[523.25, 0.00, 0.08], [783.99, 0.09, 0.12]]
        : [[659.25, 0.00, 0.08], [392.00, 0.10, 0.15]];
      for (const [freq, at, dur] of tones) {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "sine";
        osc.frequency.value = freq;
        const start = t0 + at;
        gain.gain.setValueAtTime(0.0001, start);
        gain.gain.exponentialRampToValueAtTime(on ? 0.16 : 0.13, start + 0.015);
        gain.gain.exponentialRampToValueAtTime(0.0001, start + dur);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(start);
        osc.stop(start + dur + 0.03);
      }
    } catch (e) { /* audio unavailable — the visual state still flips */ }
  }

  function startVoice() {
    asrFinal = "";
    asrInterim = "";
    asrMirror = false;   // a fresh session: typed text stays a draft
    fullActive = true;
    micChime(true);      // rising chirp: the mic is live
    setMicActive(true);
    /* two duplex engines, picked by the HOST's hello: the server's
       streaming stack (Silero VAD + cloud ASR + Piper per the diagram)
       when the host offers it, this browser's Web Speech otherwise —
       same button, same live transcript, same barge-in contract */
    if (serverDuplex && !DEMO && wsOpen()) startServerDuplex();
    else startWebSpeech();
    /* no "voice on" sys line: the orange mic button and the rising
       chirp already announce it — the log stays a clean transcript */
  }

  function startWebSpeech() {
    duplexMode = "webspeech";
    if (!SR) {
      addSysLine("voice input needs a Chromium-based browser with microphone access");
      hardStopVoice();
      return;
    }
    if (!rec) setupRec();
    syncServerDuplex(true);
    try { rec.start(); } catch (e) { /* already running */ }
  }

  function hardStopVoice() {
    fullActive = false;
    clearTimeout(restartTimer);
    asrFinal = "";
    asrInterim = "";
    asrMirror = false;   // whatever is left in the box becomes a draft
    micChime(false);     // falling chirp: the mic is off
    setMicActive(false);
    if (duplexMode === "server") {
      sendDuplexStop();
      stopServerDuplex();
    } else {
      syncServerDuplex(false);
      try { if (rec) rec.stop(); } catch (e) { /* fine */ }
    }
  }

  function stopVoice() {           // mic button while active
    fullActive = false;
    clearTimeout(restartTimer);
    asrMirror = false;   // the transcript left in the box becomes a draft
    micChime(false);     // falling chirp: the mic is off
    /* the mic icon comes back ON THE CLICK: the mode is off the moment
       the button was pressed — never parked on a third-party engine's
       end event (a recognizer that died silently never fires one, and
       the server-duplex branch has no button handler at all). The
       recognizer's own onend -> hideMicState() afterwards is only a
       redundant, idempotent echo */
    setMicActive(false);
    if (duplexMode === "server") {
      sendDuplexStop();
      stopServerDuplex();
    } else {
      syncServerDuplex(false);
      try { rec.stop(); } catch (e) { /* already reverted */ }
    }
  }

  function hideMicState() {
    setMicActive(false);
  }

  micBtn.addEventListener("click", () => {
    if (fullActive) { stopVoice(); return; }
    startVoice();
  });

  /* keep the server's turn-taking in sync with the browser mic: the
     live agent's barge-in monitor follows the browser's full-duplex
     voice (best-effort: offline it stays a browser-local toggle) */
  function syncServerDuplex(on) {
    if (DEMO || !wsOpen()) return;
    try { ws.send(JSON.stringify({ type: "duplex", mode: on ? "full" : "half" })); }
    catch (e) { /* offline: stays a browser-local setting */ }
  }

  /* ------------------------------------------------------------------ */
  /* server streaming duplex — the full-duplex diagram, browser end      */
  /* ------------------------------------------------------------------ */
  /* [Audio I/O] ⇄ [VAD + Endpointing] ⇄ [Streaming ASR] — the SERVER
     runs the pipeline (Silero VAD + cloud ASR, per lava/web/duplex.py);
     this side is the audio: raw mic PCM (16 kHz mono, 512-sample
     windows) over the WebSocket as BINARY frames in, streamed TTS chunks
     played out. Capture runs WITH echoCancellation — the browser
     cancels its own playback from the mic — and the server raises its
     VAD threshold while it streams TTS: FULL duplex, so a barge-in lands
     mid-answer (the previous transcript clears, the interrupting speech
     becomes the new one) instead of being gated to the gaps between
     answers. */

  let serverDuplex = false;   // hello: the host runs the streaming stack
  let duplexMode = null;     // "server" (streaming) | "webspeech" (fallback)
  let duplexReady = false;    // the server confirmed the session
  let micStream = null;      // getUserMedia stream (server mode)
  let captureCtx = null;      // 16 kHz AudioContext for the capture worklet
  let captureNode = null;     // the worklet node (PCM -> WS)
  let workletURL = null;      // Blob URL of the inline worklet
  let playCtx = null;         // playback AudioContext (TTS chunks)
  let ttsQueue = [];          // decoded AudioBuffers waiting their turn
  let ttsSrc = null;          // the chunk currently playing
  let ttsDone = false;        // the server finished its TTS stream

  /* the capture worklet, inline (no extra file to serve): downsample to
     16 kHz with a phase accumulator, window 512 samples — Silero's
     window, the server's unit of work — and post Int16 PCM (1024 bytes
     per 32 ms) as a transferable buffer */
  const PCM_WORKLET_SRC = `
class LavaPcm extends AudioWorkletProcessor {
  constructor() {
    super();
    this.win = new Float32Array(512);
    this.n = 0;
    this.step = 16000 / sampleRate;
    this.phase = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.phase += this.step;
      if (this.phase < 1) continue;
      this.phase -= 1;
      this.win[this.n++] = ch[i];
      if (this.n === 512) {
        const pcm = new Int16Array(512);
        for (let k = 0; k < 512; k++) {
          const s = Math.max(-1, Math.min(1, this.win[k]));
          pcm[k] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        this.port.postMessage(pcm.buffer, [pcm.buffer]);
        this.n = 0;
      }
    }
    return true;
  }
}
registerProcessor("lava-pcm", LavaPcm);`;

  async function startServerDuplex() {
    duplexMode = "server";
    duplexReady = false;
    try {
      /* chat-scoped like a typed ask: the session's turns publish into
         this conversation (switching chats means a new duplex session) */
      ws.send(JSON.stringify({ type: "duplex_start", chat_id: activeSession().id }));
    } catch (e) { startWebSpeech(); return; }
    /* the mic API itself must exist first: a page opened over plain
       HTTP on another host (the appliance's LAN address) is not a
       SECURE CONTEXT — the browser hides navigator.mediaDevices and no
       permission prompt can ever appear. Web Speech cannot rescue it
       (its recognizer needs the same secure page), so the honest
       outcome is the named line + the mic back off — never a silent
       dead mic, never a pointless fallback */
    if (!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia)) {
      addSysLine("the microphone needs a secure page — open the console " +
                 "via http://localhost:<port> or https, not the LAN address");
      hardStopVoice();
      return;
    }
    /* the mic permission (the click is the gesture), with the browser's
       AEC on: the console's own voice must not come back as a question */
    try {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true,
                 autoGainControl: true, channelCount: 1 }
      });
    } catch (e) {
      /* name what actually happened: NotAllowedError is a permission
         answer, NotFoundError is a machine with no mic — the user can
         only fix what the message names */
      addSysLine((e && e.name === "NotFoundError"
                  ? "no microphone found on this machine"
                  : e && e.name ? ("microphone unavailable (" + e.name + ")")
                  : "microphone blocked — allow mic access in the browser to talk to lava"));
      hardStopVoice();
      return;
    }
    /* the toggle may have flipped while the permission prompt was up:
    the session is over — close the stream we just opened (a live mic
    track nobody listens to is an open mic) and stop here */
    if (duplexMode !== "server") {
      micStream.getTracks().forEach((t) => { try { t.stop(); } catch (e) { } });
      micStream = null;
      return;
    }
    /* the ready confirmation and the permission grant race: whichever
       lands second starts the streaming */
    if (duplexMode === "server" && duplexReady) beginDuplexCapture();
    /* an unavailable stack answers duplex_unavailable -> Web Speech
       (the session never confirmed; the stream never starts) */
  }

  async function beginDuplexCapture() {
    if (!micStream) return;   // stopped while the session was confirming
    if (captureNode) return;  // already streaming: never a second worklet
    try {
      if (!workletURL) {
        workletURL = URL.createObjectURL(new Blob([PCM_WORKLET_SRC],
          { type: "application/javascript" }));
      }
      const AC = window.AudioContext || window.webkitAudioContext;
      captureCtx = new AC({ sampleRate: 16000 });
      await captureCtx.audioWorklet.addModule(workletURL);
      /* an AudioContext born outside the click (this runs when BOTH the
         server's duplex_ready and the permission grant have landed —
         usually a WS event, not a gesture) can start SUSPENDED by the
         browser's autoplay policy: a suspended context runs no worklet,
         streams no frames, and raises no error anywhere — THE silent
         dead mic. Resume it; if the browser still refuses, say so and
         fall back to Web Speech rather than pretending to listen */
      if (captureCtx.state === "suspended") {
        try { await captureCtx.resume(); } catch (e) { }
      }
      if (captureCtx.state !== "running") {
        addSysLine("audio capture is suspended by the browser — click the mic again");
        stopServerDuplex();
        startWebSpeech();
        return;
      }
      const src = captureCtx.createMediaStreamSource(micStream);
      captureNode = new AudioWorkletNode(captureCtx, "lava-pcm",
        { numberOfInputs: 1, numberOfOutputs: 0 });
      captureNode.port.onmessage = (ev) => {
        if (duplexMode === "server" && wsOpen()) {
          try { ws.send(ev.data); } catch (e) { /* a dropped frame is 32 ms */ }
        }
      };
      src.connect(captureNode);   // the worklet does the rest
    } catch (e) {
      addSysLine("audio capture unavailable in this browser — falling back to Web Speech");
      stopServerDuplex();
      startWebSpeech();
    }
  }

  function sendDuplexStop() {
    if (wsOpen()) {
      try { ws.send(JSON.stringify({ type: "duplex_stop" })); } catch (e) { }
    }
  }

  function stopServerDuplex() {
    duplexMode = null;
    duplexReady = false;
    hostSpeaking = false;   // the session is over: no host voice to name
    if (captureNode) {
      try { captureNode.port.onmessage = null; captureNode.disconnect(); } catch (e) { }
      captureNode = null;
    }
    if (captureCtx) { try { captureCtx.close(); } catch (e) { } captureCtx = null; }
    if (micStream) {
      micStream.getTracks().forEach((t) => { try { t.stop(); } catch (e) { } });
      micStream = null;
    }
    stopTtsPlayback();
  }

  /* streamed TTS playback: chunks decode and play IN ORDER — the first
     sentence sounds while the rest is still being synthesized. A Stop,
     a barge-in or a new question empties the queue and cuts the source;
     one undecodable chunk skips without breaking the stream. Chunks of
     a turn the user STOPPED never play: turnStopped gates the whole
     stream, not just the first chunk (the server stops synthesizing on
     its own interrupt, but the chunks already in flight must die here
     too — Stop means STOP everywhere at once) */
  async function playTtsChunk(data) {
    if (duplexMode !== "server") return;   // a late chunk after a stop
    if (turnStopped) return;               // the stopped turn stays mute
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!playCtx) playCtx = new AC();
      if (playCtx.state === "suspended") { try { await playCtx.resume(); } catch (e) { } }
      const raw = data instanceof ArrayBuffer ? data : await data.arrayBuffer();
      const buf = await playCtx.decodeAudioData(raw);
      ttsQueue.push(buf);
      ttsDrain();
    } catch (e) { /* one bad chunk skips, never breaks the stream */ }
  }

  function ttsDrain() {
    if (ttsSrc) return;                     // a chunk is playing
    if (!ttsQueue.length) {
      if (ttsDone) setSpeaking(false);      // the stream ended and drained
      return;
    }
    if (turnStopped) {                      // the turn died mid-drain: the
      ttsQueue = [];                       // rest of the queue dies with it
      return;
    }
    const src = playCtx.createBufferSource();
    src.buffer = ttsQueue.shift();
    src.connect(playCtx.destination);
    src.onended = () => { if (ttsSrc === src) ttsSrc = null; ttsDrain(); };
    ttsSrc = src;
    try { src.start(); } catch (e) { ttsSrc = null; ttsDrain(); }
    setSpeaking(true);   // the answer is being read aloud: Stop stays up
  }

  function stopTtsPlayback() {
    ttsQueue = [];
    ttsDone = false;
    if (ttsSrc) { try { ttsSrc.stop(); } catch (e) { } }
    ttsSrc = null;
    setSpeaking(false);
  }

  /* stop the mic when the tab goes to the background */
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && fullActive) hardStopVoice();
  });

  /* ------------------------------------------------------------------ */
  /* browser TTS — answers spoken IN the browser (Web Speech API)          */
  /* ------------------------------------------------------------------ */

  /* The server's speakers carry the Pi's own voice turns; answers to
     questions asked FROM this browser (typed or through its mic) are
     spoken here, so a laptop session hears the response. Best-effort by
     design: the text is already in the chat log, TTS failing must never
     break a turn. Citation markers [n] are stripped: they are for
     reading, not for saying.

     Two engines, best first:
     1. the SERVER's neural Piper voice (GET /tts, offered in hello) —
        the same natural voice the Pi speaks with. The browser's own
        speechSynthesis is the fallback precisely because system voices
        are the robotic ones people complain about;
     2. speechSynthesis with the least-robotic system voice we can find
        (Premium/Enhanced/Neural/Google tiers before compact defaults). */
  const browserTTS = "speechSynthesis" in window;
  let serverVoice = false;   // hello.tts: the host offers /tts
  let activeAudio = null;    // <audio> playing a server-Piper clip
  let saidSystemVoice = false;   // the fallback was named once, not per turn

  function noteSystemVoice(why) {
    /* the system voice is a FALLBACK, and a silent one is a mystery
       ("why is TTS the browser default?") — one line says whose voice
       is speaking and why, once per page load */
    if (saidSystemVoice) return;
    saidSystemVoice = true;
    addSysLine(why);
  }

  let speechEpoch = 0;   // bumped on every stop: stale synth callbacks die

  function stopBrowserSpeech() {
    speechEpoch++;   // an in-flight /tts fetch aborts instead of playing
    stopTtsPlayback();   // the streamed TTS queue dies with everything else
    if (activeAudio) {
      try { activeAudio.pause(); } catch (e) { }
      activeAudio = null;
    }
    if (browserTTS) { try { window.speechSynthesis.cancel(); } catch (e) { } }
    setSpeaking(false);   // the console stopped talking: Send returns
  }

  function speakInBrowser(text) {
    /* citation markers are for reading, not for saying: the voice
       never speaks "[1]" */
    const spoken = String(text || "").replace(/\s*\[\d+\]/g, "").trim();
    if (!spoken) return;
    if (!browserTTS && !serverVoice) return;   // nothing can talk: no Stop state
    /* this speech turn's identity: a Stop click (or a newer answer)
       bumps the epoch and every callback captured below dies silently */
    const epoch = ++speechEpoch;
    setSpeaking(true);   // the answer is being read aloud: Stop stays up
    if (serverVoice) {
      speakWithServerVoice(spoken, epoch);   // falls back to the system voice
      return;
    }
    if (browserTTS) {
      noteSystemVoice("no neural voice on this host — answers use the " +
                      "browser's system voice (see the piper setup notes " +
                      "in models/README.md)");
      speakSystem(spoken, epoch);
      return;
    }
    setSpeaking(false);  // no voice at all: the text is already in the log
  }

  async function speakWithServerVoice(spoken, epoch) {
    try {
      /* the WHOLE answer: /tts synthesizes every sentence and returns
         one concatenated clip — no length cap anywhere in the chain */
      const r = await fetch("/tts?text=" + encodeURIComponent(spoken));
      if (epoch !== speechEpoch) return;   // stopped mid-synthesis
      if (!r.ok) throw new Error("tts " + r.status);
      const blob = await r.blob();
      if (epoch !== speechEpoch) return;   // stopped before the clip landed
      /* replace a previous clip WITHOUT bumping the epoch (a full
         stopBrowserSpeech() here would orphan this turn's own callbacks) */
      if (activeAudio) { try { activeAudio.pause(); } catch (e) { } }
      const a = new Audio(URL.createObjectURL(blob));
      activeAudio = a;
      a.onended = a.onerror = () => {
        if (activeAudio === a) activeAudio = null;
        if (epoch === speechEpoch) setSpeaking(false);   // read to the end
      };
      await a.play();
      return;
    } catch (e) { /* synth outage or autoplay refusal: system voice */ }
    if (epoch !== speechEpoch) return;   // stopped while failing: stay mute
    if (browserTTS) {
      /* the host ADVERTISED the neural voice and then could not deliver
         it: say which one is actually speaking, or "the TTS sounds like
         the browser default" is an unfixable mystery */
      noteSystemVoice("neural voice unavailable (" +
                      ((e && e.message) || "tts failed") +
                      ") — using the browser's system voice");
      speakSystem(spoken, epoch);
    } else {
      setSpeaking(false);               // no fallback voice: nothing plays
    }
  }

  const NATURAL_VOICE_RE =
    /(premium|enhanced|neural|natural|google us english|samantha|ava|zoe|karen|serena|moira)/i;

  function pickSystemVoice() {
    const voices = window.speechSynthesis.getVoices();
    return voices.find((v) => NATURAL_VOICE_RE.test(v.name) && /^en/i.test(v.lang))
        || voices.find((v) => /^en[-_]US/i.test(v.lang))
        || voices.find((v) => /^en/i.test(v.lang))
        || null;
  }

  function speakSystem(spoken, epoch) {
    if (!browserTTS) return;
    try {
      window.speechSynthesis.cancel();   // a new answer replaces the old one
      /* Long answers die silently in some browsers (utterance length
         caps, ~15-30 s of speech): split into sentence chunks and queue
         them in order — the whole answer is read, one chunk after
         another. */
      const chunks = splitForSystemVoice(spoken);
      chunks.forEach((chunk, i) => {
        const u = new SpeechSynthesisUtterance(chunk);
        u.lang = "en-US";
        const v = pickSystemVoice();
        if (v) u.voice = v;
        u.rate = 1.02;
        if (i === chunks.length - 1) {
          /* the last chunk's end is the answer's end: the button returns
             to Send. Cancelled mid-read? stopBrowserSpeech already
             cleared the state — and the epoch check keeps a stale
             onend from silencing a NEWER answer's speech */
          u.onend = u.onerror = () => {
            if (epoch === speechEpoch) setSpeaking(false);
          };
        }
        window.speechSynthesis.speak(u);
      });
    } catch (e) { /* never break the turn over TTS */ }
  }

  const SYS_VOICE_CHUNK = 220;   // ~2 spoken sentences; safe for every engine

  function splitForSystemVoice(spoken) {
    const sentences = spoken.match(/[^.!?]+[.!?]+["')\]]*|[^.!?]+$/g) || [spoken];
    const chunks = [];
    let cur = "";
    for (const s of sentences) {
      if (cur && (cur + " " + s).length > SYS_VOICE_CHUNK) {
        chunks.push(cur.trim());
        cur = s;
      } else {
        cur = cur ? cur + " " + s : s;
      }
    }
    if (cur.trim()) chunks.push(cur.trim());
    return chunks.length ? chunks : [spoken];
  }

  /* full-duplex barge-in: speech captured while a turn was answering.
     The server's full mode promises "the interrupting speech is kept and
     becomes the next question" — the browser mode honors the same: the
     utterance cuts the in-flight turn and is answered next, never
     dropped on the floor. The chatbox CLEARS the moment the barge-in is
     captured: the phrase is in flight (queued), not sitting in the
     composer — the next phrase starts from a clean slate */
  let pendingBargein = "";

  function flushPendingBargein() {
    const q = pendingBargein;
    pendingBargein = "";
    if (q && !askBusy) submitQuestion(q, true);
  }

  function sendVoice(q) {
    if (!askBusy) { submitQuestion(q, true); return; }
    if (!wsOpen()) {   // demo / offline: no live turn to cut
      addSysLine("one moment — lava is still answering (stop it to barge in)");
      return;          // NOT a barge-in: the text stays for a manual send
    }
    /* REAL barge-in: keep the utterance, cut the active turn (WS
       "interrupt"), and submit it as the next question the moment the
       turn confirms the interrupt — or completes first, in which case
       the flush on "answer" sends it anyway */
    pendingBargein = q;
    addSysLine("barge-in — interrupting the current answer…");
    clearVoiceTranscript();   // the barge-in left the chatbox — clean slate
    stopBrowserSpeech();
    try { ws.send(JSON.stringify({ type: "interrupt" })); } catch (e) { }
  }

  /* ------------------------------------------------------------------ */
  /* add files: the chatbox's + opens the OS file picker directly —      */
  /* documents, photos and images, ZIP archives. No dialog, no tabs:     */
  /* browse, select, upload. (The window-level drag & drop below feeds   */
  /* the same path.)                                                      */
  /* ------------------------------------------------------------------ */

  const plusBtn = $("plus-btn");
  const fileInput = $("file-input");

  /* file types the pipeline can index — mirrors the server's accept
     list, and the picker's accept attribute shows the same */
  const UPLOAD_TYPES =
    /\.(zip|txt|md|csv|docx|xlsm|xlsx|pptx|pdf|epub|html?|png|jpe?g)$/i;

  /* click + -> the picker, immediately */
  plusBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    const files = [...fileInput.files];
    fileInput.value = "";        // re-picking the same file re-fires change
    addFiles(files);
  });

  async function addFiles(files) {
    if (!files.length) return;
    /* keep what the pipeline can index; name the rest honestly */
    const usable = files.filter((f) => UPLOAD_TYPES.test(f.name || ""));
    const skipped = files.filter((f) => !UPLOAD_TYPES.test(f.name || ""));
    for (const f of skipped) {
      addSysLine("can't index " + (f.name || "that file") + " — a zip " +
                 "archive or a document (pdf, docx, xlsx, pptx, csv, md, " +
                 "txt, epub, html, png, jpg) works");
    }
    if (!usable.length) return;
    if (usable.length === 1) {
      /* one file — a document, a photo, or a whole archive — uploads
         AS ITSELF: the pipeline indexes loose files directly, so the
         log and the sources panel show the real name (mydoc.pdf),
         never a renamed .zip wrapper */
      await uploadZip(usable[0]);
      return;
    }
    /* several files still travel as ONE archive: an ingest replaces
       the corpus, so they must arrive together */
    const d = new Date();
    const p = (x) => String(x).padStart(2, "0");
    const name = "sources-" + d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate()) +
                 "-" + p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds()) + ".zip";
    const blob = await buildZip(usable);
    await uploadZip(blob, name);
  }

  /* a file name -> its icon family (the sources panel's rows) */
  function fileTag(name) {
    const n = (name || "").toLowerCase();
    if (/\.pdf$/.test(n)) return "pdf";
    if (/\.(xlsx?|csv|pptx?|ods)$/.test(n)) return "xls";
    if (/\.(docx?|odt|rtf|epub)$/.test(n)) return "doc";
    if (/\.(png|jpe?g|gif|bmp|webp|tiff?)$/.test(n)) return "img";
    if (/\.(zip|tar|gz|7z)$/.test(n)) return "zip";
    return "txt";
  }


  /* --- minimal zip writer (STORE method, CRC-32, no deps) --------------
   * ONLY for multi-file adds: several documents must arrive as ONE
   * archive because a single ingest replaces the corpus. A lone
   * document uploads as itself — no wrapper, no renamed copy. */

  let CRC_TABLE = null;
  function crc32(u8) {
    if (!CRC_TABLE) {
      CRC_TABLE = new Uint32Array(256);
      for (let n = 0; n < 256; n++) {
        let c = n;
        for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
        CRC_TABLE[n] = c >>> 0;
      }
    }
    let c = 0xFFFFFFFF;
    for (let i = 0; i < u8.length; i++) c = CRC_TABLE[(c ^ u8[i]) & 0xFF] ^ (c >>> 8);
    return (c ^ 0xFFFFFFFF) >>> 0;
  }

  async function buildZip(files) {
    const enc = new TextEncoder();
    const parts = [];
    const central = [];
    let offset = 0;
    const now = new Date();
    const dosTime = ((now.getHours() << 11) | (now.getMinutes() << 5) |
                     (now.getSeconds() >>> 1)) & 0xFFFF;
    const dosDate = (((now.getFullYear() - 1980) & 0x7F) << 9) |
                    ((now.getMonth() + 1) << 5) | now.getDate();

    for (const f of files) {
      const data = new Uint8Array(await f.arrayBuffer());
      const name = (f.name || "file").split("/").pop();
      const nb = enc.encode(name);
      const crc = crc32(data);

      const lh = new Uint8Array(30);
      const dv = new DataView(lh.buffer);
      dv.setUint32(0, 0x04034b50, true);   // local file header signature
      dv.setUint16(4, 20, true);           // version needed
      dv.setUint16(6, 0x0800, true);       // flags: UTF-8 names
      dv.setUint16(8, 0, true);            // method: STORE
      dv.setUint16(10, dosTime, true);
      dv.setUint16(12, dosDate, true);
      dv.setUint32(14, crc, true);
      dv.setUint32(18, data.length, true); // compressed size
      dv.setUint32(22, data.length, true); // uncompressed size
      dv.setUint16(26, nb.length, true);
      dv.setUint16(28, 0, true);           // extra length
      parts.push(lh, nb, data);

      central.push({ nb, crc, size: data.length, offset });
      offset += 30 + nb.length + data.length;
    }

    const cdParts = [];
    let cdSize = 0;
    for (const e of central) {
      const ch = new Uint8Array(46);
      const dv = new DataView(ch.buffer);
      dv.setUint32(0, 0x02014b50, true);   // central directory signature
      dv.setUint16(4, 20, true);           // version made by
      dv.setUint16(6, 20, true);           // version needed
      dv.setUint16(8, 0x0800, true);       // flags: UTF-8
      dv.setUint16(10, 0, true);           // method: STORE
      dv.setUint16(12, dosTime, true);
      dv.setUint16(14, dosDate, true);
      dv.setUint32(16, e.crc, true);
      dv.setUint32(20, e.size, true);
      dv.setUint32(24, e.size, true);
      dv.setUint16(28, e.nb.length, true);
      dv.setUint32(38, 0, true);           // external attrs
      dv.setUint32(42, e.offset, true);    // local header offset
      cdParts.push(ch, e.nb);
      cdSize += 46 + e.nb.length;
    }

    const eocd = new Uint8Array(22);
    const dv = new DataView(eocd.buffer);
    dv.setUint32(0, 0x06054b50, true);     // end of central directory
    dv.setUint16(8, central.length, true); // entries on this disk
    dv.setUint16(10, central.length, true);
    dv.setUint32(12, cdSize, true);
    dv.setUint32(16, offset, true);        // central dir offset

    return new Blob([...parts, ...cdParts, eocd], { type: "application/zip" });
  }

  /* ------------------------------------------------------------------ */
  /* upload + ingest — everything reports into the chat log               */
  /* ------------------------------------------------------------------ */

  function humanSize(n) {
    if (n >= 1048576) return (n / 1048576).toFixed(1) + " MB";
    return Math.max(1, Math.round(n / 1024)) + " KB";
  }

  async function uploadZip(file, forcedName) {
    if (!file) return;
    const name = forcedName || file.name || "upload.zip";
    if (!UPLOAD_TYPES.test(name)) {
      addSysLine("can't index " + name + " — a zip archive or a document " +
                 "(pdf, docx, xlsx, pptx, csv, md, txt, epub, html, png, jpg) works");
      return;
    }
    /* no log lines for the happy path — the Sources panel IS the progress
       UI: the file appears there with its spinner the moment the upload
       lands, and flips to a checkmark when the corpus has it */
    try {
      const body = new FormData();
      body.append("file", file, name);
      /* the upload belongs to the ACTIVE chat: sources are chat-scoped
         (each conversation owns its documents, and they never appear in
         another chat), so the chat id rides both the upload and the
         ingest that indexes it */
      const chatId = encodeURIComponent(activeSession().id);
      const r = await fetch("/upload?chat=" + chatId, { method: "POST", body });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.error || "upload failed (" + r.status + ")");
      const stored = data.file || name;
      rememberUpload(stored, null, activeSession().id, true);
      if (wsOpen()) {
        ws.send(JSON.stringify({ type: "ingest", file: stored, chat_id: activeSession().id }));
      } else {
        addSysLine(DEMO
          ? "demo mode — connect to a running lava instance for real answers"
          : "not connected — is 'lava serve --web' running?");
        if (DEMO) {              // demo: simulate the ingest finishing
          demoIngest(stored);
        }
      }
    } catch (e) {
      addSysLine("upload failed: " + (e.message || e));
    }
  }

  /* the demo twin of the ingest pipeline: the spinner runs ~900 ms, then
     the demo corpus gains the file and the row flips to its checkmark —
     exactly the two states a real upload renders, minus the server */
  function demoIngest(stored) {
    setTimeout(() => {
      demoSources.push({ file: stored, chunks: 24, placeholders: 0, checked: true });
      renderSources(demoSources);
      renderChatSources();
      rememberUpload(stored, null, activeSession().id, false);
    }, 900);
  }

  /* ---- window-level drag & drop: same path as the + button — zips,
     documents and photos all upload directly --------------------------- */

  let dragDepth = 0;
  function hasFiles(e) {
    return e.dataTransfer && [...(e.dataTransfer.types || [])].includes("Files");
  }
  window.addEventListener("dragenter", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth++;
  });
  window.addEventListener("dragover", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
  });
  window.addEventListener("dragleave", (e) => {
    if (!hasFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
  });
  window.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    const files = [...e.dataTransfer.files];
    if (files.length) addFiles(files);
  });

  /* ------------------------------------------------------------------ */
  /* sources panel — collapsible; scoped to the ACTIVE chat                */
  /* ------------------------------------------------------------------ */

  /* Sources are per-chat: a session records the uploads made into it
     (zip name + counts), and the panel shows exactly those. A brand-new
     chat starts EMPTY — nothing preloaded, nothing from other chats;
     the global /sources endpoint stays the server-side truth that a
     chat's list is reconciled against (so the panel never shows a source
     the corpus no longer has, and never shows corpus files this chat
     did not add). */

  const sourcesPanel = $("sources-panel");
  const sourcesScrim = $("sources-scrim");
  const sourcesToggle = $("src-toggle");
  const sourcesBody = $("sources-body");
  const srcFab = $("src-fab");
  let sourcesOpen = false;
  let sourcesTimer = null;
  let corpus = [];            // server-side corpus summary (all files)
  let deletingFile = null;    // guards double-clicks on a delete button

  function docIcon(name) {
    return fileTag(name);
  }
  const SRC_ICONS = {
    pdf: '<path d="M7 3h7l5 5v13a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M14 3v5h5" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><text x="12" y="17.5" text-anchor="middle" font-size="6.5" font-weight="700" fill="currentColor">PDF</text>',
    xls: '<rect x="3.5" y="4.5" width="17" height="15" rx="2" fill="none" stroke="currentColor" stroke-width="2"/><path d="M3.5 9.5h17M3.5 14.5h17M9.5 4.5v15M15 4.5v15" stroke="currentColor" stroke-width="1.6"/>',
    doc: '<path d="M7 3h7l5 5v13a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M14 3v5h5M9 13h6M9 16.5h6" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>',
    img: '<rect x="4" y="5" width="16" height="14" rx="2" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="9" cy="10" r="1.6" fill="currentColor"/><path d="M5 18l4.5-5 3.5 4 2.5-2.5L19 18" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>',
    zip: '<path d="M7 3h10a1 1 0 0 1 1 1v16a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 3v3m0 2v3m0 2v3" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
    txt: '<path d="M7 3h7l5 5v13a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M14 3v5h5M9 12h6M9 15.5h4" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
  };

  function renderSources(list) {
    corpus = Array.isArray(list) ? list : [];
    renderChatSources();
  }

  /* the panel renders the ACTIVE chat's sources — reconciled with the
     chat's own server-side corpus summary (fetched with this chat's id),
     so a source deleted server-side drops out of the list and the
     numbers stay honest */
  function renderChatSources() {
    const s = activeSession();
    if (!Array.isArray(s.sources)) s.sources = [];
    const visible = [];
    for (const src of s.sources) {
      const live = corpus.find((c) => c.file === src.file);
      if (live) {
        /* server truth: the file is indexed — checked (the row's
           checkmark keys off it) and never still processing */
        const merged = Object.assign({}, src, live);
        merged.checked = true;
        merged.processing = false;
        visible.push(merged);
      } else {
        visible.push(src);
      }
    }
    s.sources = visible;
    sourcesBody.textContent = "";
    if (!visible.length) {
      sourcesBody.appendChild(el("p", "sources-empty",
        "no sources in this chat yet — add files with + to start"));
    } else {
      for (const item of visible) {
        sourcesBody.appendChild(sourceRow(item));
      }
    }
    /* corpus count pill in the panel header follows this chat's sources */
    const badge = $("src-count");
    badge.textContent = String(visible.length);
    badge.hidden = visible.length === 0;
  }

  /* a source row stays minimal: the file name and its processing status
     — a spinner while it uploads/indexes, a checkmark once the corpus
     has it, a quiet ✕ when it failed or could not be read. No chunk
     counts, no status text; the tooltips carry the rest. */
  function sourceRow(s) {
    const row = el("div", "src-item");
    if (sourceFailed(s)) row.classList.add("unreadable");
    const icon = el("span", "src-icon");
    icon.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">' +
      (SRC_ICONS[docIcon(s.file)] || SRC_ICONS.txt) + "</svg>";
    row.appendChild(icon);
    const main = el("div", "src-main");
    main.appendChild(el("div", "src-name", s.file));
    row.appendChild(main);
    row.appendChild(statusMark(s));
    /* delete: removes the source from this chat's list AND from the
       retrieval corpus (server rebuilds the index without it) */
    const del = el("button", "src-del");
    del.type = "button";
    del.setAttribute("aria-label", "Delete source " + s.file);
    del.title = "Delete this source";
    del.innerHTML = '<svg viewBox="0 0 24 24" width="13" height="13" aria-hidden="true">' +
      '<path d="M4 7h16M9 7V5a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2m-9 0l1 13a1 1 0 0 0 1 1h6' +
      'a1 1 0 0 0 1-1l1-13M10 11v6m4-6v6" fill="none" stroke="currentColor" ' +
      'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    del.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteSource(s);
    });
    row.appendChild(del);
    return row;
  }

  function sourceFailed(s) {
    return !!s.failed ||
      (!!s.checked && ((s.chunks | 0) === 0 || s.placeholders > 0));
  }

  /* the processing status, one mark: spinner (still uploading, indexing,
     or waiting on the server's truth), checkmark (the corpus has it),
     ✕ (failed / unreadable — the row dims with it) */
  function statusMark(s) {
    const failed = sourceFailed(s);
    const state = failed ? "is-failed"
      : (s.processing || !s.checked) ? "is-processing" : "is-ready";
    const mark = el("span", "src-status " + state);
    if (state === "is-processing") {
      mark.title = "processing";
      mark.innerHTML = '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">' +
        '<circle cx="12" cy="12" r="8.5" fill="none" stroke="currentColor" ' +
        'stroke-width="2.6" stroke-linecap="round" stroke-dasharray="34 20"/></svg>';
    } else if (state === "is-failed") {
      mark.title = s.failed ? "failed to index" : "no readable text found";
      mark.innerHTML = '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">' +
        '<path d="M6.5 6.5l11 11m0-11l-11 11" fill="none" stroke="currentColor" ' +
        'stroke-width="2.4" stroke-linecap="round"/></svg>';
    } else {
      mark.title = "ready";
      mark.innerHTML = '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">' +
        '<path d="M5.5 12.5l4.5 4.5L19 8" fill="none" stroke="currentColor" ' +
        'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    }
    return mark;
  }

  /* deleting a source takes it out of THIS chat's corpus (the chat owns
     its documents exclusively: no other conversation is affected) and
     out of its list; the retrieval context is rebuilt server-side and
     the running engine hot-reloads it */
  function deleteSource(s) {
    if (deletingFile) return;           // one delete at a time
    if (!window.confirm('Delete "' + s.file + '" from this chat? ' +
        "It is removed from the sources list and the retrieval corpus.")) return;
    deletingFile = s.file;
    /* no "deleting…" line: the row simply leaves the panel when the
       server confirms (sources_removed) */
    if (wsOpen()) {
      ws.send(JSON.stringify({ type: "delete_source", file: s.file,
                               chat_id: activeSession().id }));
    } else if (DEMO) {
      demoDeleteSource(s.file);
    } else {
      deletingFile = null;
      addSysLine("not connected — is 'lava serve --web' running?");
    }
  }

  function dropFromSession(file, chatId) {
    /* a source deleted from ONE chat leaves that chat only: sessions are
       independent, each with its own sources list (a chat_id-less event
       keeps the legacy every-session sweep for the shared scope) */
    if (chatId) {
      const c = chats.find((x) => x.id === chatId);
      if (c && Array.isArray(c.sources)) {
        c.sources = c.sources.filter((src) => src.file !== file);
      }
    } else {
      for (const c of chats) {
        if (Array.isArray(c.sources)) {
          c.sources = c.sources.filter((src) => src.file !== file);
        }
      }
    }
    saveChats();
    renderChatSources();
  }

  /* an upload made in a chat records its sources into that chat. The
     zip name is PROVISIONAL until ingest_done names the actual files it
     added (a zip explodes into N sources); deleting then acts on the
     real source files, never on a name the server never indexed. The
     ``processing`` flag is the row's spinner: true while the file
     uploads/indexes, cleared when the corpus takes it. */
  function rememberUpload(zipName, realFiles, chatId, processing) {
    if (!zipName) return;
    /* the ingest that reported may belong to another tab/chat: record
       into THAT chat, not whichever one is active here now */
    const s = chatId
      ? (chats.find((c) => c.id === chatId) || activeSession())
      : activeSession();
    if (!Array.isArray(s.sources)) s.sources = [];
    let changed = false;
    const touch = (file) => {      // entry exists-or-created; state follows
      let entry = s.sources.find((src) => src.file === file);
      if (!entry) {
        s.sources.push({ file, chunks: 0, placeholders: 0,
                         processing: !!processing });
        changed = true;
      } else if (!!entry.processing !== !!processing) {
        entry.processing = !!processing;
        changed = true;
      }
    };
    if (Array.isArray(realFiles) && realFiles.length) {
      for (const f of realFiles) {
        touch(f);
      }
      // drop the provisional zip entry (replaced by the real files)
      if (zipName && !realFiles.includes(zipName)) {
        const before = s.sources.length;
        s.sources = s.sources.filter((src) => src.file !== zipName);
        changed = changed || s.sources.length !== before;
      }
    } else {
      touch(zipName);
    }
    if (changed) {
      saveChats();
      renderChatSources();
    }
  }

  /* an ingest that failed leaves its mark ON THE ROW (✕), not only in
     the log: the spinner must not spin forever on a dead upload */
  function markSourceFailed(file, chatId) {
    const s = chatId
      ? (chats.find((c) => c.id === chatId) || activeSession())
      : activeSession();
    const entry = Array.isArray(s.sources) &&
      s.sources.find((src) => src.file === file);
    if (entry) {
      entry.processing = false;
      entry.failed = true;
      saveChats();
      renderChatSources();
    }
  }

  async function refreshSources() {
    if (DEMO) {
      /* demo has no server truth: the demo corpus starts empty and only
         grows from uploads staged in this page (never preloaded) */
      renderSources(demoSources);
      renderChatSources();
      return;
    }
    clearTimeout(sourcesTimer);
    sourcesTimer = setTimeout(async () => {
      try {
        /* the ACTIVE chat's server-side truth: /sources?chat=<id> returns
           exactly this conversation's documents (another chat's files
           never enter this panel) */
        const chatId = encodeURIComponent(activeSession().id);
        const r = await fetch("/sources?chat=" + chatId);
        if (!r.ok) return;
        const data = await r.json();
        renderSources(Array.isArray(data.sources) ? data.sources : []);
        renderChatSources();
      } catch (e) { /* offline — keep the last list */ }
    }, 120);
  }

  /* ---- open / close / collapse ----------------------------------------- */

  /* Two independent states:
     - sourcesOpen drives the NARROW-screen drawer (slide-over + scrim).
     - src-collapsed is the user's collapse choice on ANY screen: the
       panel is out of the way, the restore fab (src-fab) shows. The
       choice persists like the sidebar's. */

  const LS_SRC = "lava.src.collapsed";

  function setSourcesOpen(open) {
    sourcesOpen = open;
    app.classList.toggle("sources-open", open);
    sourcesScrim.hidden = !open;
    sourcesToggle.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      refreshSources();
      $("sources-close").focus();
    }
  }

  function setSourcesCollapsed(collapsed) {
    app.classList.toggle("src-collapsed", collapsed);
    if (collapsed) setSourcesOpen(false);   // collapsed beats the drawer
    srcFab.hidden = !collapsed;
    srcFab.setAttribute("aria-expanded", collapsed ? "true" : "false");
    $("src-collapse").setAttribute("aria-label",
      collapsed ? "Show sources" : "Collapse sources");
    try { localStorage.setItem(LS_SRC, collapsed ? "1" : "0"); } catch (e) { }
  }

  sourcesToggle.addEventListener("click", () => setSourcesOpen(!sourcesOpen));
  sourcesScrim.addEventListener("click", () => setSourcesOpen(false));
  $("sources-close").addEventListener("click", () => setSourcesOpen(false));
  $("src-collapse").addEventListener("click", () => setSourcesCollapsed(true));
  srcFab.addEventListener("click", () => setSourcesCollapsed(false));
  /* restore the user's collapse choice (before first paint) */
  try {
    if (localStorage.getItem(LS_SRC) === "1") setSourcesCollapsed(true);
  } catch (e) { }

  /* the sources panel header has no + of its own anymore: adding
     sources lives in ONE place, the dock's + above the chatbox (it
     opens the file picker directly) */

  /* Escape closes whatever is topmost */
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (!chatMenu.hidden) { closeChatMenu(); return; }
    if (!userMenu.hidden) { closeUserMenu(); return; }
    if (app.classList.contains("sb-open")) { closeSidebar(); return; }
    if (sourcesOpen) { setSourcesOpen(false); return; }
    if (app.classList.contains("src-collapsed")) setSourcesCollapsed(false);
  });

  /* ------------------------------------------------------------------ */
  /* websocket                                                           */
  /* ------------------------------------------------------------------ */

  let ws = null;
  let wsAttempts = 0;
  let wsTimer = null;

  const wsOpen = () => ws && ws.readyState === WebSocket.OPEN;

  function wsURL() {
    if (!/^https?:$/.test(location.protocol)) return null;
    return (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws";
  }

  function scheduleReconnect() {
    if (DEMO) return;
    const wait = Math.min(8000, 500 * Math.pow(2, wsAttempts++));
    wsTimer = setTimeout(connect, wait);
  }

  function connect() {
    const url = wsURL();
    if (!url) return;
    try {
      ws = new WebSocket(url);
    } catch (e) {
      scheduleReconnect();
      return;
    }
    ws.onmessage = (ev) => {
      /* a BINARY frame is streamed TTS audio: the tts_chunk event right
         before it announced it; everything else is JSON */
      if (typeof ev.data !== "string") { playTtsChunk(ev.data); return; }
      try { handleEvent(JSON.parse(ev.data)); } catch (e) { /* ignore */ }
    };
    ws.onclose = () => {
      /* the socket died: the server session died with it — the mic
         must not sit silently hot streaming into a closed pipe */
      if (duplexMode === "server") hardStopVoice();
      scheduleReconnect();
    };
    ws.onerror = () => { /* onclose follows */ };
  }

  function handleEvent(ev) {
    if (!ev || typeof ev !== "object") return;
    switch (ev.type) {
      case "hello":
        /* the agent reports its turn-taking mode. The popover is gone:
           the browser's mic is its own full-duplex toggle, so the hello
           mode is informational only (it still drives nothing here). */
        /* the host's neural Piper voice: prefer it over this browser's
           robotic system voices for every spoken answer */
        serverVoice = !!ev.tts;
        /* the host runs the streaming duplex stack (Silero VAD +
           cloud ASR + Piper): the mic button streams PCM to the server
           pipeline instead of this browser's Web Speech */
        serverDuplex = ev.duplex === "server";
        break;

      case "user":
        /* chat-scoped events carry chat_id: a turn from another tab's
           chat (or the shared voice scope) renders in THIS log only when
           it carries no chat scope or this chat's id */
        if (ev.chat_id && ev.chat_id !== activeSession().id) break;
        /* spoken turns render like typed ones: the bare text, no voice
           suffix — the conversation reads as a plain transcript */
        if (ev.via !== "chat") {
          turnStopped = false;   /* a fresh voice turn: a stale Stop from
             the previous turn must not mute THIS turn's answer (typed
             turns reset it in submitQuestion; voice turns never passed
             through it) */
          addMsg("you", ev.text || "");
          /* the turn the duplex session dispatched has left the
           * composer: its asr_final is in the log now — the chatbox
           * comes back empty for the next phrase (the same reset a
           * sent typed draft gets) */
          clearVoiceTranscript();
          /* a voice turn from the host's mic is a turn in flight here
             too: the console's button becomes Stop until its answer (or
             an interrupt) lands — and it is stoppable from any tab */
          setAskBusy(true);
        }
        break;

      case "answer":
        /* an answer to another chat's question belongs to that chat's
           log, not this one's */
        if (ev.chat_id && ev.chat_id !== activeSession().id) break;
        clearProgressLine();  /* the narration dies with the turn */
        addMsg("lava", ev.text || "", ev);
        if (ev.via === "chat") {
          if (askBusy) setAskBusy(false);
          /* flush BEFORE speaking: a queued barge-in resubmits (which
             calls stopBrowserSpeech), and in the old order that cancelled
             the speech this very handler had just started — a stale
             queued barge-in silenced every following answer */
          flushPendingBargein();
          if (!askBusy) {
            /* asked from THIS browser: speak the response here (the Pi
               speaks its own voice turns through its speaker). A turn
               the user STOPPED renders in the log but never speaks */
            if (turnStopped) turnStopped = false;
            else speakInBrowser(ev.text || "");
          }
        } else {
          if (askBusy) setAskBusy(false);
          /* a duplex turn on a host WITHOUT Piper: the session marked
             the answer speak_local — this browser voices it with its own
             engine (with Piper, the session streams the audio instead,
             and nothing speaks here) */
          if (ev.speak_local && !turnStopped) {
            turnStopped = false;
            speakInBrowser(ev.text || "");
          }
        }
        break;

      case "interrupted":
        stopBrowserSpeech();
        clearProgressLine();  /* the turn was cut: the narration goes too */
        addSysLine("interrupted");
        if (askBusy) setAskBusy(false);
        flushPendingBargein();     // the barge-in speech becomes the question
        break;

      case "tool":
        /* tool calls are NOT rendered in this UI — the log shows the
           agent's narration ("agent_progress") and the finished answer,
           never the plumbing behind them. The server still publishes
           these events (the tests assert them; other consumers may
           listen), so the case stays, deliberately doing nothing */
        break;

      case "agent_progress":
        /* the agentic loop thinking out loud, one line at a time:
           what it's doing NOW, in its own words. Renders only in this
           chat's turns; the duplex session speaks the same line */
        if (ev.chat_id && ev.chat_id !== activeSession().id) break;
        setProgressLine(ev.text || "");
        break;

      case "file_offer":
        /* send_file shipped a file to the browser: a download card in
           the log, persisted with the session (the token expires
           server-side; the card then downloads nothing, as it says) */
        if (ev.chat_id && ev.chat_id !== activeSession().id) break;
        addOfferMessage(ev);
        break;

      case "upload":
        /* a file landed server-side (this tab or another): the row
           appears in THIS chat's panel with its spinner — the panel is
           the whole progress UI, the log stays quiet */
        if (!ev.chat_id || ev.chat_id === activeSession().id) {
          rememberUpload(ev.file, null, ev.chat_id || null, true);
        }
        break;

      case "ingest_start":
        /* indexing began (this tab or another): keep the spinner up */
        if (!ev.chat_id || ev.chat_id === activeSession().id) {
          rememberUpload(ev.file, null, ev.chat_id || null, true);
        }
        break;

      case "ingest_done":
        /* the upload belongs to the chat that was active when it was
           sent (its chat_id): the sources land in THAT conversation's
           list only; another chat's panel never sees them. No "corpus
           ready" line — the row's checkmark IS the notice */
        if (ev.chat_id && ev.chat_id !== activeSession().id) break;
        rememberUpload(ev.file, Array.isArray(ev.sources) ? ev.sources : null,
                       ev.chat_id || null);
        refreshSources();
        break;

      case "sources_removed":
        /* the source left ITS chat's corpus: drop it from that chat's
           list and re-render the panel (the engine already hot-reloaded
           that chat's index) — no "removed" line, the row leaving IS
           the notice */
        deletingFile = null;
        dropFromSession(ev.file, ev.chat_id || null);
        if (!ev.chat_id || ev.chat_id === activeSession().id) {
          refreshSources().then(() => renderChatSources());
        }
        break;

      case "chat_flushed":
        /* a chat was deleted: its documents, extracted content,
           embeddings, indexes and uploads are purged server-side. The
           panel shows it (its rows are gone); the log keeps only what
           needs reading */
        refreshSources();
        break;

      case "chat_flush_error":
        addSysLine("flush failed for chat: " + (ev.message || "see lava logs"));
        break;

      case "source_delete_error":
        deletingFile = null;
        addSysLine("delete failed for " + ev.file + ": " +
                   (ev.message || "see lava logs"));
        break;

      case "ingest_error":
        if (!ev.chat_id || ev.chat_id === activeSession().id) {
          /* the row keeps its ✕; the log line stays too — an error is
             worth reading, unlike the happy-path stages */
          markSourceFailed(ev.file, ev.chat_id || null);
          addSysLine("ingest failed for " + ev.file + ": " +
                     (ev.message || "see lava logs"));
        }
        break;

      case "error":
        addSysLine(ev.message || "error");
        if (ev.ask) { setAskBusy(false); flushPendingBargein(); }
        if (ev.ask) clearProgressLine();  /* the turn died: the narration goes */
        break;

      case "duplex":
        /* the agent confirmed a mode switch. The popover is gone; the
           browser's mic toggle stays the single source of truth for ITS
           voice input, so the broadcast is informational only. */
        break;

      case "duplex_ready":
        /* the server's streaming session is live: the mic starts
           streaming PCM once the permission grant lands (the two race;
           whichever comes second starts the capture) */
        duplexReady = true;
        if (duplexMode === "server" && micStream) beginDuplexCapture();
        break;

      case "duplex_unavailable":
        /* the host runs no VAD/ASR: no dead mic — this browser's Web
           Speech duplex takes the same button over */
        if (duplexMode === "server") {
          stopServerDuplex();
          startWebSpeech();
        }
        break;

      case "duplex_state":
        /* listening | turning | speaking — the server's state manager.
           The button's look stays the waveform either way (the design's
           third state: LAVA speaking, STILL listening); the speaking
           flag re-aims the tooltip at whose voice is in the air */
        if (duplexMode === "server") {
          hostSpeaking = ev.state === "speaking";
          syncMicTitle();
        }
        break;

      case "asr_partial":
        /* the live hypothesis, streamed as the user speaks (the full
           transcript so far, not a delta): the chatbox mirrors it in
           real time, before anything is sent */
        if (duplexMode === "server") {
          asrFinal = "";
          asrInterim = (ev.text || "").trim();
          reflectASR();
        }
        break;

      case "asr_final":
        /* the endpoint's authoritative transcript. It shows in the box
           until the turn it dispatched publishes its "user" event — then
           the phrase has left the composer and the box resets */
        if (duplexMode === "server") {
          asrInterim = "";
          asrFinal = (ev.text || "").trim();
          reflectASR();
        }
        break;

      case "barge_in":
        /* speech mid-answer: the previous transcript is COMPLETELY
           cleared from the chatbox — the new utterance's partials
           replace it — and the streamed answer stops mid-sentence */
        addSysLine("barge-in — interrupting the current answer…");
        stopBrowserSpeech();
        clearVoiceTranscript();
        break;

      case "tts_chunk":
        /* a binary WAV frame follows right behind this event: the
           chunk's seq (the socket guarantees the order; seq is the
           bookkeeping) */
        ttsDone = false;
        break;

      case "tts_done":
        /* the stream ended: once the queue drains, the console stops
           talking and Send returns */
        ttsDone = true;
        ttsDrain();
        break;

      case "pong":
        break;
    }
  }

  /* ------------------------------------------------------------------ */
  /* demo mode (?demo=1) — the chat console without a server              */
  /* ------------------------------------------------------------------ */

  /* demo mode starts with an EMPTY sources panel too: sample sources are
     exactly what a new chat must not show. Uploading in demo mode stages
     demo entries; deleting works the same as live (minus the server). */
  let demoSources = [];

  function demoChats() {
    const mk = (title, messages, sources) => ({
      id: "c" + Math.random().toString(36).slice(2, 8),
      title, titled: true, created: Date.now(),
      messages: messages.map(([role, text, meta]) => ({ role, text, meta })),
      sources: sources || [],
    });
    const c1 = mk("Chat 1", []);
    c1.titled = false;          // fresh chat: auto-titles on its first question
    /* the seeded demo conversations carry their own sources; the ACTIVE
       chat is c1, so the panel is empty until something is added */
    return [
      c1,
      mk("Product Research", [
        ["you", "Which source files could not be read?"],
        ["lava", "scan004.tiff could not be parsed — it landed as a placeholder chunk. [1] Every other file in the corpus indexed cleanly. [2]",
         { verdict: "SUPPORTED", outcome: "ANSWERED",
           citations: ["emea_revenue.xlsx sheet 2", "product_spec.docx table 2"] }],
      ], [
        { file: "emea_revenue.xlsx", chunks: 12, placeholders: 0, checked: true },
        { file: "product_spec.docx", chunks: 42, placeholders: 0, checked: true },
        { file: "scan004.tiff", chunks: 0, placeholders: 1, checked: true },
      ]),
      mk("Fit Assistant", [
        ["you", "Which inspection steps apply to the Aurora B housing?"],
        ["lava", "The housing must pass the seal-integrity check and the thermal-cycle test before shipping. [1]",
         { verdict: "PARTIAL", citations: ["inspection_guide.epub ch. 3"] }],
      ], [
        { file: "inspection_guide.epub", chunks: 31, placeholders: 0, checked: true },
      ]),
      mk("Project Plan", [
        ["you", "Draft a three-milestone plan for the certification exam."],
        ["lava", "Milestone 1 — freeze the corpus and policy. Milestone 2 — item writing and review. Milestone 3 — standard setting and publication. [1]",
         { verdict: "SUPPORTED", citations: ["policy.pdf section 2"] }],
      ], [
        { file: "policy.pdf", chunks: 18, placeholders: 0, checked: true },
      ]),
    ];
  }

  /* demo twin of the delete path: drops the file from the ACTIVE chat's
     list and from the demo corpus summary — quietly, like the real one
     (the row leaving the panel is the whole notice) */
  function demoDeleteSource(file) {
    setTimeout(() => {
      demoSources = demoSources.filter((s) => s.file !== file);
      deletingFile = null;
      dropFromSession(file, activeSession().id);
      renderSources(demoSources);
      renderChatSources();
    }, 600);
  }

  /* demo twin of the flush path: a deleted chat's sources simply stop
     existing (no server, no files) */
  function demoFlushChat(chatId) {
    addSysLine("chat deleted — its sources are flushed (demo)");
  }

  let demoTimer = null;
  let demoToken = 0;

  /* the demo turn shows what a live turn looks like offline: the
     narration line while it "works" (agent_progress is what a real
     server sends), then the cited answer. Tool calls render nowhere
     in this UI — on purpose — so the demo doesn't fake them either. */
  function demoChatTurn(q, viaVoice) {
    addMsg("you", q);   // demo twin: no voice tag either
    setAskBusy(true);
    const token = ++demoToken;
    setTimeout(() => {
      if (token === demoToken)
        setProgressLine("Checking the indexed documents for the sensor rating.");
    }, 250);
    demoTimer = setTimeout(() => {
      if (token !== demoToken) return;
      clearProgressLine();
      addMsg("lava",
        "The Aurora B sensor is rated IP67. [1] The housing is sealed against " +
        "dust and brief immersion. [2] Its detection score is " +
        "\\(S = \\frac{TP}{TP + FP}\\). [1]",
        { verdict: "SUPPORTED", outcome: "ANSWERED",
          citations: ["product_spec.docx table 2", "inspection_guide.epub ch. 3"] });
      setAskBusy(false);
    }, 1600);
  }

  /* ------------------------------------------------------------------ */
  /* boot                                                                 */
  /* ------------------------------------------------------------------ */

  if (DEMO && !loadChats()) {
    chats = demoChats();
    activeId = chats[0].id;
  }

  renderChatList();
  renderSession();
  refreshSources();
  renderChatSources();   // panel paints the active chat's (empty) sources

  if (DEMO) {
    /* optional mic-state preview without a mic: ?demo=1&voice=1 lights
       the full-duplex button — waveform, tooltip and all — so the
       active state can be inspected offline */
    if (params.get("voice") === "1") { fullActive = true; setMicActive(true); }
  } else if (!wsURL()) {
    addSysLine("open this page via 'lava serve --web', or add ?demo=1 to preview");
  } else {
    connect();
  }

})();
