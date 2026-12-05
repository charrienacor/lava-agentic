/* Full Duplex voice: the mic button's engine — and the console's voice.
 *
 * Two things ride ONE fdx socket, at two different times:
 *
 *   1. THE VOICE LINK (no mic): the page opens it at load with
 *      startTTS() — no capture, no permissions, safe before any
 *      gesture. Answers handed over as {"type":"speak", text} come
 *      back as binary PCM (the server's local Piper) and play here.
 *      This is why the console never needs the browser's system voice
 *      while the fdx server is up.
 *   2. THE MIC (full duplex): the button's click joins its capture to
 *      the already-open link. Click ON — the mode starts; click OFF —
 *      only the mic stops, the voice link stays up.
 *
 * What the mic click "starts", in order:
 *
 *   1. getUserMedia({audio: {echoCancellation, noiseSuppression,
 *      autoGainControl}}) — the browser's own AEC runs FIRST (pitfall
 *      1: no duplex agent ships without client-side echo cancellation;
 *      whatever the mic hears minus the agent's own playout).
 *   2. the link (reused when open; opened here when the page skipped
 *      startTTS), a worklet capturing 16 kHz mono Int16 PCM in 20 ms
 *      frames.
 *   3. the socket's binary frames OUT (mic) and IN (Piper's TTS
 *      playout through one AudioContext).
 *
 * What mic-OFF means: the worklet and the mic track are torn down; the
 * link and the playout context stay (the next answer still plays).
 * Everything down happens only when the link itself dies — and a dead
 * link reconnects quietly in the background while the console falls
 * back to its browser voice.
 *
 * Server events (text frames): {"type":"partial"|"final","text":...}
 * transcripts (a small status line shows them), {"type":"metrics",...}
 * (p999 frame-gap report), {"type":"agent-speaking","on":bool} (the
 * reading's state), {"type":"fdx-mode","answer":...}. Binary frames
 * in: raw PCM to play.
 *
 * There is no hard-coded port here: the URL comes from
 * window.LAVA_FDX_URL (lava.js sets it from the server's config; see
 * the fdxWsURL() in lava.js) — config/fdx.yaml is the one source.
 */
(function () {
  "use strict";

  const RATE = 16000;          // must match fdx.yaml audio.sample_rate
  const FRAME_MS = 20;         // must match fdx.yaml audio.frame_ms
  const CHUNK = (RATE / 1000) * FRAME_MS;   // samples per message

  /* ---- state ------------------------------------------------------------ */
  let on = false;              // the mic is capturing (full duplex mode)
  let ttsWanted = false;       // the console's voice link is wanted
  let ttsUrl = null;           // remembered for the quiet reconnects
  let ws = null;               // the shared link: voice out, mic + audio in
  let connPromise = null;      // an open() is in flight (shared by both paths)
  let ttsRetry = 0;            // reconnect backoff counter
  let audioCtx = null;         // playout context (created at link start)
  let micStream = null;
  let workletNode = null;
  let statusCb = null;         // optional: lava.js's status line
  let transcriptCb = null;     // (text, isFinal) -> void: every transcript
  let userSpeechCb = null;     // () -> void: the user started a fresh utterance
  let modeCb = null;           // (answer) -> void: "chat" | "pipeline"
  let agentSpeakingCb = null;  // (on) -> void: the agent's voice started/stopped
  let downCb = null;           // () -> void: the mic mode died with the link
  let linkCb = null;           // (state, code) -> void: the link's health,
                               // shown in the console ("up" | "down" |
                               // "retrying" | "busy"; 1013 = server busy)
  let lastClose = { code: 0, reason: "" };   // how the link died last
  let answer = "pipeline";     // until the server's fdx-mode event arrives

  const FDX = {
    /* Is the mic mode on right now? */
    get on() { return on; },

    /* Can answers be handed to the server's Piper right now? (the
     * link is open — mic on or off). lava.js picks the voice with
     * this: Piper when true, its browser voice only otherwise. */
    get canSpeak() {
      return !!(ws && ws.readyState === WebSocket.OPEN);
    },

    /* Who answers a committed turn — "chat" (the console sends the
     * transcript as a chat message) or "pipeline" (this pipeline's own
     * Gemini→Piper voice). Reported by the server on pipeline start. */
    get answer() { return answer; },

    /* lava.js registers a status callback: (text) -> void, shown in the
     * console's status line while the mode runs. */
    onStatus(cb) { statusCb = cb; },

    /* The agent's voice started/stopped (Piper playout server-side):
     * (on) -> void — lava.js drives its Stop state and its echo report
     * from this. */
    onAgentSpeaking(cb) { agentSpeakingCb = cb; },

    /* The mic mode died WITH the link (socket lost mid-session):
     * () -> void — lava.js flips its button back without a click. */
    onDown(cb) { downCb = cb; },

    /* The link's health, for the console's status line: (state, code)
     * -> void with "up" (cleared), "down" (closed; code 1013 = the
     * server's single slot is held — another tab) or "retrying" (the
     * quiet reconnect is scheduled). */
    onLink(cb) { linkCb = cb; },

    /* CHAT MODE'S VOICE: the answer text, read by the local Piper and
     * streamed back as binary PCM (lava.js hands the answer over here
     * instead of speaking it with the browser's voice). Works whatever
     * the mic is doing — the link is the console's voice line. */
    speak(text) {
      if (ws && ws.readyState === WebSocket.OPEN) {
        try { ws.send(JSON.stringify({type: "speak", text: String(text || "")})); }
        catch (e) { /* the link died mid-send: the reconnect takes over */ }
      }
    },

    /* Stop the reading: the server dies mid-word (generation bump) and
     * the locally queued frames fall silent at once. */
    speakStop() {
      if (ws && ws.readyState === WebSocket.OPEN) {
        try { ws.send(JSON.stringify({type: "speak-stop"})); }
        catch (e) { /* the link died: the queued frames die with it */ }
      }
      stopPlayout();
    },

    /* Every transcript, partial or final: (text, isFinal) -> void.
     * chat mode types the partials into the chatbox and sends the
     * final; pipeline mode leaves the handling to the status line. */
    onTranscript(cb) { transcriptCb = cb; },

    /* The user started a fresh utterance (VAD/turn start — the barge-in
     * signal): () -> void. */
    onUserSpeech(cb) { userSpeechCb = cb; },

    /* The server's answer-mode announcement (rides the fdx-mode event
     * on pipeline start). */
    onMode(cb) { modeCb = cb; },

    /* THE VOICE LINK. Connect (or reuse) the fdx socket for playout
     * only — no mic, no permissions, safe at page load. Resolves true
     * when the link is live; a failure schedules a quiet background
     * retry and resolves false (the console reads with its browser
     * voice until the link comes up). */
    async startTTS(url) {
      if (!url) return false;
      ttsWanted = true;
      ttsUrl = url;
      ttsRetry = 0;
      getCtx();            // suspended until a gesture; resumed on the first
      return ensureTTS(url, true);
    },

    /* START (the mic). The link is reused when it is already up (the
     * page opened it for the voice at load); only a capture joins it.
     * Resolves true when the full chain (mic + link) is live, false
     * (with the mic torn back down) if anything refused. */
    async start(url) {
      if (on) return true;
      if (!url) { report("fdx: no server URL"); return false; }
      /* getUserMedia exists only in a SECURE context (https, or
       * http://localhost): on plain http://<lan-ip> Chrome leaves
       * navigator.mediaDevices undefined — fail here with the actual
       * instruction instead of a TypeError from the undefined read */
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        report("fdx: the mic needs a secure context — open via http://localhost" +
               " (ssh -N -L 8000:127.0.0.1:8000 -L 8755:127.0.0.1:8755 <pi>)" +
               " or serve https; Chrome hides it on http://<ip>");
        return false;
      }

      ttsWanted = true;    // a mic session implies the voice link too
      ttsUrl = url;
      /* the link may be mid-reconnect or racing a wedged attempt: give
       * the click a few honest tries before reporting failure */
      let linked = false;
      for (let i = 0; i < 3 && !linked; i++) {
        linked = await ensureTTS(url, false);
        if (linked) linked = !!(ws && ws.readyState === WebSocket.OPEN);
        if (!linked && i < 2) {
          await new Promise((res) => setTimeout(res, 800));
        }
      }
      if (!linked) {
        if (lastClose.code === 1013)
          report("fdx: the voice server is busy — close other lava tabs");
        else
          report("fdx: the voice link would not come up — is ./run.sh running?");
        return false;
      }

      let stream = null, ctx = null, node = null;
      try {
        // 1. the mic, with the browser's AEC — pitfall 1's requirement
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
            sampleRate: RATE,
            channelCount: 1,
          },
        });

        // 2. the capture worklet (16 kHz Int16, 20 ms per post)
        ctx = getCtx();
        if (ctx.state === "suspended") {
          try { await ctx.resume(); } catch (e) { }
        }
        await ctx.audioWorklet.addModule("fdx-worklet.js");
        node = new AudioWorkletNode(ctx, "fdx-capture");
        node.port.onmessage = (ev) => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(ev.data);           // Int16 PCM frame, binary
          }
        };
        const src = ctx.createMediaStreamSource(stream);
        src.connect(node);

        // commit the state only when everything above succeeded
        on = true;
        micStream = stream; workletNode = node;
        return true;
      } catch (e) {
        // tear down whatever got built before the failure — no half-on state
        try { if (node) node.disconnect(); } catch (x) { }
        try { if (stream) stream.getTracks().forEach(t => t.stop()); } catch (x) { }
        report("fdx: " + (e && e.message ? e.message : "failed to start"));
        return false;
      }
    },

    /* The mic stops; the console's voice link stays up (the next
     * answer still plays through it). */
    stopMic() {
      if (!on && !micStream && !workletNode) return;
      on = false;
      stopPlayout();
      teardownMic();
      report("");
    },

    /* STOP everything — the link included. Kept for completeness (the
     * page's mic-OFF uses stopMic; only a deliberate full stop lands
     * here, and it disables the background reconnects). */
    stop() {
      if (!on && !ws && !micStream) return;
      on = false;
      ttsWanted = false;
      stopPlayout();
      teardownMic();
      try { if (ws) { ws.onclose = null; ws.close(); } } catch (e) { }
      ws = null;
      report("");
    },
  };

  /* ---- the link ---------------------------------------------------------- */

  /* One socket, bound once, committed to `ws` immediately: the
   * handlers are on before the connect completes, so connect-time
   * events (fdx-mode, a first transcript) can never be dropped, and
   * inbound audio plays from the first frame. Resolves with the socket
   * once it is open; rejects on error or the 8 s timeout. */
  function connectSocket(url) {
    return new Promise((res, rej) => {
      const socket = new WebSocket(url);
      socket.binaryType = "arraybuffer";
      let opened = false;
      const timeout = setTimeout(() => {
        if (!opened) {
          try { socket.close(); } catch (e) { }
          rej(new Error("fdx connect timeout"));
        }
      }, 8000);

      socket.onopen = () => {
        opened = true;
        clearTimeout(timeout);
        if (linkCb) linkCb("up");
        res(socket);
      };
      socket.onmessage = (ev) => {
        if (typeof ev.data === "string") {
          try { handleEvent(JSON.parse(ev.data)); } catch (e) { }
        } else { playPcm(ev.data); }
      };
      socket.onerror = () => {
        if (!opened) {
          clearTimeout(timeout);
          rej(new Error("cannot reach the fdx server"));
        }
      };
      socket.onclose = (ev) => {
        if (ws !== socket) return;   // a replaced socket's death is noise
        ws = null;
        lastClose.code = ev && ev.code ? ev.code : 0;
        lastClose.reason = ev && ev.reason ? ev.reason : "";
        const code = lastClose.code;
        if (linkCb) linkCb("down", code, lastClose.reason);
        if (agentSpeakingCb) agentSpeakingCb(false);  // the reading died too
        if (on) {                    // the mic mode dies with the link
          on = false;
          stopPlayout();
          teardownMic();
          report("");
          if (downCb) downCb();      // lava.js flips its button back
        }
        if (opened && ttsWanted) scheduleTTSReconnect();
      };

      ws = socket;
    });
  }

  /* Get (or reuse) the open link. `quiet` connects never touch the
   * status line — background reconnects must not nag the user. */
  function ensureTTS(url, quiet) {
    if (ws && ws.readyState === WebSocket.OPEN) return Promise.resolve(true);
    if (connPromise) return connPromise;
    connPromise = connectSocket(url)
      .then(() => { ttsRetry = 0; return true; })
      .catch((e) => {
        if (ws) {                     // still owned here: drop it silently
          const dead = ws;
          ws = null;
          try { dead.close(); } catch (x) { }
        }
        if (!quiet)
          report("fdx: " + (e && e.message ? e.message : "failed to start"));
        scheduleTTSReconnect();
        return false;
      })
      /* the link's death surfaces through the link callback too — the
       * console's status line carries it (1013 = the server's single
       * slot is held, almost always another open lava tab) */
      .then((ok) => {
        if (!ok && linkCb) {
          if (lastClose.code === 1013) linkCb("busy", 1013, lastClose.reason);
        }
        return ok;
      })
      .finally(() => { connPromise = null; });
    return connPromise;
  }

  /* The link died while the voice was wanted: try again, quieter each
   * time (1.5 s doubling, capped at 30 s). The mic start path always
   * retries in the foreground instead. */
  function scheduleTTSReconnect() {
    if (!ttsWanted || connPromise) return;
    const wait = Math.min(30000, 1500 * Math.pow(2, Math.min(ttsRetry++, 5)));
    if (linkCb) {
      /* a busy server stays "busy" through its retries — the message
       * must not downgrade to a generic "retrying" the user can't act
       * on (1013 = the server's single slot is held) */
      linkCb(lastClose.code === 1013 ? "busy" : "retrying", 0, "");
    }
    setTimeout(() => {
      if (ttsWanted && !ws) ensureTTS(ttsUrl, true);
    }, wait);
  }

  /* ---- helpers ----------------------------------------------------------- */

  function report(text) {
    if (statusCb) statusCb(text);
  }

  function handleEvent(ev) {
    if (!ev || typeof ev !== "object") return;
    if (ev.type === "partial" || ev.type === "final") {
      if (transcriptCb) transcriptCb(ev.text || "", ev.type === "final");
      /* the chatbox carries the words in chat mode; the status line
       * narrates only in pipeline mode (no chatbox draft there) */
      if (answer !== "chat")
        report(ev.type === "final"
          ? "you: " + (ev.text || "") : "… " + (ev.text || ""));
    } else if (ev.type === "fdx-mode") {
      answer = ev.answer === "chat" ? "chat" : "pipeline";
      if (modeCb) modeCb(answer);
    } else if (ev.label === "rtvi-ai" &&
               (ev.type === "user-started-speaking" ||
                ev.type === "bot-interrupted")) {
      /* a fresh utterance began — the barge-in signal */
      if (userSpeechCb) userSpeechCb();
    } else if (ev.type === "agent-speaking") {
      if (agentSpeakingCb) agentSpeakingCb(!!ev.on);
    } else if (ev.type === "metrics") {
      /* p999 is in here (pitfall 5); surfaced when lava.js asks */
      FDX.lastMetrics = ev;
    }
  }

  /* The playout context: created once at link start (a page-load
   * AudioContext starts suspended — no gesture yet), resumed by the
   * first user gesture and again defensively on every frame. */
  function getCtx() {
    if (!audioCtx || audioCtx.state === "closed") {
      audioCtx = new AudioContext({ sampleRate: RATE });
      const resume = () => {
        if (audioCtx && audioCtx.state === "suspended")
          audioCtx.resume().catch(() => { });
      };
      resume();   // a gesture may already have happened (mic path)
      window.addEventListener("pointerdown", resume, { passive: true });
      window.addEventListener("keydown", resume, { passive: true });
    }
    return audioCtx;
  }

  /* Inbound binary PCM (from Piper) → audible playout. One context, one
   * queue: frames schedule themselves at the previous frame's end so
   * gaps can't stack (the client-side half of pitfall 5's frame-gap
   * discipline). Scheduled sources are tracked so a Stop can silence
   * the reading at once. */
  let playQ = 0;
  let liveSources = [];
  function playPcm(buf) {
    if (!audioCtx || audioCtx.state === "closed") return;
    if (audioCtx.state === "suspended")
      audioCtx.resume().catch(() => { });
    const i16 = new Int16Array(buf);
    const f32 = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
    const abuf = audioCtx.createBuffer(1, f32.length, RATE);
    abuf.copyToChannel(f32, 0);
    const src = audioCtx.createBufferSource();
    src.buffer = abuf;
    const now = audioCtx.currentTime;
    const at = Math.max(now + 0.02, playQ);
    src.connect(audioCtx.destination);
    src.start(at);
    playQ = at + abuf.duration;
    liveSources.push(src);
    src.onended = () => {
      liveSources = liveSources.filter((s) => s !== src);
    };
  }

  /* The reading falls silent NOW: every scheduled frame is stopped and
   * the queue resets (the Stop button, a barge-in, the mode going off). */
  function stopPlayout() {
    for (const s of liveSources) {
      try { s.stop(); } catch (e) { }
    }
    liveSources = [];
    playQ = 0;
  }

  /* The mic's capture only — the link and the playout context are not
   * the mic's to tear down (mic-OFF keeps the voice line open). */
  function teardownMic() {
    try { if (workletNode) workletNode.disconnect(); } catch (e) { }
    try {
      if (micStream) micStream.getTracks().forEach((t) => t.stop());
    } catch (e) { }
    workletNode = null;
    micStream = null;
  }

  window.FDX = FDX;
})();

/* The capture worklet (loaded by name above). It must be its own file
 * (fdx-worklet.js, served next to this one) — see that file. */
