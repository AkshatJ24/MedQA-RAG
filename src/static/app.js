/* ============================================================
   MedQA frontend — talks to the FastAPI backend in src/api.py.

   Conversation history lives HERE, in the browser, and is sent with
   every request. The server stays stateless, so there is nothing to
   evict and no way for one visitor's conversation to reach another.
   ============================================================ */

(function () {
    "use strict";

    const THEME_KEY = "medqa-theme";
    const SVG_NS = "http://www.w3.org/2000/svg";

    const el = {
        app:        document.querySelector(".app"),
        sidebar:    document.getElementById("sidebar"),
        scrim:      document.getElementById("scrim"),
        themeToggle: document.getElementById("theme-toggle"),

        chat:       document.getElementById("chat-flow"),
        chatScroll: document.getElementById("chat-scroll"),
        empty:      document.getElementById("empty-state"),
        form:       document.getElementById("composer"),
        input:      document.getElementById("question"),
        send:       document.getElementById("send-btn"),
        clear:      document.getElementById("clear-btn"),
        jump:       document.getElementById("jump-btn"),

        chip:       document.getElementById("status-chip"),
        chipText:   document.getElementById("status-text"),
        chipDetail: document.getElementById("status-detail"),

        viewChat:   document.getElementById("view-chat"),
        viewEval:   document.getElementById("view-eval"),
        evalSelect: document.getElementById("eval-run"),
        evalStatus: document.getElementById("eval-status"),
        evalContent: document.getElementById("eval-content"),
        evalCards:  document.getElementById("eval-cards"),
        evalBars:   document.getElementById("eval-bars"),
        evalRows:   document.getElementById("eval-rows"),
        evalCount:  document.getElementById("eval-count"),
        evalCsv:    document.getElementById("eval-csv"),
    };

    /** Conversation so far, in the API's wire format. */
    let history = [];
    let busy = false;

    /* ── DOM helpers ─────────────────────────────────────── */
    function node(tag, className, text) {
        const n = document.createElement(tag);
        if (className) n.className = className;
        if (text !== undefined) n.textContent = text;
        return n;
    }

    /** A sprite reference. SVG class must go through setAttribute. */
    function icon(name, extra) {
        const svg = document.createElementNS(SVG_NS, "svg");
        svg.setAttribute("class", "icon" + (extra ? " " + extra : ""));
        svg.setAttribute("aria-hidden", "true");
        const use = document.createElementNS(SVG_NS, "use");
        use.setAttribute("href", "#i-" + name);
        svg.appendChild(use);
        return svg;
    }

    /* ── Theme ───────────────────────────────────────────────
       One switch, not two buttons. Streamlit needed a pair of
       radio-ish buttons because it could not style a real control
       and every click cost a full st.rerun(); here it is a data
       attribute flip, so the repaint is instant. */
    function applyTheme(name) {
        document.documentElement.dataset.theme = name;
        el.themeToggle.setAttribute("aria-checked", String(name === "dark"));
        try { localStorage.setItem(THEME_KEY, name); } catch (e) { /* private mode */ }
    }

    function initTheme() {
        let saved = null;
        try { saved = localStorage.getItem(THEME_KEY); } catch (e) { /* ignore */ }
        applyTheme(saved === "dark" || saved === "light" ? saved : "light");
        el.themeToggle.addEventListener("click", function () {
            applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
        });
    }

    /* ── Markdown ────────────────────────────────────────────
       Escape FIRST, then apply formatting. Because the model's
       output is escaped before any tag is introduced, it cannot
       inject markup — this is why no sanitiser library is needed. */
    const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

    function escapeHtml(s) {
        return String(s).replace(/[&<>"']/g, function (c) { return ESCAPES[c]; });
    }

    function inlineFormat(s) {
        return s
            .replace(/`([^`]+)`/g, "<code>$1</code>")
            .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
            .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    }

    function renderMarkdown(src) {
        const lines = escapeHtml(src).split("\n");
        const out = [];
        let list = null;

        function closeList() {
            if (list) { out.push("</" + list + ">"); list = null; }
        }

        lines.forEach(function (raw) {
            const line = raw.trim();
            if (!line) { closeList(); return; }

            let m;
            if ((m = line.match(/^(#{1,6})\s+(.*)$/))) {
                closeList();
                const level = Math.min(m[1].length + 2, 6);
                out.push("<h" + level + ">" + inlineFormat(m[2]) + "</h" + level + ">");
            } else if ((m = line.match(/^[-*+]\s+(.*)$/))) {
                if (list !== "ul") { closeList(); out.push("<ul>"); list = "ul"; }
                out.push("<li>" + inlineFormat(m[1]) + "</li>");
            } else if ((m = line.match(/^\d+[.)]\s+(.*)$/))) {
                if (list !== "ol") { closeList(); out.push("<ol>"); list = "ol"; }
                out.push("<li>" + inlineFormat(m[1]) + "</li>");
            } else {
                closeList();
                out.push("<p>" + inlineFormat(line) + "</p>");
            }
        });

        closeList();
        return out.join("");
    }

    /* ── Scrolling ───────────────────────────────────────────
       The chat pane scrolls, not the window, so a long answer never
       pushes the composer off-screen. Auto-follow only while the
       reader is already at the bottom — otherwise streaming tokens
       would yank the page away from whatever they scrolled back to. */
    function distanceFromBottom() {
        const s = el.chatScroll;
        return s.scrollHeight - s.scrollTop - s.clientHeight;
    }

    function atBottom() { return distanceFromBottom() < 120; }

    function scrollToEnd(behavior) {
        el.chatScroll.scrollTo({
            top: el.chatScroll.scrollHeight,
            behavior: behavior || "smooth",
        });
    }

    function follow() { if (atBottom()) scrollToEnd(); }

    /* ── Chat turns ──────────────────────────────────────── */
    function userTurn(text) {
        const row = node("div", "turn is-user");
        row.appendChild(node("div", "user-msg", text));
        return row;
    }

    function botShell() {
        const row = node("div", "turn is-bot");
        const av = node("span", "avatar");
        av.appendChild(icon("pulse"));
        row.appendChild(av);
        const main = node("div", "bot-main");
        row.appendChild(main);
        return { row: row, main: main };
    }

    function botHead(label, chipText, chipClass, chipIcon) {
        const head = node("div", "bot-head");
        head.appendChild(node("span", "who", label));
        if (chipText) {
            const chip = node("span", "chip " + chipClass);
            if (chipIcon) chip.appendChild(icon(chipIcon));
            chip.appendChild(node("span", null, chipText));
            head.appendChild(chip);
        }
        return head;
    }

    function callout(variant, text) {
        const box = node("div", "callout " + variant);
        box.appendChild(icon("alert"));
        box.appendChild(node("span", null, text));
        return box;
    }

    function sourcesBlock(sources) {
        const details = node("details", "sources");

        const summary = node("summary");
        summary.appendChild(icon("book"));
        summary.appendChild(node("span", null,
            sources.length + " retrieved NIH record" + (sources.length === 1 ? "" : "s")));
        summary.appendChild(icon("chevron", "chevron"));
        details.appendChild(summary);

        const list = node("div", "src-list");
        sources.forEach(function (s, i) {
            const item = node("div", "src");
            item.appendChild(node("span", "src-idx", String(i + 1)));

            const col = node("div");
            col.appendChild(node("div", "src-q", s.original_question || "—"));
            const meta = node("div", "src-meta");
            meta.appendChild(node("span", "tag", s.qtype || "n/a"));
            meta.appendChild(node("span", null, s.source || "NIH MedQuAD"));
            col.appendChild(meta);

            item.appendChild(col);
            list.appendChild(item);
        });
        details.appendChild(list);
        return details;
    }

    function formatTimings(t) {
        const parts = Object.keys(t)
            .filter(function (k) { return k !== "total"; })
            .map(function (k) { return k + " " + t[k].toFixed(2) + "s"; });
        return parts.join("  ·  ") + "  ·  total " + t.total.toFixed(2) + "s";
    }

    function assistantTurn(data) {
        const shell = botShell();

        if (data.fallback) {
            const ood = data.fallback_type === "out_of_domain";
            shell.main.appendChild(botHead(
                "MedQA",
                ood ? "Outside scope" : "Insufficient evidence",
                ood ? "is-neutral" : "is-warn",
                "alert"
            ));
            shell.main.appendChild(callout(ood ? "is-neutral" : "is-warn", data.answer));
        } else {
            shell.main.appendChild(botHead("MedQA", "Grounded", "is-ok", "check"));
            const prose = node("div", "prose");
            prose.innerHTML = renderMarkdown(data.answer);
            shell.main.appendChild(prose);
        }

        if (data.sources && data.sources.length) {
            shell.main.appendChild(sourcesBlock(data.sources));
        }
        if (data.timings) {
            shell.main.appendChild(node("div", "timings", formatTimings(data.timings)));
        }
        return shell.row;
    }

    function errorTurn(message) {
        const shell = botShell();
        shell.main.appendChild(botHead("MedQA", "Request failed", "is-warn", "alert"));
        shell.main.appendChild(callout("is-warn", message));
        return shell.row;
    }

    function pendingTurn() {
        const shell = botShell();
        const typing = node("div", "typing");
        const dots = node("span", "dots");
        dots.appendChild(node("i"));
        dots.appendChild(node("i"));
        dots.appendChild(node("i"));
        typing.appendChild(dots);
        typing.appendChild(node("span", null, "Searching verified NIH records…"));
        shell.main.appendChild(typing);
        return shell.row;
    }

    /**
     * An assistant turn whose parts are filled in as stream events land.
     * The slots are created in display order up front, because `sources`
     * arrives before the first token but belongs *below* the answer.
     */
    function liveTurn() {
        const shell = botShell();
        shell.main.appendChild(botHead("MedQA", "Grounded", "is-ok", "check"));

        const body = node("div", "prose");
        const sources = node("div");
        const meta = node("div", "timings");
        meta.hidden = true;

        shell.main.appendChild(body);
        shell.main.appendChild(sources);
        shell.main.appendChild(meta);
        return { row: shell.row, body: body, sources: sources, meta: meta };
    }

    /**
     * Parse a Server-Sent Events byte stream into {event, data} objects.
     * Written by hand because EventSource only speaks GET, and we need to
     * POST the question and conversation history.
     */
    async function* readSSE(stream) {
        const reader = stream.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const step = await reader.read();
            if (step.done) break;
            buffer += decoder.decode(step.value, { stream: true });

            let split;
            while ((split = buffer.indexOf("\n\n")) !== -1) {
                const frame = buffer.slice(0, split);
                buffer = buffer.slice(split + 2);

                let name = "message";
                const data = [];
                frame.split(/\r?\n/).forEach(function (line) {
                    if (line.indexOf("event:") === 0) name = line.slice(6).trim();
                    else if (line.indexOf("data:") === 0) data.push(line.slice(5).trim());
                });

                if (data.length) {
                    yield { event: name, data: JSON.parse(data.join("\n")) };
                }
            }
        }
    }

    /* ── Networking ──────────────────────────────────────── */
    async function ask(question) {
        if (busy) return;
        const text = question.trim();
        if (!text) return;

        busy = true;
        el.send.disabled = true;
        el.empty.hidden = true;
        el.chat.setAttribute("aria-busy", "true");

        el.chat.appendChild(userTurn(text));
        let placeholder = pendingTurn();
        el.chat.appendChild(placeholder);
        scrollToEnd();

        let live = null;
        let answer = "";

        try {
            const res = await fetch("/api/ask/stream", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ question: text, history: history }),
            });

            if (!res.ok) {
                let detail = "HTTP " + res.status;
                try {
                    const err = await res.json();
                    if (typeof err.detail === "string") detail = err.detail;
                    else if (Array.isArray(err.detail) && err.detail[0]) detail = err.detail[0].msg;
                } catch (e) { /* non-JSON error body */ }
                throw new Error(detail);
            }

            for await (const frame of readSSE(res.body)) {
                // The HTTP status was 200 before anything went wrong, so a
                // mid-stream failure can only be reported in-band.
                if (frame.event === "error") throw new Error(frame.data.detail);

                if (frame.event === "refusal") {
                    history = frame.data.history;
                    placeholder.replaceWith(assistantTurn(frame.data));
                    placeholder = null;
                    break;
                }

                // First useful frame — swap the spinner for the live turn.
                if (!live) {
                    live = liveTurn();
                    placeholder.replaceWith(live.row);
                    placeholder = null;
                }

                if (frame.event === "sources") {
                    if (frame.data.sources.length) {
                        live.sources.appendChild(sourcesBlock(frame.data.sources));
                    }
                } else if (frame.event === "token") {
                    answer += frame.data.text;
                    live.body.innerHTML = renderMarkdown(answer);
                    follow();
                } else if (frame.event === "done") {
                    history = frame.data.history;
                    live.body.innerHTML = renderMarkdown(frame.data.answer);
                    live.meta.textContent = formatTimings(frame.data.timings);
                    live.meta.hidden = false;
                }
            }
        } catch (e) {
            const message = e instanceof TypeError
                ? "Could not reach the server. Is it still running?"
                : e.message;
            if (placeholder) placeholder.replaceWith(errorTurn(message));
            else if (live) live.body.appendChild(node("p", null, message));
            else el.chat.appendChild(errorTurn(message));
        } finally {
            busy = false;
            el.send.disabled = false;
            el.chat.setAttribute("aria-busy", "false");
            follow();
        }
    }

    async function checkHealth() {
        try {
            const res = await fetch("/api/health");
            const data = await res.json();
            if (data.status === "ok") {
                el.chip.dataset.state = "ok";
                el.chipText.textContent = "System operational";
                el.chipDetail.textContent = data.chunk_count
                    ? data.chunk_count.toLocaleString() + " chunks indexed"
                    : "";
            } else {
                el.chip.dataset.state = "loading";
                el.chipText.textContent = "Loading index…";
            }
        } catch (e) {
            el.chip.dataset.state = "error";
            el.chipText.textContent = "Backend unreachable";
            el.chipDetail.textContent = "";
        }
    }

    /* ── Views ───────────────────────────────────────────── */
    let evalLoaded = false;

    function setSidebar(open) {
        el.sidebar.classList.toggle("is-open", open);
        el.scrim.hidden = !open;
    }

    function setView(name) {
        el.viewChat.hidden = name !== "chat";
        el.viewEval.hidden = name !== "eval";
        document.querySelectorAll(".nav-item").forEach(function (btn) {
            btn.classList.toggle("is-active", btn.dataset.view === name);
        });
        setSidebar(false);

        // Fetched on first open, not at page load — the per-question rows
        // are large and most visitors only ever use the chat.
        if (name === "eval" && !evalLoaded) {
            evalLoaded = true;
            loadEvalRuns();
        }
        if (name === "chat") el.input.focus();
    }

    /* ── Evaluation ──────────────────────────────────────── */
    function fixed4(v) { return typeof v === "number" ? v.toFixed(4) : "N/A"; }

    function metricCard(label, value, extras) {
        const card = node("div", "metric");
        card.appendChild(node("div", "metric-label", label));
        card.appendChild(node("div", "metric-value", value));
        extras.forEach(function (n) { card.appendChild(n); });
        return card;
    }

    function renderEvalCards(d) {
        el.evalCards.replaceChildren();

        const rag = d.rag_scores.faithfulness;
        const base = d.baseline_scores.faithfulness;
        const delta = d.faithfulness_delta;

        const extras = [];
        if (typeof delta === "number") {
            const up = delta >= 0;
            const rel = (typeof base === "number" && base) ? (delta / base) * 100 : null;
            extras.push(node("div", "delta " + (up ? "is-up" : "is-down"),
                (up ? "▲" : "▼") + " " + Math.abs(delta).toFixed(4) +
                (rel === null ? "" : "  " + (up ? "+" : "−") + Math.abs(rel).toFixed(1) + "%")));
        }
        extras.push(node("div", "metric-foot", "Zero-shot baseline scored " + fixed4(base)));
        el.evalCards.appendChild(metricCard("Faithfulness", fixed4(rag), extras));

        el.evalCards.appendChild(metricCard("Benchmark size", String(d.eval_size), [
            node("div", "metric-foot", "questions scored · " + d.metric),
        ]));

        el.evalCards.appendChild(metricCard(
            "Refused",
            d.refusal_rate === null ? "N/A" : (d.refusal_rate * 100).toFixed(1) + "%",
            [node("div", "metric-foot",
                d.gate_refusals + " stopped by the similarity gate · " +
                d.model_refusals + " declined by the model on retrieved context")]
        ));
    }

    function renderEvalBars(d) {
        el.evalBars.replaceChildren();
        [
            ["MedQA RAG", d.rag_scores.faithfulness, ""],
            ["Zero-shot baseline", d.baseline_scores.faithfulness, "is-muted"],
        ].forEach(function (entry) {
            const value = typeof entry[1] === "number" ? entry[1] : 0;

            const bar = node("div", "bar");
            bar.appendChild(node("div", "bar-name", entry[0]));

            const track = node("div", "bar-track");
            const fill = node("div", "bar-fill " + entry[2]);
            fill.style.width = "0%";
            track.appendChild(fill);
            bar.appendChild(track);
            bar.appendChild(node("div", "bar-num", fixed4(entry[1])));
            el.evalBars.appendChild(bar);

            // Width is set on the next frame so the CSS transition runs.
            requestAnimationFrame(function () {
                fill.style.width = Math.max(0, Math.min(1, value)) * 100 + "%";
            });
        });
    }

    function renderEvalRows(d) {
        el.evalRows.replaceChildren();
        el.evalCount.textContent = d.rows.length ? d.rows.length + " questions" : "";

        if (!d.rows.length) {
            el.evalRows.appendChild(node("div", "note",
                "No per-question CSV found for this run."));
            return;
        }

        d.rows.forEach(function (r, i) {
            const row = node("details", "qrow");

            const summary = node("summary");
            summary.appendChild(icon("chevron", "chevron"));
            summary.appendChild(node("span", "qrow-n", String(i + 1).padStart(2, "0")));
            summary.appendChild(node("span", "qrow-q", r.question));
            summary.appendChild(node("span", "tag", r.qtype || "n/a"));
            if (r.refused) {
                // Two different refusals: the gate stopped it, or the model
                // had context above the gate and declined anyway.
                const gated = r.rag_fallback;
                const chip = node("span", "chip " + (gated ? "is-warn" : "is-neutral"));
                chip.appendChild(node("span", null, gated ? "gate refusal" : "declined"));
                summary.appendChild(chip);
            }
            row.appendChild(summary);

            const body = node("div", "qrow-body");
            const grid = node("div", "cmp");

            const ragCol = node("div", "cmp-col is-rag");
            ragCol.appendChild(node("h4", null, "MedQA RAG"));
            ragCol.appendChild(node("p", null, r.rag_answer || "—"));
            grid.appendChild(ragCol);

            const baseCol = node("div", "cmp-col");
            baseCol.appendChild(node("h4", null, "Zero-shot baseline"));
            baseCol.appendChild(node("p", null, r.baseline_answer || "—"));
            grid.appendChild(baseCol);

            body.appendChild(grid);

            const truth = node("div", "cmp-col truth");
            truth.appendChild(node("h4", null, "Ground truth · NIH MedQuAD"));
            truth.appendChild(node("p", null, r.ground_truth || "—"));
            body.appendChild(truth);

            row.appendChild(body);
            el.evalRows.appendChild(row);
        });
    }

    async function loadEvalRuns() {
        try {
            const res = await fetch("/api/eval-runs");
            if (!res.ok) throw new Error("HTTP " + res.status);
            const runs = await res.json();

            if (!runs.length) {
                el.evalStatus.textContent =
                    "No evaluation runs found in data/eval_results. Run " +
                    "`python eval.py --sample-size 50` to generate benchmark data.";
                return;
            }

            el.evalSelect.replaceChildren();
            runs.forEach(function (r) {
                const opt = document.createElement("option");
                opt.value = r.timestamp;
                opt.textContent = r.timestamp + " · " + r.eval_size + " questions";
                el.evalSelect.appendChild(opt);
            });
            await loadEvalRun(runs[0].timestamp);
        } catch (e) {
            el.evalStatus.textContent = "Could not load evaluation runs: " + e.message;
        }
    }

    async function loadEvalRun(timestamp) {
        el.evalStatus.hidden = false;
        el.evalStatus.textContent = "Loading run " + timestamp + "…";
        el.evalContent.hidden = true;
        try {
            const res = await fetch("/api/eval-runs/" + encodeURIComponent(timestamp));
            if (!res.ok) throw new Error("HTTP " + res.status);
            const data = await res.json();

            renderEvalCards(data);
            renderEvalBars(data);
            renderEvalRows(data);
            el.evalCsv.href = "/api/eval-runs/" + encodeURIComponent(timestamp) + "/csv";

            el.evalStatus.hidden = true;
            el.evalContent.hidden = false;
        } catch (e) {
            el.evalStatus.textContent = "Could not load that run: " + e.message;
        }
    }

    /* ── Composer ────────────────────────────────────────── */
    function autoGrow() {
        el.input.style.height = "auto";
        el.input.style.height = Math.min(el.input.scrollHeight, 184) + "px";
    }

    /* ── Wiring ──────────────────────────────────────────── */
    el.form.addEventListener("submit", function (e) {
        e.preventDefault();
        const text = el.input.value;
        el.input.value = "";
        autoGrow();
        ask(text);
    });

    el.input.addEventListener("input", autoGrow);
    el.input.addEventListener("keydown", function (e) {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            el.form.requestSubmit();
        }
    });

    el.clear.addEventListener("click", function () {
        history = [];
        el.chat.replaceChildren();
        el.empty.hidden = false;
        el.input.value = "";
        autoGrow();
        el.input.focus();
    });

    document.querySelectorAll(".prompt").forEach(function (btn) {
        btn.addEventListener("click", function () {
            ask(btn.querySelector(".prompt-text").textContent);
        });
    });

    document.querySelectorAll(".nav-item").forEach(function (btn) {
        btn.addEventListener("click", function () { setView(btn.dataset.view); });
    });

    document.querySelectorAll("[data-menu]").forEach(function (btn) {
        btn.addEventListener("click", function () { setSidebar(true); });
    });
    document.getElementById("sidebar-close")
        .addEventListener("click", function () { setSidebar(false); });
    el.scrim.addEventListener("click", function () { setSidebar(false); });

    document.addEventListener("keydown", function (e) {
        if (e.key === "Escape") setSidebar(false);
    });

    el.evalSelect.addEventListener("change", function () {
        loadEvalRun(el.evalSelect.value);
    });

    el.chatScroll.addEventListener("scroll", function () {
        el.jump.hidden = distanceFromBottom() < 160 || !el.chat.childElementCount;
    });
    el.jump.addEventListener("click", function () { scrollToEnd(); });

    initTheme();
    checkHealth();
    setView("chat");
    autoGrow();
})();
