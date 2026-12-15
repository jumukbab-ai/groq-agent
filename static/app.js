/* Groq AI Agent — Frontend Controller & SSE Streaming Renderer */

(() => {
  const state = {
    sessionId: `sess_${Math.random().toString(36).slice(2, 10)}`,
    hasServerKey: false,
    serverKeyPreview: null,
    keyVerification: {
      status: "idle", // idle | checking | verified | format_ok_offline | invalid | invalid_format | error
      valid: false,
      keyPreview: "",
      message: "",
      modelCount: 0,
    },
    verifyTimer: null,
    verifySeq: 0,
    models: [],
    tools: [],
    enabledTools: new Set(),
    isStreaming: false,
    abortController: null,
  };

  const els = {
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebar-backdrop"),
    openSidebarBtn: document.getElementById("open-sidebar-btn"),
    closeSidebarBtn: document.getElementById("close-sidebar-btn"),
    newChatBtn: document.getElementById("new-chat-btn"),
    modelSelect: document.getElementById("model-select"),
    modelSpeedTag: document.getElementById("model-speed-tag"),
    modelDescription: document.getElementById("model-description"),
    toolsList: document.getElementById("tools-list"),
    activeToolsCount: document.getElementById("active-tools-count"),
    temperatureRange: document.getElementById("temperature-range"),
    temperatureValue: document.getElementById("temperature-value"),
    apiKeyInput: document.getElementById("api-key-input"),
    verifyKeyBtn: document.getElementById("verify-key-btn"),
    apiKeyFeedback: document.getElementById("api-key-feedback"),
    toggleKeyVisibility: document.getElementById("toggle-key-visibility"),
    apiStatusBadge: document.getElementById("api-status-badge"),
    demoModeToggle: document.getElementById("demo-mode-toggle"),
    topbarModelName: document.getElementById("topbar-model-name"),
    topbarStatusDot: document.getElementById("topbar-status-dot"),
    topbarApiPill: document.getElementById("topbar-api-pill"),
    topbarApiIcon: document.getElementById("topbar-api-icon"),
    topbarApiText: document.getElementById("topbar-api-text"),
    themeToggle: document.getElementById("theme-toggle"),
    themeIconSun: document.getElementById("theme-icon-sun"),
    themeIconMoon: document.getElementById("theme-icon-moon"),
    chatViewport: document.getElementById("chat-viewport"),
    welcomeView: document.getElementById("welcome-view"),
    messagesContainer: document.getElementById("messages-container"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    composerHint: document.getElementById("composer-hint"),
    sendBtn: document.getElementById("send-btn"),
    stopBtn: document.getElementById("stop-btn"),
    lightbox: document.getElementById("image-lightbox"),
    lightboxImg: document.getElementById("lightbox-img"),
    lightboxClose: document.getElementById("lightbox-close"),
  };

  // --- Utilities ---
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderInlineMarkdown(escapedLine) {
    return escapedLine
      .replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>")
      .replace(
        /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
        '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
      );
  }

  function renderMarkdown(rawText) {
    if (!rawText) return "";
    const codeBlocks = [];
    let text = String(rawText).replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || "text", code: code.replace(/\n$/, "") });
      return `\u0000CODEBLOCK_${idx}\u0000`;
    });

    const lines = text.split("\n");
    const htmlParts = [];
    let inUl = false;
    let inOl = false;
    let tableRows = [];

    const flushLists = () => {
      if (inUl) {
        htmlParts.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        htmlParts.push("</ol>");
        inOl = false;
      }
    };

    const flushTable = () => {
      if (tableRows.length === 0) return;
      const rows = tableRows;
      tableRows = [];
      if (rows.length >= 2 && /^\|?[\s:-]+\|/.test(rows[1])) {
        const parseCells = (r) =>
          r
            .replace(/^\|/, "")
            .replace(/\|$/, "")
            .split("|")
            .map((c) => renderInlineMarkdown(escapeHtml(c.trim())));
        const headers = parseCells(rows[0]);
        const bodyRows = rows.slice(2).map(parseCells);
        let t = '<div class="md-table-wrap"><table><thead><tr>';
        headers.forEach((h) => {
          t += `<th>${h}</th>`;
        });
        t += "</tr></thead><tbody>";
        bodyRows.forEach((cols) => {
          t += "<tr>";
          cols.forEach((c) => {
            t += `<td>${c}</td>`;
          });
          t += "</tr>";
        });
        t += "</tbody></table></div>";
        htmlParts.push(t);
      } else {
        rows.forEach((r) => htmlParts.push(`<p>${renderInlineMarkdown(escapeHtml(r))}</p>`));
      }
    };

    for (const line of lines) {
      const trimmed = line.trim();

      if (/^\|.+\|$/.test(trimmed)) {
        flushLists();
        tableRows.push(trimmed);
        continue;
      } else {
        flushTable();
      }

      const codePlaceholder = trimmed.match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
      if (codePlaceholder) {
        flushLists();
        const block = codeBlocks[Number(codePlaceholder[1])];
        const safeCode = escapeHtml(block.code);
        const safeLang = escapeHtml(block.lang);
        htmlParts.push(
          `<div class="code-block-wrap">` +
            `<div class="code-block-bar"><span>${safeLang}</span><button type="button" class="copy-code-btn">복사</button></div>` +
            `<pre><code>${safeCode}</code></pre>` +
            `</div>`
        );
        continue;
      }

      if (!trimmed) {
        flushLists();
        continue;
      }

      const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        flushLists();
        const level = hMatch[1].length;
        htmlParts.push(`<h${level}>${renderInlineMarkdown(escapeHtml(hMatch[2]))}</h${level}>`);
        continue;
      }

      const bqMatch = trimmed.match(/^>\s?(.*)$/);
      if (bqMatch) {
        flushLists();
        htmlParts.push(`<blockquote>${renderInlineMarkdown(escapeHtml(bqMatch[1]))}</blockquote>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
      if (ulMatch) {
        if (inOl) {
          htmlParts.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          htmlParts.push("<ul>");
          inUl = true;
        }
        htmlParts.push(`<li>${renderInlineMarkdown(escapeHtml(ulMatch[1]))}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      if (olMatch) {
        if (inUl) {
          htmlParts.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          htmlParts.push("<ol>");
          inOl = true;
        }
        htmlParts.push(`<li>${renderInlineMarkdown(escapeHtml(olMatch[1]))}</li>`);
        continue;
      }

      flushLists();
      htmlParts.push(`<p>${renderInlineMarkdown(escapeHtml(line))}</p>`);
    }

    flushLists();
    flushTable();
    return htmlParts.join("");
  }

  function scrollToBottom() {
    els.chatViewport.scrollTop = els.chatViewport.scrollHeight;
  }

  function autoResizeTextarea() {
    els.chatInput.style.height = "auto";
    els.chatInput.style.height = `${Math.min(els.chatInput.scrollHeight, 180)}px`;
  }

  // --- Theme ---
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("groq_agent_theme", theme);
    els.themeIconSun.hidden = theme === "dark";
    els.themeIconMoon.hidden = theme !== "dark";
  }

  applyTheme(localStorage.getItem("groq_agent_theme") || "light");

  const ICON_CHECK =
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M20 6L9 17l-5-5"/></svg>';
  const ICON_ALERT =
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5h.01"/></svg>';
  const ICON_SPINNER = '<span class="spinner" style="width:11px;height:11px;border-width:1.8px;"></span>';

  // --- Connection Status UI ---
  function updateConnectionStatus() {
    const userKey = els.apiKeyInput.value.trim();
    const demo = els.demoModeToggle.checked;
    const selectedModel = els.modelSelect.value || "openai/gpt-oss-120b";
    const kv = state.keyVerification;

    els.topbarStatusDot.className = "topbar-dot";

    if (demo) {
      els.apiStatusBadge.textContent = "데모 모드";
      els.apiStatusBadge.className = "status-badge status-demo";
      els.topbarStatusDot.classList.add("demo");
      els.topbarModelName.textContent = `${selectedModel} · demo`;
      els.topbarApiPill.className = "topbar-api-pill is-demo";
      els.topbarApiIcon.innerHTML = "";
      els.topbarApiText.textContent = "데모 모드 실행 중";
      els.composerHint.textContent = "데모 모드: 로컬 도구(Python 실행·시각 조회)가 실제로 동작합니다";
      return;
    }

    els.topbarModelName.textContent = selectedModel;

    if (userKey) {
      if (kv.status === "checking") {
        els.apiStatusBadge.textContent = "확인 중…";
        els.apiStatusBadge.className = "status-badge status-warn";
        els.topbarApiPill.className = "topbar-api-pill is-checking";
        els.topbarApiIcon.innerHTML = ICON_SPINNER;
        els.topbarApiText.textContent = "API 키 확인 중…";
        els.composerHint.textContent = "Groq API 키 유효성을 확인하고 있습니다…";
      } else if (kv.valid) {
        const isLive = kv.status === "verified";
        els.apiStatusBadge.textContent = isLive ? "인증 완료" : "입력 완료";
        els.apiStatusBadge.className = "status-badge status-ok";
        els.topbarStatusDot.classList.add("connected");
        els.topbarApiPill.className = "topbar-api-pill is-connected";
        els.topbarApiIcon.innerHTML = ICON_CHECK;
        els.topbarApiText.textContent = isLive
          ? `API 키 정상 연결됨 · ${kv.keyPreview}`
          : `API 키 입력됨 · ${kv.keyPreview}`;
        els.composerHint.textContent = `Groq API 연결됨 · 활성 도구 ${state.enabledTools.size}개`;
      } else if (kv.status === "invalid" || kv.status === "invalid_format" || kv.status === "error") {
        els.apiStatusBadge.textContent = "키 오류";
        els.apiStatusBadge.className = "status-badge status-error";
        els.topbarStatusDot.classList.add("error");
        els.topbarApiPill.className = "topbar-api-pill is-error";
        els.topbarApiIcon.innerHTML = ICON_ALERT;
        els.topbarApiText.textContent = "API 키 오류 · 확인 필요";
        els.composerHint.textContent = kv.message || "API 키가 올바르지 않습니다.";
      } else {
        els.apiStatusBadge.textContent = "입력됨";
        els.apiStatusBadge.className = "status-badge status-warn";
        els.topbarApiPill.className = "topbar-api-pill is-idle";
        els.topbarApiIcon.innerHTML = "";
        els.topbarApiText.textContent = "API 키 확인 대기";
        els.composerHint.textContent = "확인 버튼을 누르면 API 키 연결 상태를 검증합니다";
      }
      return;
    }

    if (state.hasServerKey) {
      els.apiStatusBadge.textContent = "서버 .env 연결";
      els.apiStatusBadge.className = "status-badge status-ok";
      els.topbarStatusDot.classList.add("connected");
      els.topbarApiPill.className = "topbar-api-pill is-connected";
      els.topbarApiIcon.innerHTML = ICON_CHECK;
      const preview = state.serverKeyPreview ? ` · ${state.serverKeyPreview}` : "";
      els.topbarApiText.textContent = `서버 API 키 연결됨${preview}`;
      els.composerHint.textContent = `Groq API 연결됨 · 활성 도구 ${state.enabledTools.size}개`;
    } else {
      els.apiStatusBadge.textContent = "키 필요";
      els.apiStatusBadge.className = "status-badge status-warn";
      els.topbarApiPill.className = "topbar-api-pill is-idle";
      els.topbarApiIcon.innerHTML = "";
      els.topbarApiText.textContent = "API 키 미입력";
      els.composerHint.textContent = "사이드바에 GROQ_API_KEY를 입력하거나 데모 모드를 켜세요";
    }
  }

  function renderKeyFeedback(kind, message) {
    if (!message) {
      els.apiKeyFeedback.hidden = true;
      els.apiKeyFeedback.textContent = "";
      return;
    }
    els.apiKeyFeedback.hidden = false;
    els.apiKeyFeedback.className = `api-key-feedback ${kind}`;
    els.apiKeyFeedback.textContent = message;
  }

  async function verifyApiKey(rawKey) {
    const key = (rawKey ?? els.apiKeyInput.value).trim();
    const seq = ++state.verifySeq;

    if (!key) {
      state.keyVerification = { status: "idle", valid: false, keyPreview: "", message: "", modelCount: 0 };
      renderKeyFeedback("", "");
      updateConnectionStatus();
      return;
    }

    state.keyVerification = { status: "checking", valid: false, keyPreview: "", message: "", modelCount: 0 };
    els.verifyKeyBtn.disabled = true;
    renderKeyFeedback("is-checking", "Groq API 키를 확인하는 중입니다…");
    updateConnectionStatus();

    try {
      const res = await fetch("/api/verify-key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: key }),
      });
      const data = await res.json();
      if (seq !== state.verifySeq) return;

      state.keyVerification = {
        status: data.status || (data.valid ? "verified" : "invalid"),
        valid: Boolean(data.valid),
        keyPreview: data.key_preview || "",
        message: data.message || "",
        modelCount: data.model_count || 0,
      };
      renderKeyFeedback(data.valid ? "is-ok" : "is-error", data.message || "");
    } catch (err) {
      if (seq !== state.verifySeq) return;
      state.keyVerification = {
        status: "error",
        valid: false,
        keyPreview: "",
        message: `검증 요청 실패: ${err.message}`,
        modelCount: 0,
      };
      renderKeyFeedback("is-error", state.keyVerification.message);
    } finally {
      if (seq === state.verifySeq) {
        els.verifyKeyBtn.disabled = false;
        updateConnectionStatus();
      }
    }
  }

  function updateModelInfo() {
    const current = state.models.find((m) => m.id === els.modelSelect.value);
    if (current) {
      els.modelSpeedTag.textContent = `~${current.speed_tps} t/s`;
      els.modelDescription.textContent = current.description;
    }
    updateConnectionStatus();
  }

  function renderToolsPanel() {
    els.toolsList.innerHTML = "";
    state.tools.forEach((tool) => {
      const checked = state.enabledTools.has(tool.name);
      const label = document.createElement("label");
      label.className = "tool-item";
      label.innerHTML = `
        <div class="tool-item-copy">
          <span class="tool-item-label">${escapeHtml(tool.label)}</span>
          <span class="tool-item-desc">${escapeHtml(tool.description)}</span>
        </div>
        <input type="checkbox" class="switch-input" data-tool="${escapeHtml(tool.name)}" ${checked ? "checked" : ""} />
        <span class="switch-track" aria-hidden="true"></span>
      `;
      const input = label.querySelector("input");
      input.addEventListener("change", () => {
        if (input.checked) {
          state.enabledTools.add(tool.name);
        } else {
          state.enabledTools.delete(tool.name);
        }
        els.activeToolsCount.textContent = `${state.enabledTools.size} / ${state.tools.length}`;
        updateConnectionStatus();
      });
      els.toolsList.appendChild(label);
    });
    els.activeToolsCount.textContent = `${state.enabledTools.size} / ${state.tools.length}`;
  }

  // --- Bootstrap Config ---
  async function loadConfig() {
    try {
      const res = await fetch("/api/config");
      const cfg = await res.json();
      state.hasServerKey = Boolean(cfg.has_server_api_key);
      state.serverKeyPreview = cfg.server_key_preview || null;
      state.models = cfg.models || [];
      state.tools = cfg.tools || [];
      state.enabledTools = new Set(state.tools.map((t) => t.name));

      els.modelSelect.innerHTML = "";
      state.models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.name;
        els.modelSelect.appendChild(opt);
      });
      if (cfg.default_model) {
        els.modelSelect.value = cfg.default_model;
      }

      const savedKey = sessionStorage.getItem("groq_api_key");
      if (savedKey) {
        els.apiKeyInput.value = savedKey;
      }

      renderToolsPanel();
      updateModelInfo();

      if (savedKey) {
        verifyApiKey(savedKey);
      }
    } catch (err) {
      els.composerHint.textContent = `서버 설정을 불러오지 못했습니다: ${err.message}`;
    }
  }

  // --- DOM Builders for Chat Turns ---
  function ensureChatVisible() {
    els.welcomeView.hidden = true;
    els.messagesContainer.hidden = false;
  }

  function appendUserMessage(text) {
    ensureChatVisible();
    const row = document.createElement("div");
    row.className = "msg-row user";
    const bubble = document.createElement("div");
    bubble.className = "user-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    els.messagesContainer.appendChild(row);
    scrollToBottom();
  }

  function createAssistantTurn() {
    ensureChatVisible();
    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const turn = document.createElement("div");
    turn.className = "assistant-turn";
    turn.innerHTML = `
      <div class="assistant-header">
        <span class="assistant-avatar" aria-hidden="true">G</span>
        <span>Groq Agent</span>
        <span class="thinking-indicator"><span class="spinner"></span><span>생각 중…</span></span>
      </div>
      <details class="reasoning-box" hidden>
        <summary>추론 과정 보기</summary>
        <div class="reasoning-content"></div>
      </details>
      <div class="tool-cards"></div>
      <div class="assistant-body"></div>
      <div class="metrics-footer" hidden></div>
    `;

    row.appendChild(turn);
    els.messagesContainer.appendChild(row);
    scrollToBottom();

    return {
      row,
      thinkingEl: turn.querySelector(".thinking-indicator"),
      reasoningBox: turn.querySelector(".reasoning-box"),
      reasoningContent: turn.querySelector(".reasoning-content"),
      toolCardsEl: turn.querySelector(".tool-cards"),
      bodyEl: turn.querySelector(".assistant-body"),
      metricsEl: turn.querySelector(".metrics-footer"),
      toolCardMap: new Map(),
      rawMarkdown: "",
      rawReasoning: "",
    };
  }

  function formatToolPreview(name, args) {
    if (!args || typeof args !== "object") return String(args || "");
    if (name === "get_weather" && args.location) {
      const days = args.days ? ` (${args.days}일 예보)` : "";
      return `${args.location}${days}`;
    }
    if (name === "web_search" && args.query) return `"${args.query}"`;
    if (name === "fetch_webpage" && args.url) return args.url;
    if (name === "get_current_time") return args.timezone || "Asia/Seoul";
    if (name === "run_python" && args.code) {
      const firstLine = String(args.code).trim().split("\n")[0] || "Python snippet";
      return firstLine.slice(0, 68);
    }
    return JSON.stringify(args).slice(0, 68);
  }

  function formatToolArgsBody(name, args) {
    if (name === "run_python" && args && typeof args === "object" && args.code) {
      return args.code;
    }
    if (typeof args === "string") return args;
    return JSON.stringify(args, null, 2);
  }

  function addToolCallCard(turn, event) {
    const card = document.createElement("div");
    card.className = "tool-card";
    const preview = formatToolPreview(event.name, event.arguments);
    const argsDisplay = formatToolArgsBody(event.name, event.arguments);

    card.innerHTML = `
      <button type="button" class="tool-card-header" aria-expanded="false">
        <span class="tool-card-left">
          <span class="tool-name-pill">${escapeHtml(event.name)}</span>
          <span class="tool-arg-preview">${escapeHtml(preview)}</span>
        </span>
        <span class="tool-card-right">
          <span class="tool-duration"></span>
          <span class="tool-state running">실행 중…</span>
        </span>
      </button>
      <div class="tool-card-body" hidden>
        <div>
          <div class="tool-block-label">${event.name === "run_python" ? "Python Code" : "Input"}</div>
          <pre class="tool-pre tool-input-pre"></pre>
        </div>
        <div class="tool-output-section" hidden>
          <div class="tool-block-label">Output</div>
          <pre class="tool-pre tool-output-pre"></pre>
        </div>
      </div>
      <div class="tool-artifacts" hidden></div>
    `;

    card.querySelector(".tool-input-pre").textContent = argsDisplay;

    const headerBtn = card.querySelector(".tool-card-header");
    const bodyEl = card.querySelector(".tool-card-body");
    headerBtn.addEventListener("click", () => {
      const isHidden = bodyEl.hidden;
      bodyEl.hidden = !isHidden;
      headerBtn.setAttribute("aria-expanded", String(isHidden));
    });

    turn.toolCardsEl.appendChild(card);
    turn.toolCardMap.set(event.id, card);
    scrollToBottom();
  }

  function updateToolResultCard(turn, event) {
    const card = turn.toolCardMap.get(event.id);
    if (!card) return;

    const stateEl = card.querySelector(".tool-state");
    const durEl = card.querySelector(".tool-duration");
    const outSection = card.querySelector(".tool-output-section");
    const outPre = card.querySelector(".tool-output-pre");
    const artifactsEl = card.querySelector(".tool-artifacts");

    durEl.textContent = `${event.duration_ms} ms`;
    stateEl.textContent = event.ok ? "완료" : "오류";
    stateEl.className = `tool-state ${event.ok ? "done" : "failed"}`;

    outSection.hidden = false;
    let formattedOutput = event.output || "";
    if (event.name === "run_python" && formattedOutput) {
      try {
        const parsed = JSON.parse(formattedOutput);
        const sections = [];
        if (parsed.stdout) sections.push(parsed.stdout);
        if (parsed.stderr) sections.push(`[stderr]\n${parsed.stderr}`);
        if (parsed.error) sections.push(`[error] ${parsed.error}`);
        if (sections.length > 0) {
          formattedOutput = sections.join("\n\n");
        }
      } catch {
        // Keep raw output if not JSON
      }
    }
    outPre.textContent = formattedOutput;

    if (Array.isArray(event.artifacts) && event.artifacts.length > 0) {
      artifactsEl.hidden = false;
      artifactsEl.innerHTML = "";
      event.artifacts.forEach((art) => {
        if (art.data_url) {
          const fig = document.createElement("figure");
          fig.className = "artifact-figure";
          const img = document.createElement("img");
          img.className = "artifact-img";
          img.src = art.data_url;
          img.alt = art.name || "생성된 차트";
          img.addEventListener("click", () => {
            els.lightboxImg.src = art.data_url;
            els.lightbox.hidden = false;
          });
          const cap = document.createElement("figcaption");
          cap.className = "artifact-caption";
          cap.textContent = art.name || "chart.png";
          fig.appendChild(img);
          fig.appendChild(cap);
          artifactsEl.appendChild(fig);
        }
      });
    }
    scrollToBottom();
  }

  function wireCopyButtons(container) {
    container.querySelectorAll(".copy-code-btn").forEach((btn) => {
      if (btn.dataset.wired) return;
      btn.dataset.wired = "1";
      btn.addEventListener("click", async () => {
        const codeEl = btn.closest(".code-block-wrap")?.querySelector("code");
        if (!codeEl) return;
        try {
          await navigator.clipboard.writeText(codeEl.textContent || "");
          btn.textContent = "복사됨";
          setTimeout(() => {
            btn.textContent = "복사";
          }, 1400);
        } catch {
          btn.textContent = "실패";
        }
      });
    });
  }

  // --- Send Message & Stream SSE ---
  async function sendMessage(text) {
    const trimmed = text.trim();
    if (!trimmed || state.isStreaming) return;

    appendUserMessage(trimmed);
    els.chatInput.value = "";
    autoResizeTextarea();

    state.isStreaming = true;
    state.abortController = new AbortController();
    els.sendBtn.disabled = true;
    els.stopBtn.hidden = false;

    const turn = createAssistantTurn();

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          session_id: state.sessionId,
          message: trimmed,
          model: els.modelSelect.value,
          api_key: els.apiKeyInput.value.trim() || null,
          enabled_tools: Array.from(state.enabledTools),
          temperature: Number(els.temperatureRange.value),
          demo_mode: els.demoModeToggle.checked,
        }),
      });

      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let receivedError = false;

      const processChunk = (chunk) => {
        const dataLines = chunk
          .split(/\r?\n/)
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).trim());
        if (dataLines.length === 0) return;
        const jsonStr = dataLines.join("\n");
        if (!jsonStr || jsonStr === "[DONE]") return;

        let evt;
        try {
          evt = JSON.parse(jsonStr);
        } catch {
          return;
        }

        if (evt.type === "iteration_start") {
          turn.thinkingEl.innerHTML = `<span class="spinner"></span><span>단계 ${evt.iteration} 추론 중…</span>`;
        } else if (evt.type === "reasoning_delta") {
          turn.reasoningBox.hidden = false;
          turn.rawReasoning += evt.content || "";
          turn.reasoningContent.textContent = turn.rawReasoning;
        } else if (evt.type === "tool_call") {
          turn.thinkingEl.innerHTML = `<span class="spinner"></span><span>${escapeHtml(evt.name)} 실행 중…</span>`;
          addToolCallCard(turn, evt);
        } else if (evt.type === "tool_result") {
          updateToolResultCard(turn, evt);
        } else if (evt.type === "assistant_delta") {
          turn.rawMarkdown += evt.content || "";
          turn.bodyEl.innerHTML = renderMarkdown(turn.rawMarkdown);
          wireCopyButtons(turn.bodyEl);
          scrollToBottom();
        } else if (evt.type === "metrics") {
          const parts = [evt.model];
          if (evt.tokens_per_sec > 0) parts.push(`${evt.tokens_per_sec} tok/s`);
          if (evt.total_tokens > 0) parts.push(`${evt.total_tokens} tokens`);
          parts.push(`${evt.elapsed_sec}s`);
          turn.metricsEl.textContent = parts.join(" · ");
          turn.metricsEl.hidden = false;
        } else if (evt.type === "error") {
          receivedError = true;
          const errBox = document.createElement("div");
          errBox.className = "error-banner";
          errBox.textContent = evt.message || "오류가 발생했습니다.";
          turn.bodyEl.appendChild(errBox);
        } else if (evt.type === "done") {
          turn.thinkingEl.hidden = true;
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (value) {
          buffer += decoder.decode(value, { stream: !done });
        } else if (done) {
          buffer += decoder.decode();
        }

        const chunks = buffer.split(/\r?\n\r?\n/);
        buffer = chunks.pop() || "";
        for (const chunk of chunks) {
          processChunk(chunk);
        }

        if (done) {
          if (buffer.trim()) {
            processChunk(buffer);
          }
          break;
        }
      }

      if (!receivedError && !turn.rawMarkdown.trim() && turn.toolCardMap.size === 0) {
        const errBox = document.createElement("div");
        errBox.className = "error-banner";
        errBox.textContent = "서버에서 응답 내용을 받지 못했습니다. API 키 상태나 선택한 모델을 확인한 뒤 다시 시도해 주세요.";
        turn.bodyEl.appendChild(errBox);
      }
    } catch (err) {
      if (err.name === "AbortError") {
        const note = document.createElement("p");
        note.style.color = "var(--text-muted)";
        note.style.fontSize = "12.5px";
        note.textContent = "응답 생성이 중지되었습니다.";
        turn.bodyEl.appendChild(note);
      } else {
        const errBox = document.createElement("div");
        errBox.className = "error-banner";
        errBox.textContent = `연결 오류: ${err.message}`;
        turn.bodyEl.appendChild(errBox);
      }
    } finally {
      turn.thinkingEl.hidden = true;
      state.isStreaming = false;
      state.abortController = null;
      els.sendBtn.disabled = false;
      els.stopBtn.hidden = true;
      scrollToBottom();
    }
  }

  // --- Event Wiring ---
  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(els.chatInput.value);
  });

  els.chatInput.addEventListener("input", autoResizeTextarea);
  els.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendMessage(els.chatInput.value);
    }
  });

  els.stopBtn.addEventListener("click", () => {
    if (state.abortController) {
      state.abortController.abort();
    }
  });

  document.querySelectorAll(".starter-card").forEach((card) => {
    card.addEventListener("click", () => {
      const prompt = card.getAttribute("data-prompt") || "";
      if (!els.apiKeyInput.value.trim() && !state.hasServerKey && !els.demoModeToggle.checked) {
        // Auto-enable demo mode if no API key is present when clicking a starter card?
        // No, keep explicit: fill the prompt or run directly so user sees clear guidance.
      }
      sendMessage(prompt);
    });
  });

  els.newChatBtn.addEventListener("click", async () => {
    if (state.abortController) state.abortController.abort();
    await fetch(`/api/sessions/${encodeURIComponent(state.sessionId)}/reset`, { method: "POST" }).catch(() => {});
    state.sessionId = `sess_${Math.random().toString(36).slice(2, 10)}`;
    els.messagesContainer.innerHTML = "";
    els.messagesContainer.hidden = true;
    els.welcomeView.hidden = false;
    els.chatInput.focus();
    closeMobileSidebar();
  });

  els.modelSelect.addEventListener("change", updateModelInfo);

  els.temperatureRange.addEventListener("input", () => {
    els.temperatureValue.textContent = els.temperatureRange.value;
  });

  els.apiKeyInput.addEventListener("input", () => {
    const val = els.apiKeyInput.value.trim();
    if (state.verifyTimer) clearTimeout(state.verifyTimer);

    if (val) {
      sessionStorage.setItem("groq_api_key", val);
      if (els.demoModeToggle.checked) {
        els.demoModeToggle.checked = false;
      }
      state.keyVerification = { status: "idle", valid: false, keyPreview: "", message: "", modelCount: 0 };
      renderKeyFeedback("", "");
      updateConnectionStatus();
      state.verifyTimer = setTimeout(() => verifyApiKey(val), 550);
    } else {
      sessionStorage.removeItem("groq_api_key");
      state.keyVerification = { status: "idle", valid: false, keyPreview: "", message: "", modelCount: 0 };
      renderKeyFeedback("", "");
      updateConnectionStatus();
    }
  });

  els.apiKeyInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      if (state.verifyTimer) clearTimeout(state.verifyTimer);
      verifyApiKey(els.apiKeyInput.value);
    }
  });

  els.verifyKeyBtn.addEventListener("click", () => {
    if (state.verifyTimer) clearTimeout(state.verifyTimer);
    verifyApiKey(els.apiKeyInput.value);
  });

  els.toggleKeyVisibility.addEventListener("click", () => {
    els.apiKeyInput.type = els.apiKeyInput.type === "password" ? "text" : "password";
  });

  els.demoModeToggle.addEventListener("change", updateConnectionStatus);

  els.themeToggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(current === "dark" ? "light" : "dark");
  });

  // Mobile sidebar drawer
  function openMobileSidebar() {
    els.sidebar.classList.add("open");
    els.sidebarBackdrop.classList.add("open");
  }
  function closeMobileSidebar() {
    els.sidebar.classList.remove("open");
    els.sidebarBackdrop.classList.remove("open");
  }
  els.openSidebarBtn.addEventListener("click", openMobileSidebar);
  els.closeSidebarBtn.addEventListener("click", closeMobileSidebar);
  els.sidebarBackdrop.addEventListener("click", closeMobileSidebar);

  // Lightbox
  els.lightboxClose.addEventListener("click", () => {
    els.lightbox.hidden = true;
  });
  els.lightbox.addEventListener("click", (e) => {
    if (e.target === els.lightbox) {
      els.lightbox.hidden = true;
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !els.lightbox.hidden) {
      els.lightbox.hidden = true;
    }
  });

  loadConfig();
})();
