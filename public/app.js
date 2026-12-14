(() => {
  const STORAGE_KEY = "folio_threads_v1";
  const ACTIVE_KEY = "folio_active_thread_v1";
  const MAX_TEXTAREA_HEIGHT = 150;

  const dom = {
    sidebar: document.getElementById("sidebar"),
    drawerBackdrop: document.getElementById("drawerBackdrop"),
    openSidebarBtn: document.getElementById("openSidebarBtn"),
    closeSidebarBtn: document.getElementById("closeSidebarBtn"),
    newChatBtn: document.getElementById("newChatBtn"),
    clearAllBtn: document.getElementById("clearAllBtn"),
    threadList: document.getElementById("threadList"),
    threadCount: document.getElementById("threadCount"),
    activeThreadTitle: document.getElementById("activeThreadTitle"),
    sessionBadge: document.getElementById("sessionBadge"),
    exportBtn: document.getElementById("exportBtn"),
    chatStream: document.getElementById("chatStream"),
    emptyState: document.getElementById("emptyState"),
    messagesContainer: document.getElementById("messagesContainer"),
    composerForm: document.getElementById("composerForm"),
    messageInput: document.getElementById("messageInput"),
    sendBtn: document.getElementById("sendBtn"),
    starterCards: document.querySelectorAll(".starter-card")
  };

  let state = {
    threads: loadThreads(),
    activeId: null,
    isSending: false
  };

  init();

  function init() {
    const savedActive = localStorage.getItem(ACTIVE_KEY);
    if (savedActive && state.threads.some((t) => t.id === savedActive)) {
      state.activeId = savedActive;
    } else if (state.threads.length > 0) {
      state.activeId = state.threads[0].id;
    } else {
      createNewThread({ focusInput: false });
    }

    bindEvents();
    render();
    resizeTextarea();
  }

  function bindEvents() {
    dom.newChatBtn.addEventListener("click", () => {
      if (state.isSending) return;
      const current = getActiveThread();
      if (current && current.messages.length === 0) {
        closeDrawer();
        dom.messageInput.focus();
        return;
      }
      createNewThread({ focusInput: true });
      closeDrawer();
    });

    dom.clearAllBtn.addEventListener("click", () => {
      if (state.isSending || state.threads.length === 0) return;
      state.threads = [];
      createNewThread({ focusInput: true });
      closeDrawer();
    });

    dom.exportBtn.addEventListener("click", exportActiveThread);

    dom.composerForm.addEventListener("submit", (event) => {
      event.preventDefault();
      submitFromInput();
    });

    dom.messageInput.addEventListener("input", () => {
      resizeTextarea();
      updateSendButtonState();
    });

    dom.messageInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        submitFromInput();
      }
    });

    dom.starterCards.forEach((card) => {
      card.addEventListener("click", () => {
        if (state.isSending) return;
        const prompt = card.getAttribute("data-prompt");
        if (prompt) sendQuestion(prompt);
      });
    });

    dom.openSidebarBtn.addEventListener("click", openDrawer);
    dom.closeSidebarBtn.addEventListener("click", closeDrawer);
    dom.drawerBackdrop.addEventListener("click", closeDrawer);

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeDrawer();
    });
  }

  function createId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return "sess-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
  }

  function loadThreads() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveState() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.threads));
      if (state.activeId) {
        localStorage.setItem(ACTIVE_KEY, state.activeId);
      }
    } catch {
      // Ignore storage quota errors cleanly
    }
  }

  function getActiveThread() {
    return state.threads.find((t) => t.id === state.activeId) || null;
  }

  function createNewThread({ focusInput = true } = {}) {
    const thread = {
      id: createId(),
      title: "New Inquiry",
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: []
    };
    state.threads.unshift(thread);
    state.activeId = thread.id;
    saveState();
    render();
    if (focusInput) dom.messageInput.focus();
  }

  function selectThread(id) {
    if (state.isSending || state.activeId === id) {
      closeDrawer();
      return;
    }
    state.activeId = id;
    saveState();
    render();
    closeDrawer();
    dom.messageInput.focus();
  }

  function deleteThread(id) {
    if (state.isSending) return;
    state.threads = state.threads.filter((t) => t.id !== id);
    if (state.activeId === id) {
      if (state.threads.length > 0) {
        state.activeId = state.threads[0].id;
      } else {
        createNewThread({ focusInput: false });
        return;
      }
    }
    saveState();
    render();
  }

  function submitFromInput() {
    const text = dom.messageInput.value.trim();
    if (!text || state.isSending) return;
    dom.messageInput.value = "";
    resizeTextarea();
    sendQuestion(text);
  }

  async function sendQuestion(messageText, { skipUserAppend = false } = {}) {
    const thread = getActiveThread();
    if (!thread || state.isSending) return;

    if (!skipUserAppend) {
      if (thread.messages.length === 0) {
        thread.title = deriveTitle(messageText);
      }
      thread.messages.push({
        id: createId(),
        role: "user",
        text: messageText,
        timestamp: Date.now()
      });
    }

    thread.updatedAt = Date.now();
    state.isSending = true;
    saveState();
    render();

    const thinkingNode = appendThinkingTurn();
    scrollToBottom();

    try {
      const response = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: messageText,
          session_id: thread.id
        })
      });

      if (!response.ok) {
        let detail = `Server responded with status ${response.status}`;
        try {
          const errData = await response.json();
          if (errData && typeof errData.detail === "string" && errData.detail.trim()) {
            detail = errData.detail.trim();
          }
        } catch {
          // Non-JSON error body; keep HTTP status message
        }
        throw new Error(detail);
      }

      const data = await response.json();
      const answer = typeof data.answer === "string" && data.answer.trim()
        ? data.answer.trim()
        : "No response was returned.";

      thread.messages.push({
        id: createId(),
        role: "assistant",
        text: answer,
        timestamp: Date.now(),
        isError: false
      });
    } catch (error) {
      thread.messages.push({
        id: createId(),
        role: "assistant",
        text: `Unable to reach the assistant (${error.message}). Please check that the server is running and try again.`,
        timestamp: Date.now(),
        isError: true,
        retryPrompt: messageText
      });
    } finally {
      if (thinkingNode && thinkingNode.parentNode) {
        thinkingNode.remove();
      }
      thread.updatedAt = Date.now();
      state.isSending = false;
      saveState();
      render();
      scrollToBottom();
      dom.messageInput.focus();
    }
  }

  function retryMessage(errorMsgId, promptText) {
    if (state.isSending) return;
    const thread = getActiveThread();
    if (!thread) return;
    thread.messages = thread.messages.filter((m) => m.id !== errorMsgId);
    sendQuestion(promptText, { skipUserAppend: true });
  }

  function render() {
    const thread = getActiveThread();
    renderSidebar();
    renderHeader(thread);
    renderMessages(thread);
    updateSendButtonState();
  }

  function renderSidebar() {
    dom.threadCount.textContent = String(state.threads.length);
    dom.clearAllBtn.disabled = state.threads.length === 0 || state.isSending;
    dom.threadList.innerHTML = "";

    if (state.threads.length === 0) {
      const empty = document.createElement("div");
      empty.className = "thread-empty";
      empty.textContent = "No conversations yet.";
      dom.threadList.appendChild(empty);
      return;
    }

    state.threads.forEach((thread) => {
      const item = document.createElement("div");
      item.className = "thread-item" + (thread.id === state.activeId ? " active" : "");

      const selectBtn = document.createElement("button");
      selectBtn.type = "button";
      selectBtn.className = "thread-select";
      selectBtn.addEventListener("click", () => selectThread(thread.id));

      const title = document.createElement("span");
      title.className = "thread-item-title";
      title.textContent = thread.title;

      const meta = document.createElement("span");
      meta.className = "thread-item-meta";
      const turns = thread.messages.length;
      meta.textContent = `${turns} ${turns === 1 ? "msg" : "msgs"} · ${formatShortDate(thread.updatedAt)}`;

      selectBtn.append(title, meta);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "thread-delete";
      delBtn.setAttribute("aria-label", `Delete ${thread.title}`);
      delBtn.innerHTML = `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6L6 18M6 6l12 12"/></svg>`;
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteThread(thread.id);
      });

      item.append(selectBtn, delBtn);
      dom.threadList.appendChild(item);
    });
  }

  function renderHeader(thread) {
    if (!thread) return;
    dom.activeThreadTitle.textContent = thread.title;
    dom.sessionBadge.textContent = `session · ${thread.id.slice(0, 8)}`;
    dom.exportBtn.disabled = thread.messages.length === 0;
  }

  function renderMessages(thread) {
    dom.messagesContainer.innerHTML = "";

    if (!thread || thread.messages.length === 0) {
      dom.emptyState.hidden = false;
      dom.messagesContainer.hidden = true;
      return;
    }

    dom.emptyState.hidden = true;
    dom.messagesContainer.hidden = false;

    thread.messages.forEach((msg) => {
      dom.messagesContainer.appendChild(buildMessageElement(msg));
    });
  }

  function buildMessageElement(msg) {
    const isUser = msg.role === "user";
    const article = document.createElement("article");
    article.className = `turn ${isUser ? "turn-user" : "turn-assistant"}${msg.isError ? " is-error" : ""}`;

    const card = document.createElement("div");
    card.className = "turn-card";

    const meta = document.createElement("div");
    meta.className = "turn-meta";

    const roleWrap = document.createElement("div");
    roleWrap.className = "turn-role-wrap";

    const pip = document.createElement("span");
    pip.className = "role-pip";
    pip.setAttribute("aria-hidden", "true");

    const roleLabel = document.createElement("span");
    roleLabel.className = "turn-role";
    roleLabel.textContent = isUser ? "You" : (msg.isError ? "Connection Issue" : "Folio");

    roleWrap.append(pip, roleLabel);

    const time = document.createElement("span");
    time.className = "turn-time";
    time.textContent = formatTime(msg.timestamp);

    meta.append(roleWrap, time);

    const body = document.createElement("div");
    body.className = "turn-body";
    if (isUser) {
      body.textContent = msg.text;
    } else {
      renderRichText(body, msg.text);
    }

    card.append(meta, body);

    if (!isUser) {
      const actions = document.createElement("div");
      actions.className = "turn-actions";

      if (msg.isError && msg.retryPrompt) {
        const retryBtn = document.createElement("button");
        retryBtn.type = "button";
        retryBtn.className = "turn-action-btn";
        retryBtn.textContent = "Retry question";
        retryBtn.addEventListener("click", () => retryMessage(msg.id, msg.retryPrompt));
        actions.appendChild(retryBtn);
      } else {
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "turn-action-btn";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", () => copyText(msg.text, copyBtn));
        actions.appendChild(copyBtn);
      }

      card.appendChild(actions);
    }

    article.appendChild(card);
    return article;
  }

  function appendThinkingTurn() {
    dom.emptyState.hidden = true;
    dom.messagesContainer.hidden = false;

    const article = document.createElement("article");
    article.className = "turn turn-assistant";

    const card = document.createElement("div");
    card.className = "turn-card";

    const meta = document.createElement("div");
    meta.className = "turn-meta";
    meta.innerHTML = `
      <div class="turn-role-wrap">
        <span class="role-pip" aria-hidden="true"></span>
        <span class="turn-role">Folio</span>
      </div>
      <span class="turn-time">Just now</span>
    `;

    const row = document.createElement("div");
    row.className = "thinking-row";
    row.innerHTML = `
      <span class="thinking-dots" aria-hidden="true"><span></span><span></span><span></span></span>
      <span>Searching notes &amp; composing answer...</span>
    `;

    card.append(meta, row);
    article.appendChild(card);
    dom.messagesContainer.appendChild(article);
    return article;
  }

  /* Safe DOM markdown-lite renderer: paragraphs, bullet/ordered lists, **bold**, *italic*, `code` */
  function renderRichText(container, text) {
    const lines = text.replace(/\r\n/g, "\n").split("\n");
    let paragraphLines = [];
    let listEl = null;
    let listType = null;

    const flushParagraph = () => {
      if (paragraphLines.length === 0) return;
      const p = document.createElement("p");
      appendInlineFormatted(p, paragraphLines.join(" "));
      container.appendChild(p);
      paragraphLines = [];
    };

    const flushList = () => {
      if (!listEl) return;
      container.appendChild(listEl);
      listEl = null;
      listType = null;
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        flushParagraph();
        flushList();
        continue;
      }

      const ulMatch = line.match(/^[-*•]\s+(.+)$/);
      const olMatch = line.match(/^\d+[.)]\s+(.+)$/);

      if (ulMatch) {
        flushParagraph();
        if (listType !== "ul") {
          flushList();
          listEl = document.createElement("ul");
          listType = "ul";
        }
        const li = document.createElement("li");
        appendInlineFormatted(li, ulMatch[1]);
        listEl.appendChild(li);
      } else if (olMatch) {
        flushParagraph();
        if (listType !== "ol") {
          flushList();
          listEl = document.createElement("ol");
          listType = "ol";
        }
        const li = document.createElement("li");
        appendInlineFormatted(li, olMatch[1]);
        listEl.appendChild(li);
      } else {
        flushList();
        paragraphLines.push(line);
      }
    }

    flushParagraph();
    flushList();
  }

  function appendInlineFormatted(parent, text) {
    const tokenPattern = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
    let lastIndex = 0;
    let match;

    while ((match = tokenPattern.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith("`")) {
        const code = document.createElement("code");
        code.textContent = token.slice(1, -1);
        parent.appendChild(code);
      } else if (token.startsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = token.slice(2, -2);
        parent.appendChild(strong);
      } else if (token.startsWith("*")) {
        const em = document.createElement("em");
        em.textContent = token.slice(1, -1);
        parent.appendChild(em);
      }
      lastIndex = tokenPattern.lastIndex;
    }

    if (lastIndex < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
  }

  async function copyText(text, button) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const temp = document.createElement("textarea");
      temp.value = text;
      temp.style.position = "fixed";
      temp.style.opacity = "0";
      document.body.appendChild(temp);
      temp.select();
      document.execCommand("copy");
      temp.remove();
    }

    button.textContent = "Copied";
    button.classList.add("copied");
    setTimeout(() => {
      button.textContent = "Copy";
      button.classList.remove("copied");
    }, 1600);
  }

  function exportActiveThread() {
    const thread = getActiveThread();
    if (!thread || thread.messages.length === 0) return;

    const lines = [
      `Folio — Conversation Export`,
      `Title: ${thread.title}`,
      `Session: ${thread.id}`,
      `Exported: ${new Date().toLocaleString()}`,
      `----------------------------------------`,
      ""
    ];

    thread.messages.forEach((m) => {
      const who = m.role === "user" ? "YOU" : "FOLIO";
      lines.push(`[${formatTime(m.timestamp)}] ${who}:`);
      lines.push(m.text);
      lines.push("");
    });

    const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${slugify(thread.title)}.txt`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  function deriveTitle(text) {
    const cleaned = text.replace(/\s+/g, " ").trim();
    return cleaned.length > 42 ? cleaned.slice(0, 42).trim() + "..." : cleaned;
  }

  function slugify(text) {
    return (
      text
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "") || "conversation"
    );
  }

  function formatTime(ts) {
    return new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function formatShortDate(ts) {
    return new Date(ts).toLocaleDateString([], { month: "short", day: "numeric" });
  }

  function resizeTextarea() {
    dom.messageInput.style.height = "auto";
    const next = Math.min(dom.messageInput.scrollHeight, MAX_TEXTAREA_HEIGHT);
    dom.messageInput.style.height = `${next}px`;
  }

  function updateSendButtonState() {
    const hasText = dom.messageInput.value.trim().length > 0;
    dom.sendBtn.disabled = !hasText || state.isSending;
    dom.messageInput.disabled = state.isSending;
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      dom.chatStream.scrollTop = dom.chatStream.scrollHeight;
    });
  }

  function openDrawer() {
    dom.sidebar.classList.add("open");
    dom.drawerBackdrop.classList.add("open");
  }

  function closeDrawer() {
    dom.sidebar.classList.remove("open");
    dom.drawerBackdrop.classList.remove("open");
  }
})();
