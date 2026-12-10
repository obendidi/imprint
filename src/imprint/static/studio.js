/* Imprint Studio — Client controller (zero external dependencies) */
(() => {
  "use strict";

  const VIEW_TITLES = {
    chat: "Studio",
    souls: "Souls",
    train: "Train",
    ledger: "Facts",
    benchmarks: "Benchmarks",
    lab: "Lab",
  };

  const state = {
    view: "chat",
    status: null,
    souls: [],
    selectedSoul: null,
    selectedSoulDetail: null,
    jobs: [],
    facts: [],
    corrections: [],
    corrFilter: "all",
    synth: null,
    compareMode: true,
    voiceSelector: "workbench", // "workbench" | "base" | "<alias>" | "<blend>"
    blendWeights: {}, // { [name]: number }
    streamHistory: { base: [], soul: [] },
    activeAbort: null,
    jobPollTimer: null,
    pendingImportFile: null,
    customBlends: [],
    seenTerminalJobs: new Set(),
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(s) {
    return String(s ?? "").replace(/[&<>"]/g, (c) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
    }[c]));
  }

  function formatBytes(n) {
    if (!Number.isFinite(n) || n <= 0) return "0 B";
    if (n < 1024) return `${n} B`;
    if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / 1048576).toFixed(2)} MB`;
  }

  function shortModelName(id) {
    if (!id) return "—";
    const tail = id.split("/").pop();
    if (tail.includes("Qwen3.6-35B")) return "Qwen3.6-35B-A3B";
    if (tail.includes("gemma-4-26B")) return "Gemma-4-26B-A4B";
    if (tail.includes("Llama-3.2-3B")) return "Llama-3.2-3B";
    return tail;
  }

  function kindLabel(kind) {
    return kind === "hub" ? "hub vector" : "trained adapter";
  }

  function sanitizeAlias(raw) {
    let cleaned = String(raw || "")
      .toLowerCase()
      .replace(/\.soul$|\.imprint$/i, "")
      .replace(/[^a-z0-9_-]+/g, "-")
      .replace(/^[-_]+|[-_]+$/g, "");
    if (!cleaned || !/^[a-z]/.test(cleaned)) {
      cleaned = cleaned ? `s-${cleaned}` : "soul";
    }
    cleaned = cleaned.slice(0, 48);
    if (cleaned === "base") cleaned = "s-base";
    return cleaned;
  }

  function toast(msg, kind = "info") {
    const el = $("toast");
    el.textContent = msg;
    el.className = `toast show${kind === "error" ? " error" : kind === "success" ? " success" : ""}`;
    clearTimeout(el._t);
    el._t = setTimeout(() => {
      el.classList.remove("show");
    }, 3600);
  }

  async function api(path, opts = {}) {
    const headers = opts.rawBody ? (opts.headers || {}) : { "Content-Type": "application/json", ...(opts.headers || {}) };
    const fetchOpts = { ...opts, headers };
    delete fetchOpts.rawBody;
    const res = await fetch(path, fetchOpts);
    let data = null;
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      data = await res.json();
    } else {
      const text = await res.text();
      data = { detail: text };
    }
    if (!res.ok) {
      const msg = (data && (data.detail || (data.error && data.error.message))) || `Request failed (${res.status})`;
      throw new Error(msg);
    }
    return data;
  }

  async function copyText(text, label = "Copied to clipboard.") {
    try {
      await navigator.clipboard.writeText(text);
      toast(label, "success");
    } catch (_) {
      toast("Clipboard unavailable in this browser context.", "error");
    }
  }

  // =========================================================================
  // Theme, Sidebar & Navigation
  // =========================================================================
  function syncThemeIcons() {
    const dark = document.documentElement.dataset.theme === "dark";
    $("themeIconSun").hidden = !dark;
    $("themeIconMoon").hidden = dark;
    $("btnThemeToggle").title = dark ? "Switch to light theme" : "Switch to dark theme";
  }

  function toggleTheme() {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("imprint-theme", next);
    } catch (_) {}
    syncThemeIcons();
  }

  function setDrawerOpen(open) {
    $("studioShell").classList.toggle("drawer-open", open);
  }

  function toggleRail() {
    if (window.innerWidth <= 860) {
      setDrawerOpen(false);
      return;
    }
    const collapsed = $("studioShell").classList.toggle("rail-collapsed");
    try {
      localStorage.setItem("imprint-rail", collapsed ? "1" : "0");
    } catch (_) {}
    $("btnRailToggle").title = collapsed ? "Expand sidebar" : "Collapse sidebar";
  }

  function switchView(target) {
    state.view = target;
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === target);
    });
    document.querySelectorAll(".view").forEach((v) => {
      v.classList.toggle("active", v.id === `view-${target}`);
    });
    $("topbarTitle").textContent = VIEW_TITLES[target] || target;
    setDrawerOpen(false);
    closePopovers();

    if (target === "benchmarks") loadBenchmarks().catch((e) => toast(e.message, "error"));
    if (target === "souls") {
      loadSouls().catch((e) => toast(e.message, "error"));
      loadJobs().catch(() => {});
    }
  }

  function closePopovers() {
    $("blendPopover").hidden = true;
    $("btnBlendToggle").setAttribute("aria-expanded", "false");
    $("paramsPopover").hidden = true;
    $("btnParamsToggle").setAttribute("aria-expanded", "false");
  }

  function closeModals() {
    $("compileModal").hidden = true;
    $("importModal").hidden = true;
  }

  // =========================================================================
  // Status & Navigation Counts
  // =========================================================================
  async function refreshStatus() {
    const st = await api("/api/status");
    state.status = st;

    const short = shortModelName(st.model_id);
    $("sbModel").textContent = short;
    $("sbModel").title = st.model_id;
    $("topbarModel").textContent = short;
    $("topbarModel").title = st.model_id;
    $("sbAdapter").textContent = `${(st.lora_bytes_bf16 / 1048576).toFixed(2)} MiB · v${st.profile.active_imprint_version}`;

    $("previewPill").hidden = st.engine_mode === "mlx";

    $("navFactCount").textContent = st.fact_count > 0 ? String(st.fact_count) : "";
    $("navFactCount").classList.toggle("has-items", st.fact_count > 0);
    $("navPendingCount").textContent = st.pending_corrections > 0 ? String(st.pending_corrections) : "";
    $("navPendingCount").classList.toggle("has-items", st.pending_corrections > 0);

    $("statPending").textContent = String(st.pending_corrections);
    $("statVersion").textContent = `v${st.profile.active_imprint_version}`;

    // Lab & Parameters system line
    const sysInput = $("sysPrompt");
    if (!sysInput.dataset.dirty) sysInput.value = st.profile.system_prompt;
    const paramSys = $("paramSysPrompt");
    if (!paramSys.dataset.dirty) paramSys.value = st.profile.system_prompt;

    $("soulKind").textContent = kindLabel(st.imprint_kind);
    $("soulModel").textContent = st.model_id;
    $("soulModel").title = st.model_id;
    $("soulLora").textContent = `${(st.lora_bytes_bf16 / 1048576).toFixed(2)} MiB (r${st.lora_rank}, L${st.adapted_layers})`;
    $("soulRouter").textContent = `${(st.router_bias_bytes_bf16 / 1024).toFixed(1)} KiB`;
    $("chkRouterBias").checked = !!st.router_bias_enabled;

    const soul = st.soul;
    $("soulOrigin").textContent = soul
      ? `${soul.bytes.toLocaleString()} B · ${soul.origin === "cold_start" ? "cold start" : shortModelName(soul.source_model_id)}`
      : "none yet";

    const hubErr = $("hubError");
    hubErr.textContent = st.hub_error || "";
    hubErr.hidden = !st.hub_error;

    const sel = $("portTarget");
    if (sel.options.length === 0 && Array.isArray(st.presets)) {
      for (const p of st.presets) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `${p.label} (${p.disk_gb} GB)`;
        if (p.id === st.port_target_model_id) opt.selected = true;
        sel.appendChild(opt);
      }
    }
  }

  // =========================================================================
  // Souls Library, Blend Mixer & Compile Jobs
  // =========================================================================
  async function loadSouls() {
    const data = await api("/api/souls");
    state.souls = data.souls || [];

    $("navSoulsCount").textContent = state.souls.length > 0 ? String(state.souls.length) : "";
    $("navSoulsCount").classList.toggle("has-items", state.souls.length > 0);

    rebuildVoiceSelector();
    renderBlendList();
    renderSoulsList();

    if (state.selectedSoul && state.souls.some((s) => s.name === state.selectedSoul)) {
      await selectSoul(state.selectedSoul, { silent: true });
    } else if (state.souls.length > 0 && !state.selectedSoul) {
      await selectSoul(state.souls[0].name, { silent: true });
    } else if (state.souls.length === 0) {
      state.selectedSoul = null;
      state.selectedSoulDetail = null;
      renderSoulInspector(null);
    }
  }

  function rebuildVoiceSelector() {
    const sel = $("voiceSelect");
    const prev = state.voiceSelector;
    const compatible = state.souls.filter((s) => s.compatible);

    const opts = [
      { value: "workbench", label: "Active adapter (workbench)" },
      { value: "base", label: "Base model (no soul)" },
    ];
    for (const s of compatible) {
      const tag = s.portal && s.portal.has_attention ? `L${s.portal.num_layers} attn` : (s.portal ? `L${s.portal.num_layers} MLP` : s.payload_kind);
      opts.push({ value: s.name, label: `${s.name} · ${tag}` });
    }
    for (const b of state.customBlends) {
      opts.push({ value: b, label: `Blend: ${b}` });
    }

    sel.innerHTML = opts
      .map((o) => `<option value="${escapeHtml(o.value)}">${escapeHtml(o.label)}</option>`)
      .join("");

    if (opts.some((o) => o.value === prev)) {
      sel.value = prev;
    } else {
      state.voiceSelector = "workbench";
      sel.value = "workbench";
    }
    syncChatToolbarForVoice();
  }

  function syncChatToolbarForVoice() {
    const isWorkbench = state.voiceSelector === "workbench";
    const isBase = state.voiceSelector === "base";
    $("ledgerToggleWrap").hidden = !isWorkbench;
    $("segCompareOn").disabled = isBase;
    if (isBase && state.compareMode) {
      setCompareMode(false);
    }
  }

  function setCompareMode(on) {
    state.compareMode = on;
    $("segCompareOn").classList.toggle("active", on);
    $("segCompareOff").classList.toggle("active", !on);
    $("chatStream").classList.toggle("single-col", !on);
  }

  function buildBlendSelector() {
    const compatibleByName = new Map(state.souls.filter((s) => s.compatible).map((s) => [s.name, s]));
    const active = Object.entries(state.blendWeights)
      .filter(([name, w]) => compatibleByName.has(name) && Number.isFinite(w) && Math.abs(w) > 0.001)
      .slice(0, 4);
    let rankSum = 0;
    for (const [name] of active) {
      const s = compatibleByName.get(name);
      rankSum += (s && s.portal && s.portal.rank) || 0;
    }
    const selector = active.length
      ? active
          .map(([name, w], idx) => {
            const weightStr = Number(w).toFixed(1);
            if (idx === 0) return Math.abs(w - 1.0) < 0.01 ? name : `${name}@${weightStr}`;
            return `${name}:${weightStr}`;
          })
          .join("+")
      : "base";
    return { selector, rankSum, count: active.length };
  }

  function renderBlendList() {
    const list = $("blendList");
    const compatible = state.souls.filter((s) => s.compatible);
    if (!compatible.length) {
      list.innerHTML = `<p class="subtle">Install or compile compatible <code>.soul</code> cartridges under Souls to blend voices.</p>`;
      $("blendPreview").textContent = "base";
      $("blendRankMeter").textContent = "Rank 0 / 128";
      $("btnBlendApply").disabled = true;
      return;
    }

    list.innerHTML = compatible
      .map((s) => {
        const checked = Object.prototype.hasOwnProperty.call(state.blendWeights, s.name);
        const w = checked ? state.blendWeights[s.name] : 0.7;
        return `
          <div class="blend-row">
            <input type="checkbox" data-blend-check="${escapeHtml(s.name)}" ${checked ? "checked" : ""} aria-label="Include ${escapeHtml(s.name)}" />
            <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${escapeHtml(s.name)}">${escapeHtml(s.name)}</span>
            <input type="range" min="-2" max="2" step="0.1" value="${w.toFixed(1)}" data-blend-range="${escapeHtml(s.name)}" ${checked ? "" : "disabled"} />
            <span class="tabular" style="text-align:right;" data-blend-val="${escapeHtml(s.name)}">${w.toFixed(1)}</span>
          </div>`;
      })
      .join("");

    list.querySelectorAll("[data-blend-check]").forEach((cb) => {
      cb.addEventListener("change", () => {
        const name = cb.dataset.blendCheck;
        const range = list.querySelector(`[data-blend-range="${CSS.escape(name)}"]`);
        if (cb.checked) {
          const currentCount = Object.keys(state.blendWeights).length;
          if (currentCount >= 4) {
            cb.checked = false;
            toast("Blends support up to 4 souls at once.", "error");
            return;
          }
          state.blendWeights[name] = Number(range.value) || 0.7;
          range.disabled = false;
        } else {
          delete state.blendWeights[name];
          range.disabled = true;
        }
        updateBlendSummary();
      });
    });

    list.querySelectorAll("[data-blend-range]").forEach((rg) => {
      rg.addEventListener("input", () => {
        const name = rg.dataset.blendRange;
        const val = Number(rg.value);
        state.blendWeights[name] = val;
        const label = list.querySelector(`[data-blend-val="${CSS.escape(name)}"]`);
        if (label) label.textContent = val.toFixed(1);
        updateBlendSummary();
      });
    });

    updateBlendSummary();
  }

  function updateBlendSummary() {
    const { selector, rankSum, count } = buildBlendSelector();
    $("blendPreview").textContent = selector;
    $("blendRankMeter").textContent = `Rank ${rankSum} / 128`;
    $("blendRankMeter").style.color = rankSum > 128 ? "var(--danger)" : "";
    $("btnBlendApply").disabled = count === 0 || rankSum > 128;
  }

  function renderSoulsList() {
    const q = ($("soulsFilter").value || "").trim().toLowerCase();
    const list = $("soulsList");
    const items = state.souls.filter(
      (s) => !q || s.name.toLowerCase().includes(q) || s.base_model.toLowerCase().includes(q)
    );
    if (!items.length) {
      list.innerHTML = `<div class="empty-block">
        <p class="subtle">${state.souls.length ? "No souls match that filter." : "No .soul cartridges installed yet."}</p>
      </div>`;
      return;
    }

    list.innerHTML = items
      .map((s) => {
        const selected = s.name === state.selectedSoul;
        const arch = s.portal
          ? `L${s.portal.num_layers} ${s.portal.has_attention ? "attn" : "MLP"} · r${s.portal.rank}`
          : s.payload_kind;
        return `
          <button class="soul-row${selected ? " selected" : ""}" data-soul-name="${escapeHtml(s.name)}">
            <div class="soul-row-top">
              <span class="soul-row-name">
                <span class="compat-dot${s.compatible ? "" : " incompatible"}" title="${s.compatible ? "Matches active base model" : "Built for a different base model"}"></span>
                <span>${escapeHtml(s.name)}</span>
              </span>
              <span class="subtle tabular">${formatBytes(s.size_bytes)}</span>
            </div>
            <div class="soul-row-sub">
              <span>${escapeHtml(arch)}</span>
              <span>${escapeHtml(shortModelName(s.base_model))}</span>
            </div>
          </button>`;
      })
      .join("");

    list.querySelectorAll("[data-soul-name]").forEach((btn) => {
      btn.addEventListener("click", () => selectSoul(btn.dataset.soulName));
    });
  }

  async function selectSoul(name, { silent = false } = {}) {
    state.selectedSoul = name;
    renderSoulsList();
    try {
      const data = await api(`/api/souls/${encodeURIComponent(name)}`);
      state.selectedSoulDetail = data.soul;
      renderSoulInspector(data.soul);
    } catch (e) {
      if (!silent) toast(e.message, "error");
      renderSoulInspector(null);
    }
  }

  function parseSpecimenCard(md) {
    if (!md || !md.trim()) return [];
    const blocks = md.split(/^##\s+/m).slice(1);
    const pairs = [];
    for (const block of blocks) {
      const lines = block.split("\n");
      const prompt = lines[0].replace(/^\d+\.\s*/, "").trim();
      const rest = lines.slice(1).join("\n");
      const baseMatch = rest.match(/-\s+\*\*base:\*\*\s*([\s\S]*?)(?=\n-\s+\*\*[^*]+:\*\*|$)/i);
      const soulMatch = rest.match(/-\s+\*\*(?!base:)([^*]+):\*\*\s*([\s\S]*?)$/i);
      if (prompt && baseMatch && soulMatch) {
        pairs.push({
          prompt,
          base: baseMatch[1].trim(),
          soulLabel: soulMatch[1].trim(),
          soul: soulMatch[2].trim(),
        });
      }
    }
    return pairs;
  }

  function renderSoulInspector(soul) {
    const pane = $("soulsInspector");
    if (!soul) {
      pane.innerHTML = `
        <div class="empty-block">
          <p class="muted prose-cap">Select an installed <code>.soul</code> cartridge to inspect its architecture and specimen card, or click <strong>New soul</strong> to compile one from example replies.</p>
        </div>`;
      return;
    }

    const p = soul.portal;
    const archText = p
      ? `Layers ${p.first_layer}–${p.first_layer + p.num_layers - 1} (${p.has_attention ? "Attn + MLP" : "MLP"}${p.router_enabled ? " + router" : ""})`
      : soul.payload_kind;
    const rankText = p ? `r=${p.rank} · α=${p.alpha} · ${p.slot_count} slots` : "1,024 B vector";
    const compatPill = soul.compatible
      ? ""
      : `<span class="status-pill warning">Different base model</span>`;

    const pairs = parseSpecimenCard(soul.card_md);
    let cardHtml = "";
    if (pairs.length > 0) {
      cardHtml = `<div class="card-qa-list">${pairs
        .map(
          (q) => `
          <div class="card-qa-item">
            <div class="card-qa-prompt">${escapeHtml(q.prompt)}</div>
            <div class="card-qa-cols">
              <div class="card-qa-col">
                <div class="card-qa-tag">Base model</div>
                <div>${escapeHtml(q.base)}</div>
              </div>
              <div class="card-qa-col">
                <div class="card-qa-tag">${escapeHtml(q.soulLabel)}</div>
                <div>${escapeHtml(q.soul)}</div>
              </div>
            </div>
          </div>`
        )
        .join("")}</div>`;
    } else if (soul.card_md && soul.card_md.trim()) {
      cardHtml = `<pre class="card-raw-pre">${escapeHtml(soul.card_md)}</pre>`;
    } else {
      cardHtml = `<p class="muted">No specimen card embedded in this archive. Generate one against the loaded base model.</p>`;
    }

    pane.innerHTML = `
      <div class="inspector-head">
        <div style="display:flex; flex-direction:column; gap:6px; min-width:0;">
          <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
            <h2 class="inspector-title">${escapeHtml(soul.name)}</h2>
            ${compatPill}
          </div>
          <span class="subtle mono" title="${escapeHtml(soul.digest)}">sha256:${escapeHtml(soul.digest.slice(0, 16))}</span>
        </div>
        <div class="inspector-actions">
          <button class="btn btn-sm" id="btnInspChat" ${soul.compatible ? "" : "disabled"}>Test in Studio</button>
          <a class="btn btn-secondary btn-sm" href="/api/souls/${encodeURIComponent(soul.name)}/download" download="${escapeHtml(soul.name)}.soul" style="text-decoration:none;">Download .soul</a>
          <button class="btn btn-secondary btn-sm" id="btnInspRegenCard" ${soul.compatible ? "" : "disabled"}>Refresh card</button>
          <button class="btn btn-ghost btn-sm" id="btnInspCopyPeft">Copy export cmd</button>
          <button class="btn btn-danger btn-sm" id="btnInspRemove">Remove</button>
        </div>
      </div>

      <div class="spec-grid">
        <div class="spec-cell">
          <span class="spec-k">Base model</span>
          <span class="spec-v mono" title="${escapeHtml(soul.base_model)}">${escapeHtml(shortModelName(soul.base_model))}</span>
        </div>
        <div class="spec-cell">
          <span class="spec-k">Pinned revision</span>
          <span class="spec-v mono" title="${escapeHtml(soul.revision)}">${escapeHtml(soul.revision.slice(0, 12))}</span>
        </div>
        <div class="spec-cell">
          <span class="spec-k">Architecture</span>
          <span class="spec-v">${escapeHtml(archText)}</span>
        </div>
        <div class="spec-cell">
          <span class="spec-k">Adapter shape</span>
          <span class="spec-v tabular">${escapeHtml(rankText)}</span>
        </div>
        <div class="spec-cell">
          <span class="spec-k">Archive size</span>
          <span class="spec-v tabular">${formatBytes(soul.size_bytes)}</span>
        </div>
        <div class="spec-cell">
          <span class="spec-k">OpenAI selector</span>
          <span class="spec-v mono">${escapeHtml(soul.name)}</span>
        </div>
      </div>

      <div style="display:flex; flex-direction:column; gap:10px;">
        <div class="section-heading">
          <h2>Specimen card</h2>
          <span class="subtle">Zero raw training text stored in archive</span>
        </div>
        ${cardHtml}
      </div>`;

    $("btnInspChat").addEventListener("click", () => {
      state.voiceSelector = soul.name;
      rebuildVoiceSelector();
      state.streamHistory = { base: [], soul: [] };
      switchView("chat");
      $("chatInput").focus();
    });

    $("btnInspCopyPeft").addEventListener("click", () => {
      copyText(
        `uv run imprint export ${soul.name} --llama-cpp ./${soul.name}-peft`,
        "Export command copied."
      );
    });

    $("btnInspRegenCard").addEventListener("click", async () => {
      const btn = $("btnInspRegenCard");
      btn.disabled = true;
      btn.textContent = "Generating…";
      try {
        const res = await api(`/api/souls/${encodeURIComponent(soul.name)}/card`, { method: "POST" });
        soul.card_md = res.card_md;
        renderSoulInspector(soul);
        toast("Specimen card updated.", "success");
      } catch (e) {
        toast(e.message, "error");
        btn.disabled = false;
        btn.textContent = "Refresh card";
      }
    });

    const rmBtn = $("btnInspRemove");
    rmBtn.addEventListener("click", async () => {
      if (rmBtn.dataset.armed !== "1") {
        rmBtn.dataset.armed = "1";
        rmBtn.textContent = "Confirm remove";
        setTimeout(() => {
          if (rmBtn.isConnected && rmBtn.dataset.armed === "1") {
            rmBtn.dataset.armed = "";
            rmBtn.textContent = "Remove";
          }
        }, 3500);
        return;
      }
      try {
        await api(`/api/souls/${encodeURIComponent(soul.name)}`, { method: "DELETE" });
        toast(`Removed ${soul.name}.`, "success");
        state.selectedSoul = null;
        await loadSouls();
      } catch (e) {
        toast(e.message, "error");
      }
    });
  }

  async function loadJobs() {
    const data = await api("/api/compile/jobs");
    const jobs = data.jobs || [];
    state.jobs = jobs;

    const active = jobs.filter((j) => j.state === "queued" || j.state === "running");
    $("compilePill").hidden = active.length === 0;
    if (active.length > 0) {
      $("compilePillText").textContent = `Compiling ${active[0].name}`;
    }

    // Detect freshly finished jobs to refresh the soul library
    let newlyDone = false;
    for (const j of jobs) {
      if (j.state !== "queued" && j.state !== "running" && !state.seenTerminalJobs.has(j.id)) {
        if (state.seenTerminalJobs.size > 0 || state.jobPollTimer !== null) {
          newlyDone = true;
          if (j.state === "succeeded") toast(`Compiled soul "${j.name}".`, "success");
          else if (j.state === "failed") toast(`Compile failed for "${j.name}": ${j.error_detail || j.error_code}`, "error");
        }
        state.seenTerminalJobs.add(j.id);
      }
    }
    if (newlyDone) {
      await loadSouls();
    }

    const tray = $("jobsTray");
    const list = $("jobsList");
    if (!jobs.length) {
      tray.hidden = true;
      stopJobPolling();
      return;
    }

    tray.hidden = false;
    list.innerHTML = jobs
      .slice(0, 6)
      .map((j) => {
        const isActive = j.state === "queued" || j.state === "running";
        const pillCls =
          j.state === "succeeded" ? "success" :
          j.state === "failed" ? "danger" :
          isActive ? "info" : "warning";
        return `
          <div class="job-row">
            <div style="min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">
              <strong>${escapeHtml(j.name)}</strong>
              ${j.error_detail && j.state === "failed" ? `<div class="subtle" title="${escapeHtml(j.error_detail)}">${escapeHtml(j.error_detail)}</div>` : ""}
            </div>
            <div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">
              <span class="status-pill ${pillCls}">${isActive ? '<span class="pulse-dot"></span>' : ""}${escapeHtml(j.state)}</span>
              ${isActive ? `<button class="btn btn-ghost btn-sm" style="height:24px; padding:0 6px;" data-cancel-job="${escapeHtml(j.id)}">Cancel</button>` : ""}
            </div>
          </div>`;
      })
      .join("");

    list.querySelectorAll("[data-cancel-job]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await api(`/v1/compile/${encodeURIComponent(b.dataset.cancelJob)}`, { method: "DELETE" });
          toast("Compile job cancelled.");
          await loadJobs();
        } catch (e) {
          toast(e.message, "error");
        }
      });
    });

    if (active.length > 0) startJobPolling();
    else stopJobPolling();
  }

  function startJobPolling() {
    if (state.jobPollTimer !== null) return;
    state.jobPollTimer = setInterval(() => {
      loadJobs().catch(() => {});
    }, 1500);
  }

  function stopJobPolling() {
    if (state.jobPollTimer !== null) {
      clearInterval(state.jobPollTimer);
      state.jobPollTimer = null;
    }
  }

  function parseCompileExamples(raw) {
    const trimmed = (raw || "").trim();
    if (!trimmed) return [];
    const lines = trimmed.split(/\r?\n/).filter((l) => l.trim());
    // Check if JSONL
    if (lines.every((l) => l.trim().startsWith("{") && l.trim().endsWith("}"))) {
      const pairs = [];
      for (const l of lines) {
        try {
          const obj = JSON.parse(l);
          const resp = String(obj.response || obj.preferred_response || obj.completion || "").trim();
          const prompt = String(obj.prompt || obj.instruction || "Write a reply in this voice.").trim();
          if (resp) pairs.push([prompt, resp]);
        } catch (_) {}
      }
      if (pairs.length) return pairs;
    }
    return trimmed
      .split(/\n\s*-{3,}\s*\n/)
      .map((s) => s.trim())
      .filter(Boolean)
      .map((r) => ["Write a reply in this voice.", r]);
  }

  // =========================================================================
  // Studio Chat (Workbench /api/chat + Streaming /v1/chat/completions SSE)
  // =========================================================================
  function updateChatEmptyVisibility() {
    const hasExchanges = $("chatStream").querySelectorAll(".exchange").length > 0;
    $("chatEmpty").hidden = hasExchanges;
  }

  function createReplyPane({ label, isSoul, text = "", metaText = "", promptForTeach = "" }) {
    const pane = document.createElement("div");
    pane.className = `reply-pane${isSoul ? " soul-arm" : ""}`;
    pane.innerHTML = `
      <div class="reply-head">
        <span class="reply-label"><span class="arm-dot" aria-hidden="true"></span><span>${escapeHtml(label)}</span></span>
        <span class="reply-metrics">${escapeHtml(metaText)}</span>
      </div>
      <div class="reply-text"></div>
      <div class="reply-foot">
        <button class="btn btn-ghost btn-sm btn-copy-reply" type="button">Copy</button>
        <button class="btn btn-ghost btn-sm btn-edit-reply" type="button">Edit reply</button>
      </div>
      <div class="inline-edit">
        <textarea rows="3" class="edit-textarea"></textarea>
        <div style="display:flex; justify-content:flex-end; gap:6px;">
          <button class="btn btn-ghost btn-sm btn-edit-cancel" type="button">Cancel</button>
          <button class="btn btn-sm btn-edit-save" type="button">Queue correction</button>
        </div>
      </div>`;

    const bodyEl = pane.querySelector(".reply-text");
    const metricsEl = pane.querySelector(".reply-metrics");
    const editBox = pane.querySelector(".inline-edit");
    const editTa = pane.querySelector(".edit-textarea");
    bodyEl.textContent = text;

    pane.querySelector(".btn-copy-reply").addEventListener("click", () => {
      copyText(bodyEl.textContent || "", "Reply copied.");
    });

    pane.querySelector(".btn-edit-reply").addEventListener("click", () => {
      editTa.value = bodyEl.textContent || "";
      editBox.classList.toggle("open");
      if (editBox.classList.contains("open")) editTa.focus();
    });

    pane.querySelector(".btn-edit-cancel").addEventListener("click", () => {
      editBox.classList.remove("open");
    });

    pane.querySelector(".btn-edit-save").addEventListener("click", async () => {
      const pref = editTa.value.trim();
      if (!pref) return;
      try {
        await api("/api/corrections", {
          method: "POST",
          body: JSON.stringify({
            prompt: promptForTeach,
            base_response: bodyEl.textContent || "",
            preferred_response: pref,
          }),
        });
        editBox.classList.remove("open");
        toast("Correction queued for sleep consolidation.", "success");
        await Promise.all([refreshStatus(), loadCorrections()]);
      } catch (e) {
        toast(e.message, "error");
      }
    });

    return { pane, bodyEl, metricsEl };
  }

  function appendChatExchange(prompt, res) {
    const stream = $("chatStream");
    const ex = document.createElement("div");
    ex.className = "exchange";

    if (prompt) {
      const u = document.createElement("div");
      u.className = "user-bubble";
      u.textContent = prompt;
      ex.appendChild(u);
    }

    if (res.retrieved_facts && res.retrieved_facts.length > 0) {
      const strip = document.createElement("div");
      strip.className = "facts-line";
      strip.innerHTML =
        `<span>Facts used:</span>` +
        res.retrieved_facts
          .map((f) => `<span class="fact-tag">${escapeHtml(f.category)} · ${escapeHtml(f.title)}</span>`)
          .join("");
      ex.appendChild(strip);
    }

    const grid = document.createElement("div");
    grid.className = res.compare_ab ? "reply-grid" : "reply-grid single";

    if (res.base) {
      const m = res.base;
      const meta = m.completion_tokens || m.wall_seconds
        ? `${m.prompt_tokens}p / ${m.completion_tokens}c · ${m.tok_per_sec} tok/s · ${m.wall_seconds}s`
        : "";
      const { pane } = createReplyPane({
        label: "Base model",
        isSoul: false,
        text: m.text,
        metaText: meta,
        promptForTeach: prompt,
      });
      grid.appendChild(pane);
    }

    if (res.imprinted) {
      const m = res.imprinted;
      const meta = m.completion_tokens || m.wall_seconds
        ? `${m.prompt_tokens}p / ${m.completion_tokens}c · ${m.tok_per_sec} tok/s · ${m.wall_seconds}s`
        : "";
      const { pane } = createReplyPane({
        label: res.soulLabel || `Active adapter (${kindLabel(state.status && state.status.imprint_kind)})`,
        isSoul: true,
        text: m.text,
        metaText: meta,
        promptForTeach: prompt,
      });
      grid.appendChild(pane);
    }

    ex.appendChild(grid);
    stream.appendChild(ex);
    updateChatEmptyVisibility();
    $("chatCanvas").scrollTop = $("chatCanvas").scrollHeight;
  }

  async function loadMessages() {
    const data = await api("/api/messages");
    const msgs = data.messages || [];
    const stream = $("chatStream");
    stream.querySelectorAll(".exchange").forEach((el) => el.remove());

    let pendingUser = null;
    for (const m of msgs) {
      if (m.role === "user") {
        pendingUser = m.content;
      } else if (m.role === "assistant") {
        const prompt = pendingUser || "";
        pendingUser = null;
        const metrics = m.metrics || {};
        const hasBase = m.base_content !== null && m.base_content !== undefined;
        const hasImp = m.imprinted_content !== null && m.imprinted_content !== undefined;
        const makeCard = (text, meta) => ({
          text,
          prompt_tokens: meta?.prompt_tokens ?? 0,
          completion_tokens: meta?.completion_tokens ?? 0,
          tok_per_sec: meta?.tok_per_sec ?? 0,
          wall_seconds: meta?.wall_seconds ?? 0,
        });
        appendChatExchange(prompt, {
          compare_ab: hasBase && hasImp,
          base: hasBase ? makeCard(m.base_content, metrics.base) : null,
          imprinted: hasImp
            ? makeCard(m.imprinted_content, metrics.imprinted)
            : (!hasBase ? makeCard(m.content, metrics.imprinted) : null),
          retrieved_facts: [],
        });
      }
    }
    updateChatEmptyVisibility();
  }

  async function streamOpenAICompletion({ model, messages, temperature, maxTokens, signal, bodyEl, metricsEl }) {
    const t0 = performance.now();
    bodyEl.classList.add("streaming");
    metricsEl.textContent = "Streaming…";

    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        model,
        messages,
        temperature,
        max_tokens: maxTokens,
        stream: true,
        stream_options: { include_usage: true },
      }),
    });

    if (!res.ok) {
      bodyEl.classList.remove("streaming");
      let detail = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        detail = (err.error && err.error.message) || err.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let fullText = "";
    let usage = null;

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";
        for (const ev of events) {
          const line = ev.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          const payloadStr = line.slice(6).trim();
          if (payloadStr === "[DONE]") continue;
          let chunk;
          try {
            chunk = JSON.parse(payloadStr);
          } catch (_) {
            continue;
          }
          if (chunk.error) {
            throw new Error(chunk.error.message || chunk.error.code || "Stream error");
          }
          const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta;
          if (delta && typeof delta.content === "string") {
            fullText += delta.content;
            bodyEl.textContent = fullText;
            $("chatCanvas").scrollTop = $("chatCanvas").scrollHeight;
          }
          if (chunk.usage) usage = chunk.usage;
        }
      }
    } finally {
      bodyEl.classList.remove("streaming");
    }

    const sec = Math.max((performance.now() - t0) / 1000, 0.01);
    if (usage) {
      const tps = (usage.completion_tokens / sec).toFixed(1);
      metricsEl.textContent = `${usage.prompt_tokens}p / ${usage.completion_tokens}c · ${tps} tok/s · ${sec.toFixed(1)}s`;
    } else {
      metricsEl.textContent = `${sec.toFixed(1)}s`;
    }
    return fullText;
  }

  async function sendChat() {
    const input = $("chatInput");
    const msg = input.value.trim();
    if (!msg || state.activeAbort) return;

    const temperature = Number($("paramTemp").value) || 0.0;
    const maxTokens = Number($("paramMaxTokens").value) || 220;
    const sendBtn = $("btnSend");
    const stopBtn = $("btnStop");

    if (state.voiceSelector === "workbench") {
      sendBtn.disabled = true;
      sendBtn.textContent = "Generating…";
      try {
        const res = await api("/api/chat", {
          method: "POST",
          body: JSON.stringify({
            message: msg,
            compare_ab: state.compareMode,
            use_ledger: $("chkLedger").checked,
            temperature,
            max_tokens: maxTokens,
          }),
        });
        input.value = "";
        autoSizeComposer();
        appendChatExchange(msg, res);
        await refreshStatus();
      } catch (e) {
        toast(e.message, "error");
      } finally {
        sendBtn.disabled = false;
        sendBtn.textContent = "Send";
      }
      return;
    }

    // Cartridge / Base / Blend SSE streaming path via /v1/chat/completions
    const selector = state.voiceSelector;
    const doCompare = state.compareMode && selector !== "base";
    const sysLine = (state.status && state.status.profile && state.status.profile.system_prompt) || "Reply to the user.";

    input.value = "";
    autoSizeComposer();

    const stream = $("chatStream");
    const ex = document.createElement("div");
    ex.className = "exchange";
    const u = document.createElement("div");
    u.className = "user-bubble";
    u.textContent = msg;
    ex.appendChild(u);

    const grid = document.createElement("div");
    grid.className = doCompare ? "reply-grid" : "reply-grid single";

    let baseUi = null;
    if (doCompare || selector === "base") {
      baseUi = createReplyPane({
        label: "Base model",
        isSoul: false,
        promptForTeach: msg,
      });
      grid.appendChild(baseUi.pane);
    }

    let soulUi = null;
    if (selector !== "base") {
      soulUi = createReplyPane({
        label: selector,
        isSoul: true,
        promptForTeach: msg,
      });
      grid.appendChild(soulUi.pane);
    }

    ex.appendChild(grid);
    stream.appendChild(ex);
    updateChatEmptyVisibility();
    $("chatCanvas").scrollTop = $("chatCanvas").scrollHeight;

    const controller = new AbortController();
    state.activeAbort = controller;
    sendBtn.hidden = true;
    stopBtn.hidden = false;

    try {
      if (baseUi) {
        const baseMsgs = [
          { role: "system", content: sysLine },
          ...state.streamHistory.base.slice(-12),
          { role: "user", content: msg },
        ];
        const baseReply = await streamOpenAICompletion({
          model: "base",
          messages: baseMsgs,
          temperature,
          maxTokens,
          signal: controller.signal,
          bodyEl: baseUi.bodyEl,
          metricsEl: baseUi.metricsEl,
        });
        state.streamHistory.base.push({ role: "user", content: msg }, { role: "assistant", content: baseReply });
      }

      if (soulUi) {
        const soulMsgs = [
          { role: "system", content: sysLine },
          ...state.streamHistory.soul.slice(-12),
          { role: "user", content: msg },
        ];
        const soulReply = await streamOpenAICompletion({
          model: selector,
          messages: soulMsgs,
          temperature,
          maxTokens,
          signal: controller.signal,
          bodyEl: soulUi.bodyEl,
          metricsEl: soulUi.metricsEl,
        });
        state.streamHistory.soul.push({ role: "user", content: msg }, { role: "assistant", content: soulReply });
      }
    } catch (e) {
      if (e.name === "AbortError") {
        toast("Generation stopped.");
      } else {
        toast(e.message, "error");
        if (soulUi && !soulUi.bodyEl.textContent) soulUi.metricsEl.textContent = "Error";
        if (baseUi && !baseUi.bodyEl.textContent) baseUi.metricsEl.textContent = "Error";
      }
    } finally {
      state.activeAbort = null;
      stopBtn.hidden = true;
      sendBtn.hidden = false;
    }
  }

  function autoSizeComposer() {
    const el = $("chatInput");
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }

  // =========================================================================
  // Loss Curve Renderer
  // =========================================================================
  function renderLossSvg(containerId, curve) {
    const el = $(containerId);
    if (!curve || curve.length < 2) {
      el.hidden = true;
      return;
    }
    el.hidden = false;
    const min = Math.min(...curve);
    const max = Math.max(...curve);
    const span = Math.max(max - min, 1e-4);
    const w = 520;
    const h = 76;
    const pts = curve
      .map((v, i) => {
        const x = (i / (curve.length - 1)) * w;
        const y = h - ((v - min) / span) * (h - 14) - 7;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
    const areaPts = `0,${h} ${pts} ${w},${h}`;

    el.innerHTML = `
      <div class="loss-head">
        <span>Training loss (${curve.length} steps)</span>
        <span>${curve[0].toFixed(2)} to <strong style="color:var(--success);">${curve[curve.length - 1].toFixed(2)}</strong></span>
      </div>
      <svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" style="width:100%; height:76px; display:block;">
        <polygon fill="var(--accent-subtle)" points="${areaPts}" />
        <polyline fill="none" stroke="var(--accent-text)" stroke-width="2" points="${pts}" />
      </svg>`;
  }

  // =========================================================================
  // Train (Sleep Consolidation + Voice Setup)
  // =========================================================================
  function setTrainTab(tab) {
    document.querySelectorAll("[data-train-tab]").forEach((btn) => {
      const on = btn.dataset.trainTab === tab;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    });
    $("trainPaneSleep").hidden = tab !== "sleep";
    $("trainPaneSetup").hidden = tab !== "setup";
  }

  function setOnboardingStep(step) {
    [1, 2, 3].forEach((n) => {
      $(`obStep${n}`).hidden = n !== step;
      const ind = $(`stepInd${n}`);
      ind.classList.toggle("active", n === step);
      ind.classList.toggle("done", n < step);
    });
  }

  function renderCorrectionsList() {
    const list = $("corrList");
    const items = state.corrFilter === "pending"
      ? state.corrections.filter((c) => !c.consumed)
      : state.corrections;

    if (!items.length) {
      list.innerHTML = `<p class="subtle">${state.corrFilter === "pending" ? "No pending corrections." : "No voice corrections saved yet."}</p>`;
      return;
    }

    list.innerHTML = items
      .map(
        (c) => `
        <div class="corr-item">
          <div class="corr-head">
            <span class="corr-prompt">${escapeHtml(c.prompt)}</span>
            <div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">
              ${c.consumed ? "" : '<span class="status-pill info">Pending</span>'}
              <button class="btn btn-ghost btn-sm" style="height:24px; padding:0 6px;" data-del-corr="${c.id}" aria-label="Delete correction">Delete</button>
            </div>
          </div>
          <div class="corr-body">${escapeHtml(c.preferred_response)}</div>
        </div>`
      )
      .join("");

    list.querySelectorAll("[data-del-corr]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await api(`/api/corrections/${b.dataset.delCorr}`, { method: "DELETE" });
          toast("Correction removed.");
          await Promise.all([loadCorrections(), refreshStatus()]);
        } catch (e) {
          toast(e.message, "error");
        }
      });
    });
  }

  async function loadCorrections() {
    const [cData, hData] = await Promise.all([api("/api/corrections"), api("/api/consolidations")]);
    state.corrections = cData.corrections || [];
    renderCorrectionsList();

    const tbody = $("consHistory");
    if (!hData.runs.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="subtle">No consolidation runs yet.</td></tr>`;
    } else {
      $("statNll").textContent = hData.runs[0].nll_after.toFixed(3);
      tbody.innerHTML = hData.runs
        .map(
          (r) => `
          <tr>
            <td class="nowrap">#${r.id} · ${r.steps} steps</td>
            <td class="num">${r.nll_before.toFixed(2)} → <strong>${r.nll_after.toFixed(2)}</strong></td>
            <td class="num">${r.kl_drift.toFixed(3)}</td>
            <td><span class="status-pill ${r.promoted ? "success" : "warning"}">${r.promoted ? "Promoted" : "Rolled back"}</span></td>
            <td class="num">${r.wall_seconds}s</td>
          </tr>`
        )
        .join("");
    }
  }

  // =========================================================================
  // Fact Ledger
  // =========================================================================
  function renderFactsTable() {
    const tbody = $("factsTable");
    const q = ($("factSearch").value || "").trim().toLowerCase();
    const cat = $("factCatFilter").value;
    const filtered = state.facts.filter((f) => {
      if (cat && f.category !== cat) return false;
      if (!q) return true;
      return (
        f.title.toLowerCase().includes(q) ||
        f.content.toLowerCase().includes(q) ||
        f.category.toLowerCase().includes(q)
      );
    });

    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="4" class="subtle">${state.facts.length ? "No facts match that filter." : "No facts stored yet."}</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map(
        (f) => `
        <tr>
          <td><code>${escapeHtml(f.category)}</code></td>
          <td><strong>${escapeHtml(f.title)}</strong></td>
          <td>${escapeHtml(f.content)}</td>
          <td class="num"><button class="btn btn-ghost btn-sm" data-del-fact="${f.id}">Delete</button></td>
        </tr>`
      )
      .join("");

    tbody.querySelectorAll("[data-del-fact]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await api(`/api/facts/${b.dataset.delFact}`, { method: "DELETE" });
          toast("Fact deleted.");
          await Promise.all([loadFacts(), refreshStatus()]);
        } catch (e) {
          toast(e.message, "error");
        }
      });
    });
  }

  async function loadFacts() {
    const data = await api("/api/facts");
    state.facts = data.facts || [];
    renderFactsTable();
  }

  // =========================================================================
  // Benchmarks
  // =========================================================================
  async function loadBenchmarks() {
    const data = await api("/api/benchmarks");
    const meta = $("benchMeta");
    const tbody = $("benchTable");
    if (!data.runs || !data.runs.length) {
      meta.textContent = "Run `uv run python scripts/bench_moe.py` to generate local MoE benchmark JSON.";
      tbody.innerHTML = `<tr><td colspan="9" class="subtle">No benchmark report found.</td></tr>`;
    } else {
      meta.textContent = `${data.hardware || "Apple Silicon"} · ${data.timestamp || ""}`;
      const roleLabel = {
        primary_source: "Source",
        cross_family_port_target: "Ported (frozen z)",
      };
      const armLabel = {
        base_minimal_prompt: "Base (5-word)",
        markdown_prompt_control: ".md prompt control",
        shared_expert_portal: "PorTAL adapter",
        portal_plus_router_bias: "PorTAL + router bias",
      };
      const rows = [];
      for (const r of data.runs) {
        const short = shortModelName(r.model_id);
        for (const [armName, arm] of Object.entries(r.arms || {})) {
          if (!arm) continue;
          const hl = armName === "shared_expert_portal" ? ' class="row-highlight"' : "";
          rows.push(`
            <tr${hl}>
              <td class="nowrap"><code>${escapeHtml(short)}</code></td>
              <td class="nowrap">${escapeHtml(roleLabel[r.role] || r.role)}</td>
              <td class="nowrap">${escapeHtml(armLabel[armName] || armName)}</td>
              <td class="num"><strong>${arm.heldout_nll.toFixed(3)}</strong></td>
              <td class="num"><strong>${arm.style_rubric.toFixed(2)}</strong></td>
              <td class="num">${arm.generic_qa_acc.toFixed(2)}</td>
              <td class="num">${Math.round(arm.mean_prompt_tokens)}</td>
              <td class="num">${arm.mean_decode_tok_s.toFixed(1)}</td>
              <td class="num">${r.peak_memory_gb.toFixed(1)} GB</td>
            </tr>`);
        }
      }
      tbody.innerHTML = rows.join("");

      const qRun = data.runs[0];
      const gRun = data.runs[1];
      const qBase = qRun?.arms?.base_minimal_prompt?.samples?.[0];
      const qImp = qRun?.arms?.shared_expert_portal?.samples?.[0];
      const gImp = gRun?.arms?.shared_expert_portal?.samples?.[0];
      if (qBase && qImp) {
        $("benchSamplesCard").hidden = false;
        $("benchSamplePrompt").textContent = `Prompt: "${qBase.prompt}"`;
        const cards = [
          { title: "Base Qwen3.6-35B", cls: "", text: qBase.output, score: qBase.rubric },
          { title: "Qwen3.6-35B + PorTAL", cls: "soul-arm", text: qImp.output, score: qImp.rubric },
        ];
        if (gImp) {
          cards.push({ title: "Gemma-4-26B ported", cls: "soul-arm", text: gImp.output, score: gImp.rubric });
        }
        $("benchSamplesGrid").innerHTML = cards
          .map(
            (c) => `
            <div class="sample-box ${c.cls}">
              <div class="meta-row">
                <strong>${escapeHtml(c.title)}</strong>
                <span class="subtle tabular">rubric ${c.score.toFixed(2)}</span>
              </div>
              <div class="sample-body">${escapeHtml(c.text)}</div>
            </div>`
          )
          .join("");
      }
    }

    const pData = await api("/api/platonic/benchmarks");
    if (pData && pData.locked_dev_suite) {
      $("platonicBenchCard").hidden = false;
      $("platonicBenchMeta").textContent = `${pData.hardware || ""} · ${pData.calibration_tier || "88-persona+causal"}`;
      const dev = pData.locked_dev_suite;
      const blind = pData.blind_holdout_confirmation;
      const pRows = [
        `<tr class="row-highlight">
          <td>Locked Dev Suite (U01..U04, 24 queries)</td>
          <td class="num"><strong>${dev.PLATONIC_METRIC.toFixed(2)} / 100</strong> (+${dev.delta_vs_control.toFixed(1)})</td>
          <td class="num">${dev.phase1_portability.mean_port_id_acc.toFixed(4)}</td>
          <td class="num">${dev.phase3_jepa.mean_cold_id_acc.toFixed(4)} · ${dev.phase3_jepa.mean_cold_latency_ms.toFixed(1)} ms</td>
          <td class="num">${dev.phase2_ledger.recall_at_3.toFixed(3)} / ${dev.phase2_ledger.mrr.toFixed(3)}</td>
          <td class="num">${dev.phase4_guardrails.generic_qa_acc_gemma4.toFixed(2)} / ${dev.phase4_guardrails.generic_qa_kl_gemma4.toFixed(4)}</td>
          <td class="num">${dev.phase4_guardrails.max_toggle_off_drift.toFixed(1)} / ${dev.phase2_ledger.post_deletion_leaks}</td>
        </tr>`,
      ];
      if (blind) {
        const bQa = Object.values(blind.phase4_multi_soul_qa_gemma4).filter((x) => x && typeof x === "object");
        const meanKl = bQa.reduce((a, x) => a + x.qa_kl, 0) / Math.max(bQa.length, 1);
        pRows.push(`<tr>
          <td>Blind Hold-Out (B01..B04, 12 queries)</td>
          <td class="num">dBase <strong>+${blind.phase1_portability.mean_port_dBase.toFixed(3)}</strong> / <strong>+${blind.phase3_jepa.mean_cold_dBase.toFixed(3)}</strong></td>
          <td class="num">${blind.phase1_portability.mean_port_id.toFixed(4)}</td>
          <td class="num">${blind.phase3_jepa.mean_cold_id.toFixed(4)} · ${blind.phase3_jepa.mean_cold_latency_ms.toFixed(1)} ms</td>
          <td class="num">${blind.phase2_ledger.recall_at_3.toFixed(3)} / ${blind.phase2_ledger.mrr.toFixed(3)}</td>
          <td class="num">1.00 (48/48) / ${meanKl.toFixed(4)}</td>
          <td class="num">${blind.phase4_multi_soul_qa_gemma4.max_toggle_off_drift.toFixed(1)} / ${blind.phase2_ledger.post_deletion_leaks}</td>
        </tr>`);
      }
      $("platonicBenchTable").innerHTML = pRows.join("");
    }
  }

  // =========================================================================
  // Event Binding
  // =========================================================================
  function bindEvents() {
    syncThemeIcons();
    try {
      if (localStorage.getItem("imprint-rail") === "1" && window.innerWidth > 860) {
        $("studioShell").classList.add("rail-collapsed");
      }
    } catch (_) {}

    $("btnThemeToggle").addEventListener("click", toggleTheme);
    $("btnRailToggle").addEventListener("click", toggleRail);
    $("btnMobileMenu").addEventListener("click", () => setDrawerOpen(true));
    $("railBackdrop").addEventListener("click", () => setDrawerOpen(false));

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closePopovers();
        closeModals();
        setDrawerOpen(false);
      }
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".voice-picker-wrap")) {
        closePopovers();
      }
    });

    // Studio Chat controls
    $("voiceSelect").addEventListener("change", (e) => {
      state.voiceSelector = e.target.value;
      state.streamHistory = { base: [], soul: [] };
      syncChatToolbarForVoice();
    });

    $("segCompareOn").addEventListener("click", () => setCompareMode(true));
    $("segCompareOff").addEventListener("click", () => setCompareMode(false));

    $("btnBlendToggle").addEventListener("click", () => {
      const pop = $("blendPopover");
      const open = pop.hidden;
      closePopovers();
      pop.hidden = !open;
      $("btnBlendToggle").setAttribute("aria-expanded", open ? "true" : "false");
    });

    $("btnBlendReset").addEventListener("click", () => {
      state.blendWeights = {};
      renderBlendList();
    });

    $("btnBlendApply").addEventListener("click", () => {
      const { selector, rankSum, count } = buildBlendSelector();
      if (!count || rankSum > 128) return;
      if (!state.customBlends.includes(selector) && !state.souls.some((s) => s.name === selector)) {
        state.customBlends.push(selector);
      }
      state.voiceSelector = selector;
      state.streamHistory = { base: [], soul: [] };
      rebuildVoiceSelector();
      closePopovers();
      toast(`Active voice set to ${selector}.`, "success");
    });

    $("btnParamsToggle").addEventListener("click", () => {
      const pop = $("paramsPopover");
      const open = pop.hidden;
      closePopovers();
      pop.hidden = !open;
      $("btnParamsToggle").setAttribute("aria-expanded", open ? "true" : "false");
    });

    $("paramSysPrompt").addEventListener("input", (e) => {
      e.target.dataset.dirty = "1";
    });

    $("btnParamsSaveSys").addEventListener("click", async () => {
      const input = $("paramSysPrompt");
      try {
        await api("/api/profile", { method: "PATCH", body: JSON.stringify({ system_prompt: input.value }) });
        delete input.dataset.dirty;
        delete $("sysPrompt").dataset.dirty;
        closePopovers();
        toast("System line saved.", "success");
        await refreshStatus();
      } catch (e) {
        toast(e.message, "error");
      }
    });

    document.querySelectorAll("[data-starter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("chatInput").value = btn.dataset.starter;
        autoSizeComposer();
        sendChat();
      });
    });

    $("chatInput").addEventListener("input", autoSizeComposer);
    $("chatInput").addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        sendChat();
      }
    });
    $("btnSend").addEventListener("click", sendChat);
    $("btnStop").addEventListener("click", () => {
      if (state.activeAbort) state.activeAbort.abort();
    });

    $("btnClearChat").addEventListener("click", async () => {
      state.streamHistory = { base: [], soul: [] };
      try {
        await api("/api/messages", { method: "DELETE" });
      } catch (_) {}
      $("chatStream").querySelectorAll(".exchange").forEach((el) => el.remove());
      updateChatEmptyVisibility();
      toast("Conversation cleared.");
    });

    // Souls Library modals & import
    $("soulsFilter").addEventListener("input", renderSoulsList);
    $("btnRefreshJobs").addEventListener("click", () => loadJobs().catch((e) => toast(e.message, "error")));

    $("btnOpenCompile").addEventListener("click", () => {
      $("compileModal").hidden = false;
      $("cmpName").focus();
    });
    $("btnCloseCompile").addEventListener("click", closeModals);
    $("btnCancelCompileModal").addEventListener("click", closeModals);
    $("compileModal").addEventListener("click", (e) => {
      if (e.target === $("compileModal")) closeModals();
    });
    $("importModal").addEventListener("click", (e) => {
      if (e.target === $("importModal")) closeModals();
    });

    $("btnCmpLoadFile").addEventListener("click", () => $("cmpFileInput").click());
    $("cmpFileInput").addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const text = await file.text();
      $("cmpExamples").value = text;
      if (!$("cmpName").value.trim()) {
        $("cmpName").value = sanitizeAlias(file.name.replace(/\.[^.]+$/, ""));
      }
      e.target.value = "";
    });

    $("btnCmpLoadFounder").addEventListener("click", async () => {
      try {
        const data = await api("/api/presets/founder");
        const synth = await api("/api/onboarding/synthesize", {
          method: "POST",
          body: JSON.stringify({
            display_name: data.defaults.display_name,
            decision_style: data.defaults.decision_style,
            formatting_rules: data.defaults.formatting_rules,
            pet_peeves: data.defaults.pet_peeves,
            sample_messages: [],
            include_founder_pack: true,
          }),
        });
        const lines = (synth.pairs || []).map((p) =>
          JSON.stringify({ prompt: p.prompt, response: p.preferred_response })
        );
        $("cmpExamples").value = lines.join("\n");
        if (!$("cmpName").value.trim()) $("cmpName").value = "founder";
        toast(`Loaded ${lines.length} Founder Voice pairs.`, "success");
      } catch (e) {
        toast(e.message, "error");
      }
    });

    $("btnSubmitCompile").addEventListener("click", async () => {
      const name = $("cmpName").value.trim();
      if (!/^[a-z][a-z0-9_-]{0,47}$/.test(name) || name === "base") {
        toast("Alias must be lowercase letters, digits, '-' or '_' (not 'base').", "error");
        return;
      }
      const examples = parseCompileExamples($("cmpExamples").value);
      const teacher = $("cmpTeacher").value.trim();
      if (!examples.length && !teacher) {
        toast("Paste example replies or provide a teacher prompt.", "error");
        return;
      }
      const btn = $("btnSubmitCompile");
      btn.disabled = true;
      btn.textContent = "Queuing…";
      try {
        const job = await api("/v1/compile", {
          method: "POST",
          body: JSON.stringify({
            name,
            examples,
            teacher_prompt: teacher,
            recipe: $("cmpRecipe").value,
            steps: Number($("cmpSteps").value) || 32,
            kl_weight: Number($("cmpKl").value) || 0.3,
            include_card: $("cmpCard").checked,
            replace: $("cmpReplace").checked,
          }),
        });
        closeModals();
        toast(`Compile job queued for "${job.name}".`, "success");
        await loadJobs();
      } catch (e) {
        toast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Compile soul";
      }
    });

    // Import .soul archive
    $("btnOpenImport").addEventListener("click", () => $("soulFileInput").click());
    $("soulFileInput").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      state.pendingImportFile = file;
      $("importFileInfo").textContent = `${file.name} (${formatBytes(file.size)})`;
      $("importName").value = sanitizeAlias(file.name);
      $("importReplace").checked = false;
      $("importModal").hidden = false;
      $("importName").focus();
      e.target.value = "";
    });
    $("btnCloseImport").addEventListener("click", closeModals);
    $("btnCancelImport").addEventListener("click", closeModals);

    $("btnConfirmImport").addEventListener("click", async () => {
      const file = state.pendingImportFile;
      if (!file) return;
      const name = $("importName").value.trim();
      if (!/^[a-z][a-z0-9_-]{0,47}$/.test(name) || name === "base") {
        toast("Alias must be lowercase letters, digits, '-' or '_' (not 'base').", "error");
        return;
      }
      const btn = $("btnConfirmImport");
      btn.disabled = true;
      btn.textContent = "Installing…";
      try {
        const qs = new URLSearchParams({ name, replace: String($("importReplace").checked) });
        const buf = await file.arrayBuffer();
        await api(`/api/souls/install?${qs}`, {
          method: "POST",
          rawBody: true,
          headers: { "Content-Type": "application/octet-stream" },
          body: buf,
        });
        closeModals();
        state.pendingImportFile = null;
        state.selectedSoul = name;
        toast(`Installed "${name}".`, "success");
        await loadSouls();
      } catch (e) {
        toast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Install soul";
      }
    });

    // Train view sub-tabs & actions
    document.querySelectorAll("[data-train-tab]").forEach((btn) => {
      btn.addEventListener("click", () => setTrainTab(btn.dataset.trainTab));
    });
    document.querySelectorAll("[data-corr-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.corrFilter = btn.dataset.corrFilter;
        document.querySelectorAll("[data-corr-filter]").forEach((b) =>
          b.classList.toggle("active", b.dataset.corrFilter === state.corrFilter)
        );
        renderCorrectionsList();
      });
    });

    $("btnAddCorr").addEventListener("click", async () => {
      const prompt = $("corrPrompt").value.trim();
      const preferred = $("corrPref").value.trim();
      const note = $("corrNote").value.trim();
      if (!prompt || !preferred) {
        toast("Enter both a prompt and a preferred reply.", "error");
        return;
      }
      try {
        await api("/api/corrections", {
          method: "POST",
          body: JSON.stringify({ prompt, preferred_response: preferred, note }),
        });
        $("corrPrompt").value = "";
        $("corrPref").value = "";
        $("corrNote").value = "";
        toast("Correction saved.", "success");
        await Promise.all([loadCorrections(), refreshStatus()]);
      } catch (e) {
        toast(e.message, "error");
      }
    });

    $("btnConsolidate").addEventListener("click", async () => {
      const btn = $("btnConsolidate");
      btn.disabled = true;
      btn.textContent = "Consolidating…";
      try {
        const res = await api("/api/consolidate", {
          method: "POST",
          body: JSON.stringify({
            mode: $("consMode").value,
            steps: Number($("consSteps").value),
            kl_weight: Number($("consKl").value),
          }),
        });
        renderLossSvg("sleepLossChart", res.loss_curve);
        toast(
          res.run.promoted
            ? `Promoted: NLL ${res.run.nll_before} to ${res.run.nll_after} (KL ${res.run.kl_drift}).`
            : `Rolled back by eval gate (KL ${res.run.kl_drift}).`,
          res.run.promoted ? "success" : "info"
        );
        await Promise.all([loadCorrections(), refreshStatus()]);
      } catch (e) {
        toast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Consolidate";
      }
    });

    // Voice setup wizard
    $("btnLoadFounderPreset").addEventListener("click", async () => {
      try {
        const data = await api("/api/presets/founder");
        $("obName").value = data.defaults.display_name;
        $("obDecision").value = data.defaults.decision_style;
        $("obFormat").value = data.defaults.formatting_rules;
        $("obPeeves").value = data.defaults.pet_peeves;
        $("obIncludePack").checked = true;
        toast("Loaded Founder Voice preset.", "success");
      } catch (e) {
        toast(e.message, "error");
      }
    });

    $("btnSynthesize").addEventListener("click", async () => {
      const rawSamples = $("obSamples").value.trim();
      const sample_messages = rawSamples ? rawSamples.split(/\n?---\n?/).map((s) => s.trim()).filter(Boolean) : [];
      try {
        const data = await api("/api/onboarding/synthesize", {
          method: "POST",
          body: JSON.stringify({
            display_name: $("obName").value,
            decision_style: $("obDecision").value,
            formatting_rules: $("obFormat").value,
            pet_peeves: $("obPeeves").value,
            sample_messages,
            include_founder_pack: $("obIncludePack").checked,
          }),
        });
        state.synth = data;
        const tooFew = data.pasted_examples < data.min_pasted_examples && !$("obIncludePack").checked;
        $("obPairCount").textContent = `${data.pairs.length} pairs (${data.pasted_examples} pasted)`;
        const warn = $("obOwnWarning");
        warn.textContent = `Paste at least ${data.min_pasted_examples} messages (found ${data.pasted_examples}), or include the Founder pack.`;
        warn.hidden = !tooFew;
        $("btnBakeSoul").disabled = tooFew;
        $("obSynthSummary").textContent = data.summary;
        $("obTraits").innerHTML = data.voice_traits
          .map((t) => `<span class="trait-tag">${escapeHtml(t)}</span>`)
          .join("");
        $("obPairsPreview").innerHTML = data.pairs
          .slice(0, 4)
          .map(
            (p) => `
            <div class="sample-box">
              <strong style="font-size:12.5px;">${escapeHtml(p.prompt)}</strong>
              <div class="sample-body">${escapeHtml(p.preferred_response)}</div>
            </div>`
          )
          .join("");
        setOnboardingStep(2);
      } catch (e) {
        toast(e.message, "error");
      }
    });

    $("btnObBack").addEventListener("click", () => setOnboardingStep(1));
    $("btnObRestart").addEventListener("click", () => setOnboardingStep(1));
    $("btnObTestChat").addEventListener("click", () => {
      state.voiceSelector = "workbench";
      rebuildVoiceSelector();
      switchView("chat");
      $("chatInput").value = "Should we hire two generalists now or wait 4 months for a specialist?";
      autoSizeComposer();
      $("chatInput").focus();
    });

    $("btnBakeSoul").addEventListener("click", async () => {
      if (!state.synth) return;
      const btn = $("btnBakeSoul");
      btn.disabled = true;
      btn.textContent = "Training…";
      try {
        const res = await api("/api/onboarding/imprint", {
          method: "POST",
          body: JSON.stringify({
            display_name: state.synth.display_name,
            summary: state.synth.summary,
            voice_traits: state.synth.voice_traits,
            sample_pairs: state.synth.pairs,
            run_consolidation: true,
            steps: Number($("obSteps").value),
          }),
        });
        const cons = res.consolidation;
        if (cons) {
          const r = cons.run;
          $("obNllDelta").textContent = `${r.nll_before.toFixed(2)} → ${r.nll_after.toFixed(2)}`;
          $("obKlVal").textContent = r.kl_drift.toFixed(3);
          const badge = $("obGateBadge");
          badge.textContent = r.promoted ? "Promoted" : "Rolled back";
          badge.className = `status-pill ${r.promoted ? "success" : "warning"}`;
          const loraMb = state.status ? (state.status.lora_bytes_bf16 / 1048576).toFixed(2) : "0.94";
          $("obArtifactSize").textContent = `${cons.soul_bytes} B z · ${loraMb} MiB`;
          renderLossSvg("obLossChart", cons.loss_curve);
        }
        setOnboardingStep(3);
        toast("Adapter training complete.", "success");
        await Promise.all([refreshStatus(), loadCorrections()]);
      } catch (e) {
        toast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Train adapter";
      }
    });

    // Fact Ledger
    $("factSearch").addEventListener("input", renderFactsTable);
    $("factCatFilter").addEventListener("change", renderFactsTable);
    $("btnAddFact").addEventListener("click", async () => {
      const title = $("factTitle").value.trim();
      const content = $("factContent").value.trim();
      if (!title || !content) {
        toast("Enter both a title and an exact fact.", "error");
        return;
      }
      try {
        await api("/api/facts", {
          method: "POST",
          body: JSON.stringify({
            category: $("factCat").value,
            title,
            content,
          }),
        });
        $("factTitle").value = "";
        $("factContent").value = "";
        toast("Fact added.", "success");
        await Promise.all([loadFacts(), refreshStatus()]);
      } catch (e) {
        toast(e.message, "error");
      }
    });

    // Lab actions
    $("sysPrompt").addEventListener("input", (e) => {
      e.target.dataset.dirty = "1";
    });
    $("btnSaveSys").addEventListener("click", async () => {
      const input = $("sysPrompt");
      try {
        await api("/api/profile", { method: "PATCH", body: JSON.stringify({ system_prompt: input.value }) });
        delete input.dataset.dirty;
        delete $("paramSysPrompt").dataset.dirty;
        toast("System line saved.", "success");
        await refreshStatus();
      } catch (e) {
        toast(e.message, "error");
      }
    });

    $("chkRouterBias").addEventListener("change", async (e) => {
      try {
        await api("/api/router-bias", {
          method: "POST",
          body: JSON.stringify({ enabled: e.target.checked }),
        });
        toast(`MoE router bias ${e.target.checked ? "enabled" : "disabled"}.`);
        await refreshStatus();
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btnExportSoul").addEventListener("click", async () => {
      try {
        const payload = await api("/api/export/soul");
        const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "imprint-workbench-backup.json";
        a.click();
      } catch (e) {
        toast(e.message, "error");
      }
    });

    $("btnPort").addEventListener("click", async () => {
      const btn = $("btnPort");
      const pre = $("portOutput");
      btn.disabled = true;
      btn.textContent = "Switching…";
      try {
        const res = await api("/api/port", {
          method: "POST",
          body: JSON.stringify({
            target_model_id: $("portTarget").value,
            steps: Number($("portSteps").value),
          }),
        });
        pre.hidden = false;
        pre.textContent = JSON.stringify(res, null, 2);
        const short = shortModelName(res.target_model_id);
        toast(
          res.method === "hub"
            ? `Switched to ${short} via 0-step hub.`
            : `Switched to ${short} (alignment steps: ${res.steps}, promoted: ${res.promoted}).`,
          "success"
        );
        await Promise.all([refreshStatus(), loadSouls()]);
      } catch (e) {
        toast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Switch model";
      }
    });

    $("btnColdStart").addEventListener("click", async () => {
      const btn = $("btnColdStart");
      const pre = $("coldOutput");
      const messages = $("coldMessages")
        .value.split(/\n\s*-{3,}\s*\n/)
        .map((m) => m.trim())
        .filter(Boolean)
        .slice(0, 4);
      if (!messages.length) {
        toast("Paste at least one message.", "error");
        return;
      }
      btn.disabled = true;
      btn.textContent = "Predicting…";
      try {
        const res = await api("/api/cold-start", { method: "POST", body: JSON.stringify({ messages }) });
        pre.hidden = false;
        pre.textContent = JSON.stringify(res, null, 2);
        toast(
          res.applied_to_model
            ? `Predicted hub vector in ${res.latency_ms} ms and applied.`
            : `Saved hub vector: ${res.note}`,
          res.applied_to_model ? "success" : "info"
        );
        await refreshStatus();
      } catch (e) {
        toast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Predict hub vector";
      }
    });
  }

  function boot(hooks = {}) {
    bindEvents();
    const loadMsgFn = hooks.loadMessages || loadMessages;
    Promise.all([
      refreshStatus(),
      loadMsgFn(),
      loadSouls(),
      loadJobs(),
      loadFacts(),
      loadCorrections(),
    ]).catch((e) => toast(`Startup error: ${e.message}`, "error"));
  }

  window.ImprintStudio = {
    boot,
    loadMessages,
    loadSouls,
    loadJobs,
    switchView,
  };
})();
