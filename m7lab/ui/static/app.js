"use strict";

const $ = (s) => document.querySelector(s);
const state = {
  status: null,
  source: localStorage.getItem("m7.source") || "raw",
  last: {},            // step id -> {key, state, code, elapsed, source, started}
  since: 0,
  view: null,          // key of the run whose output the console shows
  polling: false,
  openStages: new Set(),
  lastNewest: undefined,
};

/* ------------------------------------------------ helpers */
async function api(path, body) {
  const opt = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opt);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
  return data;
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const t = document.createElement("textarea");
    t.value = text; document.body.append(t); t.select(); document.execCommand("copy"); t.remove();
  }
  if (btn) {
    const old = btn.textContent;
    btn.textContent = "Kopyalandı";
    setTimeout(() => (btn.textContent = old), 1200);
  }
}

const fmtSec = (s) => `${s.toFixed(1).replace(".", ",")} s`;
const fmtSize = (b) => (b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`);
const srcName = (s) => (s === "raw" ? "CR2" : "JPEG");

/* ------------------------------------------------ status + facts */
function renderFacts(st) {
  const f = st.frame || {};
  $("#f-frame").textContent = f.name || "bulunamadı";
  $("#f-time").textContent = f.time ? f.time.replace(/^(\d{4}):(\d{2}):(\d{2})/, "$3.$2.$1") : "EXIF okunamadı";
  const optics = [f.focal && `${f.focal} mm`, f.fnumber && `f/${f.fnumber}`, f.iso && `ISO ${f.iso}`, f.exposure && `${f.exposure} s`].filter(Boolean);
  $("#f-optics").textContent = optics.length ? optics.join(", ") : "bilinmiyor";
  $("#f-data").textContent = `${st.counts.raw} CR2, ${st.counts.jpg} JPEG`;
  $("#f-python").textContent = `${st.python}${st.in_venv ? ", .venv" : ", sanal ortam dışı"}`;
  $("#f-python").classList.toggle("warn", !st.in_venv);
  const a = st.astap;
  const dd = $("#f-astap");
  if (a.exe) {
    dd.textContent = a.databases.length ? `kurulu, veritabanı ${a.databases.join(" ve ")}` : "kurulu, veritabanı yok";
    dd.title = a.exe;
    dd.classList.toggle("warn", !a.databases.length);
  } else {
    dd.textContent = "kurulu değil";
    dd.title = "Kurulum için sol üstteki Nasıl kullanılır panelini açın.";
    dd.classList.add("warn");
  }
}

function renderSteps() {
  const st = state.status;
  const list = $("#step-list");
  list.replaceChildren();
  for (const s of st.steps) {
    const li = document.createElement("li");
    li.className = "step" + (s.ready ? "" : " is-locked");
    li.dataset.id = s.id;
    const cmd = s.command[state.source];
    li.innerHTML = `
      <span class="step-no" aria-hidden="true">${s.stage}</span>
      <span class="step-title"></span>
      <button class="btn step-run"></button>
      <span class="step-about"></span>
      <div class="step-cmd"><code></code><button class="btn btn-quiet btn-small">Kopyala</button></div>
      <span class="step-last"></span>`;
    li.querySelector(".step-title").textContent = s.title;
    li.querySelector(".step-about").textContent =
      s.ready ? s.about : `${s.about} Kodu Aşama ${s.stage}'de eklenecek.`;
    li.querySelector(".step-cmd code").textContent = cmd;
    li.querySelector(".step-cmd .btn").addEventListener("click", (e) => copyText(cmd, e.currentTarget));
    const run = li.querySelector(".step-run");
    run.textContent = s.ready ? "Çalıştır" : `Aşama ${s.stage}`;
    run.disabled = !s.ready;
    run.setAttribute("aria-label", `${s.title} adımını çalıştır`);
    run.addEventListener("click", () => runStep(s.id));
    paintLast(li, s.id);
    list.append(li);
  }
  syncRunning();
}

function paintLast(li, id) {
  const el = li.querySelector(".step-last");
  const l = state.last[id];
  el.className = "step-last";
  el.replaceChildren();
  if (!l) return;
  const src = state.status.steps.find((s) => s.id === id).source ? `${srcName(l.source)}, ` : "";
  const text = document.createElement("span");
  if (l.state === "running") text.textContent = "Çalışıyor…";
  else if (l.state === "done") { text.textContent = `Tamamlandı (${src}${fmtSec(l.elapsed)})`; el.classList.add("ok"); }
  else if (l.state === "stopped") { text.textContent = "Durduruldu"; el.classList.add("bad"); }
  else { text.textContent = `Hata, çıkış kodu ${l.code} (${src}${fmtSec(l.elapsed)})`; el.classList.add("bad"); }
  el.append(text);
  if (l.key) {
    const b = document.createElement("button");
    b.className = "show-log";
    const shown = state.view === l.key;
    b.textContent = shown ? "konsolda" : "Çıktıyı göster";
    b.disabled = shown;
    b.addEventListener("click", () => showRun(l.key));
    el.append(b);
  }
}

function paintAllLast() {
  document.querySelectorAll(".step").forEach((li) => paintLast(li, li.dataset.id));
}

/* show the stored output of an earlier run (kept by the server while it runs) */
async function showRun(key) {
  try {
    const job = await api(`/api/job?key=${encodeURIComponent(key)}&since=0`);
    state.view = key;
    $("#log").textContent = "";
    onJob(job);
    $("#log").scrollTop = 0;
    paintAllLast();
    $("#log").closest("section")?.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    showConsoleError(e.message);
  }
}

function syncRunning() {
  const running = Object.values(state.last).some((l) => l.state === "running");
  document.querySelectorAll(".step").forEach((li) => {
    const s = state.status.steps.find((x) => x.id === li.dataset.id);
    li.querySelector(".step-run").disabled = !s.ready || running;
    li.classList.toggle("is-active", state.last[s.id]?.state === "running");
  });
}

async function loadStatus() {
  state.status = await api("/api/status");
  renderFacts(state.status);
  renderSteps();
}

/* ------------------------------------------------ running a step */
async function runStep(id) {
  try {
    const job = await api("/api/run", { step: id, source: state.source });
    $("#log").textContent = "";
    state.since = 0;
    state.view = job.key;
    onJob(job);
    paintAllLast();
    poll();
  } catch (e) {
    showConsoleError(e.message);
  }
}

function showConsoleError(msg) {
  const st = $("#console-state");
  st.textContent = msg;
  st.className = "state bad";
}

function onJob(job) {
  if (!job || job.state === "idle") return;
  const prev = state.last[job.step];
  if (!prev || prev.key === job.key || (job.started ?? 0) >= (prev.started ?? 0))
    state.last[job.step] = { key: job.key, state: job.state, code: job.code, elapsed: job.elapsed,
                             source: job.source, started: job.started };
  if (job.state === "running") state.since = job.total;
  if (state.view === null) state.view = job.key;
  if (job.key !== state.view) {             // a run in the background while another output is shown
    const li = document.querySelector(`.step[data-id="${job.step}"]`);
    if (li) paintLast(li, job.step);
    syncRunning();
    return;
  }
  $("#console-cmd").textContent = job.command;
  const log = $("#log");
  if (job.lines.length) {
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    log.append(document.createTextNode(job.lines.join("\n") + "\n"));
    if (atBottom) log.scrollTop = log.scrollHeight;
  }
  const st = $("#console-state");
  const labels = { running: `Çalışıyor, ${fmtSec(job.elapsed)}`, done: `Tamamlandı, ${fmtSec(job.elapsed)}`,
                   failed: `Hata, çıkış kodu ${job.code}`, stopped: "Durduruldu" };
  st.textContent = labels[job.state] || job.state;
  st.className = "state" + (job.state === "done" ? " ok" : job.state === "running" ? "" : " bad");
  $("#stop").hidden = job.state !== "running";
  $("#copy-log").disabled = false;
  const li = document.querySelector(`.step[data-id="${job.step}"]`);
  if (li) paintLast(li, job.step);
  syncRunning();
}

async function poll() {
  if (state.polling) return;
  state.polling = true;
  try {
    for (;;) {
      const job = await api(`/api/job?since=${state.since}`);
      onJob(job);
      if (job.state !== "running") break;
      await new Promise((r) => setTimeout(r, 600));
    }
    await Promise.all([loadResults(), loadStatus()]);
  } catch (e) {
    showConsoleError(`Sunucuya ulaşılamıyor: ${e.message}`);
  } finally {
    state.polling = false;
  }
}

/* ------------------------------------------------ results */
async function loadResults() {
  const files = await api("/api/results");
  const root = $("#gallery");
  root.replaceChildren(); $("#files").replaceChildren();
  const byStage = new Map();
  for (const f of files) {
    const e = explainFor(f.path);
    if (!byStage.has(e.stage)) byStage.set(e.stage, []);
    byStage.get(e.stage).push({ f, e });
  }
  // newest output decides which stage opens by itself; user toggles are remembered
  const newest = files.length ? explainFor(files[0].path).stage : null;
  if (newest !== state.lastNewest) { state.openStages = new Set([newest]); state.lastNewest = newest; }
  for (const st of STAGES) {
    const items = byStage.get(st.n);
    if (!items) continue;
    items.sort((a, b) => a.f.path.localeCompare(b.f.path));
    const sec = document.createElement("details");
    sec.className = "rstage";
    sec.open = state.openStages.has(st.n);
    sec.addEventListener("toggle", () => { sec.open ? state.openStages.add(st.n) : state.openStages.delete(st.n); });
    sec.innerHTML = `<summary><span class="rstage-no"></span><span class="rstage-t"></span><span class="rstage-c"></span></summary><p class="rstage-lead"></p>`;
    sec.querySelector(".rstage-c").textContent = `${items.length} çıktı${st.n === newest ? ", en yeni" : ""}`;
    sec.querySelector(".rstage-no").textContent = st.n;
    sec.querySelector(".rstage-t").textContent = st.title;
    sec.querySelector(".rstage-lead").textContent = st.lead;
    for (const { f, e } of items) {
      const href = `/results/${f.path.split("/").map(encodeURIComponent).join("/")}?v=${Math.round(f.mtime)}`;
      const card = document.createElement("article");
      card.className = "rcard";
      const img = /\.(png|jpg)$/i.test(f.path);
      card.innerHTML = `${img ? '<a class="rthumb" target="_blank" rel="noopener"><img loading="lazy" alt=""></a>' : ""}
        <div class="rtext"><h4><span class="rtitle"></span> <span class="rsrc"></span></h4>
        <dl></dl><a class="rfile" target="_blank" rel="noopener"></a></div>`;
      if (img) { card.querySelector(".rthumb").href = href; card.querySelector("img").src = href; }
      card.querySelector(".rtitle").textContent = e.title;
      card.querySelector(".rsrc").textContent = sourceOf(f.path);
      const dl = card.querySelector("dl");
      for (const [k, v] of [["Bu nedir", e.what], ["Ne görmeyi bekleriz", e.expect], ["Ne anlama gelir", e.meaning]]) {
        if (!v) continue;
        const dt = document.createElement("dt"); dt.textContent = k;
        const dd = document.createElement("dd"); dd.textContent = v;
        dl.append(dt, dd);
      }
      const a = card.querySelector(".rfile");
      a.href = href; a.textContent = `${f.path} (${fmtSize(f.size)})`;
      sec.append(card);
    }
    root.append(sec);
  }
  $("#results-empty").hidden = files.length > 0;
}

/* ------------------------------------------------ how-to drawer */
function setupHowto() {
  const panel = $("#howto"), scrim = $("#scrim"), openBtn = $("#howto-open");
  panel.querySelectorAll("pre.cmd").forEach((pre) => {
    const b = document.createElement("button");
    b.className = "btn btn-quiet btn-small";
    b.textContent = "Kopyala";
    b.addEventListener("click", () => copyText(pre.querySelector("code").textContent, b));
    pre.append(b);
  });
  const open = () => {
    panel.hidden = false; scrim.hidden = false;
    requestAnimationFrame(() => panel.classList.add("is-open"));
    openBtn.setAttribute("aria-expanded", "true");
    $("#howto-close").focus();
  };
  const close = () => {
    panel.classList.remove("is-open"); scrim.hidden = true;
    openBtn.setAttribute("aria-expanded", "false");
    const done = () => { panel.hidden = true; };
    matchMedia("(prefers-reduced-motion: reduce)").matches ? done() : setTimeout(done, 190);
    openBtn.focus();
  };
  openBtn.addEventListener("click", open);
  $("#howto-close").addEventListener("click", close);
  scrim.addEventListener("click", close);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !panel.hidden) close(); });
}

/* ------------------------------------------------ init */
function init() {
  const night = $("#night");
  night.checked = localStorage.getItem("m7.night") === "1";
  document.documentElement.classList.toggle("is-night", night.checked);
  night.addEventListener("change", () => {
    document.documentElement.classList.toggle("is-night", night.checked);
    localStorage.setItem("m7.night", night.checked ? "1" : "0");
  });

  document.querySelectorAll('input[name="source"]').forEach((r) => {
    r.checked = r.value === state.source;
    r.addEventListener("change", () => {
      state.source = r.value;
      localStorage.setItem("m7.source", r.value);
      renderSteps();
    });
  });

  $("#plate-img").addEventListener("error", (e) => { e.currentTarget.closest(".plate").classList.add("is-empty"); });
  $("#stop").addEventListener("click", () => api("/api/stop", {}).catch((e) => showConsoleError(e.message)));
  $("#copy-log").addEventListener("click", (e) => {
    const text = `${$("#console-cmd").textContent}\n${$("#console-state").textContent}\n\n${$("#log").textContent}`;
    copyText(text, e.currentTarget);
  });

  setupHowto();
  loadStatus()
    .then(() => api("/api/jobs").then((jobs) => {
      // restore every step's last status; the console shows the newest run
      jobs.sort((a, b) => a.started - b.started).forEach((j) => onJob({ ...j, lines: [] }));
      state.view = null;
      paintAllLast();
    }))
    .then(() => Promise.all([loadResults(), api("/api/job?since=0").then((j) => {
      if (j.state === "idle") return;
      state.view = j.key; $("#log").textContent = ""; state.since = 0; onJob(j); paintAllLast();
      if (j.state === "running") poll();
    })]))
    .catch((e) => showConsoleError(`Sunucuya ulaşılamıyor: ${e.message}`));
}

init();
