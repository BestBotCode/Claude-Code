/* ── BestAIProduction – Frontend ─────────────────────────────────────────── */

const GALLERY_TITLES = { image: "Generated Images", video: "Generated Videos", audio: "Generated Audio" };
const PLACEHOLDERS   = {
  image: "Describe the image you want to create… e.g. \"A cinematic shot of a lone astronaut on Mars at sunset, hyper-realistic, 8K\"",
  video: "Describe the video you want to create… e.g. \"A drone shot flying over a misty mountain range at dawn, cinematic\"",
  audio: "Describe the audio you want to create… e.g. \"Upbeat lo-fi hip hop with warm piano and chill beats, 90 BPM\"",
};

// ── API layer ─────────────────────────────────────────────────────────────────
const API = {
  generate: (type, body) => post(`/api/generate/${type}`, body),
  status:   id           => get(`/api/status/${id}`),
  jobs:     ()           => get("/api/jobs"),
  models:   ()           => get("/api/models"),
  clear:    ()           => del("/api/jobs"),
};
const get  = url  => fetch(url).then(r => r.json());
const post = (url, body) => fetch(url, { method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body) }).then(r => r.json());
const del  = url  => fetch(url, { method:"DELETE" }).then(r => r.json());

// ── State ─────────────────────────────────────────────────────────────────────
let activeTab  = "image";
let generating = false;
let modelMeta  = { image:{}, video:{}, audio:{} };
const pollers  = new Map();

// ── Boot ──────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", async () => {
  modelMeta = await API.models().catch(() => modelMeta);
  populateModelSelects();
  setupNav();
  setupForm();
  setupNegPromptToggle();
  setupRangeLabels();
  setupClearBtn();
  setupLightbox();
  setupPanelCollapse();
  await loadHistory();
});

// ── Navigation ────────────────────────────────────────────────────────────────
function setupNav() {
  document.querySelectorAll(".nav-tab").forEach(tab => {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
  });
}

function switchTab(tab) {
  activeTab = tab;

  // Nav active state
  document.querySelectorAll(".nav-tab").forEach(t => t.classList.toggle("active", t.dataset.tab === tab));

  // Sidebar panels
  document.querySelectorAll(".tab-settings").forEach(p => {
    p.style.display = p.dataset.tab === tab ? "" : "none";
  });

  // Galleries
  document.querySelectorAll(".gallery-grid").forEach(g => {
    g.style.display = g.id === `gallery-${tab}` ? "" : "none";
  });

  // Gallery title
  document.getElementById("gallery-title").textContent = GALLERY_TITLES[tab];

  // Placeholder
  document.getElementById("prompt").placeholder = PLACEHOLDERS[tab];

  // Show/hide negative prompt (image only)
  document.getElementById("neg-prompt-block").style.display = tab === "image" ? "" : "none";
}

// ── Model selects ─────────────────────────────────────────────────────────────
function populateModelSelects() {
  for (const type of ["image","video","audio"]) {
    const sel = document.getElementById(`model-${type}`);
    if (!sel) continue;
    Object.entries(modelMeta[type] || {}).forEach(([key, info]) => {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = info.label;
      sel.appendChild(opt);
    });
    sel.addEventListener("change", () => updateModelCard(type));
    updateModelCard(type);
  }
}

function updateModelCard(type) {
  const sel  = document.getElementById(`model-${type}`);
  const card = document.getElementById(`model-desc-${type}`);
  if (!sel || !card) return;
  const info = (modelMeta[type] || {})[sel.value];
  card.textContent = info?.description ?? "";
}

// ── Form ──────────────────────────────────────────────────────────────────────
function setupForm() {
  document.getElementById("generate-btn").addEventListener("click", handleGenerate);
  document.getElementById("prompt").addEventListener("keydown", e => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) handleGenerate();
  });
}

async function handleGenerate() {
  const prompt = document.getElementById("prompt").value.trim();
  if (!prompt)   { toast("Please enter a prompt.", "error"); return; }
  if (generating) return;

  setGenerating(true);

  try {
    const payload      = buildPayload(activeTab, prompt);
    const { job_id }   = await API.generate(activeTab, payload);
    if (!job_id) throw new Error("Server did not return a job_id.");

    const card = insertPendingCard(job_id, prompt, activeTab, payload.model);
    pollJob(job_id, card, activeTab);
  } catch (err) {
    toast(`Error: ${err.message}`, "error");
    setGenerating(false);
  }
}

function val(id)  { return document.getElementById(id)?.value ?? ""; }
function num(id)  { return Number(document.getElementById(id)?.value ?? 0); }

function buildPayload(type, prompt) {
  if (type === "image") return {
    prompt,
    negative_prompt: val("negative_prompt"),
    model:           val("model-image"),
    steps:           num("img-steps"),
    guidance_scale:  num("img-guidance"),
    width:           num("img-width"),
    height:          num("img-height"),
    seed:            num("img-seed"),
  };
  if (type === "video") return {
    prompt,
    model:          val("model-video"),
    num_frames:     num("vid-frames"),
    steps:          num("vid-steps"),
    guidance_scale: num("vid-guidance"),
    seed:           num("vid-seed"),
  };
  // audio
  return {
    prompt,
    model:    val("model-audio"),
    duration: num("aud-duration"),
    seed:     num("aud-seed"),
  };
}

// ── Pending card ──────────────────────────────────────────────────────────────
function insertPendingCard(jobId, prompt, type, modelKey) {
  const grid = document.getElementById(`gallery-${type}`);
  grid.querySelector(".empty-state")?.remove();

  const thumbClass = type === "video" ? "video-thumb" : type === "audio" ? "audio-thumb" : "";
  const card = document.createElement("div");
  card.className = "media-card pending-card";
  card.id = `card-${jobId}`;
  card.innerHTML = `
    <div class="media-card-thumb ${thumbClass}">
      <div class="skeleton-shimmer"></div>
      <div class="pending-status">
        <span class="pending-text">Generating…</span>
        <div class="mini-progress"><div class="mini-progress-fill" style="width:0%"></div></div>
      </div>
    </div>
    <div class="media-card-info">
      <span class="media-card-prompt">${esc(prompt)}</span>
      <span class="media-card-model">${esc(modelKey)}</span>
    </div>`;
  grid.prepend(card);
  return card;
}

// ── Polling ───────────────────────────────────────────────────────────────────
function pollJob(jobId, card, type) {
  let ticks = 0;
  const id = setInterval(async () => {
    ticks++;
    try {
      const job = await API.status(jobId);
      const fill = card.querySelector(".mini-progress-fill");
      if (fill) fill.style.width = `${job.progress ?? 0}%`;
      updateMainProgress(job.progress ?? 0);

      if (job.status === "completed") {
        clearInterval(id); pollers.delete(jobId);
        await finaliseCard(card, job, type);
        setGenerating(false);
        toast("✓ Generation complete!", "success");
      } else if (job.status === "failed") {
        clearInterval(id); pollers.delete(jobId);
        card.remove();
        setGenerating(false);
        toast(`Failed: ${job.error}`, "error");
      }
    } catch { if (ticks > 600) { clearInterval(id); pollers.delete(jobId); setGenerating(false); } }
  }, 1500);
  pollers.set(jobId, id);
}

async function finaliseCard(card, job, type) {
  const thumb = card.querySelector(".media-card-thumb");
  thumb.querySelector(".skeleton-shimmer")?.remove();
  thumb.querySelector(".pending-status")?.remove();

  if (type === "image") {
    const img = Object.assign(document.createElement("img"), { src: job.result, alt: "", loading: "lazy" });
    thumb.appendChild(img);
    thumb.appendChild(makeOverlay(job.result, "image"));
  } else if (type === "video") {
    const vid = Object.assign(document.createElement("video"), { src: job.result, loop: true, muted: true, autoplay: true, playsInline: true });
    thumb.appendChild(vid);
    thumb.appendChild(makeOverlay(job.result, "video"));
  } else {
    thumb.innerHTML = `<div class="audio-player"><audio controls src="${job.result}"></audio></div>`;
  }

  card.classList.remove("pending-card");
}

function makeOverlay(src, type) {
  const div   = document.createElement("div");
  div.className = "media-overlay";

  const expand = document.createElement("button");
  expand.className = "btn-overlay";
  expand.title = "Fullscreen";
  expand.textContent = type === "video" ? "▶" : "⛶";
  expand.onclick = () => openLightbox(src, type);

  const dl = Object.assign(document.createElement("a"), { href: src, download: "", title: "Download" });
  dl.className = "btn-overlay";
  dl.textContent = "↓";

  div.append(expand, dl);
  return div;
}

// ── Progress bar ──────────────────────────────────────────────────────────────
function updateMainProgress(pct) {
  const fill = document.querySelector(".progress-bar-fill");
  const lbl  = document.querySelector(".progress-label");
  if (fill) fill.style.width = `${pct}%`;
  if (lbl)  lbl.textContent  = `${pct}%`;
}

function setGenerating(v) {
  generating = v;
  const btn = document.getElementById("generate-btn");
  btn.disabled = v;
  btn.classList.toggle("loading", v);
  document.querySelector(".progress-wrap").classList.toggle("visible", v);
  if (!v) updateMainProgress(0);
}

// ── Negative prompt ───────────────────────────────────────────────────────────
function setupNegPromptToggle() {
  document.getElementById("neg-prompt-toggle")?.addEventListener("click", () => {
    const wrap = document.getElementById("neg-prompt-wrap");
    wrap.classList.toggle("open");
    document.getElementById("neg-prompt-toggle").textContent =
      wrap.classList.contains("open") ? "▲ Negative prompt" : "▼ Negative prompt";
  });
}

// ── Range labels ──────────────────────────────────────────────────────────────
function setupRangeLabels() {
  document.querySelectorAll("input[type=range]").forEach(r => {
    const lbl = document.getElementById(`${r.id}-val`);
    if (lbl) {
      lbl.textContent = r.value;
      r.addEventListener("input", () => { lbl.textContent = r.value; });
    }
  });
}

// ── Clear ─────────────────────────────────────────────────────────────────────
function setupClearBtn() {
  document.getElementById("clear-btn")?.addEventListener("click", async () => {
    await API.clear();
    pollers.forEach(id => clearInterval(id)); pollers.clear();
    setGenerating(false);
    for (const t of ["image","video","audio"]) {
      const g = document.getElementById(`gallery-${t}`);
      if (g) g.innerHTML = emptyHTML(t);
    }
    toast("History cleared.");
  });
}

// ── Panel collapse ────────────────────────────────────────────────────────────
function setupPanelCollapse() {
  document.querySelectorAll(".panel-header").forEach(h => {
    h.addEventListener("click", () => h.closest(".panel")?.classList.toggle("collapsed"));
  });
}

// ── Lightbox ──────────────────────────────────────────────────────────────────
function setupLightbox() {
  const lb = document.getElementById("lightbox");
  document.getElementById("lightbox-close")?.addEventListener("click", () => lb.classList.remove("open"));
  lb?.addEventListener("click", e => { if (e.target === lb) lb.classList.remove("open"); });
}

function openLightbox(src, type) {
  const content = document.getElementById("lightbox-content");
  content.innerHTML = type === "video"
    ? `<video src="${src}" controls autoplay loop></video>`
    : `<img src="${src}" alt="">`;
  document.getElementById("lightbox").classList.add("open");
}

// ── History restore ───────────────────────────────────────────────────────────
async function loadHistory() {
  const jobs = await API.jobs().catch(() => []);
  for (const job of jobs.filter(j => j.status === "completed")) {
    const grid = document.getElementById(`gallery-${job.type}`);
    if (!grid) continue;
    grid.querySelector(".empty-state")?.remove();

    const thumbClass = job.type === "video" ? "video-thumb" : job.type === "audio" ? "audio-thumb" : "";
    const card = document.createElement("div");
    card.className = "media-card";
    card.id = `card-${job.id}`;
    card.innerHTML = `
      <div class="media-card-thumb ${thumbClass}"></div>
      <div class="media-card-info">
        <span class="media-card-prompt">${esc(job.type)}</span>
        <span class="media-card-model">${esc(job.type)}</span>
      </div>`;
    grid.appendChild(card);
    await finaliseCard(card, job, job.type);
  }
}

// ── Toast ─────────────────────────────────────────────────────────────────────
function toast(msg, type = "info") {
  const c = document.getElementById("toast-container");
  const t = Object.assign(document.createElement("div"), { className: `toast ${type}`, textContent: msg });
  c.appendChild(t);
  setTimeout(() => t.remove(), 4000);
}

// ── Helpers ───────────────────────────────────────────────────────────────────
const esc = s => String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");

function emptyHTML(type) {
  const icons = { image:"🖼️", video:"🎬", audio:"🎵" };
  const subs  = { image:"Describe any scene, style, or concept", video:"Describe motion, setting, and camera style", audio:"Describe the genre, mood, instruments, and tempo" };
  return `<div class="empty-state"><div class="empty-icon">${icons[type]}</div><div class="empty-title">Nothing generated yet</div><div class="empty-sub">${subs[type]}</div></div>`;
}
