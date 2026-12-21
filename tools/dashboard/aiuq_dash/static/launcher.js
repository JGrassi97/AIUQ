/* AIUQ Launcher — create AIUQ experiments and start/stop their runs on the Autosubmit host.
   Every write goes through POST /api/launcher/* with the X-AIUQ-Launcher header and an explicit confirmation. */
"use strict";

// command output may carry terminal colour codes (ESC[33m, or just "[33;20m" once the ESC byte was dropped)
const noAnsi = (x) => String(x).replace(/\x1b?\[[0-9;]+m/g, "");

function launcherViewFromUrl() {
  const v = new URLSearchParams(location.search).get("view");
  return ["new", "runs", "delete", "activity"].includes(v) ? v : "new";
}
const lnDefaults = () => ({
  branch: "main", model: null, checkpoint: null, ics: "era5", run_type: "hindcast", forcing: "ESA-CCI-v3.0",
  members: 10, dates: ["19890101"], chunk_size: 30, chunk_unit: "day", num_chunks: 1,
  out_vars: ["t", "z"], out_levs: [1000, 850, 500], out_res: "1", out_freq: "daily", description: "",
  output_store: null,
  out_compression: null,          // null: the default for the initial conditions (mixed for ecmwf-an, else lossless)
  out_compression_opts: {},       // keepbits, chunks, complevel, custom: {variable: {step, offset} | {keepbits} | {mode}}
});
const lnRegDefaults = () => ({ from: "1989-01-01", to: "1989-12-31", every: 10 });
const L = {
  view: launcherViewFromUrl(),   // which of the four views is shown: new | runs | delete | activity
  q: "", state: "all",           // filters of the experiment lists: text, and one state (or all)
  built: false, opts: null, branches: [], preview: null, issues: [], task: null, poll: null, taskHidden: false,
  tpl: null,                     // experiment the form was filled from, if any
  spy: 1,                        // step of the form in view (highlighted in the summary)
  pk: { q: "", i: 0 },           // "copy an experiment" picker: search text and highlighted row
  dateMode: "single", reg: lnRegDefaults(), listText: "",
  cfg: lnDefaults(),
};
const ICS_LABEL = { era5: ["ERA5", "Google Cloud · from 1940"], eerie: ["EERIE", "MARS · ECMWF Web API"],
  "ecmwf-an": ["ECMWF analysis", "Open Data · latest cycle"], "ec-earth3": ["EC-Earth3", "CMIP6 · ESGF · 1850-2100"],
  "eerie-fesom": ["EERIE coupled", "IFS-FESOM2-SR · DKRZ · 1970-2099"] };
// Climate-simulation states: an AMIP run would force them with observed SST (another climate).
const HINDCAST_ONLY_ICS = new Set(["eerie-fesom"]);
const SUP = { ok: ["ok", "supported"], wip: ["wip", "work in progress"], no: ["no", "not supported"] };
const PRODUCER = { ecmwf: "ECMWF", microsoft: "Microsoft", google: "Google", "google-deepmind": "Google DeepMind", nvidia: "NVIDIA" };
const STEP_NAMES = ["Start from", "Model", "Initial conditions", "Ensemble & dates", "Outputs"];
const LI = {
  play: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5v14l11-7z"/></svg>',
  stop: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>',
  copy: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>',
  ext: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 16l8-8M9 8h7v7"/></svg>',
  blank: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></svg>',
  check: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  cross: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  bang: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v9M12 18v.5"/></svg>',
  trash: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/></svg>',
  plus: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg>',
  reset: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 11a8 8 0 1 1 2.3 5.7M4 4v7h7"/></svg>',
  search: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>',
};
const icsName = (ic) => (ICS_LABEL[ic] || [ic || "?"])[0];
const lnWhat = (c) => `${esc(MODEL_NAMES[c.model] || c.model || "?")} · ${esc(icsName(c.ics))}`;
function fmtEst(sec) {   // an estimate: no seconds once it is minutes
  if (sec == null || !isFinite(sec)) return "—";
  if (sec < 90) return `${Math.max(1, Math.round(sec))} s`;
  if (sec < 3600) return `${Math.round(sec / 60)} min`;
  if (sec < 172800) { const h = Math.floor(sec / 3600), m = Math.round((sec % 3600) / 60); return m ? `${h} h ${m} min` : `${h} h`; }
  return `${Math.floor(sec / 86400)} d ${Math.round((sec % 86400) / 3600)} h`;
}

async function lapi(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-AIUQ-Launcher": "1" }, body: JSON.stringify(body ?? {}) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || `${r.status}`);
  return d;
}

// ------------------------------------------------------------------ draft (the form survives a reload)
const LN_DRAFT = "aiuq-launcher-draft";
function saveDraft() {
  try { localStorage.setItem(LN_DRAFT, JSON.stringify({ cfg: L.cfg, dateMode: L.dateMode, reg: L.reg, listText: L.listText, tpl: L.tpl })); } catch { /* ignore */ }
}
function loadDraft() {
  try {
    const d = JSON.parse(localStorage.getItem(LN_DRAFT) || "null");
    if (!d || typeof d.cfg !== "object" || !d.cfg) return;
    const def = lnDefaults();
    for (const k of Object.keys(def)) {   // only known settings, and only values of the kind the form expects
      const v = d.cfg[k], dv = def[k];
      if (v === undefined) continue;
      const ok = dv === null ? (v === null || typeof v === "string")
        : Array.isArray(dv) ? (Array.isArray(v) || (k === "out_levs" && v === "original"))
        : typeof dv === "object" ? (!!v && typeof v === "object" && !Array.isArray(v)) : typeof v === typeof dv;
      if (ok) L.cfg[k] = v;
    }
    if (["single", "regular", "list"].includes(d.dateMode)) L.dateMode = d.dateMode;
    if (d.reg && typeof d.reg === "object") L.reg = { from: String(d.reg.from || L.reg.from), to: String(d.reg.to || L.reg.to), every: +d.reg.every || L.reg.every };
    if (typeof d.listText === "string") L.listText = d.listText;
    if (typeof d.tpl === "string") L.tpl = d.tpl;
  } catch { /* a broken draft is ignored */ }
}
loadDraft();

function resetForm() {
  const branch = L.cfg.branch;
  L.cfg = lnDefaults(); L.cfg.branch = branch;
  L.dateMode = "single"; L.reg = lnRegDefaults(); L.listText = ""; L.tpl = null;
  if ($("#ln-banner")) $("#ln-banner").innerHTML = "";
  fixCfg(); renderForm(); updatePreview();
  window.scrollTo({ top: 0, behavior: "smooth" });
  toast("Form back to the default settings");
}

// ------------------------------------------------------------------ dates
const ymd = (d) => d.toISOString().slice(0, 10).replace(/-/g, "");
const iso = (s) => `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)}`;
function expandDatelist(text) {  // YYYYMMDD, YYYY-MM-DD or Autosubmit 'YYYYMM[DD DD]'
  const out = [];
  const t = String(text || "").replace(/(\d{4})-(\d{2})-(\d{2})/g, "$1$2$3");
  for (const m of t.matchAll(/(\d+)(?:\[([^\]]*)\])?/g)) {
    if (m[2] === undefined) out.push(m[1]); else for (const dd of m[2].split(/\s+/).filter(Boolean)) out.push(m[1] + dd);
  }
  return [...new Set(out)].sort();
}
function regularDates({ from, to, every }) {
  const a = new Date(`${from}T00:00:00Z`), b = new Date(`${to}T00:00:00Z`), step = Math.max(1, +every || 1);
  if (!(a <= b)) return [];
  const out = [];
  for (let d = new Date(a); d <= b && out.length < 2001; d.setUTCDate(d.getUTCDate() + step)) out.push(ymd(d));
  return out;
}
function compress(dates) {
  const g = {};
  for (const d of dates) (g[d.slice(0, 6)] ||= []).push(d.slice(6));
  return Object.keys(g).sort().map((ym) => (g[ym].length === 1 ? ym + g[ym][0] : `${ym}[${g[ym].join(" ")}]`)).join(" ");
}
function syncDates() {
  if (L.dateMode === "regular") L.cfg.dates = regularDates(L.reg);
  else if (L.dateMode === "list") L.cfg.dates = expandDatelist(L.listText);
}
function datesInfoHTML() {
  const d = L.cfg.dates;
  if (!d.length) return `<div class="bad">No valid start date yet.</div>`;
  const shown = 10;
  return `<div><b>${d.length}</b> start date${d.length === 1 ? "" : "s"} · ${fmtDate(d[0])}${d.length > 1 ? ` → ${fmtDate(d[d.length - 1])}` : ""}</div>
    ${d.length > 1 ? `<div class="date-chips">${d.slice(0, shown).map((x) => `<span>${fmtDate(x)}</span>`).join("")}${d.length > shown ? `<span class="more">+${d.length - shown} more</span>` : ""}</div>` : ""}`;
}
function leadText() {
  const c = L.cfg, n = c.chunk_size * c.num_chunks;
  return `${n} ${c.chunk_unit}${n === 1 ? "" : "s"} of forecast${c.num_chunks > 1 ? `, in ${c.num_chunks} consecutive jobs` : ""}`;
}

// ------------------------------------------------------------------ page
function setLauncherView(view) {
  L.view = view;
  const url = new URL(location.href);
  if (view === "new") url.searchParams.delete("view"); else url.searchParams.set("view", view);
  history.replaceState(history.state, "", url);
  const main = $("#main");
  if (main.dataset.view) main.dataset.view = view;
  renderTabs();
  if (view === "runs") renderExpList();
  if (view === "activity") renderTasks();
  if (view === "delete") renderDeleteList();
  window.scrollTo({ top: 0 });
}

const filterBox = (id) => `<div class="side-search">${LI.search}
  <input type="search" id="${id}" data-filter="1" placeholder="Filter by id, model, initial conditions, description" aria-label="Filter experiments" autocomplete="off" spellcheck="false" value="${esc(L.q)}"><kbd>/</kbd></div>`;
const toolbar = (n) => `<div class="ln-toolbar">${filterBox(`ln-q${n}`)}<div class="state-chips" id="ln-chips${n}" role="group" aria-label="Filter by state"></div></div>`;
// same order as the Monitor panel (running first, newest ids first), narrowed to one state when a chip is on
const lnGroups = () => groupedExps(L.q).filter((g) => L.state === "all" || g[0] === L.state);

function renderLauncher() {
  const main = $("#main");
  if (!L.built || !$("#ln-form")) {
    L.built = true;
    main.removeAttribute("data-tab");
    main._html = null;
    main.innerHTML = `
      <div class="ln-head" data-view="new"><h2>New experiment</h2>
        <span class="lede">Five steps on one page. Creating registers the experiment in Autosubmit and builds its workflow: <b>nothing runs until you launch it</b>.</span></div>
      <div id="ln-banner" data-view="new"></div>
      <div class="ln-grid" data-view="new">
        <div id="ln-form">${'<div class="skeleton block" style="margin-bottom:16px"></div>'.repeat(3)}</div>
        <aside class="ln-side" id="ln-side" aria-label="Summary of the new experiment"><div class="skeleton block"></div></aside>
      </div>
      <div class="ln-bar" id="ln-bar" data-view="new"></div>

      <div class="ln-head" data-view="runs"><h2>Launch &amp; stop</h2>
        <span class="lede">Start, resume or stop the run of an experiment, or reuse its settings for a new one. Every action asks for confirmation and is logged.</span></div>
      <section class="card ln-list" id="ln-exps" data-view="runs">${toolbar(1)}<div id="ln-exp-list"></div></section>

      <div class="ln-head danger" data-view="delete"><h2>Delete experiments</h2>
        <span class="lede">Removes an experiment from Autosubmit, its working folder on the HPC and its archived outputs. <b>It cannot be undone.</b></span></div>
      <section class="card ln-list danger-zone" id="ln-delete" data-view="delete">${toolbar(2)}<div id="ln-del-list"></div></section>

      <div class="ln-head" data-view="activity"><h2>Activity</h2>
        <span class="lede">What this dashboard did since it started. The full history is in <span class="mono">~/.local/share/aiuq-dashboard/launcher.log</span>.</span></div>
      <section class="card ln-list" id="ln-tasks" data-view="activity"><div id="ln-task-list"></div></section>`;
    $("#ln-form").addEventListener("click", onFormClick);
    $("#ln-form").addEventListener("change", onFormChange);
    $("#ln-form").addEventListener("input", onFormInput);
    $("#ln-side").addEventListener("click", onSideClick);
    $("#ln-bar").addEventListener("click", onSideClick);
    $("#ln-exps").addEventListener("click", onExpClick);
    $("#ln-delete").addEventListener("click", onDeleteClick);
    $("#ln-task-list").addEventListener("click", (e) => { const b = e.target.closest("[data-task]"); if (b) openTask(b.dataset.task); });
    main.addEventListener("input", (e) => {
      if (!e.target.dataset?.filter) return;
      L.q = e.target.value;
      main.querySelectorAll("input[data-filter]").forEach((x) => { if (x !== e.target) x.value = L.q; });
      renderExpList(); renderDeleteList(false);
    });
    main.addEventListener("keydown", (e) => {
      if (!e.target.dataset?.filter || e.key !== "Escape") return;
      if (e.target.value) { e.target.value = ""; e.target.dispatchEvent(new Event("input", { bubbles: true })); } else e.target.blur();
    });
    main.addEventListener("click", (e) => {
      const chip = e.target.closest(".state-chips button[data-state]");
      if (chip) { L.state = chip.dataset.state; renderExpList(); renderDeleteList(false); }
    });
    // coming back to the Launcher: show the form as it was left at once, and re-read the repository behind it
    if (L.opts && model()) { renderForm(); renderSide(); }
    loadBranches(!!L.opts);
  }
  main.dataset.view = L.view;
  main.querySelectorAll("input[data-filter]").forEach((x) => { if (x !== document.activeElement && x.value !== L.q) x.value = L.q; });
  renderExpList();
  renderDeleteList(L.view === "delete");
  if (L.view === "activity") renderTasks();
}

async function loadBranches(quiet = false) {
  try {
    L.branches = (await api("/api/launcher/branches")).branches;
    if (!L.branches.includes(L.cfg.branch)) L.cfg.branch = L.branches.includes("main") ? "main" : L.branches[0];
    await loadOptions(quiet);
  } catch (e) { if ($("#ln-form")) $("#ln-form").innerHTML = `<div class="err-banner"><b>Cannot read the AIUQ repository</b><br>${esc(e.message)}</div>`; }
}

async function loadOptions(quiet = false) {
  if (!$("#ln-form")) return;
  if (!quiet) $("#ln-form").classList.add("busy");
  try { L.opts = await api(`/api/launcher/options?branch=${encodeURIComponent(L.cfg.branch)}`); }
  catch (e) { if ($("#ln-form")) $("#ln-form").innerHTML = `<div class="err-banner"><b>Cannot read branch ${esc(L.cfg.branch)}</b><br>${esc(e.message)}</div>`; return; }
  if (!$("#ln-form")) return;   // the user left the Launcher while this was loading
  $("#ln-form").classList.remove("busy");
  fixCfg();
  renderForm();
  updatePreview();
}

function model() { return L.opts?.models.find((m) => m.name === L.cfg.model); }
function ckpt() { return model()?.checkpoints.find((c) => c.name === L.cfg.checkpoint); }
// What the chosen checkpoint writes (model card), else what the model writes.
function outVars() {
  const m = model(), k = ckpt();
  if (!k?.variables) return m.variables;
  const by = Object.fromEntries(m.variables.map((v) => [v.name, v]));
  return k.variables.map((n) => by[n]).filter(Boolean);
}
function outLevels() { return ckpt()?.levels || model().levels; }
const VAR_GROUPS = { pl: "On pressure levels", sfc: "At the surface", soil: "At the surface",
  period: "Totals and means over a period", wave: "Ocean waves (sea points only)" };
function varGroups() {   // [[title, variables]] in the order they are shown
  const by = {};
  for (const g of Object.values(VAR_GROUPS)) by[g] = [];
  for (const v of outVars()) (by[VAR_GROUPS[v.group || v.type] || "Other"] ||= []).push(v);
  return Object.entries(by).filter(([, vs]) => vs.length);
}

// ------------------------------------------------------------------ output compression
const cmp = () => L.opts?.compression || { supported: false, presets: [], defaults: {} };
const cmpPreset = () => L.cfg.out_compression || cmp().defaults?.[L.cfg.ics] || "lossless";
const cmpBits = () => +(L.cfg.out_compression_opts.keepbits ?? cmp().keepbits?.default ?? 12);
function cmpDefaultRule(name) {   // what 'mixed' would do with this variable: a starting point for a custom rule
  const pack = outVars().find((v) => v.name === name)?.pack;
  return pack?.mixed ? { step: +pack.mixed, ...(pack.offset ? { offset: +pack.offset } : {}) } : { keepbits: cmpBits() };
}
function cmpFixCustom() {         // one rule per selected variable while 'custom' is chosen
  const o = L.cfg.out_compression_opts;
  if (cmpPreset() !== "custom") return;
  const rules = {};
  for (const v of L.cfg.out_vars) rules[v] = o.custom?.[v] || cmpDefaultRule(v);
  o.custom = rules;
}
const cmpRuleMode = (r) => ("step" in r ? "step" : "keepbits" in r ? "bits" : "lossless");
function cmpStepText(v, step, offset) {   // a step in the unit people read, when the variable has one
  const pack = v?.pack, base = pack?.integer ? +pack.integer : null;
  const unit = { t2m: "°C", d2m: "°C", t: "°C", skt: "°C", stl1: "°C", stl2: "°C", sst: "°C", msl: "hPa", sp: "hPa", z: "m",
    tp: "mm", cp: "mm", sf: "mm", ro: "mm", avg_tprate: "mm in 6 h", avg_tsrwe: "mm in 6 h", tcw: "mm", tcwv: "mm" }[v?.name];
  if (["tcc", "lcc", "mcc", "hcc", "ci", "fscov"].includes(v?.name)) return `${+(step * 100).toPrecision(3)} %`;
  if (unit && base) return `${+(step / base).toPrecision(3)} ${unit}`;
  return `${+(+step).toPrecision(4)} ${v?.units || ""}`.trim();
}
function cmpStorageText(v) {              // how one variable is stored with the current choice
  const preset = cmpPreset(), o = L.cfg.out_compression_opts;
  if (preset === "none") return "as the model writes it";
  if (preset === "lossless") return "float32, nothing rounded";
  if (preset === "bits") return `${cmpBits()} significant bits`;
  if (preset === "custom") {
    const r = o.custom?.[v.name];
    if (!r) return `${cmpBits()} significant bits`;
    return "step" in r ? `step ${cmpStepText(v, r.step, r.offset)}` : "keepbits" in r ? `${r.keepbits} significant bits` : "float32, nothing rounded";
  }
  const step = v.pack?.[preset];
  return step ? `step ${cmpStepText(v, step, v.pack.offset)}` : `${cmpBits()} significant bits`;
}
function compressionBlock() {
  const cinfo = cmp(), c = L.cfg, o = c.out_compression_opts;
  if (!cinfo.supported) return `<div class="ln-sub"><span>Compression</span></div><div class="note">Branch <span class="mono">${esc(c.branch)}</span> does not have this setting: the outputs are written as its code does.</div>`;
  const preset = cmpPreset(), sizes = L.preview?.compression?.sizes || {};
  const isDefault = !c.out_compression, def = cinfo.defaults?.[c.ics] || "lossless";
  const selected = outVars().filter((v) => c.out_vars.includes(v.name));
  const chunks = Array.isArray(o.chunks) ? "custom" : (o.chunks || "point");
  const custom = preset !== "custom" ? "" : `
      <div class="ln-sub"><span>A rule for each output variable</span></div>
      <div class="tbl-wrap"><table class="cmp-rules"><thead><tr><th>Variable</th><th>Store as</th><th>Step or bits</th><th>Offset</th><th>Which is</th></tr></thead><tbody>
      ${selected.map((v) => { const r = o.custom?.[v.name] || cmpDefaultRule(v.name), mode = cmpRuleMode(r);
        return `<tr><td><b class="mono">${esc(v.name)}</b> <span class="note">${esc(v.long)}${v.units ? ` [${esc(v.units)}]` : ""}</span></td>
          <td><select data-k="cr.${esc(v.name)}.mode">${[["step", "integers with a step"], ["bits", "significant bits"], ["lossless", "lossless"]].map(([m, t]) => `<option value="${m}" ${m === mode ? "selected" : ""}>${t}</option>`).join("")}</select></td>
          <td>${mode === "step" ? `<input type="number" step="any" min="0" data-k="cr.${esc(v.name)}.step" value="${r.step}" style="width:120px">`
            : mode === "bits" ? `<input type="number" min="${cinfo.keepbits.min}" max="${cinfo.keepbits.max}" data-k="cr.${esc(v.name)}.keepbits" value="${r.keepbits}" style="width:120px">` : "—"}</td>
          <td>${mode === "step" ? `<input type="number" step="any" data-k="cr.${esc(v.name)}.offset" value="${r.offset ?? 0}" style="width:100px">` : "—"}</td>
          <td class="note" data-cmp-text="${esc(v.name)}">${esc(cmpStorageText(v))}</td></tr>`; }).join("")}
      </tbody></table></div>
      <div class="note">A step is in the units of the variable; the offset is subtracted first (273.15 stores a temperature in °C). The error is at most half a step.</div>`;
  return `
      <div class="ln-sub"><span>Compression</span><span class="cnt">${isDefault ? `proposed for ${esc(icsName(c.ics))}` : "your choice"}</span><span class="spacer"></span>
        ${isDefault ? "" : `<a href="#" class="link" data-k="out_compression" data-v="">Back to the default (${esc(def)})</a>`}</div>
      <div class="choice-grid cmp-grid">${cinfo.presets.map((p) => choice("out_compression", p.name, p.name === preset,
        `<span class="ch-top"><b>${esc(p.label)}</b>${p.name === def ? tag("ok", "default") : ""}</span><small>${esc(p.description)}</small>
         <span class="size" data-size="${esc(p.name)}" ${sizes[p.name] ? "" : "hidden"}>${sizes[p.name] ? `~${fmtBytes(sizes[p.name])}` : ""}</span>`)).join("")}</div>
      <div class="note">Sizes are estimates for this experiment, from forecasts compressed with each scheme.</div>
      ${["integer", "mixed"].includes(preset) && selected.length ? `<div class="cmp-how">${selected.map((v) => `<span><b class="mono">${esc(v.name)}</b> ${esc(cmpStorageText(v))}</span>`).join("")}</div>` : ""}
      ${custom}
      <details class="ln-adv" data-k="cmpadv" ${L.cmpAdvOpen ? "open" : ""}><summary>Advanced: bits, chunks, zlib level</summary>
        <div class="ln-row">
          <label class="ln-field">Significant bits <input type="number" min="${cinfo.keepbits.min}" max="${cinfo.keepbits.max}" data-k="cmp.keepbits" value="${cmpBits()}" style="width:80px" ${["none", "lossless"].includes(preset) ? "disabled" : ""}>
            <small class="note">${preset === "bits" ? "for every variable" : "for the variables without a step"}</small></label>
          <div class="ln-field">Chunks ${lnSeg("cmp.chunks", [["point", "points and small maps"], ["map", "whole maps"]].concat(chunks === "custom" ? [["custom", o.chunks.join(" × ")]] : []), chunks)}
            <small class="note">${chunks === "map" ? "one global map per chunk: fastest for maps, slow for a time series at a point" : "4 times × 45 latitudes × 90 longitudes: a point in milliseconds, about 5 % larger files"}</small></div>
          <label class="ln-field">zlib level <input type="number" min="1" max="9" data-k="cmp.complevel" value="${o.complevel ?? 1}" style="width:70px" ${preset === "none" ? "disabled" : ""}>
            <small class="note">1 is as small as higher levels, and faster</small></label>
        </div></details>`;
}
function updateSizes() {   // the size of each scheme arrives with the preview: write it on the cards without rebuilding the form
  const sizes = L.preview?.compression?.sizes || {};
  document.querySelectorAll("#ln-form [data-size]").forEach((el) => {
    const b = sizes[el.dataset.size];
    el.hidden = !b; el.textContent = b ? `~${fmtBytes(b)}` : "";
  });
}

function fixCmp() {
  const c = L.cfg;
  if (!c.out_compression_opts || typeof c.out_compression_opts !== "object") c.out_compression_opts = {};
  if (c.out_compression && !cmp().presets.some((p) => p.name === c.out_compression)) c.out_compression = null;
  if (cmpPreset() === "custom") cmpFixCustom(); else delete c.out_compression_opts.custom;
}
function fixCfg() {  // keep the form consistent with what the branch offers
  const o = L.opts, c = L.cfg;
  if (!model()) c.model = (o.models.find((m) => m.on_platform) || o.models[0])?.name;
  const m = model();
  const usable = (k) => !o.checkpoints_checked || k.present;   // a checkpoint missing on the HPC cannot be chosen
  if (!ckpt() || !usable(ckpt())) c.checkpoint = (m.checkpoints.find((k) => usable(k) && k.ensemble) || m.checkpoints.find(usable) || m.checkpoints[0])?.name;
  const icsOk = (ic) => ckpt()?.support?.[ic] !== "no";        // 'not implemented' in the support matrix
  if (!o.ics.includes(c.ics) || !icsOk(c.ics)) c.ics = o.ics.find(icsOk) || o.ics[0];
  if (c.run_type === "amip" && !m.amip) c.run_type = "hindcast";
  if (c.run_type === "amip" && HINDCAST_ONLY_ICS.has(c.ics)) c.run_type = "hindcast";
  // drop what the new model or checkpoint does not write; propose the usual ones only if that leaves nothing
  const names = new Set(outVars().map((v) => v.name)), levels = outLevels();
  const hadVars = c.out_vars.length;
  c.out_vars = c.out_vars.filter((v) => names.has(v));
  if (hadVars && !c.out_vars.length) c.out_vars = ["t", "z"].filter((v) => names.has(v));
  if (c.out_levs !== "original") {
    const hadLevs = c.out_levs.length;
    c.out_levs = c.out_levs.filter((l) => !levels.length || levels.includes(l));
    if (hadLevs && !c.out_levs.length) c.out_levs = [1000, 850, 500].filter((l) => levels.includes(l));
  }
  fixCmp();
}

// ------------------------------------------------------------------ form
const step = (n, title, sub, body) => `<section class="card ln-step" id="ln-s${n}" aria-labelledby="ln-h${n}"><div class="card-head"><span class="step-n" data-step="${n}">${n}</span><h3 id="ln-h${n}">${title}</h3>${sub ? `<span class="sub">${sub}</span>` : ""}</div>${body}</section>`;
const choice = (k, v, on, inner, disabled, title, cls = "") => `<button type="button" class="choice ${cls} ${on ? "on" : ""}" data-k="${k}" data-v="${esc(v)}" ${disabled ? "disabled" : ""} ${title ? `title="${esc(title)}"` : ""} aria-pressed="${on}">${inner}</button>`;
const tag = (cls, t) => `<span class="tag ${cls}">${esc(t)}</span>`;

// ------------------------------------------------------------------ checkpoint names and facts
// From docs/support-matrix.yml: the Launcher form gets them with each checkpoint of the chosen branch (k.info), the
// Monitor and the experiment lists from GET /api/checkpoints (main). Without them a checkpoint is its file name.
const CK_INFO = { byFile: {}, loaded: false };
const httpUrl = (u) => (/^https?:\/\/[^\s"'<>]+$/i.test(u || "") ? u : "");
const ckInfo = (file, info) => (info && Object.keys(info).length ? info : CK_INFO.byFile[file]) || {};
const ckTitle = (file, info) => ckInfo(file, info).title || file || "";
const extLink = (url, inner, cls = "", title = "") => `<a class="${cls}" href="${esc(url)}" target="_blank" rel="noopener noreferrer"${title ? ` title="${esc(title)}"` : ""}>${inner}</a>`;
function ckName(file, info) {   // the checkpoint's name, linked to its page when it has one
  const i = ckInfo(file, info), url = httpUrl(i.url), t = esc(ckTitle(file, info));
  return url ? extLink(url, `${t}<span class="ext" aria-hidden="true">↗</span>`, "ck-title", `${file}: open the checkpoint's page`)
    : `<span class="ck-title" title="${esc(file || "")}">${t}</span>`;
}
const CK_FACTS = [["developer", "Developer"], ["released", "Released"], ["training", "Training"], ["grid", "Grid"], ["licence", "Licence"]];
function ckFacts(file, info) {  // <dl> of the standard facts, "" when the matrix has none
  const i = ckInfo(file, info);
  const rows = CK_FACTS.filter(([k]) => i[k]).map(([k, l]) => `<dt>${l}</dt><dd>${esc(i[k])}</dd>`);
  if (i.paper) rows.push(`<dt>Paper</dt><dd>${httpUrl(i.paper_url) ? extLink(httpUrl(i.paper_url), esc(i.paper)) : esc(i.paper)}</dd>`);
  return rows.length ? `<dl class="ck-facts">${rows.join("")}</dl>` : "";
}
async function loadCheckpointInfo() {
  try { CK_INFO.byFile = (await api("/api/checkpoints")) || {}; } catch { /* older server or no repository: file names */ }
  CK_INFO.loaded = true;
}
// segmented control; an item may carry a third value: why it cannot be chosen
const lnSeg = (k, items, cur) => `<div class="seg" data-k="${k}">${items.map(([v, t, why]) => `<button type="button" data-v="${esc(v)}" aria-pressed="${v === cur}" ${why ? `disabled title="${esc(why)}"` : ""}>${esc(t)}</button>`).join("")}</div>`;

function renderForm() {
  const form = $("#ln-form"), act = document.activeElement;
  L.cmpAdvOpen = !!form.querySelector('details[data-k="cmpadv"]')?.open;
  const focusKey = form.contains(act) ? [act.dataset.k || act.closest("[data-k]")?.dataset.k, act.dataset.v, act.tagName] : null;
  buildForm();
  markSteps();
  if (focusKey?.[0]) {   // the form was rebuilt: put the focus back where it was
    const same = [...form.querySelectorAll(`[data-k="${focusKey[0]}"]`)].flatMap((x) => (x.matches("button, input, select, textarea") ? [x] : [...x.querySelectorAll("button")]))
      .find((x) => x.tagName === focusKey[2] && (focusKey[1] === undefined || x.dataset.v === focusKey[1]));
    same?.focus({ preventScroll: true });
  }
}
function buildForm() {
  const o = L.opts, c = L.cfg, m = model(), k = ckpt();
  const icsSup = (ics) => k?.support?.[ics];
  const levels = outLevels(), groups = varGroups();
  const tplExp = L.tpl ? S.list.find((e) => e.expid === L.tpl) : null;
  const anySupport = m.checkpoints.some((kk) => Object.keys(kk.support || {}).length);
  const hasStore = !!o.store_by_ics?.[c.ics];
  const noAmip = !m.amip ? "AMIP runs are available with NeuralGCM only"
    : HINDCAST_ONLY_ICS.has(c.ics) ? `${icsName(c.ics)} initial conditions: hindcasts only (an AMIP run would replace the simulation's SST and sea ice with observed ones)` : "";

  $("#ln-form").innerHTML =
    step(1, "Start from", "a blank form, or the settings of an experiment you already ran", `
      <div class="from-grid">
        ${choice("tpl", "", !L.tpl, `<span class="from-ico">${LI.blank}</span><span class="from-t"><b>Blank form</b><small>The default settings</small></span>`, false, "", "from")}
        ${choice("pick", "", !!L.tpl, `<span class="from-ico">${LI.copy}</span><span class="from-t">${L.tpl
          ? `<b>Settings of ${esc(L.tpl)}</b><small>${tplExp ? `${lnWhat(tplExp.conf)}${tplExp.description ? ` · ${esc(tplExp.description)}` : ""}` : "copied into the form"}</small>`
          : `<b>Copy an experiment…</b><small>${S.list.length ? `Search the ${S.list.length} experiments and start from one of them` : "Start from an experiment you already ran"}</small>`}</span>
          ${L.tpl ? `<span class="from-change">Change</span>` : ""}`, false, "", "from")}
      </div>
      <div class="ln-row">
        <label class="ln-field grow">Description <input type="text" data-k="description" maxlength="200" value="${esc(c.description)}" placeholder="e.g. Aurora ensemble, ERA5, winter 1989" aria-required="true">
          <small class="note">One line that tells this experiment from the others: it is shown next to its id everywhere.</small></label>
        <label class="ln-field">Code branch <select data-k="branch">${L.branches.map((b) => `<option ${b === c.branch ? "selected" : ""}>${esc(b)}</option>`).join("")}</select>
          <small class="note">of the AIUQ repository</small></label>
      </div>`)
    + step(2, "Model", `with a ${esc(o.platform)} configuration on branch <span class="mono">${esc(c.branch)}</span>`, `
      <div class="choice-grid">${o.models.map((mm) => choice("model", mm.name, mm.name === c.model,
        `<span class="ch-top"><b><i class="mdot" data-model="${esc(mm.name)}" aria-hidden="true"></i>${esc(mm.label)}</b></span><small>${esc(PRODUCER[mm.producer] || mm.producer || "")}</small>
         <small class="ch-facts">${mm.variables.length} variables · ${mm.levels.length} levels</small>${mm.on_platform ? "" : tag("no", `not on ${o.platform}`)}`,
        !mm.on_platform, mm.on_platform ? "" : `${mm.label} has no job configuration for ${o.platform} on this branch`)).join("")}</div>
      <div class="ln-sub"><span>Checkpoint</span><span class="cnt">${o.checkpoints_checked ? `checked on ${esc(o.platform)}` : `${m.checkpoints.length} in the support matrix`}</span></div>
      <div class="ck-list">${m.checkpoints.map((kk) => { const missing = o.checkpoints_checked && !kk.present;
        const ki = ckInfo(kk.name, kk.info);
        return choice("checkpoint", kk.name, kk.name === c.checkpoint,
          `<span class="ck-main"><span class="ck-head"><b class="ck-title">${esc(ckTitle(kk.name, kk.info))}</b>${ki.title ? `<span class="ck-name mono">${esc(kk.name)}</span>` : ""}</span>
           ${ki.about ? `<small class="ck-about">${esc(ki.about)}</small>` : ""}</span>
           <span class="tags">${kk.ensemble ? tag("ens", "ensemble") : tag("det", "deterministic")}${missing ? tag("no", "missing on the HPC") : ""}</span>
           <span class="sup-list">${Object.entries(kk.support || {}).map(([ic, s]) => `<span class="sup ${SUP[s]?.[0] || ""}" title="${esc(icsName(ic))}: ${esc(SUP[s]?.[1] || s)}">${esc(icsName(ic))}</span>`).join("")}</span>`,
          missing, missing ? "This checkpoint is not in the support folder on the HPC" : "", "ck"); }).join("")}</div>
      ${k && (ckInfo(k.name, k.info).title || ckFacts(k.name, k.info)) ? `<div class="ck-card">
        <div class="ck-card-head">${ckName(k.name, k.info)}<span class="mono note">${esc(k.name)}</span></div>
        ${ckInfo(k.name, k.info).about ? `<div class="note">${esc(ckInfo(k.name, k.info).about)}</div>` : ""}${ckFacts(k.name, k.info)}</div>` : ""}
      ${anySupport ? `<div class="sup-legend note">Initial conditions each checkpoint works with: <span class="sup ok">supported</span><span class="sup wip">work in progress</span><span class="sup no">not supported</span></div>` : ""}`)
    + step(3, "Initial conditions & run type", `where the simulations start from${k ? ` · support for <b>${esc(ckTitle(k.name, k.info))}</b>` : ""}`, `
      <div class="choice-grid">${o.ics.map((ic) => choice("ics", ic, ic === c.ics,
        `<span class="ch-top"><b>${esc(icsName(ic))}</b></span><small>${esc((ICS_LABEL[ic] || ["", ""])[1])}</small>${icsSup(ic) ? tag(SUP[icsSup(ic)]?.[0], SUP[icsSup(ic)]?.[1]) : ""}`,
        icsSup(ic) === "no", icsSup(ic) === "no" ? `${ckTitle(k.name, k.info)} does not support these initial conditions` : "")).join("")}</div>
      <div class="ln-row">
        <div class="ln-field">Run type ${lnSeg("run_type", [["hindcast", "Hindcast"], ["amip", "AMIP", noAmip]], c.run_type)}
          <small class="note">${c.run_type === "amip" ? "the ocean surface is prescribed from observations" : noAmip || "a free forecast from the initial conditions"}</small></div>
        ${c.run_type === "amip" ? `<label class="ln-field">Forcing <select data-k="forcing">${o.forcings.map((f) => `<option ${f === c.forcing ? "selected" : ""}>${esc(f)}</option>`).join("")}</select><small class="note">sea surface temperature and sea ice</small></label>` : ""}
      </div>`)
    + step(4, "Ensemble & start dates", "how many simulations, how long, and when they start", `
      <div class="ln-cols">
        <div class="ln-field">Members
          <div class="stepper"><button type="button" data-k="mem" data-v="-1" aria-label="One member less">−</button><input type="number" min="1" max="100" data-k="members" value="${c.members}" aria-label="Members"><button type="button" data-k="mem" data-v="1" aria-label="One member more">+</button>
            <input type="range" min="1" max="50" data-k="members" value="${c.members}" aria-label="Members" tabindex="-1"></div>
          <small class="note">${k && !k.ensemble ? "this checkpoint is deterministic: its members would be identical" : "simulations for each start date"}</small></div>
        <div class="ln-field">Each simulation
          <div class="ln-inline"><input type="number" min="1" data-k="chunk_size" value="${c.chunk_size}" style="width:76px" aria-label="Chunk size">
            <select data-k="chunk_unit" aria-label="Chunk unit">${o.chunk_units.map((u) => `<option value="${u}" ${u === c.chunk_unit ? "selected" : ""}>${u}s</option>`).join("")}</select><span>×</span>
            <input type="number" min="1" data-k="num_chunks" value="${c.num_chunks}" style="width:64px" aria-label="Number of chunks"><span>chunks</span></div>
          <small class="note" id="ln-lead">${leadText()}</small></div>
      </div>
      <div class="ln-sub"><span>Start dates</span></div>
      ${lnSeg("dateMode", [["single", "One date"], ["regular", "Regular dates"], ["list", "List"]], L.dateMode)}
      <div class="ln-row">${
        L.dateMode === "single" ? `<label class="ln-field">Date <input type="date" data-k="single" value="${c.dates[0] ? iso(c.dates[0]) : ""}"></label>`
        : L.dateMode === "regular" ? `<label class="ln-field">From <input type="date" data-k="reg.from" value="${L.reg.from}"></label>
            <label class="ln-field">To <input type="date" data-k="reg.to" value="${L.reg.to}"></label>
            <label class="ln-field">Every <span class="ln-inline"><input type="number" min="1" data-k="reg.every" value="${L.reg.every}" style="width:76px"> days</span></label>`
        : `<label class="ln-field grow">Dates <textarea data-k="list" rows="3" spellcheck="false" placeholder="19890101 19890201 …   or   198901[01 11 21]">${esc(L.listText || compress(c.dates))}</textarea>
            <small class="note">YYYYMMDD or YYYY-MM-DD, separated by spaces; <span class="mono">198901[01 11 21]</span> is three dates of January 1989.</small></label>`}</div>
      <div class="dates-info" id="ln-dates-info">${datesInfoHTML()}</div>`)
    + step(5, "Outputs", `what the simulations write · ${outVars().length} variables available with <b>${esc(ckTitle(c.checkpoint, ckpt()?.info))}</b>`, `
      ${groups.map(([t, vs], gi) => { const n = vs.filter((v) => c.out_vars.includes(v.name)).length;
        return `<div class="ln-sub"><span>${esc(t)}</span><span class="cnt">${n} of ${vs.length}</span><span class="spacer"></span>
          <button type="button" class="link" data-k="vargroup" data-v="all:${gi}" ${n === vs.length ? "disabled" : ""}>All</button><button type="button" class="link" data-k="vargroup" data-v="none:${gi}" ${n ? "" : "disabled"}>None</button></div>
        <div class="var-grid">${vs.map((v) => `<button type="button" class="var" data-k="var" data-v="${esc(v.name)}" aria-pressed="${c.out_vars.includes(v.name)}" title="${esc(v.long)}${v.units ? ` [${esc(v.units)}]` : ""}${v.period ? ` · ${esc(v.period)}` : ""}"><b>${esc(v.name)}</b><span>${esc(v.long)}</span></button>`).join("")}</div>`; }).join("")}
      <div class="ln-sub"><span>Pressure levels</span><span class="cnt">${c.out_levs === "original" ? `all ${levels.length}` : `${c.out_levs.length} of ${levels.length}`} · hPa</span><span class="spacer"></span>
        <label class="switch"><input type="checkbox" data-k="alllev" ${c.out_levs === "original" ? "checked" : ""}><span class="track"></span>all the levels of the model</label></div>
      ${c.out_levs === "original" ? `<div class="chips-sel lev-all">${levels.map((l) => `<span>${l}</span>`).join("")}</div>`
        : `<div class="chips-sel">${levels.map((l) => `<button type="button" data-k="lev" data-v="${l}" aria-pressed="${c.out_levs.includes(l)}">${l}</button>`).join("")}</div>`}
      <div class="ln-sub"><span>Grid and time</span></div>
      <div class="ln-row" style="margin-top:0">
        <div class="ln-field">Resolution ${lnSeg("out_res", o.resolutions.map((r) => [r, r === "original" ? "native" : `${r}°`]), c.out_res)}</div>
        <div class="ln-field">Frequency ${lnSeg("out_freq", o.freqs.map((f) => [f, f === "original" ? "every step" : f]), c.out_freq)}</div>
      </div>
      ${compressionBlock()}
      <div class="ln-sub"><span>Output store</span>${hasStore ? info("As soon as the simulations of a start date have finished, the STORE job of that date moves its outputs from the HPC to <output store>/<expid>_<time>/outputs on the Autosubmit host and removes them from the HPC; the ARCHIVE job moves the logs and the rest at the end.") : ""}</div>
      <label class="ln-field"><input type="text" class="mono" data-k="output_store" value="${esc(c.output_store || "")}" placeholder="${esc(o.store_by_ics?.[c.ics] || "no output store on this branch")}" spellcheck="false" aria-label="Output store">
        <small class="note">${hasStore ? `Folder on the Autosubmit host where finished outputs are moved, one start date at a time. Leave it empty for the default of branch <span class="mono">${esc(c.branch)}</span> (shown in grey).` : `Branch <span class="mono">${esc(c.branch)}</span> has no ARCHIVE job: outputs stay on the HPC.`}</small></label>`);
}

function onFormClick(e) {
  const link = e.target.closest("a[data-k]");
  if (link) { e.preventDefault(); L.cfg[link.dataset.k] = link.dataset.v || null; fixCfg(); renderForm(); updatePreview(); return; }
  const b = e.target.closest("button[data-k], .seg[data-k] button[data-v]");
  if (!b || b.disabled) return;
  const k = b.dataset.k || b.closest("[data-k]")?.dataset.k;
  const v = b.dataset.v;
  const c = L.cfg;
  switch (k) {
    case "tpl": if (L.tpl) resetForm(); return;
    case "pick": openPicker(); return;
    case "model": c.model = v; c.checkpoint = null; fixCfg(); break;
    case "checkpoint": c.checkpoint = v; fixCfg(); break;
    case "ics": c.ics = v; fixCfg(); break;
    case "out_compression": c.out_compression = v || null; fixCfg(); break;
    case "var": c.out_vars = c.out_vars.includes(v) ? c.out_vars.filter((x) => x !== v) : [...c.out_vars, v]; fixCmp(); break;
    case "vargroup": {
      const [what, gi] = v.split(":"), names = (varGroups()[+gi]?.[1] || []).map((x) => x.name);
      c.out_vars = what === "all" ? [...new Set([...c.out_vars, ...names])] : c.out_vars.filter((x) => !names.includes(x));
      fixCmp(); break;
    }
    case "lev": { const l = +v; c.out_levs = c.out_levs.includes(l) ? c.out_levs.filter((x) => x !== l) : [...c.out_levs, l].sort((a, b2) => b2 - a); break; }
    case "mem": {   // − and + next to the number: no need to rebuild the form
      c.members = Math.max(1, Math.min(100, c.members + +v));
      document.querySelectorAll('#ln-form input[data-k="members"]').forEach((x) => { x.value = c.members; });
      updatePreview(); return;
    }
    default: {
      const sk = b.closest(".seg[data-k]")?.dataset.k;
      if (!sk) return;
      if (sk === "dateMode") { L.dateMode = v; if (v === "list") L.listText = compress(c.dates); syncDates(); }
      else if (sk === "cmp.chunks") { if (v === "point") delete c.out_compression_opts.chunks; else if (v !== "custom") c.out_compression_opts.chunks = v; }
      else c[sk] = v;
    }
  }
  renderForm(); updatePreview();
}
function onFormChange(e) {
  const t = e.target, k = t.dataset.k, c = L.cfg;
  if (!k) return;
  if (k === "branch") { c.branch = t.value; loadOptions(); return; }
  if (k === "forcing") c.forcing = t.value;
  if (k === "chunk_unit") c.chunk_unit = t.value;
  if (k === "alllev") c.out_levs = t.checked ? "original" : [1000, 850, 500].filter((l) => outLevels().includes(l));
  if (k === "single") c.dates = t.value ? [t.value.replace(/-/g, "")] : [];
  if (k.startsWith("cr.") && k.endsWith(".mode")) {   // a custom rule changes kind: start from a sensible value
    const name = k.slice(3, -5), base = cmpDefaultRule(name);
    c.out_compression_opts.custom[name] = t.value === "step" ? ("step" in base ? base : { step: 1 })
      : t.value === "bits" ? { keepbits: cmpBits() } : { mode: "lossless" };
  }
  if (k.startsWith("cmp.") || (k.startsWith("cr.") && !k.endsWith(".mode"))) return;   // handled on input
  if (["members", "chunk_size", "num_chunks", "reg.every", "reg.from", "reg.to", "description", "output_store", "list"].includes(k)) return;  // handled on input
  renderForm(); updatePreview();
}
function onFormInput(e) {
  const t = e.target, k = t.dataset.k, c = L.cfg;
  if (k === "description") { c.description = t.value; updatePreview(); return; }
  if (k === "cmp.keepbits" || k === "cmp.complevel") {
    const key = k.slice(4), dflt = key === "keepbits" ? (cmp().keepbits?.default ?? 12) : 1;
    if (t.value === "" || +t.value === dflt) delete c.out_compression_opts[key]; else c.out_compression_opts[key] = +t.value;
    updatePreview(); return;
  }
  if (k?.startsWith("cr.")) {
    const [, name, field] = k.split("."), rule = c.out_compression_opts.custom?.[name];
    if (!rule) return;
    if (field === "offset") { if (+t.value) rule.offset = +t.value; else delete rule.offset; } else rule[field] = t.value === "" ? null : +t.value;
    const cell = document.querySelector(`[data-cmp-text="${name}"]`), v = outVars().find((x) => x.name === name);
    if (cell && v && rule[field] !== null) cell.textContent = cmpStorageText(v);
    updatePreview(); return;
  }
  if (k === "output_store") { c.output_store = t.value.trim() || null; updatePreview(); return; }
  if (k === "members") { c.members = Math.max(1, Math.min(100, +t.value || 1)); document.querySelectorAll('#ln-form input[data-k="members"]').forEach((x) => { if (x !== t) x.value = c.members; }); updatePreview(); return; }
  if (k === "chunk_size" || k === "num_chunks") { c[k] = Math.max(1, +t.value || 1); if ($("#ln-lead")) $("#ln-lead").textContent = leadText(); updatePreview(); return; }
  if (k?.startsWith("reg.")) { L.reg[k.slice(4)] = t.value; syncDates(); updateDatesInfo(); updatePreview(); return; }
  if (k === "list") { L.listText = t.value; syncDates(); updateDatesInfo(); updatePreview(); }
}
function updateDatesInfo() {
  const el = $("#ln-dates-info");
  if (el) el.innerHTML = datesInfoHTML();
}

// ------------------------------------------------------------------ copy an experiment (picker)
function lnDialog(id) {   // dialogs live on <body>: an action keeps its window when the page behind it changes
  let d = document.getElementById(id);
  if (!d) { d = document.createElement("dialog"); d.id = id; document.body.append(d); }
  return d;
}
const pickerItems = () => groupedExps(L.pk.q).flatMap((g) => g[2]);
function drawPicker() {
  const items = pickerItems(), list = $("#pk-list");
  L.pk.i = Math.max(0, Math.min(items.length - 1, L.pk.i));
  list.innerHTML = items.length ? items.map((e, i) => { const c = e.conf, nm = (c.members || []).length;
    return `<button type="button" role="option" class="pk-row ${i === L.pk.i ? "cur" : ""}" data-exp="${e.expid}" aria-selected="${i === L.pk.i}">${ring(e)}
      <span class="pk-main"><span class="pk-t"><b>${e.expid}</b><span>${lnWhat(c)}</span><span class="note">${nm ? plural(nm, "member") : ""}${c.first_date ? ` · ${expWhen(c)}` : ""}</span></span>
        <span class="pk-d">${esc(e.description || "no description")}</span></span></button>`; }).join("")
    : `<div class="empty">${S.list.length ? "No experiment matches this search." : "No experiments yet."}</div>`;
  list.querySelector(".cur")?.scrollIntoView({ block: "nearest" });
}
function openPicker() {
  const d = lnDialog("ln-pick");
  if (!d.dataset.built) {
    d.dataset.built = "1";
    d.setAttribute("aria-label", "Copy the settings of an experiment");
    d.innerHTML = `<div class="pk-head"><div class="side-search">${LI.search}<input type="search" id="pk-q" placeholder="Search by id, model, initial conditions, description…" aria-label="Search experiments" autocomplete="off" spellcheck="false"></div>
        <button type="button" class="small ghost" data-act="close">Close</button></div>
      <div class="pk-list" id="pk-list" role="listbox" aria-label="Experiments"></div>
      <div class="pk-foot note"><span><kbd>↑</kbd> <kbd>↓</kbd> move</span><span><kbd>Enter</kbd> copy its settings into the form</span><span><kbd>Esc</kbd> close</span></div>`;
    d.addEventListener("input", (e) => { if (e.target.id === "pk-q") { L.pk.q = e.target.value; L.pk.i = 0; drawPicker(); } });
    d.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); L.pk.i += e.key === "ArrowDown" ? 1 : -1; drawPicker(); }
      else if (e.key === "Enter") { e.preventDefault(); const x = pickerItems()[L.pk.i]; if (x) { d.close(); useTemplate(x.expid); } }
    });
    d.addEventListener("click", (e) => {
      if (e.target === d || e.target.closest('[data-act="close"]')) { d.close(); return; }   // the backdrop, or Close
      const row = e.target.closest(".pk-row");
      if (row) { d.close(); useTemplate(row.dataset.exp); }
    });
  }
  L.pk = { q: "", i: 0 };
  $("#pk-q").value = "";
  drawPicker();
  d.showModal();
  $("#pk-q").focus();
}

async function useTemplate(expid) {
  try {
    const t = await api(`/api/launcher/template/${encodeURIComponent(expid)}`);
    if ($("#ln-banner")) $("#ln-banner").innerHTML = "";
    if (!L.branches.includes(t.branch)) {
      if ($("#ln-banner")) $("#ln-banner").innerHTML = `<div class="finding f-warn" style="margin-bottom:14px">${ICONS.warn}<div>${esc(expid)} used the branch <span class="mono">${esc(t.branch)}</span>, which no longer exists: the form keeps <span class="mono">${esc(L.cfg.branch)}</span>. Check that the model options below still match.</div></div>`;
      t.branch = L.cfg.branch;
    }
    const branchChanged = t.branch !== L.cfg.branch;
    Object.assign(L.cfg, t);
    L.tpl = expid;
    L.dateMode = t.dates.length === 1 ? "single" : "list";
    L.listText = compress(t.dates);
    if (L.view !== "new") setLauncherView("new");
    if (branchChanged && L.branches.includes(t.branch)) await loadOptions();
    else if (L.opts) { fixCfg(); renderForm(); updatePreview(); }
    toast(`Form filled with the settings of ${expid}: change what you need, then create`);
  } catch (e) { toast(`Cannot read ${expid}: ${e.message}`, true); }
}

// ------------------------------------------------------------------ preview & summary
let previewTimer = null;
function updatePreview() {
  clearTimeout(previewTimer);
  saveDraft();
  $("#ln-side")?.classList.add("stale");
  previewTimer = setTimeout(async () => {
    try { L.preview = await lapi("/api/launcher/preview", L.cfg); } catch (e) { L.preview = { ok: false, errors: [e.message], warnings: [] }; }
    renderSide();
  }, 250);
}

// Which step a message of the server is about, and the field to go to (first match wins).
const ISSUE_WHERE = [
  [/output store/i, 5, '[data-k="output_store"]'],
  [/compress|significant bits|Chunks must|Per-variable/i, 5, '[data-k="out_compression"].on'],
  [/description/i, 1, '[data-k="description"]'],
  [/job configuration|Choose a model/i, 2, '[data-k="model"].on'],
  [/^Checkpoint|Choose a checkpoint/i, 2, '[data-k="checkpoint"].on'],
  [/is deterministic|Members|simulation jobs/i, 4, 'input[type=number][data-k="members"]'],
  [/start date|ERA5 starts|IFS-FESOM|round-trip/i, 4, '[data-k="single"], [data-k="reg.from"], [data-k="list"]'],
  [/Chunk/i, 4, '[data-k="chunk_size"]'],
  [/initial conditions|work in progress|support information|AMIP|Run type|forcing/i, 3, '[data-k="ics"].on'],
  [/output variable|does not produce/i, 5, '[data-k="var"]'],
  [/level/i, 5, '[data-k="lev"], [data-k="alllev"]'],
  [/resolution|frequency/i, 5, '.seg[data-k="out_res"] button'],
];
function issueWhere(text) {
  for (const [re, n, sel] of ISSUE_WHERE) if (re.test(text)) return { n, sel };
  return { n: 0, sel: "" };
}
function gotoStep(n, sel) {
  const sec = document.getElementById(`ln-s${n}`);
  if (!sec) return;
  const target = (sel && sec.querySelector(sel)) || sec;
  if (target === sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
  else {
    (target.closest(".ln-field, .choice-grid, .var-grid, .chips-sel, .ck-list") || target).scrollIntoView({ behavior: "smooth", block: "center" });
    target.focus({ preventScroll: true });
  }
  sec.classList.remove("flash"); void sec.offsetWidth; sec.classList.add("flash");
}
function markSteps() {   // the number of a step turns red where the server found an error
  const bad = new Set(L.issues.filter((x) => x.err).map((x) => x.n));
  document.querySelectorAll("#ln-form .step-n").forEach((el) => el.classList.toggle("bad", bad.has(+el.dataset.step)));
}
function markSpy() {
  document.querySelectorAll("#ln-side .ln-recap li").forEach((li, i) => li.classList.toggle("cur", i + 1 === L.spy));
}
let spyRaf = 0;
addEventListener("scroll", () => {
  if (spyRaf || S.app !== "launcher" || L.view !== "new") return;
  spyRaf = requestAnimationFrame(() => {
    spyRaf = 0;
    let cur = 1;
    for (let n = 1; n <= 5; n++) { const el = document.getElementById(`ln-s${n}`); if (el && el.getBoundingClientRect().top <= innerHeight * 0.4) cur = n; }
    if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) cur = 5;   // at the end of the page the last step is the one in view
    if (cur !== L.spy) { L.spy = cur; markSpy(); }
  });
}, { passive: true });

function renderSide() {
  const p = L.preview, c = L.cfg, m = model(), side = $("#ln-side");
  if (!p || !m || !side) return;   // no side panel: the user left the Launcher while the preview was computed
  side.classList.remove("stale");
  const est = p.estimate, sm = p.summary;
  const levs = c.out_levs === "original" ? "all levels" : c.out_levs.length ? `${c.out_levs.join(", ")} hPa` : "no levels";
  const lead = c.chunk_size * c.num_chunks;
  L.issues = [...(p.errors || []).map((t) => ({ t, err: true, ...issueWhere(t) })), ...(p.warnings || []).map((t) => ({ t, err: false, ...issueWhere(t) }))];
  const errs = L.issues.filter((x) => x.err);
  const badSteps = new Set(errs.map((x) => x.n)), warnSteps = new Set(L.issues.filter((x) => !x.err).map((x) => x.n));
  const recap = [
    `${c.description.trim() || "no description yet"} · branch ${c.branch}${L.tpl ? ` · from ${L.tpl}` : ""}`,
    `${ckInfo(c.checkpoint, ckpt()?.info).title || `${m.label} · ${c.checkpoint || "no checkpoint"}`}`,
    `${icsName(c.ics)} · ${c.run_type === "amip" ? `AMIP, ${c.forcing}` : "hindcast"}`,
    `${c.members} member${c.members === 1 ? "" : "s"} × ${c.dates.length} start date${c.dates.length === 1 ? "" : "s"} · ${lead} ${c.chunk_unit}${lead === 1 ? "" : "s"}`,
    `${c.out_vars.join(", ") || "no variables"} · ${levs} · ${c.out_res === "original" ? "native" : c.out_res + "°"} · ${c.out_freq === "original" ? "every step" : c.out_freq}${p.compression?.preset ? ` · ${p.compression.preset}` : ""}`,
  ];
  const size = p.compression?.preset ? p.compression.sizes?.[p.compression.preset] : null;
  const raw = p.compression?.sizes?.none;
  const openKeys = new Set([...side.querySelectorAll("details[open]")].map((d) => d.dataset.k));
  const stat = (v, label, title = "") => `<div class="st" ${title ? `title="${esc(title)}"` : ""}><b>${v}</b><span>${label}</span></div>`;
  const issue = (x) => (x.n
    ? `<button type="button" class="finding ${x.err ? "f-err" : "f-warn"}" data-goto="${x.n}" data-sel="${esc(x.sel)}" title="Go to step ${x.n}: ${STEP_NAMES[x.n - 1]}">${ICONS.warn}<span>${esc(x.t)}</span><span class="go">Step ${x.n}</span></button>`
    : `<div class="finding ${x.err ? "f-err" : "f-warn"}">${ICONS.warn}<span>${esc(x.t)}</span></div>`);
  side.innerHTML = `
    <div class="ln-summary">
      <div class="sm-head"><div class="sm-title"><span class="eyebrow2">New experiment</span>
          <div class="ln-what"><i class="mdot" data-model="${esc(m.name)}" aria-hidden="true"></i>${esc(m.label)} · ${esc(icsName(c.ics))}</div><div class="note sm-ck" title="${esc(c.checkpoint || "")}">${esc(c.checkpoint ? ckTitle(c.checkpoint, ckpt()?.info) : "")}</div></div>
        <button type="button" class="small ghost btn-ico" data-act="reset" title="Put every setting back to its default">${LI.reset}Reset</button></div>
      <div class="ln-stats">
        ${stat(sm ? sm.sims.toLocaleString() : "—", `simulation${sm?.sims === 1 ? "" : "s"}`, sm ? `${sm.n_dates} start date${sm.n_dates === 1 ? "" : "s"} × ${sm.members} member${sm.members === 1 ? "" : "s"} × ${sm.num_chunks} chunk${sm.num_chunks === 1 ? "" : "s"}` : "")}
        ${stat(est ? `~${fmtEst(est.wall_s)}` : "—", est ? `wall time · ${est.gpus} GPU${est.gpus === 1 ? "" : "s"} free` : "wall time", est ? "Queue waits are not included" : "No finished experiment with this model yet, so no time estimate")}
        ${stat(est ? `~${fmtEst(est.gpu_s)}` : "—", "GPU time", est ? `plus about ${fmtEst(est.prep_s)} to prepare the initial conditions` : "")}
        ${stat(size ? `~${fmtBytes(size)}` : "—", p.compression?.preset ? `outputs · ${esc(p.compression.preset)}` : "outputs", raw && p.compression.preset !== "none" ? `about ${fmtBytes(raw)} without compression` : "")}
      </div>
      <div class="note sm-note">${est
        ? `Times from <span class="dotted" title="${esc(est.based_on.join(", "))}">${plural(est.based_on.length, "finished experiment")}</span> with this model, queue waits not included; preparing the initial conditions adds about ${fmtEst(est.prep_s)}.`
        : "No finished experiment with this model yet, so no time estimate."}</div>
      <ol class="ln-recap">${recap.map((v, i) => { const n = i + 1, st = badSteps.has(n) ? "bad" : warnSteps.has(n) ? "warn" : "ok";
        return `<li class="${st} ${n === L.spy ? "cur" : ""}"><a href="#ln-s${n}" data-goto="${n}" title="${esc(v)}"><span class="n">${st === "ok" ? LI.check : LI.bang}</span><span class="k">${STEP_NAMES[i]}</span><span class="v">${esc(v)}</span></a></li>`; }).join("")}</ol>
      ${L.issues.length ? `<div class="ln-issues">${L.issues.map(issue).join("")}</div>` : ""}
      <div class="ln-cta"><button type="button" class="primary ln-create" data-act="create" ${p.ok ? "" : "disabled"}>${p.ok ? "Create experiment" : `${plural(errs.length, "thing")} to fix before creating`}</button>
        <div class="note" style="text-align:center">Registers it in Autosubmit and builds the workflow. It does not start the run.</div></div>
    </div>
    ${p.yaml ? `<details data-k="yaml" ${openKeys.has("yaml") ? "open" : ""}><summary>conf/main.yml that will be written</summary><pre class="log">${esc(p.yaml)}</pre></details>
      <details data-k="cmd" ${openKeys.has("cmd") ? "open" : ""}><summary>Commands that will run</summary><pre class="log">${esc(p.commands.join("\n"))}</pre></details>` : ""}`;
  // on narrow screens the summary is below the form: keep the outcome and the action at hand
  setHTML($("#ln-bar"), `<div class="lb-main"><b>${sm ? `${sm.sims.toLocaleString()} simulation${sm.sims === 1 ? "" : "s"}` : esc(m.label)}</b>
      <span class="note">${[est ? `~${fmtEst(est.wall_s)}` : "", size ? `~${fmtBytes(size)}` : ""].filter(Boolean).join(" · ") || esc(icsName(c.ics))}</span></div>
    ${p.ok ? `<button type="button" class="primary" data-act="create">Create experiment</button>`
      : `<button type="button" class="danger-ghost" data-goto="${errs[0]?.n || 1}" data-sel="${esc(errs[0]?.sel || "")}">${plural(errs.length, "thing")} to fix</button>`}`);
  markSteps();
  updateSizes();
}

function askCreate() {
  const p = L.preview, c = L.cfg, est = p.estimate, size = p.compression?.sizes?.[p.compression?.preset];
  confirmDialog({
    title: "Create this experiment?", icon: LI.plus,
    body: `<dl class="dlg-facts"><dt>Description</dt><dd>${esc(c.description)}</dd>
        <dt>Model</dt><dd>${ckName(c.checkpoint, ckpt()?.info)} <span class="mono note">${esc(c.checkpoint)}</span></dd>
        <dt>Initial conditions</dt><dd>${esc(icsName(c.ics))} · ${c.run_type === "amip" ? `AMIP, ${esc(c.forcing)}` : "hindcast"}</dd>
        <dt>Simulations</dt><dd><b>${p.summary.sims.toLocaleString()}</b> · ${plural(p.summary.n_dates, "start date")} × ${plural(p.summary.members, "member")}</dd>
        ${est ? `<dt>Estimated time</dt><dd>~${fmtEst(est.wall_s)} with ${plural(est.gpus, "GPU")} free</dd>` : ""}
        ${size ? `<dt>Outputs</dt><dd>~${fmtBytes(size)} · ${esc(p.compression.preset)}</dd>` : ""}</dl>
      <p class="note">This runs <span class="mono">autosubmit expid</span>, writes <span class="mono">conf/main.yml</span> and runs <span class="mono">autosubmit create</span> on this host. Nothing is submitted to the HPC yet.</p>`,
    ok: "Create experiment", onOk: async () => startTask(await lapi("/api/launcher/create", L.cfg)),
  });
}
function onSideClick(e) {
  const go = e.target.closest("[data-goto]");
  if (go) { e.preventDefault(); gotoStep(+go.dataset.goto, go.dataset.sel); return; }
  const b = e.target.closest("button[data-act]");
  if (b?.dataset.act === "reset") { resetForm(); return; }
  if (b?.dataset.act === "create" && L.preview?.ok) askCreate();
}

// ------------------------------------------------------------------ experiments & runs
const STATE_CHIPS = [["all", "All"], ["running", "Running"], ["failed", "Needs attention"], ["stopped", "Not finished"], ["done", "Completed"]];
function renderChips(n) {
  const by = Object.fromEntries(groupedExps(L.q).map((g) => [g[0], g[2].length]));
  const total = Object.values(by).reduce((a, b) => a + b, 0);
  setHTML($(`#ln-chips${n}`), STATE_CHIPS.map(([k, t]) => { const cnt = k === "all" ? total : by[k] || 0;
    return `<button type="button" class="st-${k}" data-state="${k}" aria-pressed="${k === L.state}" ${cnt || k === L.state || k === "all" ? "" : "disabled"}>${k === "all" ? "" : "<i></i>"}${t}<span>${cnt}</span></button>`; }).join(""));
}
function expRow(e, actions) {
  const c = e.conf, s = e.summary, nm = (c.members || []).length, lead = (c.chunk_size || 0) * (c.num_chunks || 0);
  const facts = [nm ? plural(nm, "member") : "", c.first_date ? expWhen(c) : "", lead ? `${lead} ${c.chunk_unit}${lead === 1 ? "" : "s"}` : ""].filter(Boolean).join(" · ");
  return `<li class="xr">${ring(e)}
    <div class="xr-main"><div class="xr-t"><a href="?exp=${e.expid}" data-open="${e.expid}" title="Open ${e.expid} in the Monitor"><b>${e.expid}</b></a><span class="xr-what">${lnWhat(c)}</span><span class="xr-facts">${facts}</span></div>
      <div class="xr-d" title="${esc(e.description || "")}">${esc(e.description || "no description")}</div></div>
    <div class="xr-prog">${s.total ? `${miniBar(e.counts, s.total)}<span class="note"><b>${Math.floor(s.pct)}%</b> · ${statusLine(e)}</span>` : `<span class="note">no workflow yet</span>`}</div>
    <div class="xr-act">${actions}</div></li>`;
}
function expListHTML(actions) {
  if (!S.meta) return `<div class="xl-skel">${'<div class="skeleton"></div>'.repeat(6)}</div>`;
  const groups = lnGroups();
  if (!groups.length) return `<div class="empty">${!S.list.length ? "No experiments yet. Create the first one in New experiment." : L.q.trim() ? `No experiment matches “${esc(L.q.trim())}”${L.state !== "all" ? " in this state" : ""}.` : "No experiment in this state."}</div>`;
  return groups.map(([k, t, es]) => `<div class="xg-h st-${k}"><i></i>${t}<span>${es.length}</span></div><ul class="xl">${es.map((e) => expRow(e, actions(e))).join("")}</ul>`).join("");
}

function renderExpList() {
  const el = $("#ln-exp-list");
  if (!el) return;
  renderChips(1);
  setHTML(el, expListHTML((e) => { const s = e.summary;
    return `${e.active ? `<button type="button" class="small danger-ghost btn-ico" data-act="stop" data-exp="${e.expid}">${LI.stop}Stop…</button>`
        : s.total && s.completed === s.total ? ""
          : `<button type="button" class="small primary btn-ico" data-act="run" data-exp="${e.expid}" ${s.total ? "" : 'disabled title="No workflow yet"'}>${LI.play}${s.completed ? "Resume…" : "Launch…"}</button>`}
      <button type="button" class="small ghost btn-ico" data-act="tpl" data-exp="${e.expid}" title="Fill the New experiment form with the settings of ${e.expid}">${LI.copy}Reuse</button>
      <button type="button" class="small ghost icon" data-act="open" data-exp="${e.expid}" title="Open ${e.expid} in the Monitor" aria-label="Open ${e.expid} in the Monitor">${LI.ext}</button>`; }));
}

function openInMonitor(x) { switchApp("monitor"); selectExp(x); }
function onExpClick(e) {
  const a = e.target.closest("a[data-open]");
  if (a) { if (e.metaKey || e.ctrlKey) return; e.preventDefault(); openInMonitor(a.dataset.open); return; }
  const b = e.target.closest("button[data-act]");
  if (!b) return;
  const x = b.dataset.exp, ex = S.list.find((q) => q.expid === x);
  if (b.dataset.act === "open") { openInMonitor(x); return; }
  if (b.dataset.act === "tpl") { useTemplate(x); return; }
  if (b.dataset.act === "run") {
    const left = ex.summary.total - ex.summary.completed;
    confirmDialog({
      title: `${ex.summary.completed ? "Resume" : "Launch"} ${x}?`, icon: LI.play,
      body: `<dl class="dlg-facts"><dt>Experiment</dt><dd>${lnWhat(ex.conf)}${ex.description ? ` · ${esc(ex.description)}` : ""}</dd>
          <dt>Jobs</dt><dd><b>${left}</b> of ${ex.summary.total} still to do${ex.summary.failed ? ` · <b class="bad">${ex.summary.failed} failed</b> (Autosubmit retries them only if you reset them)` : ""}</dd></dl>
        <p class="note">Runs <span class="mono">autosubmit run ${x}</span> in its own systemd user unit on this host; output goes to <span class="mono">~/autosubmit/${x}_run.out</span>. Jobs will be submitted to the HPC.</p>`,
      ok: ex.summary.completed ? "Resume" : "Launch", onOk: async () => startTask(await lapi(`/api/launcher/run/${x}`)),
    });
  }
  if (b.dataset.act === "stop") {
    confirmDialog({
      title: `Stop ${x}?`, icon: LI.stop,
      body: `<p>Runs <span class="mono">autosubmit stop ${x}</span>: Autosubmit finishes its current loop and exits. Jobs already submitted keep running on the HPC unless you also cancel them.</p>
        <label class="switch dlg-switch"><input type="checkbox" id="dlg-cancel"><span class="track"></span><span>Also cancel queued and running jobs<span class="hint">autosubmit stop -c</span></span></label>`,
      ok: "Stop", danger: true,
      onOk: async () => startTask(await lapi(`/api/launcher/stop/${x}?cancel=${$("#dlg-cancel").checked}`)),
    });
  }
}

// ------------------------------------------------------------------ dialogs & tasks
function confirmDialog({ title, body, ok, onOk, danger, icon }) {
  const d = lnDialog("ln-dialog");
  d.oncancel = null;
  d.innerHTML = `<form method="dialog"><div class="dlg-head"><span class="dlg-ico ${danger ? "bad" : ""}">${icon || LI.check}</span><h3>${esc(title)}</h3></div>${body}<div class="dlg-err" id="dlg-err"></div>
    <div class="dlg-actions"><button value="cancel" type="submit">Cancel</button><button type="button" id="dlg-ok" class="${danger ? "danger" : "primary"}">${esc(ok)}</button></div></form>`;
  if (!d.open) d.showModal();
  $("#dlg-ok").focus();
  $("#dlg-ok").onclick = async () => {
    $("#dlg-ok").disabled = true;
    try { await onOk(); } catch (e) { $("#dlg-err").textContent = e.message; if ($("#dlg-ok")) $("#dlg-ok").disabled = false; }
  };
}

const taskTitle = (t) => ({ create: `Creating the experiment${t.expid ? ` · ${t.expid}` : ""}`, run: `Launching ${t.expid}`, stop: `Stopping ${t.expid}`,
  delete: `Deleting ${t.expid}`, cleanup: `Cleaning up the folders of ${t.expid}` }[t.kind] || t.kind);
const taskDone = (t) => ({ create: `${t.expid || "Experiment"} created`, run: `${t.expid} launched`, stop: `${t.expid} stopped`,
  delete: `${t.expid} deleted`, cleanup: `Folders of ${t.expid} cleaned up` }[t.kind] || t.kind);

function startTask(t) {
  L.task = t; L.taskHidden = false;
  showTask();
  renderTabs();
  clearInterval(L.poll);
  if (t.status !== "running") return;
  L.poll = setInterval(async () => {
    try { L.task = await api(`/api/launcher/tasks/${L.task.id}`); } catch { return; }
    showTask();
    if (L.task.status !== "running") {
      clearInterval(L.poll);
      if (L.taskHidden) toast(L.task.status === "done" ? taskDone(L.task) : `${taskTitle(L.task)}: failed (see Activity in the Launcher)`, L.task.status !== "done");
      load(); renderTasks(); renderDeleteList(); renderTabs();
    }
  }, 1000);
}
async function openTask(id) {   // from Activity: the steps and the output of an action, live if it is still running
  try { startTask(await api(`/api/launcher/tasks/${id}`)); } catch (e) { toast(`Cannot read this action: ${e.message}`, true); }
}

function showTask() {
  const t = L.task, d = lnDialog("ln-dialog");
  syncPill();
  if (L.taskHidden) return;   // hidden by the user: it keeps running; the pill and Activity bring it back
  const done = t.status === "done", failed = t.status === "failed", running = t.status === "running";
  const mark = (s) => (s === "done" ? LI.check : s === "failed" ? LI.cross : '<span class="spinner"></span>');
  const old = $("#task-log"), stick = !old || old.scrollHeight - old.scrollTop - old.clientHeight < 24, top = old?.scrollTop || 0;
  d.innerHTML = `<div class="task"><div class="dlg-head"><span class="dlg-ico ${failed ? "bad" : done ? "ok" : "run"}">${running ? '<span class="spinner"></span>' : failed ? LI.cross : LI.check}</span>
      <div><h3>${esc(done ? taskDone(t) : taskTitle(t))}</h3><div class="note">${failed ? "Failed" : done ? "Done" : "Running"} · started at ${fmtTime(t.started, false)} · ${fmtDur((t.finished || Date.now() / 1000) - t.started)}</div></div></div>
    <ol class="steps">${t.steps.map((s) => `<li class="${s.state}"><span>${mark(s.state)}</span>${esc(s.name)}</li>`).join("")}</ol>
    <pre class="log" id="task-log" tabindex="0" aria-label="Output of the commands">${esc(noAnsi(t.lines.join("\n")))}</pre>
    ${failed ? `<div class="dlg-err">${esc(t.error)}</div>` : ""}
    <div class="dlg-actions">
      ${done && t.kind === "create" ? `<button type="button" id="t-open">Open in the Monitor</button><button type="button" class="primary btn-ico" id="t-launch">${LI.play}Launch ${esc(t.expid)} now</button>` : ""}
      ${done && (t.kind === "run" || t.kind === "stop") ? `<button type="button" id="t-open">Open in the Monitor</button>` : ""}
      <button type="button" id="t-close">${running ? "Hide (keeps running)" : "Close"}</button></div></div>`;
  if (!d.open) d.showModal();
  const lg = $("#task-log"); lg.scrollTop = stick ? lg.scrollHeight : top;
  $("#t-close").onclick = () => { L.taskHidden = true; d.close(); syncPill(); };
  d.oncancel = () => { L.taskHidden = true; requestAnimationFrame(syncPill); };   // Esc
  if ($("#t-open")) $("#t-open").onclick = () => { L.taskHidden = true; d.close(); openInMonitor(t.expid); };
  if ($("#t-launch")) $("#t-launch").onclick = async () => {
    try { startTask(await lapi(`/api/launcher/run/${t.expid}`)); } catch (e) { toast(e.message, true); }
  };
}
function syncPill() {   // an action hidden while it runs stays one click away, on any page of the dashboard
  const t = L.task, show = !!t && t.status === "running" && L.taskHidden;
  let p = $("#ln-pill");
  if (!show) { p?.remove(); return; }
  if (!p) {
    p = document.createElement("button"); p.id = "ln-pill"; p.type = "button"; p.className = "task-pill";
    p.onclick = () => { L.taskHidden = false; showTask(); };
    document.body.append(p);
  }
  const last = t.steps[t.steps.length - 1]?.name || "";
  setHTML(p, `<span class="spinner"></span><span class="tp-main"><b>${esc(taskTitle(t))}</b><span>${esc(last)}</span></span><span class="tp-show">Show</span>`);
}

const TASK_VERB = { create: "Create", run: "Launch", stop: "Stop", delete: "Delete", cleanup: "Clean up the folders of" };
async function renderTasks() {
  if (!$("#ln-task-list")) return;
  let ts = L.tasks || [];
  try { ts = L.tasks = (await api("/api/launcher/tasks")).tasks; } catch { /* keep what was shown */ }
  setHTML($("#ln-task-list"), ts.length ? `<ul class="act-list">${ts.map((t) => { const last = noAnsi(t.error || t.lines[t.lines.length - 1] || "");
    return `<li><button type="button" class="act-row" data-task="${esc(t.id)}" title="Show the steps and the output of this action">
      <span class="act-ico ${esc(t.status)}">${t.status === "done" ? LI.check : t.status === "failed" ? LI.cross : '<span class="spinner"></span>'}</span>
      <span class="act-main"><span class="act-t"><b>${TASK_VERB[t.kind] || esc(t.kind)}</b> ${esc(t.expid || "a new experiment")}<span class="badge ${t.status === "done" ? "done" : t.status === "failed" ? "bad" : "active"}">${t.status === "done" ? "done" : t.status === "failed" ? "failed" : "running"}</span></span>
        <span class="act-d mono">${esc(last)}</span></span>
      <span class="act-when"><b>${fmtAgo(t.started)}</b><span>${fmtTime(t.started)}${t.finished ? ` · took ${fmtDur(t.finished - t.started)}` : ""}</span></span></button></li>`; }).join("")}</ul>`
    : `<div class="big-empty"><span class="be-ico">${TAB_ICON.activity}</span><b>Nothing yet</b><span>Experiments created, launched, stopped or deleted from this page are listed here, each with its steps and the output of the commands.</span></div>`);
}


// ------------------------------------------------------------------ delete experiments
async function renderDeleteList(refetch = true) {
  if (!$("#ln-del-list")) return;
  if (refetch || !L.leftovers) { try { L.leftovers = (await api("/api/launcher/leftovers")).leftovers; } catch { L.leftovers = L.leftovers || []; } }
  const left = L.leftovers, el = $("#ln-del-list");
  if (!el) return;
  renderChips(2);
  setHTML(el, `
    ${left.length ? `<div class="finding f-warn" style="margin-bottom:12px">${ICONS.warn}<div><b>Leftover folders</b> — these experiments were removed from Autosubmit but a folder could not be deleted:
      <ul class="recent" style="margin-top:6px">${left.map((x) => `<li><b>${esc(x.expid)}</b><span class="note">${x.kind === "store" ? "output store" : "HPC"}</span><span class="mono note">${esc(x.path)}</span>
        <button type="button" class="small" data-act="retry" data-exp="${esc(x.expid)}" style="margin-left:auto">Retry cleanup</button></li>`).join("")}</ul></div></div>` : ""}
    ${expListHTML((e) => (e.active ? `<span class="note xr-why">running · stop it first</span>`
      : `<button type="button" class="small danger-ghost btn-ico" data-act="delete" data-exp="${e.expid}">${LI.trash}Delete…</button>`))}`);
}

async function onDeleteClick(e) {
  const a = e.target.closest("a[data-open]");
  if (a) { if (e.metaKey || e.ctrlKey) return; e.preventDefault(); openInMonitor(a.dataset.open); return; }
  const b = e.target.closest("button[data-act]");
  if (!b || b.disabled) return;
  const x = b.dataset.exp;
  if (b.dataset.act === "retry") {
    confirmDialog({ title: `Retry deleting the leftover folders of ${x}?`, icon: LI.trash, body: `<p class="note">The folders were recorded when the deletion started; each is checked again before removing it.</p>`,
      ok: "Retry", danger: true, onOk: async () => startTask(await lapi(`/api/launcher/leftovers/${x}/retry`)) });
    return;
  }
  const d = lnDialog("ln-dialog");
  const head = (t) => `<div class="dlg-head"><span class="dlg-ico bad">${LI.trash}</span><h3>${t}</h3></div>`;
  d.oncancel = null;
  d.innerHTML = `<div>${head(`Delete ${esc(x)}?`)}<div class="series-empty"><div class="spinner"></div>Checking what would be deleted on this host and on the HPC…</div>
    <div class="dlg-actions"><button type="button" id="dl-cancel">Cancel</button></div></div>`;
  d.showModal();
  $("#dl-cancel").onclick = () => d.close();
  let p;
  try { p = await api(`/api/launcher/delete-plan/${encodeURIComponent(x)}`); }
  catch (err) { d.querySelector(".series-empty").outerHTML = `<div class="dlg-err">${esc(err.message)}</div>`; return; }
  if (!d.open) return;
  const r = p.remote;
  const remoteHtml = !r.path ? `<li><span class="note">No HPC folder recorded${r.error ? `: ${esc(r.error)}` : ""}.</span></li>`
    : !r.ok ? `<li><b style="color:var(--st-failed)">Will not be touched:</b> <span class="mono">${esc(r.path)}</span> — ${esc(r.error)}</li>`
    : !r.exists ? `<li><span class="mono">${esc(r.path)}</span> <span class="note">— already gone, nothing to delete</span></li>`
    : `<li><span class="mono">${esc(r.path)}</span> on ${esc(r.host)}<br><b>${fmtBytes(r.bytes)}</b> in ${r.files.toLocaleString()} files${r.partial ? " (count stopped early: there are more)" : ""}
        ${r.nc_files ? `<br><b style="color:var(--st-failed)">including ${r.nc_files.toLocaleString()} NetCDF outputs (${fmtBytes(r.nc_bytes)})</b>` : ""}
        <br><span class="note">contains: ${esc((r.top || []).join(", "))}</span></li>`;
  const s = p.store || {};
  const storeHtml = !s.ok ? `<li><b style="color:var(--st-failed)">Will not be touched:</b> <span class="mono">${esc(s.path)}</span> — ${esc(s.error)}</li>`
    : !s.exists ? `<li><span class="mono">${esc(s.path)}</span> <span class="note">— already gone, nothing to delete</span></li>`
    : `<li><span class="mono">${esc(s.path)}</span><br><b>${fmtBytes(s.bytes)}</b> in ${s.files.toLocaleString()} files
        ${s.nc_files ? `<br><b style="color:var(--st-failed)">including ${s.nc_files.toLocaleString()} NetCDF outputs (${fmtBytes(s.nc_bytes)})</b>` : ""}
        <br><span class="note">contains: ${esc((s.top || []).join(", "))}</span></li>`;
  d.innerHTML = `<form method="dialog">${head(`Delete ${esc(x)} forever?`)}
    <p>${esc(MODEL_NAMES[p.model] || p.model || "")} · ${esc(icsName(p.ics))}${p.description ? ` · ${esc(p.description)}` : ""}</p>
    ${p.blockers.length ? p.blockers.map((m) => `<div class="finding f-warn">${ICONS.warn}<div>${esc(m)}</div></div>`).join("") : ""}
    <div class="del-plan">
      <div><div class="chart-title">On this host — <span class="mono">autosubmit delete -f ${esc(x)}</span></div>
        <ul><li><span class="mono">${esc(p.local.path)}</span> · ${fmtBytes(p.local.bytes)} in ${p.local.files.toLocaleString()} files</li>${p.local.extra.map((t) => `<li>${esc(t)}</li>`).join("")}</ul></div>
      <div><div class="chart-title">On the HPC — working folder</div><ul>${remoteHtml}</ul></div>
      ${s.path ? `<div><div class="chart-title">On this host — output store (archived experiment)</div><ul>${storeHtml}</ul></div>` : ""}
    </div>
    <p class="note">Deletion runs in this order: Autosubmit first, then the HPC folder, then the output-store folder of an archived experiment. If a folder cannot be removed, it is listed as a leftover you can retry. If other tools (e.g. AIUQ-store) catalogue these outputs, re-sync them afterwards.</p>
    ${p.blockers.length ? "" : `<label class="ln-field dl-confirm"><span>Type <b class="mono">${esc(x)}</b> to confirm</span>
      <input type="text" id="dl-confirm" class="mono" autocomplete="off" spellcheck="false"></label>`}
    <div class="dlg-err" id="dlg-err"></div>
    <div class="dlg-actions"><button value="cancel" type="submit">Cancel</button>
      ${p.blockers.length ? "" : `<button type="button" class="danger" id="dl-ok" disabled>Delete forever</button>`}</div></form>`;
  if (p.blockers.length) return;
  const inp = $("#dl-confirm"), ok = $("#dl-ok");
  inp.focus();
  inp.addEventListener("input", () => { ok.disabled = inp.value.trim() !== x; });
  inp.addEventListener("keydown", (ev) => { if (ev.key === "Enter") ev.preventDefault(); });   // Enter neither closes the window nor deletes: the button does
  ok.onclick = async () => {
    ok.disabled = true;
    try { startTask(await lapi(`/api/launcher/delete/${encodeURIComponent(x)}`, { confirm: inp.value.trim() })); }
    catch (err) { $("#dlg-err").textContent = err.message; ok.disabled = false; }
  };
}
