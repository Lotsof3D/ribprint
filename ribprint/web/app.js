/* ribprint desktop app: talks to the local Python server. */
"use strict";
const KEY = new URLSearchParams(location.search).get("k") || "";
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];

async function api(path, body) {
  const opt = body === undefined
    ? { headers: { "X-Ribprint-Key": KEY } }
    : { method: "POST", headers: { "X-Ribprint-Key": KEY, "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch("/api/" + path, opt);
  const ct = r.headers.get("Content-Type") || "";
  if (ct.includes("json")) {
    const j = await r.json();
    if (!r.ok) { const e = new Error(j.error || ("HTTP " + r.status)); Object.assign(e, j); throw e; }
    return j;
  }
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.arrayBuffer();
}

// ---------- state ----------
const COLORS = { 1: [79, 163, 255], 2: [242, 201, 76], 3: [242, 153, 74], 4: [224, 49, 49], 5: [236, 72, 153],
  6: [0, 232, 255], // faint cartilage on the original slice, for review only
  7: [155, 231, 192], // the spinal canal, filled in
  // what the automatic steps added, when "show automatic fixes" is checked (10 + the step's code, seg.FIX_*):
  // filled insides of bones, bone joined across a gap, marrow space inside found bone, sealed rib ends,
  // thin bone walls, fitted discs, spine marrow. 13 and 15 are in both models: walls (15) are followed on the
  // scan, and the marrow space inside found bone (13) is colored in by the program.
  // 13 is deep blue: lime ran into cartilage and fitted discs with red-green color blindness, and they meet at the rib ends
  11: [168, 85, 247], 12: [34, 197, 94], 13: [0, 0, 160], 14: [0, 229, 192],
  15: [244, 114, 182], 16: [255, 176, 32], 17: [167, 139, 250],
  // both models: cartilage left out at a dark spot, and dark spots left as found
  18: [255, 255, 255], 19: [0, 0, 0] };
// a code this page has no color for: still drawn, never hidden, and named in the key under the slices
const OTHER_COLOR = [150, 90, 40];
// dark spots in the cartilage, said after every search. The last line is always there: no list says that every gap was seen
const cutWords = x => {
  if (x.dark_unknown) return " The number of dark spots in the cartilage couldn't be brought up to date, so it isn't given. Check the slices with “show automatic fixes” checked. Other gaps may still be hidden, even outside the marked spots.";
  const cut = (x.cartilage_cuts || []).length, unsure = (x.cartilage_dark_not_cut || []).length;
  return (cut ? ` The program left out cartilage at ${cut} dark spot(s). Some may be sound cartilage.` : "") +
    (unsure ? ` ${unsure} dark spot(s) in the cartilage were left as found, because the scan doesn't settle them.` : "") +
    (cut || unsure ? ` With “show automatic fixes” checked, the slices show ${[cut && "what was left out in white", unsure && "the spots left as found in black"].filter(Boolean).join(" and ")}. ` +
      "Compare them with the scan, colors off. Other gaps may still be hidden, even outside the marked spots." :
      " Gaps in the cartilage may still be hidden, even though no dark spot is marked.");
};
// found on the skin, never part of the model: metal (purple) and possible markers that aren't metal (teal)
const SKIN_NAMES = ["skin_metal", "skin_markers"];
// every scan starts with the model as found. It can print badly and look broken: said in step 4 and again at the export button
const AS_FOUND_PRINT = "Before you print: this model can have hollow bones, open rib ends, gaps and loose parts, and those can print badly. " +
  "They can come from the scan itself (faint bone or cartilage, noise). They are not a sign of an injury by themselves.";
const AS_FOUND_MORE = "Found bone and thin bone walls are followed on the scan, and the marrow space inside them is " +
  "colored in by the program. Your hand edits stay on top of either model.";
const AS_FOUND_SLIDERS = " The sliders that turn each fix up or down are not shown here, because this model has none of the fixes. " +
  "Choose “With the automatic fixes” to use them.";
const AS_FOUND_EXPORT = "You are saving the model as found. Hollow bones, open rib ends and loose parts in it can print badly. " +
  "They are not a sign of an injury by themselves. “With the automatic fixes” above usually prints more reliably.";
// said wherever gaps are counted. The same words are in app.html (3D model page), viewer.py (GAP_NOTE) and the README
const GAP_WHY = "A CT can't tell the soft tissue that holds ribs together from muscle, so the model doesn't show it. " +
  "The lowest front ribs often end free in the model. A gap in the model is not a sign of an injury by itself.";
const st = { info: null, pos: { x: 0, y: 0, z: 0 }, tool: "look", label: 2, hasLabels: false, z_range: [0, 0],
  busy: false, task: "", stale3d: false, summary: "", page: "scan", big: "", goView: false, fixRebuild: false };
let viewer3d = null, had3d = false;
let pieces3d = { gen: -1, names: [], ml: [] };   // the separate bones of the 3D preview, by number
// life-size X, Y, Z of the print in mm, only while it matches the model: { mm (without the metal at the skin),
// skinMm (with it), preview }. After an export only the size of what was saved is known.
let printSize = null;
// goes up whenever the print size shown stops holding (an edit, a height change, another model...).
// A preview or an export started before that never brings its size back.
let sizeGen = 0, jobSizeGen = 0;
function dropSize() { printSize = null; sizeGen++; }

function setLog(text, isErr) { const l = $("#log"); l.textContent = text; l.classList.toggle("err", !!isErr); l.title = text; }
const fmtMl = v => (v < 1 ? v.toFixed(1) : Math.round(v)) + " ml";
function fixWords() {
  const f = st.info && st.info.extra && st.info.extra.fixes_ml;
  if (!f) return "";
  const parts = [[f.filled, "filling bones"], [f.sealed, "sealing rib ends"], [f.bridged, "joining bone across gaps"],
    [f.pad, "fitting disc pads"], [f.marrow, "turning false discs back into bone"]].filter(([v]) => v > 0);
  // not among the fixes that guess, so the model as found has them too
  const seen = (f.wall || 0) + (f.inside || 0);
  const both = seen > 0 ? ` In both models: ${fmtMl(seen)} of thin bone walls, followed on the scan, and marrow space inside found bone, colored in by the program.` : "";
  if (!parts.length) return "Check the fix sliders for changes smaller than 0.01 ml." + both;
  const total = parts.reduce((a, [v]) => a + v, 0);
  return `The automatic fixes added ${fmtMl(total)}: ${parts.map(([v, w]) => fmtMl(v) + " " + w).join(", ")}. ` +
    "Check “show automatic fixes” under the slices to see where." + both;
}
const TURNED_DOWN_WHY = "Gaps and hollow spots those fixes would have closed can come from the scan itself " +
  "(faint bone or cartilage, noise), not from an injury.";
const fixInfo = () => (st.hasLabels && st.info && st.info.fix_sliders) || null;
const turnedDown = () => {
  const f = fixInfo();
  return !f || asFound() ? [] : Object.values(f.kinds).filter(k => k.kept < k.total).map(k => k.words);
};
const asFound = () => !!(st.hasLabels && st.info && st.info.model === "found");
// the model has changed: the 3D preview and the print size shown no longer match it
function markStale() { st.stale3d = true; dropSize(); }
function setModelPick() {
  const m = (st.info && st.info.model) || "found";
  for (const r of $$("input[name=model]")) r.checked = r.value === m;
}
function enable() {
  const open = !!(st.info && st.info.open), lab = st.hasLabels, idle = !st.busy;
  $("#modelPick").hidden = !lab;
  for (const r of $$("input[name=model]")) r.disabled = !idle;
  const down = turnedDown();
  $("#fixHint").textContent = !lab ? "" : asFound() ? AS_FOUND_PRINT
    : down.length ? "Turned down by hand: " + down.join(", ") + ". " + TURNED_DOWN_WHY : fixWords();
  $("#fixHint").classList.toggle("warnline", asFound() || down.length > 0);
  // the fix sliders: only for the model with the fixes, and usable while the 3D model rebuilds
  const fx = fixInfo(), fixBusy = st.busy && st.task !== "building the 3D preview";
  const anyFix = !!fx && Object.values(fx.kinds).some(k => k.total);
  $("#fixSliders").hidden = !lab || asFound() || !anyFix;
  $("#foundMore").hidden = $("#exportHint").hidden = !asFound();
  $("#foundMore").textContent = asFound() ? AS_FOUND_MORE + (anyFix ? AS_FOUND_SLIDERS : "") : "";
  $("#exportHint").textContent = asFound() ? AS_FOUND_EXPORT : "";
  for (const r of $$("#fixRows input")) r.disabled = fixBusy;
  $("#btnFixAuto").hidden = !fx || fx.auto;
  $("#btnFixAuto").disabled = fixBusy;
  $("#btnExport").textContent = !lab ? "Export print files…" : asFound() ? "Export print files (as found)…" : "Export print files (with the fixes)…";
  $("#c_fixes").disabled = !lab;
  $("#c_faint").disabled = !lab || st.info?.modality !== "CT";
  $("#faintHint").hidden = $("#c_faint").disabled || !$("#c_faint").checked;
  if (!$("#faintHint").hidden) $("#faintHint").textContent = $("#c_overlay").checked
    ? `Cyan marks detected cartilage below ${st.info.settings.cart_lo_hu} HU on the original CT. Noise can also cause this. The model stays unchanged.`
    : "Turn on show colors to see the highlights.";
  $("#fixKey").hidden = !(lab && $("#c_fixes").checked);
  if (!lab) dropSize();
  updatePrintSize();
  for (const id of ["#btnOpen", "#btnOpenFile", "#menuOpen", "#menuFile", "#btnGo", "#series"]) $(id).disabled = !idle;
  $("#processing").disabled = !idle;
  updateSearchControls();
  $("#btnFind").disabled = !open || !idle;
  $("#btnAnon").disabled = $("#btnNrrd").disabled = !open || !idle;
  $("#privateReport").hidden = !open || !idle;
  $("#btnInspect").disabled = !lab || !idle;
  if (!idle || !lab) clearProbe();
  for (const id of ["#btnPreview", "#btnExport", "#btnUndo", "#btnClear", "#btnSpecks"]) $(id).disabled = !lab || !idle;
  // say why a button is gray, and what to press next
  const why = !open ? "Open a scan first" : !lab ? "Turns on once step 1 has found bone and cartilage" : "";
  for (const id of ["#btnPreview", "#btnExport", "#btnUndo", "#btnClear"]) $(id).title = why;
  $("#btnFind").title = open ? "" : "Open a scan first";
  $("#tabView").disabled = !had3d;
  $("#tabView").title = had3d ? "The 3D model, full screen" : "Turns on once the 3D model has been built";
  $("#btnFull").disabled = !had3d;
  for (const v of views) v.enlarge.disabled = !open && !st.big;
  $("#btnPreview").classList.toggle("nudge", lab && idle && (st.stale3d || !had3d));
  $("#previewHint").textContent = !open ? "" : !lab ? "Turns on once step 1 has found bone and cartilage." :
    !had3d ? "Press it to see the model in 3D." : st.stale3d ? "The 3D model is out of date. Press this to show your latest changes. Until then a click on the old model still finds that spot on the slices." :
    "";
  $("#t3d").textContent = had3d
    ? (st.stale3d ? (st.tool === "blob" ? "out of date · press “Update 3D preview” before deleting"
        : "out of date · press “Update 3D preview” to show your latest changes · a click still finds that spot on the slices")
      : st.tool === "blob" ? "click a bone to delete it (it turns red first) · drag to turn · Ctrl+Z undoes"
      : "click the model to see that spot on the slices · drag to turn · scroll to zoom")
    : !open ? "the 3D model appears here once a scan is open"
    : st.busy ? "the 3D model appears here when the work is done"
    : !lab ? "press “Find bone and cartilage” (step 1) to make the 3D model"
    : "press “Update 3D preview”";
}

// ---------- dialog (instead of browser pop-ups) ----------
function ask(text, value, withInput = true) {
  return new Promise(res => {
    $("#dlgText").textContent = text;
    const inp = $("#dlgInput"); inp.hidden = !withInput; inp.value = value || "";
    $("#dialog").hidden = false; if (withInput) inp.focus();
    // a yes/no question has no input box to type in, so Enter and Escape are heard on the page
    const keys = e => {
      if (e.key === "Enter") { e.preventDefault(); e.stopImmediatePropagation(); done(true); }
      if (e.key === "Escape") { e.preventDefault(); e.stopImmediatePropagation(); done(null); }
    };
    const done = v => {
      $("#dialog").hidden = true; $("#dlgOk").onclick = $("#dlgCancel").onclick = null; inp.onkeydown = null;
      document.removeEventListener("keydown", keys, true); res(v);
    };
    $("#dlgOk").onclick = () => done(withInput ? inp.value.trim() : true);
    $("#dlgCancel").onclick = () => done(null);
    inp.onkeydown = e => { if (e.key === "Enter") done(inp.value.trim()); if (e.key === "Escape") done(null); };
    if (!withInput) document.addEventListener("keydown", keys, true);
  });
}
async function chooseFolder(title, files = false) {
  const what = files ? "file" : "folder";
  setLog(`Choose a ${what} in the window that opened…`);
  let r = { available: false };
  try { r = await api("pick_folder", { title, files }); } catch (e) { /* fall through to typing */ }
  if (r.available && r.folder) return r.folder;
  if (r.available && !r.folder) { setLog(`No ${what} chosen.`); return null; }
  return ask(title + ` (type or paste the full ${what} path)`, "");
}

// ---------- background jobs ----------
// What each job is called on screen, and how long it usually takes when the app
// can't work it out from the scan's size (s.usual, [shortest, longest] seconds).
const TASKS = {
  "opening the scan": ["Opening the scan", "usually under a minute"],
  "finding tissues": ["Finding bone and cartilage", "usually 2 to 10 minutes, longer for detailed scans or older computers"],
  "building the 3D preview": ["Building the 3D model", "usually under a minute"],
  "exporting": ["Making the print files", "usually 1 to 3 minutes"],
  "saving the scan": ["Saving the scan as one file", "compressing the pictures"],
  "saving the private report": ["Saving the private report with your scan", "compressing the pictures"],
  "making an anonymous copy": ["Copying the scan without patient details", "usually under a minute"],
};
const TASK_OF = { open: "opening the scan", find: "finding tissues", preview: "building the 3D preview",
  nrrd: "saving the scan", private_report: "saving the private report",
  export: "exporting", anonymize: "making an anonymous copy" };
const NEXT = { find: "find bone and cartilage", preview: "build the 3D model" };
let polling = false;
let chain = [];   // jobs that start by themselves when this one finishes: [path, body]
const sleep = ms => new Promise(r => setTimeout(r, ms));
const clock = sec => { sec = Math.max(0, Math.round(sec || 0)); return Math.floor(sec / 60) + ":" + String(sec % 60).padStart(2, "0"); };

// ---------- watching the search: while bone and cartilage are being found, the
// top-down view steps up and down through the scan (the line in the front and side
// views shows where), with what has been found so far colored in. The colors are
// only a preview: when the search ends, stops or fails, every view is loaded again
// from the real result. Clicking or scrolling a view hands the views back to the user. ----------
const SWEEP_MS = 150;
const sweep = { timer: null, active: false, held: false, gen: -1, dir: 1, back: null, loading: false };
function startSweep() {
  if (sweep.active || !st.info || !st.info.open) return;
  const nz = st.info.shape[0];
  sweep.active = true; sweep.held = false; sweep.loading = false;
  sweep.back = { ...st.pos }; sweep.gen = -1; sweep.dir = 1;
  st.pos.z = 0;
  const stepBy = Math.max(1, Math.round(nz / 50));     // one pass takes about 7 seconds
  sweep.timer = setInterval(async () => {
    if (sweep.loading || document.hidden) return;     // a slow computer, or the window is hidden: skip a frame
    let z = st.pos.z + sweep.dir * stepBy;
    if (z >= nz - 1 || z <= 0) { sweep.dir = -sweep.dir; z = Math.max(0, Math.min(nz - 1, z)); }
    st.pos.z = z;
    sweep.loading = true;
    try {
      await loadSlice(views.find(v => v.axis === "z"));
      for (const v of views) if (v.axis !== "z") drawView(v);
    } catch (_) { /* the job just ended */ } finally { sweep.loading = false; }
  }, SWEEP_MS);
}
function sweepFound(gen) {   // something new was found: show it in the views the sweep isn't moving
  if (!sweep.active || gen === sweep.gen) return;
  sweep.gen = gen;
  for (const v of views) if (sweep.held || v.axis !== "z") loadSlice(v).catch(() => {});
}
function holdSweep() {       // the user clicked or scrolled a view: stop moving it, and stay where they look
  if (!sweep.timer) return;
  clearInterval(sweep.timer); sweep.timer = null; sweep.back = null; sweep.held = true;
}
function stopSweep() {       // the job ended (done, stopped or failed): show the real result again
  if (!sweep.active) return;
  if (sweep.timer) clearInterval(sweep.timer);
  sweep.timer = null; sweep.active = false; sweep.held = false;
  if (sweep.back) st.pos = sweep.back;
  sweep.back = null;
  refreshAll();
}

// "usually about 2 to 5 minutes for this scan", from the scan's size. Past the longest
// usual time it says so, so a slow computer doesn't look frozen.
function usualText(s, usual) {
  const u = s.usual;
  if (!u) return usual ? ` (${usual}).` : ".";
  const [lo, hi] = u, a = Math.max(1, Math.round(lo / 60)), b = Math.max(2, Math.ceil(hi / 60));
  if (s.elapsed > Math.max(60, hi) + 30)
    return ". This is taking longer than usual, but it is still working. Slower or busy computers, and very detailed scans, can take a lot longer.";
  if (hi <= 60) return " (usually under a minute).";
  return ` (usually ${a < b ? `about ${a} to ${b}` : `about ${b}`} minutes for a scan this size, longer on older or busy computers).`;
}
function setBusy(b) { st.busy = b; if (!b) st.task = ""; document.body.classList.toggle("busy", b); enable(); }
function showWork(s) {   // the "working on it" box over the views
  if (!s.compute) $("#workMemory").textContent = s.task === "opening the scan" ? seriesSummary : "";
  st.task = s.task;
  const [title, usual] = TASKS[s.task] || [s.task, ""];
  const [done, text] = s.progress || [null, ""];
  const w = $("#work"); w.hidden = false; w.classList.remove("err");
  // while finding tissues the box moves to a corner so the slices can be watched
  const live = s.task === "finding tissues";
  // a 3D rebuild after moving a fix slider stays in the corner too, so the sliders can still be moved
  w.classList.toggle("live", live || (s.task === "building the 3D preview" && st.fixRebuild));
  if (live) { startSweep(); if (s.live) sweepFound(s.live); } else stopSweep();
  $("#workLive").textContent = live && s.waiting ? "The colors on the slices are still the last result." : live ? "The colors on the slices are only what's been found so far, not the finished result. Click or scroll a view to look around." : "";
  $("#workTitle").textContent = title + "…";
  const known = typeof done === "number";
  $("#workBar").parentElement.classList.toggle("unknown", !known);
  $("#workBar").style.width = known ? Math.max(3, Math.round(100 * done)) + "%" : "";
  $("#workStep").textContent = text || "Starting…";
  $("#workTime").textContent = clock(s.elapsed) + " so far" + usualText(s, usual);
  const next = chain.map(([p]) => NEXT[p]).filter(Boolean);
  $("#workNext").textContent = next.length ? "Then it will " + next.join(", then ") + " by itself." : "";
  const b = $("#btnStop"); b.textContent = "Stop"; b.hidden = !s.can_stop; b.disabled = false;
}
function showProblem(title, text, hint = "You can try again, or try other settings.") {
  stopSweep();
  const w = $("#work"); w.hidden = false; w.classList.add("err"); w.classList.remove("live");
  $("#workMemory").textContent = "";
  $("#workLive").textContent = "";
  $("#workTitle").textContent = title; $("#workStep").textContent = text;
  $("#workTime").textContent = hint;
  $("#workNext").textContent = "";
  const b = $("#btnStop"); b.textContent = "Close"; b.hidden = false; b.disabled = false;
  $("#btnProblemReport").hidden = false;
}
$("#btnStop").onclick = async () => {
  if ($("#work").classList.contains("err")) { $("#work").hidden = true; $("#btnProblemReport").hidden = true; return; }
  chain = []; dropRebuild();
  $("#btnStop").disabled = true; $("#workNext").textContent = "";
  try { await api("stop", {}); } catch (_) { /* it already finished */ }
  if (wakePoll) wakePoll();      // look again right away: the app is free as soon as Stop is pressed
};
// After Stop the app has everything as it was before the stopped step, so show that again: opening a
// scan had cleared the views, and a search or a rebuild had marked the 3D model as out of date.
async function showAsBefore(s) {
  await sendChanges();
  dropRebuild();       // Stop means stop: the model is shown as out of date instead of being built again by itself
  if (s.task === "opening the scan") {
    $("#printSkin").checked = beforeStep.printSkin;
    ({ on: $("#makeStand").checked, words: $("#standWords").value, typed: standTyped } = beforeStep.stand); showStand();
    // the page names the scan it shows. With none open, the one stopped can be picked again
    if (s.has_scan) nameScan(openScan); else $("#series").selectedIndex = -1;
  }
  if (!s.has_scan) return;
  const reopened = !st.info, size = sizeGen, fix = fixGen;
  st.hasLabels = s.has_labels;
  await loadInfo(reopened);
  if (reopened && s.has_labels) showNotice(st.info.extra.warnings || []);
  const r = await load3d();
  if (!r.parts.length && viewer3d && had3d) { await viewer3d.setParts([], false); had3d = false; setPage("scan"); }
  // the last export's buttons, only while its files are of the model on screen
  $("#exportDone").hidden = !(beforeStep.exportDone && st.info.export_current && size === sizeGen && fix === fixGen);
}
// A height or fix slider moved a moment ago may not have reached the app yet. Send it and wait for
// the answer, so what is asked for next (the model, its size, whether it is up to date) takes it in.
const changing = () => !!(rangeSend || rangeSending || fixInFlight);
async function sendChanges() {
  while (changing()) await (fixInFlight ? fixSending : sendRange());
}
// The 3D model as the app has it, shown as out of date unless nothing has changed since it was
// built. A change made while it is fetched and drawn isn't in the app's answer, but it moves sizeGen
// or fixGen.
async function load3d() {
  await sendChanges();
  const gen = sizeGen, fix = fixGen, r = await api("preview");
  r.parts = r.parts || [];
  if (r.parts.length) { await show3d(r, had3d, gen); st.stale3d = !r.current || sizeGen !== gen || fixGen !== fix; }
  return r;
}

// What the tissue search ran on. An NVIDIA card only does the same sums faster: the model is the
// same either way, and the card is checked against the CPU at the start of every search.
const PROCESSING_HINT = $("#computeInfo").textContent;    // the page's own words, until there is a search to tell of
function computeWords(c, running) {
  const n = (c.blur || 0) + (c.grow || 0), steps = n === 1 ? "1 step" : n + " steps";
  if (c.reason) return "switched to the CPU: " + c.reason + (n ? " (after " + steps + " on the graphics card)" : "") + ". The result is the same.";
  if (c.device) return running ? steps + " on the graphics card so far (" + c.device + ")"
    : n ? steps + " ran on the graphics card (" + c.device + "), the rest on the CPU."
    : "on the CPU. The graphics card (" + c.device + ") was ready, but no step was big enough to need it.";
  if (c.no_gpu) return "on the CPU (no NVIDIA graphics card found).";
  return c.mode === "cpu" ? "on the CPU (“CPU only” was selected)." : "on the CPU.";
}
function showCompute(s) {
  const c = s.compute || {};
  const items = [];
  const gb = mb => (mb / 1024).toFixed(1);
  if (s.ram_mb) items.push("ribprint is using " + gb(s.ram_mb) + " GB of memory");
  if (c.backend) {
    const running = s.busy && s.task === "finding tissues";
    $("#computeInfo").textContent = (running ? "This search: " : "Last search: ") + computeWords(c, running);
    if (running && (c.device || c.reason)) {
      items.push(computeWords(c, true));
      if (c.free_mb != null) items.push("graphics memory free " + gb(c.free_mb) + " of " + gb(c.total_mb) + " GB");
    }
  } else if (!s.busy) $("#computeInfo").textContent = PROCESSING_HINT;
  if (s.task === "opening the scan" && seriesSummary) items.unshift(seriesSummary);
  $("#workMemory").textContent = items.join(" · ");
}
let wakePoll = null;
let beforeStep = { exportDone: false, printSkin: false, stand: {} };     // what start() puts away, for a Stop to bring back
async function waitForJob() {
  if (polling) return;
  polling = true; setBusy(true);
  let s = null, misses = 0;
  try {
    for (;;) {
      try { s = await api("status"); misses = 0; } catch (e) {
        if (++misses > 8) { s = null; break; }
        await sleep(1000); continue;
      }
      showCompute(s);
      if (s.log && s.log.length) setLog(s.log[s.log.length - 1]);
      if (!s.busy) { stopSweep(); break; }
      showWork(s);
      await Promise.race([sleep(500), new Promise(done => { wakePoll = done; })]);
    }
    if (!s) {
      chain = []; showProblem("ribprint stopped answering", "Close ribprint and start it again.", "Your scan files are not changed.");
    } else if (s.error) {
      if (s.task === "building the 3D preview" || s.task === "exporting") dropSize();
      if (s.task === "building the 3D preview" && viewer3d && had3d) {   // never leave an old model up after a failed one
        await viewer3d.setParts([], false); had3d = false; if (st.page === "view") setPage("scan");
      }
      chain = []; showProblem("Something went wrong while " + s.task, s.error,
        "You can try again or try other settings. If it keeps happening, a troubleshooting report helps find the cause " +
        "(it has no scan or patient details; please don't share screenshots of your scan).");
      setLog("Problem while " + s.task + ": " + s.error, true);
    } else if (s.stopped) {
      chain = []; $("#work").hidden = true;
      await showAsBefore(s);
      // a search that finished just before this step still has its results (and gaps) to tell of
      setLog((st.summary ? st.summary + " " : "") + "Stopped. Nothing was changed by the step you stopped." + (fixNote ? " " + fixNote : ""));
      st.summary = "";
    } else {
      await afterJob(s);
    }
  } catch (e) {
    chain = []; showProblem("Something went wrong", e.message);
  } finally { polling = false; stopSweep(); }
  if (!chain.length && !(s && !s.error && !s.stopped && s.task === "building the 3D preview")) st.goView = false;
  if (chain.length) { const [path, body] = chain.shift(); return start(path, body); }
  st.fixRebuild = false;
  if (rebuild3d) {
    // a fix slider moved while this ran: build the 3D model again so it matches (not after a failure or Stop)
    rebuild3d = false;
    if (s && !s.error && !s.stopped && had3d) { st.fixRebuild = true; return start("preview", {}); }
  }
  if (!$("#work").classList.contains("err")) $("#work").hidden = true;
  setBusy(false);
}
async function start(path, body) {
  // a new scan, search or export: the last export's buttons go until a new export is saved in full
  fixNote = "";             // told already, and no part of this step
  beforeStep = { exportDone: !$("#exportDone").hidden, printSkin: $("#printSkin").checked,
    stand: { on: $("#makeStand").checked, words: $("#standWords").value, typed: standTyped } };
  if (path === "open" || path === "find" || path === "export") $("#exportDone").hidden = true;
  if (path === "open") $("#printSkin").checked = false;   // printing the markers is chosen anew for each scan
  if (path === "open") { $("#makeStand").checked = standTyped = false; showStand(); }     // a stand is chosen anew too, and its words start as the title again
  showWork({ task: TASK_OF[path] || path, progress: [null, "Starting…"], elapsed: 0, can_stop: false });
  setBusy(true);
  await sendChanges();        // the step is of the model as the sliders have it
  if (path === "preview") dropRebuild();     // this is that rebuild
  jobSizeGen = sizeGen;
  try { await api(path, typeof body === "function" ? body() : body); } catch (e) {
    if (e.busy) {                      // something else is still running: wait for that
      await waitForJob();
      return path === "nrrd" || path === "private_report" ? start(path, body) : undefined;   // never drop a save unsaid
    }
    chain = []; showProblem("Could not start: " + ((TASKS[TASK_OF[path]] || [path])[0]).toLowerCase(), e.message);
    setBusy(false); return;
  }
  await waitForJob();
}
async function afterJob(s) {
  if (s.task === "opening the scan") {
    openScan = opening;
    await loadInfo(true);
  } else if (s.task === "finding tissues") {
    await sendChanges();
    // the starting height may have changed too (a whole-body scan starts as just the chest)
    st.hasLabels = true; markStale(); await loadInfo(false);
    const x = st.info.extra || {};
    const out = x.left_out || {}, gone = [];
    if (out.shoulders_ml > 0) gone.push("the shoulder blades, collar bones and arms");
    if (out.contrast_ml > 0) gone.push(`blood and organs made bright by contrast dye (such as the heart, big blood vessels and kidneys, ${Math.round(out.contrast_ml)} ml)`);
    if (out.dye_ml > 0) gone.push("contrast dye in the bowel");
    const metal = x.metal || {};
    const skinText = metal.skin_pieces > 0 ? ` ${metal.skin_pieces} piece(s) of metal on the skin (skin markers, ECG leads ` +
      "or pads): shown in purple in 3D, not part of the model, and printed only if you check “Print the markers and metal " +
      "on the skin” in step 4." : metal.skin_ml > 0 ? " Left out metal at the skin (such as ECG leads)." : "";
    const mk = x.skin_markers || {};
    const markerText = mk.pieces > 0 ? ` ${mk.pieces} possible skin marker(s) that aren't metal (like a vitamin capsule ` +
      "or a plastic marker): shown in teal in 3D. They are picked out by size, shape and brightness only, so check each " +
      "one on the slices: a lump on the skin can be something else, and a marker can be missed." : "";
    if (metal.with_dye_ml > 0) gone.push("contrast dye as bright as metal");
    // no repair is silent: every gap is counted here, joined ones are green on the slices, and
    // report.json lists where each one is
    const open = (x.cartilage_gaps_open || []).length, joined = (x.bone_joins || []).length;
    const gaps = (open ? ` ${open} short cartilage gap(s) were left open.` : "") +
      (joined ? ` ${joined} bone gap(s) were joined` + (asFound() ? " in the model with the automatic fixes, and are open in this one." :
        " (green on the slices with “show automatic fixes” checked).") : "") +
      (open || joined ? " A gap can be real, or faint tissue the scan didn't show, so compare the model with the slices. " + GAP_WHY : "") + (cutSaid = cutWords(x));
    const nj = (x.spine_joints || []).length, thinDiscs = (x.spine_joints || []).filter(j => j.seen === "line").length;
    const spineNote = (nj ? ` Found ${nj} joint(s) between vertebrae` +
      (thinDiscs ? `, ${thinDiscs} of them with a disc too thin to show as a gap (drawn from its dark line on the scan)` : "") + "." : "") +
      ((x.spine_notes || []).length ? " On the spine, worth a look: " + x.spine_notes.join(" ") : "");
    setModelPick();
    const metalText = metal.pieces ? `, ${metal.pieces} metal piece(s) (pink on the slices, gray in 3D)` : "";
    const canalText = x.canal && x.canal.words ? " " + x.canal.words : "";
    st.summary = `Found ${x.discs ?? 0} spinal discs, ${x.calcium_spots ?? 0} possible calcium spot(s)${metalText}.` + gaps + skinText + markerText +
      spineNote + canalText + (gone.length ? ` Left out ${gone.join(" and ")}.` : "") + (x.chest_only ? " Kept the chest height." : "");
    setLog(st.summary + " Check the slices and touch up anything that's off.");
    showNotice(x.warnings || []);
  } else if (s.task === "building the 3D preview") {
    // out of date already: the model changed while this was built (say the height sliders moved),
    // so it is shown as that, never as the model
    const r = await load3d();
    if (!r.parts.length) markStale();
    if (st.goView) { st.goView = false; setPage("view"); }
    setLog((st.summary ? st.summary + " " : "") + (st.stale3d && (rebuild3d || rebuildTimer)
      ? "Updating the 3D model to match the fix sliders…"
      : !st.stale3d
      ? `3D model built, ${asFound() ? "as found" : "with the automatic fixes"}. Check thin walls and gaps on the original slices before printing.` + (r.left_out ? " " + r.left_out : "")
      : "The model changed while the 3D preview was being built, so it doesn't show your latest changes. Press “Update 3D preview” again."));
    st.summary = "";
  } else if (s.task === "saving the scan" || s.task === "saving the private report") {
    setLog(s.result.message);
    if ($("#notice").hidden) showNotice([]);
    const saved = document.createElement("p");
    saved.textContent = s.result.message;
    $("#noticeText").append(saved);
    $("#notice").hidden = false;
  } else if (s.task === "making an anonymous copy") {
    setLog(s.result && s.result.message ? s.result.message : "Made the copy without patient details.");
    if (s.result && s.result.skipped) showNotice([s.result.skipped]);
  } else if (s.task === "exporting") {
    const res = s.result || {};
    // the size of what was saved, only if the model is still the one saved (no edit or height
    // change since the export started), and only for the choice it was saved with
    if (res.size_mm && res.current && jobSizeGen === sizeGen) {
      const mm = res.size_mm.map(v => v / res.scale);
      printSize = res.size_covers === "both" ? { mm, skinMm: mm, preview: false }
        : res.size_covers === "with_skin_metal" ? { skinMm: mm, preview: false } : { mm, preview: false };
    }
    // with the warnings about the scan, which the box may still be showing
    const told = [...(res.stand && !res.stand.made ? [res.stand.note] : []), ...(res.print_warnings || [])];
    // (a box still open can be about the export before this one)
    if (told.length || !$("#notice").hidden) showNotice([...told, ...((st.info && st.info.extra || {}).warnings || [])]);
    setLog((res.model === "found" ? "Saved the model as found, before the automatic fixes. "
             : res.turned_down && res.turned_down.length
             ? "Saved the model with the automatic fixes, some of them turned down (" + res.turned_down.join(", ") + "). "
             : "Saved the model with the automatic fixes. ") +
           "Saved print_model.3mf (ribs, spine, cartilage, discs, spinal canal, calcium and metal, those there are, each a separate part " +
           "that can have its own filament in your slicer), " +
           "the STL files and viewer.html in a new folder of their own: " + (s.result ? s.result.folder : "inside the chosen folder") + ".");
    showExportDone(res);
  }
  enable();
}

// ---------- after an export: reveal the folder, and an optional print service link ----------
// The link only opens the service's page in the web browser (the address is set in
// ribprint/links.py; nothing is added to it). Nothing is uploaded: people choose on
// that page whether to attach print_model.3mf and report.json. Never the scan.
let printService = { available: false };
api("print_service").then(r => { printService = r || printService; }).catch(() => {});
function showExportDone(res) {
  const files = res.files || [];
  if (!res.folder || !files.length) { $("#exportDone").hidden = true; return; }
  const has3mf = files.includes("print_model.3mf");
  const which = res.model === "found" ? "The model as found is saved in a new folder" : "The model with the automatic fixes is saved in a new folder";
  $("#exportDoneText").textContent = which + (has3mf
    ? ": print_model.3mf for your slicer, plus report.json, the STLs and viewer.html."
    : " (the STLs and viewer.html).");
  if (res.hollows_filled) $("#exportDoneText").textContent += " " + res.hollows_filled.note;
  if (res.stand) $("#exportDoneText").textContent += " " + res.stand.note;
  $("#printService").hidden = !(has3mf && printService.available);
  $("#exportDone").hidden = false;
}
$("#btnReveal").onclick = () => {
  api("reveal_export", {}).then(r => {
    if (!r.opened) setLog("Couldn't open the export folder. It's the folder named in the message above, inside the folder you chose.", true);
  }).catch(() => {});
};
$("#btnPrintService").onclick = () => {
  api("open_print_service", {}).then(r => {
    if (!r.opened) setLog("Couldn't open the web browser for the print request page.", true);
  }).catch(() => {});
};

// ---------- warnings about the scan (a yellow box over the views until dismissed) ----------
function showNotice(list) {
  const box = $("#notice"), t = $("#noticeText");
  t.innerHTML = "";
  for (const w of list) { const p = document.createElement("p"); p.textContent = w; t.append(p); }
  box.hidden = !list.length;
}
$("#btnNotice").onclick = () => { $("#notice").hidden = true; };

// ---------- opening ----------
let seriesSummary = "";
// the scan on screen and the one being opened: { folder, series (all those found there), index (the one chosen) }
let openScan = null, opening = null;
// Put a scan's folder and series in the boxes at the top (null: an open scan this page has no names for)
function nameScan(scan) {
  $("#folderPath").value = scan ? scan.folder : "";
  const sel = $("#series"), series = scan ? scan.series : []; sel.innerHTML = "";
  for (const s of series) {
    const o = document.createElement("option"); o.value = s.uid;
    const label = `${s.slices} slices · ${s.modality} · ${s.slice_mm ? s.slice_mm + " mm" : ""} ${s.description || ""}`;
    o.textContent = s.recommendation ? `Recommended · ${label} · ${s.recommendation}` : label;
    o.title = o.textContent;
    sel.append(o);
  }
  sel.hidden = series.length < 2;
  if (!series.length) return;
  sel.selectedIndex = scan.index;
  sel.title = series[scan.index].recommendation || "Switch scan series";
  sel.onchange = () => openSeries({ ...scan, index: sel.selectedIndex });
}
function keepName() { if (st.info && st.info.open) nameScan(openScan); }     // nothing was opened: the scan on screen is still the last one
async function openFolder(folder, singleFile = false) {
  if (!folder || st.busy) return;
  $("#folderPath").value = folder;
  let series = [];
  seriesSummary = "";
  const started = performance.now();
  const describeSearch = () => {
    showWork({
      task: singleFile ? "Checking the scan file" : "Looking for the best scan",
      progress: [null, singleFile ? "Reading the file's header before opening the scan." :
        "Checking scan headers and comparing grain in similar series. You can switch series after the scan opens."],
      elapsed: Math.floor((performance.now() - started) / 1000), can_stop: false
    });
    $("#workNext").textContent = "Then it will open the scan, find bone and cartilage, and build the 3D model by itself.";
  };
  describeSearch();
  const timer = setInterval(describeSearch, 500);
  setBusy(true);
  try { series = (await api("list_series", { folder })).series; } catch (e) {
    showProblem("Could not open that", e.message, "Check the folder or file, then choose it again."); setLog(e.message, true); keepName(); setBusy(false); return;
  } finally { clearInterval(timer); }
  if (!series.length) {
    const msg = "No CT/MRI scan found there. Pick a DICOM folder (try one level up or down), or a .nrrd, .nii.gz or .mha scan file.";
    showProblem("No scan found there", msg, "Use “Open scan folder…” or “Open scan file…” to choose again."); setLog(msg, true); keepName(); setBusy(false); return;
  }
  await openSeries({ folder, series, index: 0 });
}
// Opening a scan also finds bone and cartilage and builds the 3D model, one after another.
async function openSeries(scan) {
  const { folder, series, index } = scan, entry = series[index];
  setBusy(true);
  await sendChanges();       // a slider moved a moment ago was of the scan still on screen
  opening = scan;
  nameScan(scan);
  seriesSummary = (series.length === 1 ? "One scan found" : series.length + " series found") +
    " · " + (entry.modality || "Scan") + " · " + entry.slices + " slices" +
    (entry.recommendation ? " · " + entry.recommendation : "");
  clearProbe();
  st.info = null;
  $("#searchAdvice").hidden = true;
  for (const v of views) {
    v.asked = (v.asked || 0) + 1;
    v.img = v.meta = v.fit = null; v.other = false;
    v.title.textContent = "";
    drawView(v);
  }
  $("#otherKey").hidden = true;
  st.hasLabels = false; st.stale3d = false; st.summary = ""; showNotice([]);
  if (viewer3d && had3d) await viewer3d.setParts([], false);
  had3d = false; setPage("scan"); setBig(""); st.goView = true;
  chain = [["find", findSettings], ["preview", {}]];
  await start("open", { folder, series_uid: entry.uid });
}
$("#btnOpen").onclick = async () => openFolder(await chooseFolder("Choose the scan folder"));
$("#btnOpenFile").onclick = async () => openFolder(await chooseFolder("Choose the scan file (.nrrd, .nii.gz, .mha)", true), true);
$("#btnGo").onclick = () => openFolder($("#folderPath").value.trim());
$("#folderPath").onkeydown = e => { if (e.key === "Enter") $("#btnGo").click(); };

function showSearchAdvice() {
  const info = st.info, x = info.extra, search = x?.cartilage_search;
  $("#searchAdvice").hidden = !st.hasLabels || !search || info.modality !== "CT";
  if ($("#searchAdvice").hidden) return;
  const grain = x.grain_hu == null ? "Noise unknown" : `Noise ~${x.grain_hu} HU`;
  const status = search.noise_compensated ? "compensation applied" :
    !info.settings.auto_cart_noise ? "compensation off" : "standard search";
  const open = (x.cartilage_gaps_open || []).length, joins = (x.bone_joins || []).length;
  // bone joins turned down with their slider are open gaps in the model
  const off = (info.fix_sliders && info.fix_sliders.bone_joins_open) || 0;
  $("#searchFacts").textContent = `${grain} · ${status} · ${x.loose_cartilage_count} loose pieces` +
    (search.followed_faint_ml ? ` · ${search.followed_faint_ml} ml of faint cartilage followed from the ribs` : "") +
    ` · ${open} short cartilage gap(s) left open · ` + (x.dark_unknown ? "number of dark spots in the cartilage unknown · " :
    `cartilage left out at ${(x.cartilage_cuts || []).length} dark spot(s), ${(x.cartilage_dark_not_cut || []).length} more left as found · `) + (asFound() && joins ? "in the model with the fixes, " : "") +
    `${joins - off} bone gap(s) joined` + (off ? ` and ${off} left open with the slider in step 4` : "");
  $("#canalFacts").textContent = x.canal?.words || ""; $("#canalFacts").hidden = !x.canal?.words;
  let tip;
  if (search.grainy) {
    tip = search.noise_compensated
      ? "Check thin tips with colors off. Try a soft-tissue series before lowering Cartilage starts at."
      : "Try a soft-tissue series or turn on Automatic noise compensation before lowering Cartilage starts at.";
  } else if (x.loose_cartilage_count) {
    tip = "Compare loose pieces with the slices, colors off. If muscle is included, try raising Cartilage starts at one step.";
  } else if (x.cartilage_gaps_open?.length) {
    tip = "A gap can be real or faint tissue, so compare the model with the slices, colors off.";
  } else {
    tip = "If tips look incomplete, highlight faint cartilage in Touch up and check the original slices.";
  }
  $("#searchTip").textContent = tip;
  $("#gapWhy").textContent = GAP_WHY;
}

// The dark spots counted are the ones in the slices kept and not edited by hand, so ask again once the app has such a change
let countsAsked = 0, cutSaid = "";      // cutSaid: the words on them in the summary of the last search
function sayCounts() {         // the search's own words too: the ones on screen and the ones still to be repeated
  if (!cutSaid || !st.hasLabels) return;
  const now = cutWords(st.info.extra), log = $("#log");
  if (log.textContent.includes(cutSaid)) log.title = log.textContent = log.textContent.replace(cutSaid, now);
  st.summary = st.summary.replace(cutSaid, now); cutSaid = now;
}
async function refreshCounts() {
  const asked = ++countsAsked;
  if (!st.info || !st.hasLabels) return;
  try {
    const r = await api("dark_spots");
    if (asked !== countsAsked || !st.info) return;
    Object.assign(st.info.extra, r, { dark_unknown: false }); showSearchAdvice(); sayCounts();
  } catch (e) {        // no answer: an old number is never left standing
    if (asked !== countsAsked || !st.info) return;
    st.info.extra.dark_unknown = true; showSearchAdvice(); sayCounts();
  }
}

async function loadInfo(resetPos) {
  const was = st.info, range = rangeGen, fix = fixGen;
  st.info = await api("info");
  if (!st.info.open) return;
  // a slider moved while this was asked for is newer than the answer, and on its way to the app
  const newRange = range !== rangeGen, newFix = fix !== fixGen;
  if (newFix && was) st.info.fix_sliders = was.fix_sliders;
  const [nz, ny, nx] = st.info.shape, sp = st.info.spacing;
  if (resetPos) {
    st.pos = { z: Math.floor(nz / 2), y: Math.floor(ny / 2), x: Math.floor(nx / 2) };
    for (const id of ["#s_lo", "#s_hi"]) { $(id).max = nz; }
  }
  if (!newRange) {
    st.z_range = st.info.z_range;
    $("#s_lo").value = st.z_range[0]; $("#s_hi").value = st.z_range[1];
  }
  if (resetPos) showNotice(st.info.scan_warnings || []);   // missing slices and the like, before the search
  showSearchAdvice();
  showRange();
  setModelPick();
  if (!newFix) buildFixRows();
  if (newRange) refreshCounts(); else { countsAsked++; sayCounts(); }     // an older answer still on its way is dropped
  $("#scanInfo").textContent = `${st.info.modality} · ${nz} slices of ${+sp[0].toFixed(2)} mm · ${(nx * sp[2]).toFixed(0)}×${(ny * sp[1]).toFixed(0)}×${(nz * sp[0]).toFixed(0)} mm` +
    (st.info.phi_fields ? " · patient details hidden" : "");
  enable(); refreshAll();
}

// ---------- slice views ----------
const views = $$(".view[data-axis]").map(el => ({ el, axis: el.dataset.axis, canvas: el.querySelector("canvas"), title: el.querySelector(".vt span"), img: null, meta: null, fit: null, cursor: null, stroke: null }));
const sliceIndex = v => st.pos[v.axis];
const axisLen = v => st.info ? st.info.shape[{ z: 0, y: 1, x: 2 }[v.axis]] : 1;

async function loadSlice(v) {
  if (!st.info || !st.info.open) return;
  const asked = v.asked = (v.asked || 0) + 1;
  const fixes = st.hasLabels && $("#c_fixes").checked ? 1 : 0;   // for show only: never changes the model
  const faint = st.hasLabels && $("#c_faint").checked ? 1 : 0;
  const buf = await api(`slice?axis=${v.axis}&i=${sliceIndex(v)}&window=${$("#window").value}&fixes=${fixes}&faint=${faint}`);
  if (asked !== v.asked) return;    // a newer slice was asked for while this one was on its way: drop it
  const dv = new DataView(buf);
  const w = dv.getUint16(0, true), h = dv.getUint16(2, true);
  const rowmm = dv.getFloat32(4, true), colmm = dv.getFloat32(8, true);
  const g = new Uint8Array(buf, 12, w * h), lab = new Uint8Array(buf, 12 + w * h, w * h);
  const c = v.img || document.createElement("canvas"); c.width = w; c.height = h;
  const ctx = c.getContext("2d"), im = ctx.createImageData(w, h), d = im.data, show = $("#c_overlay").checked;
  v.other = false;
  for (let i = 0; i < w * h; i++) {
    let r = g[i], gg = g[i], b = g[i]; const L = lab[i];
    if (show && L) {
      const col = COLORS[L] || OTHER_COLOR, a = L > 10 ? 0.8 : 0.5;     // what the automatic steps added stands out
      if (!COLORS[L]) v.other = true;
      r += (col[0] - r) * a; gg += (col[1] - gg) * a; b += (col[2] - b) * a;
    }
    d[4 * i] = r; d[4 * i + 1] = gg; d[4 * i + 2] = b; d[4 * i + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
  v.img = c; v.meta = { w, h, rowmm, colmm };
  $("#otherKey").hidden = !views.some(o => o.other);
  drawView(v);
}
function drawView(v) {
  const cv = v.canvas, dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.max(1, Math.floor(cv.clientWidth * dpr)), H = Math.max(1, Math.floor(cv.clientHeight * dpr));
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  if (!v.img || !v.meta) return;
  const { w, h, rowmm, colmm } = v.meta;
  const s = Math.min(W / (w * colmm), H / (h * rowmm));          // canvas px per mm
  const dw = w * colmm * s, dh = h * rowmm * s, ox = (W - dw) / 2, oy = (H - dh) / 2;
  v.fit = { s, ox, oy, dpr, cx: colmm * s, cy: rowmm * s };        // px per image column / row
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(v.img, ox, oy, dw, dh);
  const nz = st.info.shape[0];
  // height range: shade what's left out (front and side views)
  if (v.axis !== "z") {
    const [lo, hi] = st.z_range;
    ctx.fillStyle = "rgba(60,60,60,0.55)";
    const topRows = nz - hi, botStart = nz - lo;
    if (topRows > 0) ctx.fillRect(ox, oy, dw, topRows * v.fit.cy);
    if (botStart < nz) ctx.fillRect(ox, oy + botStart * v.fit.cy, dw, (nz - botStart) * v.fit.cy);
  }
  // crosshair: where the other two views are
  const P = st.pos; let cx, cy;
  if (v.axis === "z") { cx = P.x; cy = P.y; } else if (v.axis === "y") { cx = P.x; cy = nz - 1 - P.z; } else { cx = P.y; cy = nz - 1 - P.z; }
  ctx.strokeStyle = "rgba(120,220,255,0.55)"; ctx.lineWidth = 1 * dpr;
  ctx.beginPath(); ctx.moveTo(ox + (cx + 0.5) * v.fit.cx, oy); ctx.lineTo(ox + (cx + 0.5) * v.fit.cx, oy + dh);
  ctx.moveTo(ox, oy + (cy + 0.5) * v.fit.cy); ctx.lineTo(ox + dw, oy + (cy + 0.5) * v.fit.cy); ctx.stroke();
  // brush stroke in progress and brush outline
  const rmm = parseFloat($("#s_brush").value);
  if (v.stroke && v.stroke.length) {
    const col = st.tool === "erase" ? [0, 0, 0] : COLORS[st.label];
    ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},0.5)`;
    for (const [c, r] of v.stroke) { ctx.beginPath(); ctx.ellipse(ox + (c + 0.5) * v.fit.cx, oy + (r + 0.5) * v.fit.cy, rmm * s, rmm * s, 0, 0, 7); ctx.fill(); }
  }
  if (v.cursor && (st.tool === "paint" || st.tool === "erase")) {
    ctx.strokeStyle = st.tool === "erase" ? "#fff" : `rgb(${COLORS[st.label].join(",")})`; ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath(); ctx.ellipse(v.cursor[0], v.cursor[1], rmm * s, rmm * s, 0, 0, 7); ctx.stroke();
  }
  // LPS columns increase toward the patient's left. Sagittal views have no L/R axis.
  if (v.axis !== "x") {
    ctx.save();
    ctx.font = `bold ${15 * dpr}px system-ui`; ctx.textBaseline = "middle"; ctx.textAlign = "center";
    ctx.strokeStyle = "#000"; ctx.lineWidth = 3 * dpr; ctx.fillStyle = "#fff";
    for (const [letter, x] of [["R", 13 * dpr], ["L", W - 13 * dpr]]) {
      ctx.strokeText(letter, x, H / 2); ctx.fillText(letter, x, H / 2);
    }
    ctx.restore();
  }
  v.title.textContent = `slice ${sliceIndex(v) + 1} of ${axisLen(v)}`;
}
let probeVersion = 0;
function clearProbe() { probeVersion++; $("#voxelInfo").hidden = true; }
$("#btnInspect").onclick = async () => {
  const version = ++probeVersion, box = $("#voxelInfo");
  try {
    const p = await api("inspect", st.pos);
    if (version !== probeVersion) return;
    const value = p.value == null ? "Value unavailable" : `${p.value} ${p.unit}`;
    let text = `Original scan ${value}. Before hand edits the selected model shows ${p.automatic}.`;
    if (p.edit) text += ` Hand edit shows ${p.edit}.`;
    if (p.fix) text += ` Automatic step here: ${p.fix}` + (p.fix_left_out ? " (only in the model with the automatic fixes)." : ".");
    if (p.dark) text += ` In both models: ${p.dark}.`;
    if (p.automatic === "nothing") text += p.enclosed.length
      ? ` Bone surrounds this point in the ${p.enclosed.join(" and ")} view. The filling rules also check size and brightness.`
      : " The blue bone outline is open in all three slice views here. A continuous rim in 3D can still have a hole.";
    box.textContent = text + " Check adjacent slices with colors off.";
    box.hidden = false;
  } catch (err) { setLog(err.message, true); }
};
function refreshAll() { clearProbe(); for (const v of views) loadSlice(v).catch(e => setLog(e.message, true)); }
function redrawAll() { for (const v of views) drawView(v); }
function toImage(v, e) {
  const r = v.canvas.getBoundingClientRect(), f = v.fit;
  const px = (e.clientX - r.left) * f.dpr, py = (e.clientY - r.top) * f.dpr;
  return { col: (px - f.ox) / f.cx - 0.5, row: (py - f.oy) / f.cy - 0.5, px, py };
}
function lookAt(v, col, row) {
  clearProbe();
  const nz = st.info.shape[0], c = Math.round(col), r = Math.round(row);
  const clamp = (a, n) => Math.max(0, Math.min(n - 1, a));
  const [NZ, NY, NX] = st.info.shape;
  if (v.axis === "z") { st.pos.x = clamp(c, NX); st.pos.y = clamp(r, NY); }
  else if (v.axis === "y") { st.pos.x = clamp(c, NX); st.pos.z = clamp(nz - 1 - r, NZ); }
  else { st.pos.y = clamp(c, NY); st.pos.z = clamp(nz - 1 - r, NZ); }
  for (const o of views) if (o !== v) loadSlice(o); else drawView(o);
}
for (const v of views) {
  const cv = v.canvas;
  cv.addEventListener("wheel", e => {
    if (!st.info) return; e.preventDefault();
    holdSweep();
    clearProbe();
    const step = (e.deltaY > 0 ? -1 : 1) * (e.shiftKey ? 5 : 1);
    st.pos[v.axis] = Math.max(0, Math.min(axisLen(v) - 1, st.pos[v.axis] + step));
    loadSlice(v); for (const o of views) if (o !== v) drawView(o);
  }, { passive: false });
  cv.addEventListener("pointerdown", async e => {
    if (!st.info || !v.fit || justResized()) return;
    holdSweep();
    try { cv.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events */ }
    const p = toImage(v, e);
    if (st.tool === "look" || !st.hasLabels || st.busy) { v.looking = true; lookAt(v, p.col, p.row); return; }
    if (st.tool === "blob") {
      if (changing()) { setLog(CHANGING); return; }
      try {
        let r = await api("delete_blob", { axis: v.axis, i: sliceIndex(v), col: Math.round(p.col), row: Math.round(p.row) });
        if (r.needs_confirm) {
          if (!(await ask(bigQuestion(r), "", false))) return;
          r = await api("delete_piece", { piece: r.piece, gen: r.gen, force: true });
        }
        afterDelete(r);
      } catch (err) { setLog(err.message, true); }
      return;
    }
    v.stroke = [[p.col, p.row]]; drawView(v);
  });
  cv.addEventListener("pointermove", e => {
    if (!v.fit) return;
    const p = toImage(v, e); v.cursor = [p.px, p.py];
    if (v.looking) { lookAt(v, p.col, p.row); return; }
    if (v.stroke) v.stroke.push([p.col, p.row]);
    drawView(v);
  });
  cv.addEventListener("pointerleave", () => { v.cursor = null; drawView(v); });
  const finish = async () => {
    v.looking = false;
    if (!v.stroke) return;
    const pts = v.stroke; v.stroke = null;
    try {
      const r = await api("paint", { axis: v.axis, i: sliceIndex(v), points: pts, radius_mm: parseFloat($("#s_brush").value),
        label: st.tool === "erase" ? 0 : st.label, depth: parseInt($("#s_depth").value) });
      setLog(`${st.tool === "erase" ? "Erased" : "Painted"} ${r.changed.toLocaleString()} voxels.`);
      if (r.changed) { markStale(); enable(); refreshCounts(); }
    } catch (err) { setLog(err.message, true); }
    refreshAll();
  };
  cv.addEventListener("pointerup", finish);
  cv.addEventListener("pointercancel", finish);
}
window.addEventListener("resize", redrawAll);

// ---------- one slice view enlarged over all four. Display only: the same slice, drawn again at the new
// size, and toImage works from that drawing, so a click lands on the same voxel in either size ----------
const VIEW_NAMES = { y: "Front", x: "Side", z: "Top-down" };
let resizedAt = -1e9;
// The second half of a double click on "Enlarge" lands on whatever is under it by then. It must not paint,
// delete a piece or press another button.
const justResized = () => performance.now() - resizedAt < 400;
function setBig(axis) {         // "": back to all four
  const had = document.activeElement, from = views.find(v => v.el.contains(had));
  st.big = axis;
  $("#views").classList.toggle("big", !!axis);
  for (const v of views) {
    const on = v.axis === axis;
    v.el.classList.toggle("chosen", on);
    v.enlarge.textContent = on ? "Back to four views" : "Enlarge";
    v.enlarge.title = on ? "Show all the views again (Esc)" : "Make this view fill the page, for finer painting";
    v.enlarge.setAttribute("aria-label", on ? "Back to four views" : `Enlarge the ${VIEW_NAMES[v.axis]} view`);
    v.cursor = null; v.looking = false;      // both were of the old size
  }
  // the button in use may have just been hidden: keep the keyboard where it was
  if (from) {
    const to = axis ? views.find(v => v.axis === axis) : from;
    if (from !== to || !axis) (axis && had.dataset.go ? to.go[axis] : to.enlarge).focus();
  }
  redrawAll();
}
const drawing = () => views.some(v => v.stroke || v.looking);     // the view must not change size under a stroke
function toggleBig(v) {
  if (justResized() || drawing() || v.enlarge.disabled) return;
  resizedAt = performance.now();
  setBig(st.big ? "" : v.axis);
}
for (const v of views) {
  const bar = v.el.querySelector(".vt"), box = v.el.querySelector(".vbtn"), pick = document.createElement("div");
  const button = text => { const b = document.createElement("button"); b.textContent = text; return b; };
  pick.className = "pick"; pick.setAttribute("role", "group"); pick.setAttribute("aria-label", "Slice view shown");
  v.go = {};
  for (const [axis, name] of Object.entries(VIEW_NAMES)) {
    const b = v.go[axis] = button(name);
    b.dataset.go = axis; b.title = `Show the ${name} view here`;
    b.setAttribute("aria-pressed", String(axis === v.axis)); b.classList.toggle("on", axis === v.axis);
    b.onclick = () => { if (!justResized() && !drawing() && axis !== st.big) setBig(axis); };
    pick.append(b);
  }
  v.enlarge = button("Enlarge");
  v.enlarge.onclick = () => toggleBig(v);
  box.append(pick, v.enlarge);
  bar.addEventListener("dblclick", e => { if (!box.contains(e.target)) toggleBig(v); });
}
setBig("");
if (typeof ResizeObserver !== "undefined") new ResizeObserver(redrawAll).observe($("#views"));

// ---------- deleting separate bones (click a slice or the 3D model with "Delete piece") ----------
function pieceName(name, ml) {
  const what = { spine: "the spine", vertebra: "this vertebra", bone: "this bone", cartilage: "this piece of cartilage", disc: "this disc",
    calcium: "this calcium spot", metal: "this metal piece", "spinal canal": "the filled-in spinal canal" }[name] || "this piece";
  return `${what} (${ml < 1 ? ml.toFixed(2) : ml.toFixed(0)} ml)`;
}
function bigQuestion(r) {
  return r.label === "spine" ? `Delete the whole spine (${r.ml} ml)?`
    : r.label === "vertebra" ? `Delete this whole vertebra (${r.ml} ml)?`
    : r.label === "spinal canal" ? `Delete this piece of the filled-in spinal canal (${r.ml} ml)? Your slicer may then build supports inside the empty canal.`
    : `That ${r.label === "bone" ? "bone" : r.label} piece is big (${r.ml} ml). Delete all of it?`;
}
const CHANGING = "Your last slider change is still being made. Try again in a moment.";
function afterDelete(r) {
  if (!r.deleted) { setLog(r.message || "Nothing there."); return; }
  const what = r.label === "spine" ? "the spine" : r.label === "vertebra" ? "a vertebra"
    : r.label === "bone" ? "a bone" : r.label === "spinal canal" ? "a piece of the spinal canal" : `a piece of ${r.label}`;
  setLog(`Deleted ${what} (${r.ml} ml). Press Undo (Ctrl+Z) to bring it back.`);
  dropSize();      // the print is smaller now: the next preview or export says by how much
  // the 3D model hides it straight away when it was built from the same split
  if (had3d && r.gen === pieces3d.gen) viewer3d.setHidden([...viewer3d.hidden, r.piece]);
  else markStale();
  enable(); refreshAll(); refreshCounts();
}
async function show3d(r, keepCamera, gen) {
  if (!viewer3d) {
    viewer3d = RibViewer.create($("#c3d"), { orientation: $("#orientation"), background: [0, 0, 0] });
    viewer3d.onClick = click3d;
    let hoverQueued = null;
    $("#c3d").addEventListener("pointermove", e => {
      if (e.buttons || st.tool !== "blob" || !had3d) return;
      if (!hoverQueued) requestAnimationFrame(() => { const ev = hoverQueued; hoverQueued = null; hover3d(ev); });
      hoverQueued = e;
    });
    $("#c3d").addEventListener("pointerleave", () => { viewer3d.highlight(0); enable(); });
  }
  await viewer3d.setParts(r.parts, keepCamera); had3d = true;
  // bones deleted with a click on this model since it was built (it is kept when switching models)
  if (r.hidden && r.hidden.length) viewer3d.setHidden(r.hidden);
  // with no metal at the skin in the kept height, printing it changes nothing. Its size is
  // only taken if nothing has changed since it was asked for (also while the model was drawn)
  if (r.size_mm && gen === sizeGen) printSize = { mm: r.size_mm, skinMm: r.size_with_skin_metal_mm || r.size_mm, preview: true };
  else printSize = null;
  const metal = viewer3d.parts.find(p => p.name === "metal");
  $("#btnMetal").hidden = !metal;
  $("#btnMetal").classList.toggle("on", !!(metal && metal.visible));
  const spine = viewer3d.parts.find(p => p.name === "spine"), canal = viewer3d.parts.some(p => p.name === "spinal_canal");
  $("#btnSpine").hidden = !spine || !canal;
  if (spine && !canal && !spine.visible) { spine.visible = true; viewer3d.draw(); }     // no button left to bring it back with
  $("#btnSpine").classList.toggle("on", !!(spine && spine.visible));
  $("#btnSpine").setAttribute("aria-pressed", String(!!(spine && spine.visible)));
  const skin = viewer3d.parts.filter(p => SKIN_NAMES.includes(p.name)), skinOn = skin.some(p => p.visible);
  $("#btnSkin").hidden = !skin.length;
  $("#btnSkin").classList.toggle("on", skinOn);
  $("#btnSkin").setAttribute("aria-pressed", String(skinOn));
  pieces3d = { gen: r.gen ?? -1, names: r.names || [], ml: r.ml || [], sliceMap: r.slice_map };
}
function hover3d(e) {
  if (st.tool !== "blob" || st.busy || st.stale3d) { viewer3d.highlight(0); return; }
  const hit = viewer3d.pick(e.clientX, e.clientY);
  viewer3d.highlight(hit ? hit.id : 0);
  if (hit && pieces3d.names[hit.id]) $("#t3d").textContent = "click to delete " + pieceName(pieces3d.names[hit.id], pieces3d.ml[hit.id]);
  else enable();
}
async function click3d(e) {
  if (st.busy || !had3d) return;
  const hit = viewer3d.pick(e.clientX, e.clientY);
  if (!hit) return;
  if (st.tool !== "blob") {
    // Look: show that spot of the model on the slices
    if (!pieces3d.sliceMap || !hit.xyz) return;
    // The displayed mesh keeps its own mapping into the scan even after a paint stroke.
    const { offset_zyx, shift_xyz } = pieces3d.sliceMap;
    // undo the move onto the print bed (and the quick preview's half-size grid)
    const [z, y, x] = st.info.spacing.map((mm, i) => {
      const voxel = offset_zyx[i] + (hit.xyz[2 - i] - shift_xyz[2 - i]) / mm;
      return Math.max(0, Math.min(st.info.shape[i] - 1, Math.round(voxel)));
    });
    if (st.stale3d && (z < st.z_range[0] || z >= st.z_range[1])) {
      // the old model still shows a part that the height range has since left out
      setLog("That spot is outside the height range chosen since this 3D model was built. Widen the height range to see it on the slices.");
      return;
    }
    setPage("scan"); pickTool("look");
    st.pos = { x, y, z: Math.max(st.z_range[0], Math.min(st.z_range[1] - 1, z)) };
    refreshAll();
    setLog(st.stale3d ? "The crosshairs show the spot you clicked on the 3D model. That model is out of date; the slices show your latest changes." :
      "The crosshairs show the spot you clicked on the model (the 3D surface is smoothed, so it can be a little off). " +
      "Uncheck “show colors” to see the scan itself.");
    return;
  }
  if (changing()) { setLog(CHANGING); return; }
  if (st.stale3d) { setLog("The 3D model is out of date. Press “Update 3D preview” first, then click the bone to delete."); return; }
  try {
    // the first delete after switching back to a kept 3D model works out the separate bones again
    const slow = setTimeout(() => setLog("Telling the separate bones apart…"), 400);
    let r;
    try { r = await api("delete_piece", { piece: hit.id, gen: pieces3d.gen }); } finally { clearTimeout(slow); }
    if (r.needs_confirm) {
      if (!(await ask(bigQuestion(r), "", false))) return;
      r = await api("delete_piece", { piece: hit.id, gen: pieces3d.gen, force: true });
    }
    viewer3d.highlight(0);
    afterDelete(r);
  } catch (err) { setLog(err.message, true); }
}
function pickTool(name) {
  $$("#tools button").forEach(x => x.classList.toggle("on", x.dataset.tool === name)); st.tool = name;
  $("#btnCut3d").classList.toggle("on", name === "blob");
  enable();
  if (name !== "blob" && viewer3d) viewer3d.highlight(0);
  $("#c3d").style.cursor = name === "blob" ? "crosshair" : "";
  redrawAll();
}
$("#btnCut3d").onclick = () => pickTool(st.tool === "blob" ? "look" : "blob");

$("#btnSpecks").onclick = async () => {
  if (st.busy) return;
  try {
    const r = await api("remove_specks", { max_ml: 1.0 });
    if (!r.pieces) { setLog("No loose cartilage specks (pieces under 1 ml that touch no bone)."); return; }
    const ok = await ask(`Remove ${r.pieces} loose cartilage speck(s), ${r.ml} ml in all? These are pieces under 1 ml ` +
      "that touch no bone (grainy scans leave lots of them). Undo (Ctrl+Z) brings them back.", "", false);
    if (!ok) return;
    const done = await api("remove_specks", { max_ml: 1.0, apply: true });
    setLog(`Removed ${done.pieces} loose cartilage speck(s) (${done.ml} ml). Press Undo (Ctrl+Z) to bring them back.`);
    markStale(); enable(); refreshAll(); refreshCounts();
    if (had3d) start("preview", {});
  } catch (err) { setLog(err.message, true); }
};

// ---------- print size and printer fit ----------
function updatePrintSize() {
  // The printer box stays once there's a model, so the printer's size can always be typed in.
  // The print's size is only shown while it matches the model (and the markers choice).
  const lab = !!st.hasLabels;
  $("#printMeasure").hidden = !lab;
  $("#skinPrint").hidden = !hasSkinMetal();
  if (!lab) return;
  const withSkin = hasSkinMetal() && $("#printSkin").checked;
  const life = printSize && (withSkin ? printSize.skinMm : printSize.mm);
  const status = $("#fitStatus"), button = $("#btnFit");
  status.classList.remove("err"); button.hidden = true;
  if (!life) {
    $("#modelSize").textContent = !had3d ? "Build the 3D preview to see the print size."
      : printSize ? "Press “Update 3D preview” to see the print size " + (withSkin ? "with" : "without") + " the markers and metal on the skin."
      : "The model has changed since the 3D preview was built. Press “Update 3D preview” to see the print size.";
    status.textContent = "The fit check needs the print size.";
    return;
  }
  const bed = ["X", "Y", "Z"].map(a => $("#bed" + a).valueAsNumber), bedKnown = bed.every(v => Number.isFinite(v) && v > 0);
  const fit = bedKnown ? Math.floor(Math.min(...bed.map((v, i) => 100 * v / life[i])) + 1e-8) : 0;
  // by itself only from the 3D preview: files already saved keep the size they were saved with
  const auto = $("#fitAuto").checked && bedKnown;
  if (auto && printSize.preview && fit >= +$("#s_scale").min) $("#s_scale").value = $("#v_scale").textContent = Math.min(100, fit);
  const scale = +$("#s_scale").value, size = life.map(v => v * scale / 100);
  $("#modelSize").textContent = (printSize.preview ? "Print size, from the 3D preview: " : "Print size: ") +
    size.map(v => v.toFixed(0)).join(" × ") + " mm (width × depth × height)" +
    (withSkin ? ", with the markers and metal on the skin" : "") +
    (auto && printSize.preview && scale < 100 && fit >= scale ? `. Shrunk to ${scale}% of life size to fit your printer` : "");
  if (!bedKnown) { status.textContent = "Enter all three sizes to check."; return; }
  const over = ["width", "depth", "height"].filter((_, i) => size[i] > bed[i] + 1e-8);
  if (!over.length) { status.textContent = "Fits standing as it is. Check in your slicer too."; return; }
  status.classList.add("err");
  status.textContent = "Too big for this printer: " + over.join(", ") + ".";
  if (auto) $("#modelSize").textContent += ". Too big for your printer";      // the box with the check may be closed
  if (fit < +$("#s_scale").min) { status.textContent += " Try turning it in your slicer, or printing it in parts."; return; }
  button.textContent = `Shrink every part together to ${fit}%`;
  button.hidden = false; button.disabled = st.busy;
  button.onclick = () => { $("#s_scale").value = fit; $("#s_scale").dispatchEvent(new Event("input")); };
}
// found on the skin by the last search (metal: skin markers, ECG leads; or possible markers that aren't
// metal): shown in 3D, printed only if chosen
function hasSkinMetal() {
  const x = st.hasLabels && st.info && st.info.extra;
  return !!(x && ((x.metal && x.metal.skin_pieces > 0) || (x.skin_markers && x.skin_markers.pieces > 0)));
}
function setFitAuto(on) { $("#fitAuto").checked = on; api("settings", { fit_auto: on ? "on" : "off" }).catch(() => {}); }
$("#fitAuto").addEventListener("change", () => { setFitAuto($("#fitAuto").checked); updatePrintSize(); });
$("#s_scale").addEventListener("input", () => { if ($("#fitAuto").checked) setFitAuto(false); });      // a size set by hand stays
for (const id of ["#bedX", "#bedY", "#bedZ", "#s_scale"]) $(id).addEventListener("input", updatePrintSize);
$("#printSkin").addEventListener("change", updatePrintSize);
for (const id of ["#bedX", "#bedY", "#bedZ"]) $(id).addEventListener("change", () => {
  const bed = ["X", "Y", "Z"].map(a => $("#bed" + a).valueAsNumber);
  if (bed.every(v => Number.isFinite(v) && v > 0))       // remembered for next time
    api("settings", { printer_bed: bed.map(v => +v.toFixed(1)).join("x") }).catch(() => {});
});
api("settings").then(s => {
  const bed = ((s && s.printer_bed) || "").split("x").map(Number);
  if (bed.length === 3) ["X", "Y", "Z"].forEach((a, i) => { $("#bed" + a).value = bed[i]; });
  $("#fitAuto").checked = !!s && s.fit_auto === "on";
  updatePrintSize();
}).catch(() => {});

// ---------- controls ----------
const searchInputs = $$("#secFind input[name]");
const searchValue = r => r.type === "checkbox" ? r.checked : +r.value;
const searchSliders = searchInputs.filter(r => r.type === "range").map(r => {
  const row = r.parentElement, value = row.querySelector("b"), hint = row.querySelector("span");
  const help = hint.textContent, reset = document.createElement("button");
  reset.textContent = "Reset";
  reset.title = "Reset " + r.labels[0].textContent + " to " + r.defaultValue + " " + r.dataset.unit;
  reset.setAttribute("aria-label", reset.title);
  reset.onclick = () => {
    r.value = r.defaultValue;
    updateSearchControls();
    r.focus();
  };
  row.append(reset);
  return { r, value, hint, help, reset };
});

function updateSearchControls() {
  const applied = st.hasLabels && st.info?.settings;
  for (const r of searchInputs) r.disabled = st.busy;
  for (const { r, value, hint, help, reset } of searchSliders) {
    const inactive = r.name === "calc_hu" && !$("#c_calc").checked;
    r.disabled = st.busy || inactive;
    value.textContent = r.value + " " + r.dataset.unit;
    r.setAttribute("aria-valuetext", value.textContent);
    hint.textContent = inactive ? "Enable possible calcium buildup to use this slider." : help;
    reset.hidden = r.value === r.defaultValue;
    reset.disabled = st.busy;
  }
  $("#searchPending").hidden = !applied || !searchInputs.some(r => searchValue(r) !== applied[r.name]);
}
$("#secFind").addEventListener("input", updateSearchControls);
const sliderText = [["#s_brush", "#v_brush"], ["#s_depth", "#v_depth"], ["#s_scale", "#v_scale"]];
for (const [s, t] of sliderText) { const f = () => $(t).textContent = $(s).value; $(s).addEventListener("input", f); f(); }
$$("#tools button").forEach(b => b.onclick = () => pickTool(b.dataset.tool));
$$("#labels button").forEach(b => b.onclick = () => { $$("#labels button").forEach(x => x.classList.remove("on")); b.classList.add("on"); st.label = parseInt(b.dataset.label); });
$("#c_overlay").onchange = () => { enable(); refreshAll(); };
$("#c_faint").onchange = () => {
  if ($("#c_faint").checked) $("#c_overlay").checked = true;
  enable(); refreshAll();
};
$("#c_fixes").onchange = () => { enable(); refreshAll(); };
// one search gives both models: switching needs no new search. The 3D preview of the model left
// behind is kept, and coming back shows it again at once if nothing has changed since (no edit,
// height change or new search); otherwise a new one is built.
for (const radio of $$("input[name=model]")) radio.onchange = async () => {
  const model = radio.value;
  if (st.busy || !st.hasLabels) { setModelPick(); return; }
  try {
    const r = await api("model", { model });
    st.info.model = r.model; setModelPick(); showSearchAdvice();
    if (!r.changed) return;
    dropSize();
    setLog(r.model === "found"
      ? "Showing the model as found, before the automatic fixes. " + AS_FOUND_PRINT
      : "Showing the model with the automatic fixes. The program also fills and closes what it guesses is bone, so check it against the slices.");
    markStale(); enable(); refreshAll();
    if (r.kept) {
      await sendChanges();
      const gen = sizeGen, fix = fixGen, p = await api("preview");
      // only if it is still this model's and still up to date (nothing changed while asking)
      if (p.current && p.model === r.model && st.info.model === r.model && p.parts && p.parts.length) {
        await show3d(p, true, gen); st.stale3d = sizeGen !== gen || fixGen !== fix; enable();
        return;
      }
    }
    if (had3d) start("preview", {});
  } catch (err) { setModelPick(); setLog(err.message, true); }
};
// ---------- one slider per kind of automatic fix ----------
// Thin walls (followed on the scan) and the marrow space inside found bone have none: they are in both models.
// Each starts at all of its pieces (as set automatically). Sliding left takes the biggest pieces
// out first. The same search: the slices change at once, and the 3D model is rebuilt by itself
// (shown as out of date until then, never as the model).
const FIX_ROWS = [["filled", "Filled bone insides and pinholes", 11], ["sealed", "Sealed rib ends", 14],
  ["bridged", "Bone joined across gaps", 12], ["pad", "Fitted disc pads", 16], ["marrow", "False discs turned back into bone", 17]];
// beforeFix: how things stood before a change the app hasn't taken yet, for when it says no
let beforeFix = null, fixNote = "";
let fixSend = null, fixInFlight = false, fixSending = null, fixGen = 0, rebuild3d = false, rebuildTimer = 0;
function fixText(k, n) {
  const ml = k.ml.slice(0, n).reduce((a, v) => a + v, 0);
  if (n >= k.total) return `All ${k.total} piece(s), ${fmtMl(ml)} · as set automatically`;
  if (n === 0) return `Off · none of its ${k.total} piece(s)`;
  return `${n} of ${k.total} piece(s), ${fmtMl(ml)} · up to ${k.length_mm[n - 1]} mm long`;
}
function buildFixRows() {
  const f = fixInfo(), box = $("#fixRows");
  box.textContent = "";
  if (!f) return;
  for (const [name, title, col] of FIX_ROWS) {
    const k = f.kinds[name];
    if (!k || !k.total) continue;
    const lab = document.createElement("label"); lab.className = "sl";
    const sw = document.createElement("i"); sw.style.background = `rgb(${COLORS[col].join(",")})`;
    const v = document.createElement("span"); v.className = "fixv";
    const r = document.createElement("input");
    Object.assign(r, { type: "range", min: 0, max: k.total, step: 1, value: k.kept });
    r.dataset.kind = name;
    r.title = "Slide left to leave out this fix's biggest pieces first. Hand edits stay on top.";
    const show = () => { v.textContent = fixText(k, +r.value); lab.classList.toggle("down", +r.value < k.total); };
    r.addEventListener("input", () => { show(); queueFix(); });
    r.showText = show; show();
    const overlap = name === "bridged" && st.info.extra.bone_bridge_over_cartilage_voxels;
    lab.append(sw, document.createTextNode(title + (overlap ? ` (overlap with cartilage in ${overlap} voxels before adjustments)` : "")), v, r);
    box.append(lab);
  }
}
function queueFix() {
  const keep = {};
  for (const r of $$("#fixRows input")) keep[r.dataset.kind] = +r.value;
  fixMoved();
  fixSend = keep;
  if (!fixInFlight) sendFix();
}
function fixMoved() {        // the 3D model is out of date from this moment, not from when the app has answered
  if (!fixInFlight) beforeFix = { stale: st.stale3d, size: printSize, fixGen, sizeGen };
  else if (beforeFix && beforeFix.last !== sizeGen) beforeFix = null;   // something else changed in between (the height): no way back
  fixGen++; fixNote = "";
  markStale(); enable();
  if (beforeFix) beforeFix.last = sizeGen;
}
function sendFix(reset = false) { fixInFlight = true; fixSending = sendFixes(reset); }
async function sendFixes(reset) {
  try {
    if (reset) fixSend = {};
    while (fixSend) {          // only the latest setting is sent while a slider is dragged
      const keep = fixSend; fixSend = null;
      const r = await api("fix_keep", { keep });
      beforeFix = null;
      st.info.fix_sliders = r.fix_sliders;
      if (reset && !fixSend) buildFixRows();       // not over a newer move, still to be sent
      reset = false;
      showSearchAdvice(); markStale(); enable(); refreshAll(); plan3d();
    }
  } catch (e) {
    fixSend = null;
    buildFixRows();            // back to what the model really uses
    if (e.busy && beforeFix && beforeFix.last === sizeGen) {      // turned away and nothing else changed: as before the move
      st.stale3d = beforeFix.stale; printSize = beforeFix.size; ({ sizeGen, fixGen } = beforeFix);
    }
    fixNote = "The fix sliders were put back to what the model has. " + e.message;
    setLog(fixNote, true);
  } finally { fixInFlight = false; enable(); }
}
function plan3d() {
  if (!had3d) return;          // no 3D model yet: "Update 3D preview" builds the first one
  clearTimeout(rebuildTimer);
  rebuildTimer = setTimeout(() => {
    rebuildTimer = 0;
    if (st.busy) { rebuild3d = true; return; }     // rebuilt again once this step is done
    st.fixRebuild = true; start("preview", {});
  }, 500);
}
function dropRebuild() { clearTimeout(rebuildTimer); rebuildTimer = 0; rebuild3d = false; }
$("#btnFixAuto").onclick = () => {
  if (fixInFlight) return;
  for (const r of $$("#fixRows input")) { r.value = r.max; r.showText(); }     // so a slider moved next is sent with the others put back
  fixMoved(); sendFix(true);
};
$("#window").onchange = refreshAll;
const findSettings = () => ({ settings: {
  ...Object.fromEntries(searchInputs.map(r => [r.name, searchValue(r)])),
  processing: $("#processing").value, calc_peak_hu: +$("#s_calc").value + 100,
} });
$("#btnFind").onclick = () => { chain = [["preview", {}]]; st.goView = true; start("find", findSettings); };
async function undo() {
  if (st.busy) return;
  try {
    const r = await api("undo", {}); setLog(r.undone ? "Undone." : "Nothing to undo.");
    if (r.undone) {
      // a bone deleted on the current 3D model just comes back; anything else needs a new preview
      dropSize();
      if (r.piece && had3d && r.gen === pieces3d.gen && viewer3d.hidden.has(r.piece)) {
        const h = new Set(viewer3d.hidden); h.delete(r.piece); viewer3d.setHidden([...h]);
      } else markStale();
      enable(); refreshCounts();
    }
    refreshAll();
  } catch (e) { setLog(e.message, true); }
}
$("#btnUndo").onclick = undo;
document.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && document.activeElement.tagName !== "INPUT") { e.preventDefault(); if (st.hasLabels) undo(); } });
$("#btnClear").onclick = async () => {
  if (!(await ask("Remove every hand edit and go back to the automatic result?", "", false))) return;
  await api("clear_edits", {}); setLog("All hand edits removed."); markStale(); enable(); refreshAll(); refreshCounts();
};
function showRange() {
  if (!st.info) return;
  const sz = st.info.spacing[0];
  $("#v_lo").textContent = (st.z_range[0] * sz).toFixed(0); $("#v_hi").textContent = (st.z_range[1] * sz).toFixed(0);
}
let rangeTimer = null, rangeSend = null, rangeSending = null, rangeGen = 0;
function rangeChanged() {
  if (!st.info) return;        // no scan on screen (one is being opened)
  let lo = +$("#s_lo").value, hi = +$("#s_hi").value;
  if (hi - lo < 2) { if (this === $("#s_lo")) lo = hi - 2; else hi = lo + 2; $("#s_lo").value = lo; $("#s_hi").value = hi; }
  st.z_range = [lo, hi]; showRange(); redrawAll();
  if (st.hasLabels) { markStale(); enable(); }
  rangeSend = { lo, hi }; rangeGen++;
  clearTimeout(rangeTimer); rangeTimer = setTimeout(sendRange, 250);
}
function sendRange() {         // one at a time, so the last height set is the one the app keeps
  clearTimeout(rangeTimer);
  if (rangeSend && !rangeSending) rangeSending = (async () => {
    while (rangeSend) {
      const range = rangeSend; rangeSend = null;
      await api("range", range).catch(e => setLog(e.message, true));
    }
    rangeSending = null;
    refreshCounts();
  })();
  return rangeSending;
}
$("#s_lo").addEventListener("input", rangeChanged); $("#s_hi").addEventListener("input", rangeChanged);
$("#btnPreview").onclick = () => { if (st.page === "scan") st.goView = true; start("preview", {}); };
$$(".vbtn button[data-v]").forEach(b => b.onclick = () => viewer3d && viewer3d.setView(b.dataset.v));
// show or hide the metal in the 3D model: for looking only, the print files keep it
$("#btnMetal").onclick = () => {
  const metal = viewer3d ? viewer3d.parts.find(p => p.name === "metal") : null;
  if (!metal) return;
  metal.visible = !metal.visible;
  $("#btnMetal").classList.toggle("on", metal.visible); viewer3d.draw();
};
// show or hide the spine's bone, with the filled-in canal inside it: for looking only, the print files keep it
$("#btnSpine").onclick = () => {
  const spine = viewer3d ? viewer3d.parts.find(p => p.name === "spine") : null;
  if (!spine) return;
  spine.visible = !spine.visible;
  $("#btnSpine").classList.toggle("on", spine.visible); viewer3d.draw();
  $("#btnSpine").setAttribute("aria-pressed", String(spine.visible));
};
// show or hide the metal on the skin: for looking only, printed only if chosen at export
$("#btnSkin").onclick = () => {
  const skin = viewer3d ? viewer3d.parts.filter(p => SKIN_NAMES.includes(p.name)) : [];
  if (!skin.length) return;
  const show = !skin.some(p => p.visible);
  for (const p of skin) p.visible = show;
  $("#btnSkin").classList.toggle("on", show); viewer3d.draw();
  $("#btnSkin").setAttribute("aria-pressed", String(show));
};
// The words on the display stand start as the title and follow it until others are typed
let standTyped = false;
function showStand() {
  $("#standWordsRow").hidden = !$("#makeStand").checked;
  if (!standTyped) $("#standWords").value = $("#title").value.slice(0, 60);
}
$("#makeStand").addEventListener("change", showStand);
$("#title").addEventListener("input", showStand);
$("#standWords").addEventListener("input", () => { standTyped = true; });
$("#btnExport").onclick = async () => {
  const folder = await chooseFolder("Choose where to save the print files (each export gets a new folder inside it)");
  if (folder) start("export", { folder, fill_hollows: $("#fillHollows").checked, skin_metal: hasSkinMetal() && $("#printSkin").checked,
                                stand: $("#makeStand").checked, stand_words: $("#standWords").value,
                                title: $("#title").value, scale: +$("#s_scale").value / 100 });
};
// File and Help use the same actions as the main buttons.
const menuBar = $("#menus");
const menus = [
  { button: $("#fileButton"), panel: $("#fileMenu"),
    items: [$("#menuOpen"), $("#menuFile"), $("#btnNrrd"), $("#btnAnon"), $("#menuQuit")] },
  { button: $("#helpButton"), panel: $("#helpMenu"), items: [$("#btnReport"), $("#btnLog")] },
];
let activeMenu = null;
function closeMenu(restore = true) {
  if (!activeMenu) return;
  const { button, panel } = activeMenu;
  activeMenu = null;
  panel.hidden = true;
  button.setAttribute("aria-expanded", "false");
  if (restore) button.focus();
}
function openMenu(menu, last = false) {
  closeMenu(false);
  activeMenu = menu;
  menu.panel.hidden = false;
  menu.button.setAttribute("aria-expanded", "true");
  const enabled = menu.items.filter(b => !b.disabled);
  enabled[last ? enabled.length - 1 : 0].focus();
}
for (const menu of menus) {
  menu.button.onclick = () => activeMenu === menu ? closeMenu() : openMenu(menu);
  menu.panel.addEventListener("click", e => { if (menu.items.includes(e.target)) closeMenu(); }, true);
  for (const item of menu.items) item.tabIndex = -1;
}
menuBar.onkeydown = e => {
  const menu = menus.find(m => m.button === e.target) || activeMenu;
  if (!menu) return;
  if (e.key === "Tab") { closeMenu(); return; }
  if (e.key === "Escape") closeMenu();
  else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    const other = menus.find(m => m !== menu);
    if (activeMenu) openMenu(other); else other.button.focus();
  } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
    const up = e.key === "ArrowUp";
    if (!activeMenu) openMenu(menu, up);
    else {
      const items = menu.items.filter(b => !b.disabled);
      items[(items.indexOf(e.target) + (up ? -1 : 1) + items.length) % items.length].focus();
    }
  } else return;   // native buttons handle Enter and Space
  e.preventDefault();
  e.stopPropagation();
};
document.addEventListener("click", e => { if (activeMenu && !menuBar.contains(e.target)) closeMenu(false); });
$("#menuOpen").onclick = () => $("#btnOpen").click();
$("#menuFile").onclick = () => $("#btnOpenFile").click();
$("#menuQuit").onclick = () => $("#btnQuit").click();

$("#btnNrrd").onclick = async () => {
  const folder = await chooseFolder("Choose where to save your scan as one .nrrd file");
  if (folder) start("nrrd", { folder });
};
$("#btnAnon").onclick = async () => {
  const folder = await chooseFolder("Choose an EMPTY folder for the copy without patient details");
  if (folder) start("anonymize", { folder });
};
$("#btnLog").onclick = async () => {
  const folder = await chooseFolder("Choose where to save the log (it lists what was done, with no patient details)");
  if (!folder) return;
  try { const r = await api("save_log", { folder }); setLog(`Saved the log: ${r.file}`); }
  catch (err) { setLog(err.message, true); }
};
$("#btnQuit").onclick = async () => {
  if (!(await ask("Close ribprint? Unsaved touch-ups will be lost.", "", false))) return;
  try { await api("quit", {}); } catch (_) { /* already closed */ }
  document.body.innerHTML = "<p style='color:#ddd;padding:40px;font:16px system-ui'>ribprint is closed. You can close this tab.</p>";
};

// ---------- two pages: "Scan" (slices and settings) and "3D model" (the model fills the window) ----------
// Opening a scan still runs everything by itself; once the 3D model is built the app moves to the
// "3D model" page. "← Back to scan" (or Esc) brings the slices and settings back.
function setPage(name) {
  if (name === "view" && !had3d) name = "scan";
  if (name === st.page) return;
  st.page = name;
  setBig("");
  document.body.classList.toggle("page-view", name === "view");
  $("#tabScan").classList.toggle("on", name === "scan");
  $("#tabView").classList.toggle("on", name === "view");
  // every page starts in Look: the slice tools (paint, erase) only work on the slices, and a
  // delete mode chosen on one page must never carry over to the other, where a click meant to
  // move around (or turn the model) would delete whatever is under it
  if (st.tool !== "look") pickTool("look");
  requestAnimationFrame(redrawAll);
}
$("#tabScan").onclick = () => setPage("scan");
$("#tabView").onclick = () => setPage("view");
$("#btnFull").onclick = () => setPage("view");
$("#btnBack").onclick = () => setPage("scan");
$("#btnFold").onclick = () => {
  const folded = $("#side").classList.toggle("folded");
  $("#v3d").classList.toggle("folded-card", folded);
  $("#btnFold").textContent = folded ? "Show panel" : "Hide panel";
};
document.addEventListener("keydown", e => {
  if (e.key !== "Escape" || st.page !== "view" || !$("#dialog").hidden || e.target.tagName === "INPUT") return;
  if (st.tool === "blob") pickTool("look"); else setPage("scan");
});
// Esc on the Scan page: from an enlarged slice view back to all four. The boxes that Esc closes come first,
// and so does a text box or a list.
document.addEventListener("keydown", e => {
  const t = e.target, typing = t.tagName === "SELECT" || t.tagName === "TEXTAREA" || (t.tagName === "INPUT" && !/^(range|checkbox|radio)$/.test(t.type));
  if (e.key !== "Escape" || !st.big || !$("#dialog").hidden || typing || drawing()) return;
  setBig("");
});

// ---------- light / dark look ----------
// "auto" follows the computer's setting; pressing the button picks light or dark and the app remembers it
let themeChoice = "auto";
const darkQuery = window.matchMedia ? matchMedia("(prefers-color-scheme: dark)") : null;
function applyTheme() {
  const dark = themeChoice === "dark" || (themeChoice === "auto" && !!darkQuery && darkQuery.matches);
  if (dark) document.documentElement.dataset.theme = "dark"; else delete document.documentElement.dataset.theme;
  $("#btnTheme").textContent = dark ? "Light mode" : "Dark mode";
}
if (darkQuery) {
  const follow = () => { if (themeChoice === "auto") applyTheme(); };
  if (darkQuery.addEventListener) darkQuery.addEventListener("change", follow); else if (darkQuery.addListener) darkQuery.addListener(follow);
}
$("#btnTheme").onclick = () => {
  themeChoice = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme();
  api("settings", { theme: themeChoice }).catch(() => { /* not saved; still switched for now */ });
};
applyTheme();
$("#processing").onchange = () => {
  api("settings", { processing: $("#processing").value }).catch(() => { /* not saved; still used for the next search */ });
  $("#computeInfo").textContent = "Used from the next search on (press “Find bone and cartilage” to search again). It only changes how fast the search runs, never the model.";
};
api("settings").then(s => {
  if (s && s.processing) $("#processing").value = s.processing;
  if (s && s.theme) { themeChoice = s.theme; applyTheme(); }
}).catch(() => {});

// pick up where things are (e.g. after reloading the page)
(async () => {
  enable();
  try {
    const s = await api("status");
    showCompute(s);
    if (s.has_scan) {
      st.hasLabels = s.has_labels; await loadInfo(true);
      if (st.hasLabels && st.info.settings) {
        const settings = st.info.settings;
        for (const r of searchInputs) {
          if (r.type === "checkbox") r.checked = settings[r.name];
          else r.value = settings[r.name];
        }
        updateSearchControls();
      }
      setLog(s.has_labels ? "Scan open. Touch up, then preview or export." : "Scan open. Press “Find bone and cartilage”.");
    }
    await load3d();        // changed since it was built: shown as out of date
    enable();
    if (s.busy) waitForJob();
  } catch (e) { setLog(e.message, true); }
})();

// ---------- "a newer version is out" note ----------
// A quiet look at GitHub's list of ribprint versions, a few seconds after start-up.
// It never interrupts: no pop-up box, nothing changes, and any problem just means no note.
let updateInfo = null;
async function lookForUpdate() {
  try {
    updateInfo = await api("update");
    if (updateInfo.current) $("#aboutVersion").textContent = "This is ribprint " + updateInfo.current + ".";
    if (!updateInfo.newer) return;
    $("#updateText").textContent = "ribprint " + updateInfo.version + " is out (you have " + updateInfo.current + ").";
    $("#updateText").title = "To update, download it again from the download page. Your settings stay as they are.";
    $("#updateNote").hidden = false;
  } catch (_) { /* offline or turned off: say nothing */ }
}
setTimeout(lookForUpdate, 3000);
$("#btnUpdateGet").onclick = () => {
  api("open_release", {}).then(r => {
    if (!r.opened) setLog("Couldn't open the web browser. The download page is github.com/Lotsof3D/ribprint/releases", true);
  }).catch(() => {});
};
$("#btnUpdateClose").onclick = () => { $("#updateNote").hidden = true; };
$("#btnUpdateSkip").onclick = () => {
  $("#updateNote").hidden = true;
  if (updateInfo && updateInfo.version) api("settings", { skip_version: updateInfo.version }).catch(() => {});
};
api("settings").then(s => { $("#c_updates").checked = !(s && s.update_check === "off"); }).catch(() => {});
$("#c_updates").onchange = e => {
  api("settings", { update_check: e.target.checked ? "on" : "off" }).catch(() => {});
  if (!e.target.checked) $("#updateNote").hidden = true;
};

// ---------- About: safety note and the licenses of everything packed in ----------
$("#btnAbout").onclick = async () => {
  $("#about").hidden = false; $("#btnAboutClose").focus();
  const el = $("#aboutLic"); if (el.dataset.done) return;
  try {
    const r = await fetch("/web/licenses.txt");
    el.textContent = r.ok ? await r.text() : "This copy runs from the source code. See the LICENSE file there, and each library's own license.";
    el.dataset.done = "1";
  } catch (_) { el.textContent = "Could not load the licenses."; }
};
$("#btnAboutClose").onclick = () => { $("#about").hidden = true; $("#btnAbout").focus(); };
$("#about").onclick = e => { if (e.target.id === "about") $("#btnAboutClose").click(); };
// first in line for Esc, so it only closes this box and not the 3D model page behind it
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !$("#about").hidden) { e.stopImmediatePropagation(); $("#btnAboutClose").click(); }
}, true);

// ---------- troubleshooting: page errors go to the log, and the report the user can share ----------
// The report is made on this computer, shown in full, and only copied or saved when the user
// says so. ribprint never sends it anywhere.
let pageErrors = 0;
function logPageError(message) {
  if (++pageErrors > 30) return;            // one broken loop mustn't fill the log
  api("client_error", { message: String(message).slice(0, 4000) }).catch(() => {});
}
window.addEventListener("error", e => logPageError(`${e.message} (${(e.filename || "").split("/").pop()}:${e.lineno}:${e.colno})` +
  (e.error && e.error.stack ? "\n" + e.error.stack : "")));
window.addEventListener("unhandledrejection", e => logPageError("Unhandled: " + ((e.reason && (e.reason.stack || e.reason.message)) || e.reason)));
(function pageInfo() {
  let webgl = "none";
  try {
    const gl = document.createElement("canvas").getContext("webgl");
    if (gl) {
      const d = gl.getExtension("WEBGL_debug_renderer_info");
      webgl = d ? gl.getParameter(d.UNMASKED_RENDERER_WEBGL) : "WebGL 1";
    }
  } catch (_) { /* no WebGL */ }
  api("client_info", { browser: navigator.userAgent, screen: `${screen.width}x${screen.height}`,
    scale: String(window.devicePixelRatio || 1), webgl }).catch(() => {});
})();

// failed: opened from the error box or after a crash, when the scan is most likely needed too
async function openReport(failed) {
  $("#crashNote").hidden = true;
  $("#privateReport").open = failed === true;
  $("#btnPrivateReport").disabled = true;
  $("#report").hidden = false;
  const t = $("#reportText"); t.value = "Putting the report together…"; $("#reportNote").textContent = "";
  try {
    const r = await api("report");
    t.value = r.text;
    $("#btnPrivateReport").disabled = false;
    $("#reportNote").textContent = r.too_long_to_paste
      ? "This report is too long to paste into a GitHub issue. Save it as a text file, then drag the text file into the issue."
      : `${r.text.split("\n").length} lines.`;
    api("forget_last_run", {}).catch(() => {});
  } catch (e) { t.value = "Couldn't make the report: " + e.message; }
  t.scrollTop = 0; $("#btnReportCopy").focus();
}
$("#btnReport").onclick = openReport;
$("#btnProblemReport").onclick = () => openReport(true);
$("#btnCrashReport").onclick = () => openReport(true);
$("#btnCrashClose").onclick = () => { $("#crashNote").hidden = true; api("forget_last_run", {}).catch(() => {}); };
$("#btnReportClose").onclick = () => { $("#report").hidden = true; };
$("#report").onclick = e => { if (e.target.id === "report") $("#btnReportClose").click(); };
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !$("#report").hidden) { e.stopImmediatePropagation(); $("#btnReportClose").click(); }
}, true);
$("#btnReportCopy").onclick = async () => {
  const t = $("#reportText");
  let ok = false;
  try { await navigator.clipboard.writeText(t.value); ok = true; } catch (_) { /* older window: copy the selection */ }
  if (!ok) { t.focus(); t.select(); try { ok = document.execCommand("copy"); } catch (_) { ok = false; } }
  $("#reportNote").textContent = ok ? "Copied. Paste it into the GitHub issue (Ctrl+V, or Cmd+V on a Mac)."
                                    : "Couldn't copy by itself: click in the report, select all (Ctrl+A), then copy (Ctrl+C).";
};
$("#btnPrivateReport").onclick = async () => {
  $("#report").hidden = true;   // the browser's path prompt needs to be in front
  const folder = await chooseFolder("Choose where to save the private ZIP containing your scan");
  if (!folder) { $("#report").hidden = false; return; }
  await start("private_report", { folder, text: $("#reportText").value });
  if ($("#work").classList.contains("err")) {   // back to the report as edited: a new one would bring back what was removed
    $("#reportNote").textContent = "Not saved: " + $("#workStep").textContent;
    $("#report").hidden = false;
  }
};
$("#btnReportSave").onclick = async () => {
  const folder = await chooseFolder("Choose where to save the troubleshooting report");
  if (!folder) return;
  try {
    const r = await api("save_report", { folder, text: $("#reportText").value });
    $("#reportNote").textContent = "Saved: " + r.file;
  } catch (e) { $("#reportNote").textContent = "Couldn't save it: " + e.message; }
};
api("last_run").then(r => { if (r.unclean) $("#crashNote").hidden = false; }).catch(() => {});
