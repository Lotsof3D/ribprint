// Runs the app's real page code (ribprint/web/app.js) without a browser, against a stand-in for the
// Python server that keeps only what matters here: the scan, the height kept, the fix sliders, the
// running step and which 3D model is up to date. Started by test_page_after_stop in test_app.py:
//   node page_stop.js path/to/app.js
"use strict";
const fs = require("fs"), vm = require("vm"), assert = require("node:assert/strict");
const sleep = ms => new Promise(r => setTimeout(r, ms));

// ---------- just enough of a page ----------
class El {
  constructor(tag = "div") {
    Object.assign(this, { tag, value: "", checked: false, hidden: false, disabled: false, style: {}, dataset: {}, children: [],
      on: {}, clientWidth: 100, clientHeight: 100, selectedIndex: -1, found: {}, text: "" });
    const names = this.names = new Set();
    this.classList = { add: n => names.add(n), remove: n => names.delete(n), contains: n => names.has(n),
      toggle: (n, on = !names.has(n)) => { if (on) names.add(n); else names.delete(n); return on; } };
  }
  get textContent() { return this.text; }
  set textContent(t) { this.text = String(t); this.children = []; }
  set innerHTML(t) { this.children = []; this.selectedIndex = -1; }
  get parentElement() { return this.up = this.up || new El(); }
  append(...els) { this.children.push(...els); if (this.selectedIndex < 0) this.selectedIndex = 0; }
  addEventListener(name, fn) { (this.on[name] = this.on[name] || []).push(fn); }
  setAttribute() {}
  querySelector(q) { return this.found[q] = this.found[q] || new El(); }
  getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; }
  getContext() { return new Proxy({}, { get: () => () => ({ data: [] }), set: () => true }); }
  fire(name) { for (const fn of this.on[name] || []) fn.call(this, { target: this }); }
}
const inputsIn = el => [...(el.tag === "input" ? [el] : []), ...(el.children || []).flatMap(inputsIn)];

function newPage(code) {
  const elements = {}, $ = q => elements[q] = elements[q] || new El();
  for (const q of ["#exportDone", "#dialog", "#work", "#series"]) $(q).hidden = true;
  const models = ["found", "fixed"].map(value => Object.assign(new El("input"), { value }));
  const SERIES = { "C:/first": ["1a", "1b", "1c"], "C:/second": ["2a", "2b"] };

  // ---------- the stand-in server ----------
  const srv = { folder: "", range: null, version: 0, kept: 2, sealed: 3, model: null, job: { busy: false, task: "", log: [] },
    delay: {}, refuse: {}, asked: [], now: null, exported: null, pick: "found" };
  srv.current = () => !!srv.model && srv.model.version === srv.version;
  const finish = {
    open(b) { Object.assign(srv, { folder: b.folder, uid: b.series_uid, range: [0, 40], labels: false, model: null, exported: null, pick: "found" }); srv.version++; },
    find() { srv.labels = true; srv.kept = 2; srv.sealed = 3; srv.version++; },
    preview() { srv.model = { version: srv.now.version }; },
    export(b) { srv.model = srv.now.old; srv.exported = srv.version; srv.job.result = { folder: b.folder + "/x", files: ["print_model.3mf"], model: srv.pick, turned_down: [] }; },
  };
  const TASK = { open: "opening the scan", find: "finding tissues", preview: "building the 3D preview", export: "exporting" };
  srv.finish = () => { const { path, body } = srv.now; finish[path](body); srv.now = null; srv.job.busy = false; };
  const answer = {
    status: () => ({ ...srv.job, compute: {}, progress: [null, ""], elapsed: 1, can_stop: srv.job.busy, has_scan: !!srv.folder, has_labels: !!srv.labels }),
    info: () => srv.folder ? { open: true, shape: [40, 30, 30], spacing: [1, 1, 1], modality: "CT", z_range: [...srv.range], settings: { auto_cart_noise: true },
      model: srv.pick, scan_warnings: [], phi_fields: 0, export_current: srv.exported === srv.version, fix_sliders: srv.labels ? answer.sliders() : null,
      extra: srv.labels ? { cartilage_search: {}, loose_cartilage_count: 0, bone_joins: [{}, {}], cartilage_gaps_open: [{}], metal: { skin_pieces: 1 } } : {} } : { open: false },
    sliders: () => ({ auto: srv.kept === 2 && srv.sealed === 3, bone_joins_open: 2 - srv.kept,
      kinds: { sealed: { words: "sealed rib ends", total: 3, kept: srv.sealed, length_mm: [2, 3, 4], ml: [.1, .1, .1] },
        bridged: { words: "bone joined across gaps", total: 2, kept: srv.kept, length_mm: [4, 6], ml: [.1, .2] } } }),
    shown: () => srv.model ? { parts: [{ name: "bone" }], current: srv.current(), model: srv.pick, gen: 1, names: ["", "bone"], ml: [0, 1], ...(srv.current() ? { size_mm: [10, 10, 10] } : {}) } : { parts: [], current: false },
    range(b) { srv.range = [b.lo, b.hi]; srv.version++; return { z_range: srv.range }; },
    fix_keep(b) { srv.kept = b.keep.bridged ?? 2; srv.sealed = b.keep.sealed ?? 3; srv.version++; return { fix_sliders: answer.sliders(), model: srv.pick }; },
    model(b) { const changed = b.model !== srv.pick; srv.pick = b.model; if (changed) srv.model = null; return { changed, model: srv.pick, kept: false }; },
    pick_folder: () => ({ available: true, folder: "C:/out" }),
    list_series: b => ({ series: (SERIES[b.folder] || []).map(uid => ({ uid, slices: 40, modality: "CT", description: uid })) }),
    stop() {
      if (!srv.job.busy) return { stopping: false };
      srv.model = srv.now.old; srv.now = null;
      Object.assign(srv.job, { busy: false, stopped: true });
      return { stopping: true };
    },
  };
  const begin = (path, body) => {
    assert(!srv.job.busy, "two steps at once");
    srv.now = { path, body, old: srv.model, version: srv.version }; srv.model = null;
    srv.job = { busy: true, task: TASK[path], log: [], error: "", stopped: false };
    return { started: true };
  };
  const fetch = async (url, opt) => {
    const path = url.replace("/api/", "").split("?")[0], body = opt.body ? JSON.parse(opt.body) : null;
    srv.asked.push((body ? "do " : "get ") + path);
    const no = body && srv.refuse[path];
    const out = no ? { error: no, busy: true } : path === "slice" ? null : TASK[path] && body ? begin(path, body) : path === "preview" ? answer.shown() : answer[path] ? answer[path](body) : {};
    await sleep(srv.delay[path] || 1);            // the answer is from when it was asked for
    return { ok: !no, status: no ? 409 : 200, headers: { get: () => path === "slice" ? "x" : "json" }, json: async () => JSON.parse(JSON.stringify(out)),
      arrayBuffer: async () => new ArrayBuffer(12) };
  };

  const viewer = { parts: [], hidden: new Set(), draw() {}, highlight() {}, setHidden() {},
    pick: () => ({ id: 1, xyz: [0, 0, 0] }),
    async setParts(parts) { await sleep(srv.delay.draw || 1); this.parts = parts; } };
  const document = { querySelector: $, querySelectorAll: q => q === "#fixRows input" ? inputsIn($("#fixRows")) : q === "input[name=model]" ? models : [],
    createElement: t => new El(t), createTextNode: t => t, addEventListener() {}, body: new El(), documentElement: new El(), activeElement: new El(), hidden: false };
  const window = { addEventListener() {}, devicePixelRatio: 1 };
  const page = vm.createContext({ document, window, location: { search: "?k=x" }, URLSearchParams, fetch, performance, console, navigator: {}, screen: {},
    setTimeout: (fn, ms) => setTimeout(fn, ms).unref(), clearTimeout, setInterval: (fn, ms) => setInterval(fn, ms).unref(), clearInterval,
    requestAnimationFrame: fn => fn(), RibViewer: { create: () => viewer } });
  vm.runInContext(code, page);
  const js = e => vm.runInContext(e, page);
  const until = async (e, what = String(e)) => { for (let i = 0; !(typeof e === "string" ? js(e) : e()); i++) { assert(i < 1000, "never: " + what); await sleep(5); } };
  const step = async path => { await until(() => srv.job.busy && srv.now.path === path, path + " starts"); srv.finish(); };
  return { $, srv, js, until, step,
    idle: () => until("!st.busy && !polling"),
    click: q => $(q).onclick(),
    stop() { srv.asked.length = 0; return $("#btnStop").onclick(); },
    height(lo) { $("#s_lo").value = lo; $("#s_lo").fire("input"); },
    row: kind => inputsIn($("#fixRows")).find(r => r.dataset.kind === kind),
    slider(kept, kind = "bridged") { const r = this.row(kind); r.value = kept; r.fire("input"); },
    exported() { srv.exported = srv.version; $("#exportDone").hidden = false; },
    async open(folder) { $("#folderPath").value = folder; $("#btnGo").onclick(); await this.step("open"); await this.step("find"); await this.step("preview"); await this.idle(); },
    models,
    async choose(model) { models.find(r => r.value === model).onchange(); await this.step("preview"); await this.idle(); },
    // the page and the server agree on the height, the fixes, the print size and whether the 3D model is up to date
    agrees(current) {
      assert.equal(srv.current(), current, "the server's answer");
      assert.equal(js("st.stale3d"), !current, "the page says out of date");
      assert.equal(js("!!printSize"), current, "the print size");
      assert.deepEqual([...js("st.z_range"), +$("#s_lo").value, +$("#s_hi").value], [...srv.range, ...srv.range], "the height");
      assert.equal(js("st.info.fix_sliders.kinds.bridged.kept"), srv.kept, "the fixes kept");
      assert.deepEqual([+this.row("bridged").value, +this.row("sealed").value], [srv.kept, srv.sealed], "the fix sliders");
    } };
}

const tests = {
  async "every scan starts as found, and the page says which model is shown and saved"(p) {
    const chosen = () => p.models.filter(r => r.checked).map(r => r.value).join(), said = q => p.$(q).hidden ? "" : p.$(q).textContent;
    const fixes = () => {
      assert.equal(chosen(), "fixed"); assert.equal(p.$("#btnExport").textContent, "Export print files (with the fixes)…");
      assert.equal(p.$("#fixSliders").hidden, false); assert.equal(said("#exportHint") + said("#foundMore"), "");
      assert.doesNotMatch(said("#fixHint"), /print badly/);
    };
    const found = () => {
      assert.equal(chosen(), "found"); assert.equal(p.$("#btnExport").textContent, "Export print files (as found)…");
      // seen without opening or pointing at anything: how it can print, and that it is no sign of an injury
      for (const q of ["#fixHint", "#exportHint"]) { assert.match(said(q), /hollow bones.*open rib ends.*loose parts.*print badly.*not a sign of an injury/i, q); assert(p.$(q).names.has("warnline") || q === "#exportHint"); }
      assert.equal(p.$("#fixSliders").hidden, true); assert.match(said("#foundMore"), /sliders .* not shown here, because .*Choose “With the automatic fixes”/);
    };
    const saved = async words => {
      p.click("#btnExport"); await p.step("export"); await p.idle();
      assert.match(p.$("#exportDoneText").textContent, words); assert.match(p.$("#log").textContent, words.source.includes("as found") ? /^Saved the model as found/ : /^Saved the model with the automatic fixes/);
    };
    fixes(); await saved(/^The model with the automatic fixes is saved/);        // chosen for the first scan
    await p.open("C:/second"); p.agrees(true); found(); assert.match(p.$("#log").textContent, /3D model built, as found/);
    assert.match(p.$("#log").textContent, /joined in the model with the automatic fixes, and are open in this one/);
    await saved(/^The model as found is saved/);
    await p.choose("fixed"); p.agrees(true); fixes(); assert.match(p.$("#log").textContent, /3D model built, with the automatic fixes/);
    await p.choose("found"); p.agrees(true); found();
  },
  async "stop with nothing changed: all as before, up to date"(p) {
    for (const [button, path] of [["#btnFind", "find"], ["#btnPreview", "preview"]]) {
      p.click(button); await p.until(() => p.srv.job.busy); await p.stop(); await p.idle();
      p.agrees(true);
    }
  },
  async "A: stop opening: the page names the scan it shows"(p) {
    const named = () => [p.$("#folderPath").value, p.$("#series").children.map(o => o.value).join(), p.$("#series").selectedIndex, p.$("#series").hidden];
    p.$("#series").selectedIndex = 1; p.$("#series").onchange();             // the second series of the first folder
    await p.step("open"); await p.step("find"); await p.step("preview"); await p.idle();
    p.$("#printSkin").checked = true; p.exported();
    const before = named();
    assert.deepEqual(before, ["C:/first", "1a,1b,1c", 1, false]);
    for (const other of [() => { p.$("#folderPath").value = "C:/second"; p.click("#btnGo"); },
                         () => { p.$("#series").selectedIndex = 2; p.$("#series").onchange(); }]) {
      other(); await p.until(() => p.srv.job.busy);
      assert.equal(p.$("#printSkin").checked, false);
      await p.stop(); await p.idle();
      assert.deepEqual(named(), before);
      assert.equal(p.$("#printSkin").checked, true); assert.equal(p.$("#exportDone").hidden, false);
      p.agrees(true);
    }
    // picking a series there still opens it from the right folder
    p.$("#series").selectedIndex = 2; p.$("#series").onchange(); await p.step("open");
    assert.deepEqual([p.srv.folder, p.srv.uid], ["C:/first", "1c"]);
    await p.step("find"); await p.step("preview"); await p.idle();
    // stopped once the new scan is open: that is the scan on screen
    p.$("#printSkin").checked = true; p.exported(); p.$("#folderPath").value = "C:/second"; p.click("#btnGo");
    await p.step("open"); await p.until(() => p.srv.job.busy); await p.stop(); await p.idle();
    assert.deepEqual(named(), ["C:/second", "2a,2b", 0, false]);
    assert.equal(p.$("#printSkin").checked, false); assert.equal(p.$("#exportDone").hidden, true);
  },
  async "A: the last export's button comes back only with its model"(p) {
    p.exported(); p.click("#btnFind"); await p.until(() => p.srv.job.busy); await p.stop(); await p.idle();
    assert.equal(p.$("#exportDone").hidden, false);
    p.click("#btnFind"); await p.until(() => p.srv.job.busy); p.height(8); await p.stop(); await p.idle();
    assert.equal(p.$("#exportDone").hidden, true);        // another height than the files have
    p.srv.delay = { draw: 60 }; p.exported(); p.click("#btnFind"); await p.until(() => p.srv.job.busy);
    p.stop(); await p.until(() => p.srv.asked.includes("get preview")); await sleep(20); p.height(9); await p.idle(); p.srv.delay = {}; await sleep(300);
    assert.equal(p.$("#exportDone").hidden, true);        // ...also when moved while the page was being put back
    p.exported(); p.click("#btnFind"); await p.step("find"); await p.until(() => p.srv.job.busy); await p.stop(); await p.idle();
    assert.equal(p.$("#exportDone").hidden, true);        // the search finished: another model
  },
  async "a folder that can't be opened: the box names the scan still on screen"(p) {
    for (const refuse of [{}, { list_series: "can't read that" }]) {
      p.srv.refuse = refuse; p.$("#folderPath").value = "C:/empty"; await p.click("#btnGo");
      assert(p.$("#work").classList.contains("err")); assert.equal(p.$("#folderPath").value, "C:/first"); p.agrees(true);
    }
  },
  async "a fix slider moved: the 3D model is out of date at once, and nothing is deleted meanwhile"(p) {
    const old = what => { assert.equal(p.js("st.stale3d"), true, what); assert.equal(p.js("!!printSize"), false, what); };
    p.srv.delay = { fix_keep: 80 };
    p.slider(1); old("slider");
    p.js("st.tool = 'blob'; click3d({})");
    assert.match(p.$("#log").textContent, /Try again in a moment/);
    await sleep(20); assert(!p.srv.asked.some(a => /delete_piece/.test(a)), "deleted on the old model");
    await p.step("preview"); await p.idle(); p.agrees(true);
    p.click("#btnFixAuto"); old("reset"); await p.step("preview"); await p.idle(); p.agrees(true);
    // moved after the 3D model was fetched, with the app's answer still to come once it is drawn
    p.srv.delay = { fix_keep: 200, draw: 40 }; p.click("#btnPreview"); await p.until(() => p.srv.job.busy); p.srv.asked.length = 0;
    p.stop(); await p.until(() => p.srv.asked.includes("get preview")); await sleep(20); p.slider(0); await p.idle();
    assert(p.js("fixInFlight"), "too slow to tell"); old("moved after the fetch");
  },
  async "a refused fix slider goes back, and the page says so"(p) {
    const no = "The step you stopped is still finishing up. Try again in a moment.";
    p.srv.refuse = { fix_keep: no }; p.slider(1); p.slider(0); await sleep(30);
    p.agrees(true); assert.match(p.$("#log").textContent, /put back .* still finishing up/);
    // on its way as Stop is pressed: said after the Stop too
    p.srv.delay = { fix_keep: 60 }; p.click("#btnPreview"); await p.until(() => p.srv.job.busy); p.slider(1); await p.stop(); await p.idle();
    p.agrees(true); assert.match(p.$("#log").textContent, /^Stopped\. .* put back .* still finishing up/);
    await sleep(700); assert(!p.srv.asked.includes("do preview")); p.agrees(true);
    // with a height moved as well, the model did change
    p.slider(1); p.height(5); await sleep(400); p.agrees(false);
    // told once: a later Stop has nothing to do with it
    p.click("#btnFind"); await p.until(() => p.srv.job.busy); await p.stop(); await p.idle();
    assert.equal(p.$("#log").textContent, "Stopped. Nothing was changed by the step you stopped.");
  },
  async "a height moved between two refused fix moves stays out of date"(p) {
    p.height(8); await sleep(300); p.click("#btnPreview"); await p.step("preview"); await p.idle(); p.agrees(true);
    p.click("#btnFind"); await p.until(() => p.srv.job.busy); await p.stop(); await p.idle(); p.agrees(true);
    p.srv.refuse = { fix_keep: "Try again in a moment." }; p.srv.delay = { fix_keep: 350 };
    p.slider(1); await sleep(20); p.height(0); await sleep(20); p.slider(0);
    await p.until("!changing()"); await sleep(300); p.agrees(false); assert.equal(p.srv.range[0], 0);
    p.js("st.tool = 'blob'; click3d({})"); await sleep(20);
    assert(!p.srv.asked.includes("do delete_piece"), "deleting on a model of another height");
  },
  async "a slider moved right after all fixes are put back keeps its place"(p) {
    p.slider(0); p.slider(1, "sealed"); await p.step("preview"); await p.idle(); p.agrees(true);
    p.srv.delay = { fix_keep: 40 }; p.click("#btnFixAuto"); await sleep(10); p.slider(1);
    await p.step("preview"); await p.idle(); assert.deepEqual([p.srv.kept, p.srv.sealed], [1, 3]); p.agrees(true);
  },
  async "a rebuild asked for by hand isn't done twice"(p) {
    p.slider(1); await sleep(50); p.srv.asked.length = 0; p.click("#btnPreview"); await p.step("preview"); await p.idle(); await sleep(700);
    assert.equal(p.srv.asked.filter(a => a === "do preview").length, 1); p.agrees(true);
  },
  async "B: height moved during a search, then Stop at once"(p) {
    p.click("#btnFind"); await p.until(() => p.srv.job.busy);
    p.height(7); await p.stop(); await p.idle();
    p.agrees(false); assert.equal(p.srv.range[0], 7);
    await sleep(400); p.agrees(false);
  },
  async "B: height moved while the 3D model comes back after Stop"(p) {
    for (const [where, lo] of [["preview", 5], ["draw", 6], ["info", 8]]) {
      p.srv.delay = { [where]: 60 }; p.click("#btnFind"); await p.until(() => p.srv.job.busy);
      p.stop(); await p.until(() => p.srv.asked.includes(where === "info" ? "get info" : "get preview")); await sleep(where === "draw" ? 30 : 10);
      p.height(lo); await p.idle(); p.srv.delay = {}; await sleep(300);
      p.agrees(false); assert.equal(p.srv.range[0], lo, where);
      p.click("#btnPreview"); await p.step("preview"); await p.idle(); p.agrees(true);
    }
  },
  async "B: height moved while a finished 3D model is fetched"(p) {
    for (const [where, lo] of [["preview", 5], ["draw", 6]]) {
      p.srv.delay = { [where]: 60 }; p.click("#btnPreview"); await p.until(() => p.srv.job.busy); p.srv.asked.length = 0; p.srv.finish();
      await p.until(() => p.srv.asked.includes("get preview")); await sleep(where === "draw" ? 30 : 10);
      p.height(lo); await p.idle(); p.srv.delay = {}; await sleep(300);
      p.agrees(false); assert.match(p.$("#log").textContent, /doesn't show your latest changes/);
      p.click("#btnPreview"); await p.step("preview"); await p.idle(); p.agrees(true);
    }
  },
  async "B: height moved just before a search ends or a build starts"(p) {
    p.click("#btnFind"); await p.until(() => p.srv.job.busy); p.height(9); p.srv.finish();
    await p.step("preview"); await p.idle(); await sleep(300);
    p.agrees(true); assert.equal(p.srv.range[0], 9);
    p.height(4); p.click("#btnPreview"); await p.step("preview"); await p.idle(); await sleep(300);
    p.agrees(true); assert.equal(p.srv.range[0], 4);
  },
  async "B: a height set for the last scan never reaches the next"(p) {
    p.height(9); p.$("#folderPath").value = "C:/second"; p.click("#btnGo"); await p.until(() => p.srv.job.busy);
    p.height(12); await p.step("open"); await p.step("find"); await p.step("preview"); await p.idle(); await sleep(300);
    p.agrees(true); assert.deepEqual(p.srv.range, [0, 40]);
  },
  async "B and C: fix slider on its way when Stop is pressed"(p) {
    p.srv.delay = { fix_keep: 60 }; p.click("#btnPreview"); await p.until(() => p.srv.job.busy);
    p.slider(1); p.slider(0); await p.stop(); await p.idle();
    p.agrees(false); assert.equal(p.srv.kept, 0);
    await sleep(700); assert(!p.srv.asked.includes("do preview"), "a rebuild started by itself after Stop"); p.agrees(false);
  },
  async "C: no rebuild by itself after Stop, whenever the slider moved"(p) {
    for (const [wait, kept] of [[20, 1], [560, 0]]) {        // before and after its 500 ms timer has gone off
      p.click("#btnPreview"); await p.until(() => p.srv.job.busy); p.slider(kept); await sleep(wait);
      await p.stop(); await p.idle(); await sleep(700);
      assert(!p.srv.asked.includes("do preview"), "a rebuild started by itself after Stop"); p.agrees(false);
    }
    p.slider(1); await p.step("preview"); await p.idle(); p.agrees(true);      // moved after the Stop: rebuilt as usual
  },
  async "I: last search tells of bone joins turned off"(p) {
    const facts = () => p.$("#searchFacts").textContent;
    assert.match(facts(), /2 bone gap\(s\) joined$/);
    for (const [kept, words] of [[1, /1 bone gap\(s\) joined and 1 left open with the slider in step 4$/], [0, /0 bone gap\(s\) joined and 2 left open/], [2, /2 bone gap\(s\) joined$/]]) {
      p.slider(kept); await p.step("preview"); await p.idle(); assert.match(facts(), words); p.agrees(true);
    }
  },
};
(async () => {
  const code = fs.readFileSync(process.argv[2], "utf8");
  const failed = (await Promise.all(Object.entries(tests).map(async ([name, fn]) => {
    const p = newPage(code);
    try { await p.until("typeof openFolder === 'function'"); await sleep(20); await p.open("C:/first"); p.agrees(true); assert.equal(p.srv.pick, "found");
      await p.choose("fixed"); p.agrees(true); p.srv.asked.length = 0; await fn(p); return ""; }
    catch (e) { return `FAILED ${name}: ${e.message.split("\n").slice(0, 12).join(" ")} ${(e.stack.match(/page_stop\.js:\d+/g) || []).slice(0, 3)}`; }
  }))).filter(Boolean);
  console.log(failed.length ? failed.join("\n") : `${Object.keys(tests).length} page checks passed`);
  process.exit(failed.length ? 1 : 0);
})();
