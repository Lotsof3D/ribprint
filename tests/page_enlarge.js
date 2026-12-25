// Runs the app's real page code (ribprint/web/app.js) without a browser, to check the slice views. "Enlarge": the same
// spot is the same voxel in both sizes, Esc and the buttons go back, and nothing but the display changes. The colors:
// every code the app sends has one, in the key too, and a code this page doesn't know never stops a slice from drawing.
//   node page_enlarge.js path/to/app.js
"use strict";
const fs = require("fs"), path = require("path"), vm = require("vm"), assert = require("node:assert/strict");
const sleep = ms => new Promise(r => setTimeout(r, ms));
const SHAPE = [40, 30, 50], MM = [2.5, 1.2, 0.8];          // z, y, x: no two alike, so a mix-up shows
const BAR = 26, DPR = 1.5, GRAY = 100;
const PLANE = { z: [2, 1], y: [2, 0], x: [1, 0] };          // which of z, y, x a view's columns and rows are

// ---------- just enough of a page ----------
class El {
  constructor(tag = "div", doc = null) {
    Object.assign(this, { tag, tagName: tag.toUpperCase(), doc, value: "", type: "", checked: false, hidden: false, disabled: false, style: {}, dataset: {},
      children: [], on: {}, selectedIndex: -1, found: {}, text: "", attrs: {}, pixels: null, size: () => [100, 100], drawn: null });
    const names = this.names = new Set();
    this.classList = { add: n => names.add(n), remove: n => names.delete(n), contains: n => names.has(n),
      toggle: (n, on = !names.has(n)) => { if (on) names.add(n); else names.delete(n); return on; } };
  }
  get clientWidth() { return this.size()[0]; }
  get clientHeight() { return this.size()[1]; }
  get textContent() { return this.text; }
  set textContent(t) { this.text = String(t); this.children = []; }
  set innerHTML(t) { this.children = []; }
  get parentElement() { return this.up = this.up || new El(); }
  append(...els) { for (const e of els) if (e instanceof El) e.up = this; this.children.push(...els); }
  contains(e) { for (; e; e = e.up) if (e === this) return true; return false; }
  addEventListener(name, fn) { (this.on[name] = this.on[name] || []).push(fn); }
  setAttribute(k, v) { this.attrs[k] = v; }
  focus() { this.doc.activeElement = this; }
  setPointerCapture() {}
  querySelector(q) { return this.found[q] = this.found[q] || new El("div", this.doc); }
  getBoundingClientRect() { return { left: 300, top: 60 + BAR, width: this.clientWidth, height: this.clientHeight }; }
  getContext() {
    return new Proxy({}, { set: () => true, get: (_, k) => k === "createImageData" ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
      : k === "drawImage" ? (img, x, y, w, h) => { this.drawn = [x, y, w, h]; } : k === "putImageData" ? im => { this.pixels = im.data; } : () => {} });
  }
  fire(name, more = {}) { return Promise.all((this.on[name] || []).map(fn => fn.call(this, { target: this, preventDefault() {}, ...more }))); }
}

function newPage(code) {
  const doc = { activeElement: null }, elements = {}, $ = q => elements[q] = elements[q] || new El("div", doc);
  for (const q of ["#exportDone", "#dialog", "#work", "#series", "#about", "#report"]) $(q).hidden = true;
  $("#s_brush").value = "4"; $("#s_depth").value = "1"; $("#c_overlay").checked = true;
  // four views of 400 x 300 in a 2 x 2 grid, or one of 804 x 604, as in app.css; the canvas is under the title bar
  const page4 = new El("div", doc);
  const views = ["y", "x", "z"].map(axis => {
    const el = new El("div", doc), canvas = el.found.canvas = new El("canvas", doc), bar = el.found[".vt"] = new El("div", doc);
    const box = el.found[".vbtn"] = new El("div", doc), title = el.found[".vt span"] = new El("span", doc);
    el.dataset.axis = axis; bar.append(title, box); el.append(bar, canvas); page4.append(el);
    canvas.size = () => !$("#views").names.has("big") ? [400, 300 - BAR] : el.names.has("chosen") ? [804, 604 - BAR] : [0, 0];
    return { axis, el, canvas, bar, box, title };
  });
  const srv = { job: { busy: false, task: "", log: [] }, open: true, labels: true, sent: [], slices: [], confirm: false, extra: {}, fix_sliders: null, codes: [] };
  const info = () => ({ open: srv.open, shape: SHAPE, spacing: MM, modality: "CT", z_range: [0, SHAPE[0]], settings: {}, model: "fixed", scan_warnings: [], phi_fields: 0, extra: srv.extra, fix_sliders: srv.fix_sliders });
  const slice = q => {
    const [c, r] = PLANE[q.get("axis")], w = SHAPE[c], h = SHAPE[r], b = new ArrayBuffer(12 + 2 * w * h), d = new DataView(b);
    srv.slices.push(q.get("axis") + q.get("i"));
    d.setUint16(0, w, true); d.setUint16(2, h, true); d.setFloat32(4, MM[r], true); d.setFloat32(8, MM[c], true);
    new Uint8Array(b).fill(GRAY, 12, 12 + w * h).set(srv.codes, 12 + w * h);        // the first pixels carry these codes
    return b;
  };
  const answer = { status: () => ({ ...srv.job, compute: {}, progress: [null, ""], elapsed: 1, can_stop: srv.job.busy, has_scan: srv.open, has_labels: srv.labels }),
    info, preview: () => ({ parts: [{ name: "bone" }], current: true, gen: 1, names: ["", "bone"], ml: [0, 1] }),
    list_series: () => ({ series: [{ uid: "1", slices: 40, modality: "CT" }] }),
    stop: () => { Object.assign(srv.job, { busy: false, stopped: true }); return {}; },
    paint: () => ({ changed: 5 }), delete_blob: () => srv.confirm ? { needs_confirm: true, label: "bone", ml: 90, piece: 1, gen: 1 } : { deleted: false } };
  const job = task => { srv.job = { busy: true, task, log: [] }; return {}; };
  const fetch = async (url, opt = {}) => {
    const [path, q] = url.replace("/api/", "").split("?"), body = opt.body ? JSON.parse(opt.body) : null;
    if (body && !/^(client_|settings)/.test(path)) srv.sent.push([path, body]);
    const out = path === "slice" ? slice(new URLSearchParams(q)) : path === "find" ? job("finding tissues") : path === "open" ? job("opening the scan")
      : answer[path] ? answer[path](body) : {};
    await sleep(1);
    return { ok: true, status: 200, headers: { get: () => path === "slice" ? "x" : "json" }, json: async () => JSON.parse(JSON.stringify(out)), arrayBuffer: async () => out };
  };
  const viewer = { parts: [], hidden: new Set(), draw() {}, highlight() {}, setHidden() {}, async setParts(p) { this.parts = p; } };
  const keys = [];
  Object.assign(doc, { querySelector: $, querySelectorAll: q => q === ".view[data-axis]" ? views.map(v => v.el) : [], createElement: t => new El(t, doc), createTextNode: t => t,
    addEventListener: (name, fn, first) => { if (name === "keydown") keys[first ? "unshift" : "push"](fn); },
    removeEventListener: (_, fn) => { if (keys.includes(fn)) keys.splice(keys.indexOf(fn), 1); }, body: new El("body", doc), documentElement: new El("html", doc), hidden: false });
  doc.activeElement = doc.body;
  let skew = 0;      // the page's clock: moved by the tests alone, so a slow computer is not taken for a slow user
  const page = vm.createContext({ document: doc, window: { addEventListener() {}, devicePixelRatio: DPR }, location: { search: "?k=x" }, URLSearchParams, fetch, console, navigator: {}, screen: {},
    performance: { now: () => skew }, setTimeout: (fn, ms) => setTimeout(fn, ms).unref(), clearTimeout, setInterval: (fn, ms) => setInterval(fn, ms).unref(), clearInterval,
    requestAnimationFrame: fn => fn(), RibViewer: { create: () => viewer } });
  vm.runInContext(code, page);
  const js = e => vm.runInContext(e, page), V = axis => views.find(v => v.axis === axis);
  const until = async (e, what = String(e)) => { for (let i = 0; !(typeof e === "string" ? js(e) : e()); i++) { assert(i < 600, "never: " + what); await sleep(5); } };
  const big = axis => js(`views.find(v => v.axis === "${axis}")`).enlarge;
  // where the middle of a voxel is on screen, worked out here from the scan and the size of the view alone
  const spot = (axis, col, row) => {
    const [c, r] = PLANE[axis], [W, H] = V(axis).canvas.size(), w = SHAPE[c] * MM[c], h = SHAPE[r] * MM[r], s = Math.min(W / w, H / h);
    return { clientX: 300 + (W - w * s) / 2 + (col + .5) * MM[c] * s, clientY: 60 + BAR + (H - h * s) / 2 + (row + .5) * MM[r] * s, pointerId: 1 };
  };
  return { $, js, srv, V, until, spot, doc, big, views,
    later: () => { skew += 1000; },                       // past the pause after a change of size
    async press(b) { skew += 1000; b.focus(); b.onclick(); skew += 1000; await sleep(0); },
    go: (from, to) => js(`views.find(v => v.axis === "${from}")`).go[to],
    async key(key, target = doc.body) { let stop = false; for (const fn of [...keys]) { fn({ key, target, preventDefault() {}, stopImmediatePropagation() { stop = true; } }); if (stop) break; } },
    async click(axis, col, row) { const at = spot(axis, col, row), c = V(axis).canvas; await c.fire("pointerdown", at); await c.fire("pointerup", at); await sleep(5); },
    shown(axis) {
      assert.equal(js("st.big"), axis); assert.equal($("#views").names.has("big"), !!axis);
      for (const v of views) {
        const on = v.axis === axis, b = big(v.axis);
        assert.equal(v.el.names.has("chosen"), on); assert.equal(b.text, on ? "Back to four views" : "Enlarge");
        assert(b.attrs["aria-label"].startsWith(b.text)); assert.equal(b.disabled, false);
        if (axis && !on) continue;
        // drawn again for the size it now has, not stretched: a pixel of the canvas for each one on the screen
        const [W, H] = v.canvas.size(), [, , w, h] = v.canvas.drawn;
        assert.deepEqual([v.canvas.width, v.canvas.height], [Math.floor(W * DPR), Math.floor(H * DPR)], "the size of " + v.axis);
        assert(Math.abs(w - W * DPR) < 2 || Math.abs(h - H * DPR) < 2, "the picture fills the view");
      }
    } };
}

const tests = {
  async "a spot is the same voxel in both sizes, for every tool"(p) {
    for (const axis of ["y", "x", "z"]) for (const at of [[0, 0], [7, 11], [20, 3], [29, 29]]) {
      const got = [];
      for (const size of ["", axis]) {
        p.js(`setBig("${size}")`); p.shown(size); p.later();
        const row = [axis, size, ...at].join(" ");
        p.js("st.pos = { x: 1, y: 2, z: 3 }; pickTool('look')"); await p.click(axis, ...at);
        got.push(JSON.stringify(p.js("st.pos")));
        for (const [tool, path] of [["paint", "paint"], ["erase", "paint"], ["blob", "delete_blob"]]) {
          p.js(`pickTool("${tool}")`); p.srv.sent.length = 0; await p.click(axis, ...at);
          assert.equal(p.srv.sent.length, 1, row); const [asked, b] = p.srv.sent[0];
          assert.equal(asked, path); assert.equal(b.axis, axis); assert.equal(b.i, p.js(`st.pos.${axis}`), row);
          const [c, r] = path === "paint" ? b.points[0] : [b.col, b.row];
          assert(Math.abs(c - at[0]) < 1e-6 && Math.abs(r - at[1]) < 1e-6, `${row} ${tool}: ${c}, ${r}`);
          if (path === "paint") assert.deepEqual([b.radius_mm, b.depth, b.label], [4, 1, tool === "erase" ? 0 : 2]);
        }
      }
      assert.equal(got[0], got[1]);
      const want = { x: 1, y: 2, z: 3 }, [c, r] = PLANE[axis];
      want["zyx"[c]] = at[0]; want["zyx"[r]] = r === 0 ? SHAPE[0] - 1 - at[1] : at[1];
      assert.deepEqual(JSON.parse(got[1]), want);
    }
  },
  async "enlarge and back: the button, the title bar, never the picture"(p) {
    for (const v of p.views) {
      await p.press(p.big(v.axis)); p.shown(v.axis); await p.press(p.big(v.axis)); p.shown("");
      await v.bar.fire("dblclick"); p.shown(v.axis); p.later(); await v.bar.fire("dblclick"); p.shown(""); p.later();
      await v.bar.fire("dblclick", { target: p.big(v.axis) }); p.shown("");         // the button has had its own clicks
      assert(!v.canvas.on.dblclick);
    }
    assert.deepEqual(p.srv.sent, [], "enlarging asks the app for no change");
  },
  async "a double click on Enlarge doesn't paint, delete or press what is under it next"(p) {
    for (const tool of ["paint", "blob"]) {
      p.js(`pickTool("${tool}")`); p.later(); p.big("z").onclick();
      await p.click("z", 5, 5); p.big("z").onclick(); p.go("z", "x").onclick(); await p.V("z").bar.fire("dblclick");
      p.shown("z"); assert.deepEqual(p.srv.sent, []);
      p.later(); await p.click("z", 5, 5); assert.equal(p.srv.sent.length, 1); p.srv.sent.length = 0;
      await p.press(p.big("z")); p.shown("");
    }
  },
  async "Esc goes back, after what Esc closes already"(p) {
    const el = (tag, type = "") => Object.assign(new El(tag, p.doc), { type });
    const open = () => { p.js("setBig('y')"); p.later(); };
    open(); await p.key("Escape"); p.shown("");
    open(); await p.key("Escape", el("input", "range")); p.shown("");            // the brush size was just changed
    open(); await p.key("a"); p.shown("y");
    for (const t of [el("input", "text"), el("select"), el("textarea")]) { await p.key("Escape", t); p.shown("y"); }
    for (const box of ["#about", "#report"]) {
      const close = p.$(box === "#about" ? "#btnAboutClose" : "#btnReportClose"); close.click = close.onclick;
      p.$(box).hidden = false; await p.key("Escape"); assert.equal(p.$(box).hidden, true); p.shown("y");
    }
    p.js("ask('Sure?', '', false)"); await p.key("Escape"); assert.equal(p.$("#dialog").hidden, true); p.shown("y");
    p.js("pickTool('paint')"); await p.V("y").canvas.fire("pointerdown", p.spot("y", 5, 5));
    await p.key("Escape"); p.big("y").onclick(); p.shown("y");                    // not under a stroke
    await p.V("y").canvas.fire("pointerup", p.spot("y", 5, 5)); await p.key("Escape"); p.shown("");
    assert.equal(p.js("st.tool"), "paint");
    // the 3D page keeps its own Esc
    p.js("setPage('view'); pickTool('blob')"); await p.key("Escape"); assert.deepEqual([p.js("st.page"), p.js("st.tool")], ["view", "look"]);
    await p.key("Escape"); assert.equal(p.js("st.page"), "scan"); p.shown("");
  },
  async "switching view, and scrolling, while enlarged"(p) {
    await p.press(p.big("y"));
    for (const [from, to] of [["y", "x"], ["x", "z"], ["z", "y"]]) {
      await p.press(p.go(from, to)); p.shown(to);
      assert.equal(p.doc.activeElement, p.go(to, to), "the keyboard stays on the button pressed");
      assert.deepEqual(["y", "x", "z"].map(a => p.go(to, a).attrs["aria-pressed"]), ["y", "x", "z"].map(a => String(a === to)));
    }
    p.js("st.pos = { x: 25, y: 15, z: 20 }"); p.srv.slices.length = 0;
    await p.V("y").canvas.fire("wheel", { deltaY: -1 }); await p.V("y").canvas.fire("wheel", { deltaY: 1, shiftKey: true }); await sleep(10);
    assert.deepEqual(p.srv.slices, ["y16", "y11"]); assert.equal(p.V("y").title.text, "slice 12 of 30");
    // a spot clicked in one view is the slice the next one shows
    p.js("pickTool('look')"); await p.click("y", 33, 9); await p.press(p.go("y", "x")); assert.equal(p.V("x").title.text, "slice 34 of 50");
    p.go("x", "z").focus(); await p.key("Escape"); p.shown(""); assert.equal(p.doc.activeElement, p.big("x"), "the keyboard isn't lost");
  },
  async "never stuck: the 3D page, and another scan"(p) {
    p.js("setBig('z'); setPage('view')"); p.shown(""); p.js("setPage('scan')"); p.shown("");
    p.js("setBig('z')"); p.shown("z");
    p.$("#folderPath").value = "C:/other"; p.$("#btnGo").onclick(); await p.until(() => p.srv.sent.some(s => s[0] === "open"));
    assert.equal(p.js("st.big"), ""); assert(!p.$("#views").names.has("big")); assert(p.big("z").disabled, "no scan to enlarge");
  },
  async "while a search runs, and after Stop"(p) {
    p.$("#btnFind").onclick(); await p.until("sweep.active"); assert.equal(p.$("#work").names.has("live"), true);
    await p.press(p.big("z")); await p.until(() => p.srv.slices.length > 6); p.shown("z"); assert(p.js("!!sweep.timer"), "still moving by itself");
    await p.press(p.go("z", "y")); p.shown("y");
    p.js("pickTool('paint')"); p.srv.sent.length = 0; await p.click("y", 8, 8);
    assert.equal(p.js("st.pos.x"), 8); assert.deepEqual(p.srv.sent, [], "a click only looks while it runs");
    await p.$("#btnStop").onclick(); await p.until("!st.busy && !polling"); await sleep(10);
    p.shown("y"); p.srv.sent.length = 0; await p.click("y", 8, 8); assert.equal(p.srv.sent[0][0], "paint");
    await p.key("Escape"); p.shown("");
  },
  async "every color code is drawn, and an unknown one never stops the slice"(p) {
    const MARROW = [20, 20, 148].join();       // [0, 0, 160] at 80% over the gray
    const steps = [11, 12, 13, 14, 15, 16, 17], codes = [0, 1, 2, 3, 4, 5, 6, ...steps];
    const draw = async list => {
      p.srv.codes = list; for (const v of p.views) p.js(`views.find(v => v.axis === "${v.axis}")`).img.pixels = null;
      p.$("#log").textContent = ""; p.js("refreshAll()"); await sleep(15);
      return p.views.map(({ axis }) => {
        const px = p.js(`views.find(v => v.axis === "${axis}")`).img.pixels; assert(px, `the ${axis} view was not drawn: ${p.$("#log").text}`);
        return [...list, 0].map((_, i) => [...px.slice(4 * i, 4 * i + 3)].join());       // ...and the pixel after them
      });
    };
    p.$("#c_fixes").checked = true;
    for (const seen of await draw(codes)) {
      assert.equal(new Set(seen.slice(0, codes.length)).size, codes.length, "two codes look the same: " + seen);
      assert.equal(seen[codes.indexOf(13)], MARROW, "marrow space inside found bone is deep blue");
      assert.equal(seen.at(-1), [GRAY, GRAY, GRAY].join());
    }
    assert.equal(p.$("#otherKey").hidden, true);
    for (const seen of await draw([1, 9, 18, 200, 13])) {
      const plain = [GRAY, GRAY, GRAY].join();
      assert.equal(seen[5], plain); assert(seen[1] === seen[2] || seen[1] !== plain);
      for (const s of seen.slice(0, 5)) assert.notEqual(s, plain, "tissue of an unknown kind is hidden");
      assert.equal(seen[4], MARROW, "what comes after it is drawn too");
    }
    assert.equal(p.$("#otherKey").hidden, false, "the key says what the extra color is");
    p.js("openSeries({ folder: 'C:/x', index: 0, series: [{ uid: '1' }] })"); await sleep(0); assert.equal(p.$("#otherKey").hidden, true, "gone with its scan");
    await p.$("#btnStop").onclick(); await p.until("!st.busy && !polling");
    p.$("#c_overlay").checked = false; for (const seen of await draw([13, 200])) assert.equal(new Set(seen).size, 1, "colors off");
    // the key under the slices has the same color for each step
    const key = fs.readFileSync(path.join(path.dirname(process.argv[2]), "app.html"), "utf8").match(/<div id="fixKey"[^]*?<\/div>/)[0].toUpperCase();
    for (const c of steps) { const hex = "#" + p.js(`COLORS[${c}]`).map(v => v.toString(16).padStart(2, "0")).join("").toUpperCase(); assert(key.includes(hex), `no ${hex} in the key`); }
  },
  async "what the scan shows is told apart from what the fixes added"(p) {
    const kind = { words: "x", total: 1, kept: 1, length_mm: [2], ml: [.1] };
    const told = async (ml, kinds = {}) => { p.srv.extra = { fixes_ml: ml }; p.srv.fix_sliders = { auto: true, kinds }; await p.js("loadInfo(false)"); return p.$("#fixHint").text; };
    const t = await told({ filled: 12, sealed: 3, bridged: 0, wall: 1.6, pad: 0, marrow: 0, inside: 73 }, { filled: kind, sealed: kind });
    assert.match(t, /added 15 ml: 12 ml filling bones, 3 ml sealing rib ends\./); assert.match(t, /In both models: 75 ml of thin bone walls, followed on the scan, and marrow space .* colored in by the program/);
    assert.deepEqual(p.$("#fixRows").children.map(row => row.children.at(-1).dataset.kind), ["filled", "sealed"]);
    assert.match(await told({ wall: 2, inside: 20 }), /In both models: 22 ml/);
    for (const ml of [{ filled: 5 }, {}]) assert.doesNotMatch(await told(ml), /NaN|undefined|both models/);
    p.js("st.info.model = 'found'; enable()");
    assert.match(p.$("#fixHint").text, /can print badly.*can come from the scan itself.*not a sign of an injury/);
    assert.match(p.$("#foundMore").text, /followed on the scan.*marrow space inside them is colored in by the program/);
    assert.doesNotMatch(p.$("#foundMore").text, /slider/, "no fixes found: no sliders to look for");
  },
};
(async () => {
  const code = fs.readFileSync(process.argv[2], "utf8");
  const failed = (await Promise.all(Object.entries(tests).map(async ([name, fn]) => {
    const p = newPage(code);
    try { await p.until("!!(st.info && had3d) && views.every(v => v.fit)"); await sleep(20); p.srv.sent.length = 0; p.shown(""); await fn(p); return ""; }
    catch (e) { return `FAILED ${name}: ${e.message.split("\n").slice(0, 12).join(" ")} ${(e.stack.match(/page_enlarge\.js:\d+/g) || []).slice(0, 3)}`; }
  }))).filter(Boolean);
  console.log(failed.length ? failed.join("\n") : `${Object.keys(tests).length} enlarge checks passed`);
  process.exit(failed.length ? 1 : 0);
})();
