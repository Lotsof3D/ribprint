/* ribprint 3D viewer core: decode packed meshes, draw them with WebGL, orbit
   camera, and build STL and 3MF files. Shared by viewer.html (the shareable file) and the
   desktop app. No libraries needed. Coordinates in mm: x = patient left,
   y = toward the back, z = toward the head. */
"use strict";

const RibViewer = (() => {
  async function gunzipB64(b64) {
    const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    if (typeof DecompressionStream === "undefined")
      throw new Error("This browser is too old to open the model. Please try a current Chrome, Edge, Firefox or Safari.");
    const stream = new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Response(stream).arrayBuffer();
  }

  function decode(buf) {
    const dv = new DataView(buf);
    const nv = dv.getUint32(0, true), nf = dv.getUint32(4, true);
    const lo = [0, 1, 2].map(i => dv.getFloat32(8 + 4 * i, true));
    const hi = [0, 1, 2].map(i => dv.getFloat32(20 + 4 * i, true));
    const q = new Uint16Array(buf, 32, nv * 3);
    const offI = 32 + nv * 6;
    const idx = new Uint32Array(buf.slice(offI, offI + nf * 12));
    const pos = new Float32Array(nv * 3);
    for (let i = 0; i < nv; i++) for (let k = 0; k < 3; k++)
      pos[3 * i + k] = lo[k] + (q[3 * i + k] / 65535) * (hi[k] - lo[k]);
    const nrm = new Float32Array(nv * 3);
    for (let t = 0; t < nf; t++) {
      const a = idx[3 * t] * 3, b = idx[3 * t + 1] * 3, c = idx[3 * t + 2] * 3;
      const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
      const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const j of [a, b, c]) { nrm[j] += nx; nrm[j + 1] += ny; nrm[j + 2] += nz; }
    }
    for (let i = 0; i < nv * 3; i += 3) {
      const l = Math.hypot(nrm[i], nrm[i + 1], nrm[i + 2]) || 1;
      nrm[i] /= l; nrm[i + 1] /= l; nrm[i + 2] /= l;
    }
    return { pos, nrm, idx, nf, lo, hi };
  }

  function stlBlob(list, bridges = []) {
    let total = 0; for (const p of list) total += p.mesh.nf;
    const buf = new ArrayBuffer(84 + 50 * total), dv = new DataView(buf);
    const head = bridges.length ? "Preview mm. Artificial " + bridges.join("/") + " bridges may hide gaps."
      : "ribprint preview - reduced detail - units: millimeters";
    for (let i = 0; i < head.length; i++) dv.setUint8(i, head.charCodeAt(i));
    dv.setUint32(80, total, true);
    let o = 84;
    for (const p of list) {
      const { pos, idx, nf } = p.mesh;
      for (let t = 0; t < nf; t++) {
        const a = idx[3 * t] * 3, b = idx[3 * t + 1] * 3, c = idx[3 * t + 2] * 3;
        const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
        const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
        const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const l = Math.hypot(nx, ny, nz) || 1;
        dv.setFloat32(o, nx / l, true); dv.setFloat32(o + 4, ny / l, true); dv.setFloat32(o + 8, nz / l, true); o += 12;
        for (const j of [a, b, c]) { dv.setFloat32(o, pos[j], true); dv.setFloat32(o + 4, pos[j + 1], true); dv.setFloat32(o + 8, pos[j + 2], true); o += 12; }
        dv.setUint16(o, 0, true); o += 2;
      }
    }
    return new Blob([buf], { type: "model/stl" });
  }

  // ---- 3MF: one file, each part its own named, colored object, lined up in place.
  // Same layout as ribprint/threemf.py (see there for what each slicer does with it).
  const CRC_TABLE = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
    return t;
  })();
  function crc32(bytes) {
    let c = 0xFFFFFFFF;
    for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 255] ^ (c >>> 8);
    return (c ^ 0xFFFFFFFF) >>> 0;
  }
  async function deflateRaw(bytes) {      // null where the browser can't: the file is then just bigger
    if (typeof CompressionStream === "undefined") return null;
    try {
      const s = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate-raw"));
      return new Uint8Array(await new Response(s).arrayBuffer());
    } catch (e) { return null; }
  }
  async function zipBlob(files, type) {
    const enc = new TextEncoder(), out = [], central = [];
    const d = new Date();
    const time = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
    const date = ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
    let offset = 0;
    for (const f of files) {
      const name = enc.encode(f.name), data = typeof f.data === "string" ? enc.encode(f.data) : f.data;
      const crc = crc32(data), packed = await deflateRaw(data), body = packed || data, method = packed ? 8 : 0;
      const loc = new DataView(new ArrayBuffer(30)), cen = new DataView(new ArrayBuffer(46));
      loc.setUint32(0, 0x04034b50, true); loc.setUint16(4, 20, true); loc.setUint16(6, 0x0800, true);
      loc.setUint16(8, method, true); loc.setUint16(10, time, true); loc.setUint16(12, date, true);
      loc.setUint32(14, crc, true); loc.setUint32(18, body.length, true); loc.setUint32(22, data.length, true);
      loc.setUint16(26, name.length, true);
      cen.setUint32(0, 0x02014b50, true); cen.setUint16(4, 20, true); cen.setUint16(6, 20, true);
      cen.setUint16(8, 0x0800, true); cen.setUint16(10, method, true); cen.setUint16(12, time, true);
      cen.setUint16(14, date, true); cen.setUint32(16, crc, true); cen.setUint32(20, body.length, true);
      cen.setUint32(24, data.length, true); cen.setUint16(28, name.length, true); cen.setUint32(42, offset, true);
      out.push(loc, name, body); central.push(cen, name);
      offset += 30 + name.length + body.length;
    }
    let size = 0; for (const c of central) size += c.byteLength;
    const end = new DataView(new ArrayBuffer(22));
    end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
    end.setUint32(12, size, true); end.setUint32(16, offset, true);
    return new Blob([...out, ...central, end], { type });
  }
  function weld(mesh) {
    // the screen copy repeats corners along sharp edges; a print file needs them shared
    const { pos, idx, nf } = mesh, n = pos.length / 3, seen = new Map(), verts = [], tris = [];
    const remap = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const key = pos[3 * i] + "," + pos[3 * i + 1] + "," + pos[3 * i + 2];
      let j = seen.get(key);
      if (j === undefined) { j = verts.length / 3; seen.set(key, j); verts.push(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]); }
      remap[i] = j;
    }
    for (let t = 0; t < nf; t++) {
      const a = remap[idx[3 * t]], b = remap[idx[3 * t + 1]], c = remap[idx[3 * t + 2]];
      if (a !== b && b !== c && a !== c) tris.push(a, b, c);
    }
    return { verts, tris };
  }
  async function threemfBlob(list, title, repairNote = "") {
    const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    const num = v => (v + 0).toFixed(4);
    const live = list.filter(p => p.mesh && p.mesh.nf > 0);
    if (!live.length) throw new Error("Nothing to save: the model is empty");
    const welded = live.map(p => weld(p.mesh));
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const w of welded) for (let i = 0; i < w.verts.length; i += 3)
      for (let k = 0; k < 3; k++) { const v = w.verts[i + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
    const move = [110 - (lo[0] + hi[0]) / 2, 110 - (lo[1] + hi[1]) / 2, -lo[2]];
    const whole = live.length + 2, x = [];
    const tip = live.filter(p => p.printNote).map(p => p.label.toLowerCase() + " " + p.printNote).join(", ");
    x.push('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" ' +
      'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" ' +
      'xmlns:cura="http://software.ultimaker.com/xml/cura/3mf/2015/10">\n' +
      ` <metadata name="Title">${esc(title)}</metadata>\n <metadata name="Application">ribprint viewer</metadata>\n` +
      ` <metadata name="Description">${esc("Reduced detail preview. " + repairNote + " Suggested filaments: " + tip)}</metadata>\n <resources>\n  <basematerials id="1">\n`);
    for (const p of live) x.push(`   <base name="${esc(p.label)}" displaycolor="${p.color}FF"/>\n`);
    x.push("  </basematerials>\n");
    live.forEach((p, i) => {
      const slot = p.slot || i + 1, { verts, tris } = welded[i];
      x.push(`  <object id="${i + 2}" type="model" name="${esc(p.label)}" pid="1" pindex="${i}">\n   <metadatagroup>\n` +
        `    <metadata name="cura:extruder_nr" preserve="1">${slot - 1}</metadata>\n` +
        '    <metadata name="cura:drop_to_buildplate" preserve="1">False</metadata>\n   </metadatagroup>\n' +
        "   <mesh>\n    <vertices>\n");
      for (let j = 0; j < verts.length; j += 3)
        x.push(`     <vertex x="${num(verts[j])}" y="${num(verts[j + 1])}" z="${num(verts[j + 2])}"/>\n`);
      x.push("    </vertices>\n    <triangles>\n");
      for (let j = 0; j < tris.length; j += 3)
        x.push(`     <triangle v1="${tris[j]}" v2="${tris[j + 1]}" v3="${tris[j + 2]}"/>\n`);
      x.push("    </triangles>\n   </mesh>\n  </object>\n");
    });
    x.push(`  <object id="${whole}" type="model" name="${esc(title)}">\n   <components>\n`);
    live.forEach((p, i) => x.push(`    <component objectid="${i + 2}"/>\n`));
    x.push(`   </components>\n  </object>\n </resources>\n <build>\n  <item objectid="${whole}" ` +
      `transform="1 0 0 0 1 0 0 0 1 ${num(move[0])} ${num(move[1])} ${num(move[2])}"/>\n </build>\n</model>\n`);
    const cfg = ['<?xml version="1.0" encoding="UTF-8"?>', "<config>", `  <object id="${whole}">`,
      `    <metadata key="name" value="${esc(title)}"/>`, '    <metadata key="extruder" value="1"/>'];
    live.forEach((p, i) => cfg.push(`    <part id="${i + 2}" subtype="normal_part">`,
      `      <metadata key="name" value="${esc(p.label)}"/>`,
      `      <metadata key="extruder" value="${p.slot || i + 1}"/>`, "    </part>"));
    cfg.push("  </object>", "</config>", "");
    return zipBlob([
      { name: "[Content_Types].xml", data: '<?xml version="1.0" encoding="UTF-8"?>\n' +
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n' +
        ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n' +
        ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n' +
        ' <Default Extension="config" ContentType="application/xml"/>\n</Types>\n' },
      { name: "_rels/.rels", data: '<?xml version="1.0" encoding="UTF-8"?>\n' +
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n' +
        ' <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n' +
        '</Relationships>\n' },
      { name: "3D/3dmodel.model", data: x.join("") },
      { name: "Metadata/model_settings.config", data: cfg.join("\n") },
    ], "model/3mf");
  }

  function download(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }

  // ---- small 4x4 math (column-major) ----
  function mul(a, b) { const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; }
  function persp(fovy, asp, n, f) { const t = 1 / Math.tan(fovy / 2), o = new Float32Array(16);
    o[0] = t / asp; o[5] = t; o[10] = (f + n) / (n - f); o[11] = -1; o[14] = 2 * f * n / (n - f); return o; }
  function lookAt(e, c, u) {
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const nz = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
    const cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const f = nz(sub(c, e)), s = nz(cr(f, u)), uu = cr(s, f);
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    return new Float32Array([s[0], uu[0], -f[0], 0, s[1], uu[1], -f[1], 0, s[2], uu[2], -f[2], 0, -dot(s, e), -dot(uu, e), dot(f, e), 1]);
  }

  const VS = `
attribute vec3 aPos; attribute vec3 aNrm;
uniform mat4 uMVP; uniform mat4 uView;
varying vec3 vN; varying vec3 vP;
void main(){ vN = mat3(uView) * aNrm; vec4 p = uView * vec4(aPos,1.0); vP = p.xyz; gl_Position = uMVP * vec4(aPos,1.0); }`;
  const FS = `
precision mediump float;
uniform vec3 uColor; uniform float uAlpha;
varying vec3 vN; varying vec3 vP;
void main(){
  vec3 n = normalize(vN); vec3 v = normalize(-vP);
  if (dot(n, v) < 0.0) n = -n;
  vec3 L1 = normalize(vec3(0.35, 0.55, 1.0)); vec3 L2 = normalize(vec3(-0.6, -0.2, 0.4));
  float d = 0.28 + 0.62 * max(dot(n, L1), 0.0) + 0.22 * max(dot(n, L2), 0.0);
  float s = pow(max(dot(n, normalize(L1 + v)), 0.0), 40.0) * 0.18;
  gl_FragColor = vec4(uColor * d + s, uAlpha);
}`;

  const VIEWS = { front: [0, 0.12], back: [Math.PI, 0.12], left: [Math.PI / 2, 0.1], right: [-Math.PI / 2, 0.1], top: [0, 1.45] };

  function create(canvas, opts = {}) {
    let gl = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: !!opts.preserve });
    if (!gl) {
      gl = canvas.getContext("webgl", { antialias: true, alpha: false, preserveDrawingBuffer: !!opts.preserve });
      if (gl && !gl.getExtension("OES_element_index_uint")) gl = null;
    }
    if (!gl) throw new Error("This browser can't show 3D graphics (WebGL is off). Try another browser.");
    const compile = (type, src) => {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    const loc = {
      aPos: gl.getAttribLocation(prog, "aPos"), aNrm: gl.getAttribLocation(prog, "aNrm"),
      uMVP: gl.getUniformLocation(prog, "uMVP"), uView: gl.getUniformLocation(prog, "uView"),
      uColor: gl.getUniformLocation(prog, "uColor"), uAlpha: gl.getUniformLocation(prog, "uAlpha"),
    };
    gl.enable(gl.DEPTH_TEST);
    const bg = opts.background || [0.114, 0.125, 0.153];
    gl.clearColor(bg[0], bg[1], bg[2], 1);

    const cam = { yaw: 0, pitch: 0.12, dist: 1, target: [0, 0, 0], radius: 1, center: [0, 0, 0] };
    let parts = [], queued = false;

    function upload(mesh) {
      const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, mesh.pos, gl.STATIC_DRAW);
      const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, mesh.nrm, gl.STATIC_DRAW);
      const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.idx, gl.STATIC_DRAW);
      return { vb, nb, ib, count: mesh.nf * 3, hb: gl.createBuffer(), hcount: 0 };
    }
    function freeAll() {
      for (const p of parts) { gl.deleteBuffer(p.gpu.vb); gl.deleteBuffer(p.gpu.nb); gl.deleteBuffer(p.gpu.ib); gl.deleteBuffer(p.gpu.hb); }
      parts = [];
    }
    // ---- pieces (separate bones), when the model comes with a piece number per triangle ----
    let hidden = new Set(), lit = 0;
    function facesWhere(p, keep) {             // the triangle indices of the faces keep(id) says yes to
      const { idx, nf } = p.mesh, ids = p.ids, out = new Uint32Array(nf * 3);
      let n = 0;
      for (let t = 0; t < nf; t++) if (keep(ids[t])) { out[n++] = idx[3 * t]; out[n++] = idx[3 * t + 1]; out[n++] = idx[3 * t + 2]; }
      return out.subarray(0, n);
    }
    function refreshPieces() {
      for (const p of parts) {
        if (!p.ids) continue;
        const shown = hidden.size ? facesWhere(p, id => !hidden.has(id)) : p.mesh.idx;
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, p.gpu.ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, shown, gl.STATIC_DRAW);
        p.gpu.count = shown.length;
        const hl = lit && !hidden.has(lit) ? facesWhere(p, id => id === lit) : new Uint32Array(0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, p.gpu.hb); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, hl, gl.STATIC_DRAW);
        p.gpu.hcount = hl.length;
      }
      draw();
    }
    function setHidden(ids) { hidden = new Set(ids); refreshPieces(); }
    function highlight(id) { id = id || 0; if (lit === -1 && !id) return;   // a lasso mark stays until cleared
      if (id !== lit) { lit = id; refreshPieces(); } }
    // Reject blocks of adjacent faces before the triangle tests. Keep the
    // original order, including ties and per-face IDs after hiding a piece.
    const blockSize = 256;
    function faceBoxes({ pos, idx, nf }) {
      const boxes = [];
      for (let start = 0; start < nf; start += blockSize) {
        const end = Math.min(start + blockSize, nf);
        const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
        for (let i = 3 * start; i < 3 * end; i++) {
          for (let k = 0; k < 3; k++) {
            const v = pos[3 * idx[i] + k];
            lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v);
          }
        }
        boxes.push({ start, end, lo, hi });
      }
      return boxes;
    }
    function intersects({ lo, hi }, e, d, far) {
      let near = 0;
      for (let i = 0; i < 3; i++) {
        if (!d[i]) {
          if (e[i] < lo[i] || e[i] > hi[i]) return false;
          continue;
        }
        const a = (lo[i] - e[i]) / d[i], b = (hi[i] - e[i]) / d[i];
        near = Math.max(near, Math.min(a, b)); far = Math.min(far, Math.max(a, b));
        if (near > far) return false;
      }
      return true;
    }
    // which piece is under a point of the canvas (client pixels): the nearest triangle a ray from the eye hits
    function pick(clientX, clientY) {
      const r = canvas.getBoundingClientRect();
      const nx = ((clientX - r.left) / r.width) * 2 - 1, ny = 1 - ((clientY - r.top) / r.height) * 2;
      const e = eye(), c = cam.target;
      const nz = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
      const cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      const f = nz([c[0] - e[0], c[1] - e[1], c[2] - e[2]]), s = nz(cr(f, [0, 0, 1])), u = cr(s, f);
      const th = Math.tan(0.35), asp = r.width / Math.max(r.height, 1);
      const d = nz([0, 1, 2].map(k => f[k] + s[k] * nx * th * asp + u[k] * ny * th));
      let best = Infinity, hit = null;
      for (const p of parts) {
        if (!p.visible || !p.ids) continue;
        const { pos, idx } = p.mesh, ids = p.ids;
        if (!p.boxes) p.boxes = faceBoxes(p.mesh);
        for (const box of p.boxes) {
          if (!intersects(box, e, d, best)) continue;
          for (let t = box.start; t < box.end; t++) {
            if (hidden.size && hidden.has(ids[t])) continue;
            const a = idx[3 * t] * 3, b = idx[3 * t + 1] * 3, q = idx[3 * t + 2] * 3;
            const e1x = pos[b] - pos[a], e1y = pos[b + 1] - pos[a + 1], e1z = pos[b + 2] - pos[a + 2];
            const e2x = pos[q] - pos[a], e2y = pos[q + 1] - pos[a + 1], e2z = pos[q + 2] - pos[a + 2];
            const px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
            const det = e1x * px + e1y * py + e1z * pz;
            if (det > -1e-9 && det < 1e-9) continue;
            const inv = 1 / det, tx = e[0] - pos[a], ty = e[1] - pos[a + 1], tz = e[2] - pos[a + 2];
            const uu = (tx * px + ty * py + tz * pz) * inv; if (uu < 0 || uu > 1) continue;
            const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
            const vv = (d[0] * qx + d[1] * qy + d[2] * qz) * inv; if (vv < 0 || uu + vv > 1) continue;
            const dist = (e2x * qx + e2y * qy + e2z * qz) * inv;
            if (dist > 0 && dist < best) { best = dist; hit = { part: p.name, id: ids[t] }; }
          }
        }
      }
      if (hit) hit.xyz = e.map((origin, i) => origin + best * d[i]);
      return hit;
    }
    function eye() {
      const cp = Math.cos(cam.pitch);
      return [cam.target[0] + cam.dist * cp * Math.sin(cam.yaw), cam.target[1] - cam.dist * cp * Math.cos(cam.yaw), cam.target[2] + cam.dist * Math.sin(cam.pitch)];
    }
    function draw() { if (!queued) { queued = true; requestAnimationFrame(render); } }
    function render() {
      queued = false;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(canvas.clientWidth * dpr)), h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (!parts.length) { if (opts.orientation) opts.orientation.textContent = ""; return; }
      const view = lookAt(eye(), cam.target, [0, 0, 1]);
      if (opts.orientation) {
        // First column is the patient's +X (left) axis in camera coordinates.
        const [x, y, z] = view;
        opts.orientation.textContent = Math.abs(z) > 0.94 ? (z > 0 ? "L near · R far" : "R near · L far")
          : Math.abs(y) > Math.abs(x) ? (y > 0 ? "L ↑  R ↓" : "R ↑  L ↓")
          : x > 0 ? "R ←  → L" : "L ←  → R";
      }
      const proj = persp(0.7, w / h, cam.radius * 0.05, cam.dist + cam.radius * 4);
      gl.useProgram(prog);
      gl.uniformMatrix4fv(loc.uMVP, false, mul(proj, view));
      gl.uniformMatrix4fv(loc.uView, false, view);
      const order = parts.filter(p => p.visible).sort((a, b) => (a.alpha < 1) - (b.alpha < 1));
      for (const p of order) {
        if (p.alpha < 1) { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); }
        else { gl.disable(gl.BLEND); gl.depthMask(true); }
        gl.uniform3fv(loc.uColor, p.rgb); gl.uniform1f(loc.uAlpha, p.alpha);
        gl.bindBuffer(gl.ARRAY_BUFFER, p.gpu.vb); gl.enableVertexAttribArray(loc.aPos); gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, p.gpu.nb); gl.enableVertexAttribArray(loc.aNrm); gl.vertexAttribPointer(loc.aNrm, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, p.gpu.ib);
        gl.drawElements(gl.TRIANGLES, p.gpu.count, gl.UNSIGNED_INT, 0);
      }
      gl.depthMask(true);
      // marks to check (onTop) also show faintly through anything in front of them
      for (const p of order) {
        if (!p.onTop) continue;
        gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniform3fv(loc.uColor, p.rgb); gl.uniform1f(loc.uAlpha, 0.4);
        gl.bindBuffer(gl.ARRAY_BUFFER, p.gpu.vb); gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, p.gpu.nb); gl.vertexAttribPointer(loc.aNrm, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, p.gpu.ib);
        gl.drawElements(gl.TRIANGLES, p.gpu.count, gl.UNSIGNED_INT, 0);
        gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
      }
      // the piece under the mouse, drawn over in red
      for (const p of order) {
        if (!p.gpu.hcount) continue;
        gl.disable(gl.BLEND); gl.depthFunc(gl.LEQUAL);
        gl.uniform3fv(loc.uColor, [0.95, 0.25, 0.2]); gl.uniform1f(loc.uAlpha, 1);
        gl.bindBuffer(gl.ARRAY_BUFFER, p.gpu.vb); gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, p.gpu.nb); gl.vertexAttribPointer(loc.aNrm, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, p.gpu.hb);
        gl.drawElements(gl.TRIANGLES, p.gpu.hcount, gl.UNSIGNED_INT, 0);
        gl.depthFunc(gl.LESS);
      }
    }
    function setView(name, keepZoom) {
      [cam.yaw, cam.pitch] = VIEWS[name];
      if (!keepZoom) cam.dist = cam.radius * 2.6;
      cam.target = cam.center.slice(); draw();
    }
    async function setParts(list, keepCamera) {
      const next = [];
      for (const p of list) {
        const mesh = decode(await gunzipB64(p.data));
        const ids = p.ids ? new Uint32Array(await gunzipB64(p.ids)) : null;
        const hex = p.color.replace("#", "");
        next.push({ ...p, data: undefined, mesh, ids, visible: true, alpha: p.opacity,
          rgb: [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16) / 255) });
      }
      const old = new Map(parts.map(p => [p.name, p]));
      freeAll();
      for (const p of next) {
        p.gpu = upload(p.mesh);
        const o = old.get(p.name);
        if (o && keepCamera) { p.visible = o.visible; p.alpha = o.alpha; }
      }
      parts = next;
      hidden = new Set(); lit = 0;
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (const p of parts) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p.mesh.lo[k]); hi[k] = Math.max(hi[k], p.mesh.hi[k]); }
      if (parts.length) {
        cam.center = [0, 1, 2].map(k => (lo[k] + hi[k]) / 2);
        cam.radius = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2 || 100;
      }
      if (!keepCamera) setView("front"); else draw();
      return parts;
    }

    // ---- input ----
    const ptrs = new Map(); let last = null;
    function pan(dx, dy) {
      const k = cam.dist * 0.0018;
      const rx = Math.cos(cam.yaw), ry = Math.sin(cam.yaw);
      const up = [-Math.sin(cam.pitch) * Math.sin(cam.yaw), Math.sin(cam.pitch) * Math.cos(cam.yaw), Math.cos(cam.pitch)];
      cam.target[0] += (-dx * rx + dy * up[0]) * k; cam.target[1] += (-dx * ry + dy * up[1]) * k; cam.target[2] += dy * up[2] * k;
    }
    canvas.addEventListener("contextmenu", e => e.preventDefault());
    let down = null, onClick = null, locked = false;   // a press and release without dragging is a click
    canvas.addEventListener("pointerdown", e => { try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events */ } ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY, b: e.button, shift: e.shiftKey }); last = null;
      down = ptrs.size === 1 && e.button === 0 ? { x: e.clientX, y: e.clientY, t: Date.now() } : null; });
    canvas.addEventListener("pointerup", e => { ptrs.delete(e.pointerId); last = null;
      if (down && onClick && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5 && Date.now() - down.t < 600) onClick(e);
      down = null; });
    canvas.addEventListener("pointercancel", e => { ptrs.delete(e.pointerId); last = null; });
    canvas.addEventListener("pointermove", e => {
      if (!ptrs.has(e.pointerId)) return;
      const p = ptrs.get(e.pointerId), dx = e.clientX - p.x, dy = e.clientY - p.y;
      p.x = e.clientX; p.y = e.clientY;
      if (ptrs.size === 1) {
        if (locked && p.b === 0 && !p.shift) return;     // the app is using left-drags (lasso)
        if (p.b === 2 || p.b === 1 || p.shift) pan(dx, dy);
        else { cam.yaw -= dx * 0.008; cam.pitch = Math.max(-1.55, Math.min(1.55, cam.pitch + dy * 0.008)); }
      } else if (ptrs.size === 2) {
        const [a, b] = [...ptrs.values()];
        const d = Math.hypot(a.x - b.x, a.y - b.y), m = [(a.x + b.x) / 2, (a.y + b.y) / 2];
        if (last) { cam.dist = Math.max(cam.radius * 0.3, Math.min(cam.radius * 8, cam.dist * last.d / Math.max(d, 1))); pan(m[0] - last.m[0], m[1] - last.m[1]); }
        last = { d, m };
      }
      draw();
    });
    canvas.addEventListener("wheel", e => { e.preventDefault(); cam.dist = Math.max(cam.radius * 0.3, Math.min(cam.radius * 8, cam.dist * Math.exp(e.deltaY * 0.0012))); draw(); }, { passive: false });
    window.addEventListener("resize", draw);
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(draw).observe(canvas);

    // the camera as drawn: 16 numbers, column by column (screen x, y from -1 to 1 after dividing by w)
    function mvp() {
      const asp = Math.max(1, canvas.clientWidth) / Math.max(1, canvas.clientHeight);
      return Array.from(mul(persp(0.7, asp, cam.radius * 0.05, cam.dist + cam.radius * 4), lookAt(eye(), cam.target, [0, 0, 1])));
    }
    // client pixels to screen coordinates from -1 to 1
    function toScreen(clientX, clientY) {
      const r = canvas.getBoundingClientRect();
      return [((clientX - r.left) / r.width) * 2 - 1, 1 - ((clientY - r.top) / r.height) * 2];
    }
    function inside(pt, loop) {
      let c = false;
      for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
        const [xi, yi] = loop[i], [xj, yj] = loop[j];
        if ((yi > pt[1]) !== (yj > pt[1]) && pt[0] < (xj - xi) * (pt[1] - yi) / (yj - yi) + xi) c = !c;
      }
      return c;
    }
    // draw in red every triangle the loop (screen coordinates) holds, for the parts and pieces keep(name, id) allows
    function markLoop(loop, keep) {
      const m = mvp();
      for (const p of parts) {
        const { pos, idx, nf } = p.mesh, ids = p.ids, out = new Uint32Array(nf * 3);
        let n = 0;
        if (p.visible) for (let t = 0; t < nf; t++) {
          if (ids && hidden.size && hidden.has(ids[t])) continue;
          if (!keep(p.name, ids ? ids[t] : 0)) continue;
          let x = 0, y = 0, z = 0;
          for (let k = 0; k < 3; k++) { const j = idx[3 * t + k] * 3; x += pos[j]; y += pos[j + 1]; z += pos[j + 2]; }
          x /= 3; y /= 3; z /= 3;
          const w = m[3] * x + m[7] * y + m[11] * z + m[15];
          if (w <= 0) continue;
          const sx = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w, sy = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
          if (inside([sx, sy], loop)) { out[n++] = idx[3 * t]; out[n++] = idx[3 * t + 1]; out[n++] = idx[3 * t + 2]; }
        }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, p.gpu.hb); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, out.subarray(0, n), gl.STATIC_DRAW);
        p.gpu.hcount = n;
      }
      lit = -1; draw();
    }
    function clearMark() { lit = 0; for (const p of parts) p.gpu.hcount = 0; refreshPieces(); }

    return { setParts, setView, draw, pick, setHidden, highlight, get parts() { return parts; }, cam,
      set onClick(fn) { onClick = fn; }, get hidden() { return hidden; },
      mvp, toScreen, markLoop, clearMark, set locked(v) { locked = !!v; } };
  }

  // a packed part (as in viewer.html) back to a mesh, without drawing it
  async function unpack(b64) { return decode(await gunzipB64(b64)); }

  return { create, stlBlob, threemfBlob, download, unpack };
})();
