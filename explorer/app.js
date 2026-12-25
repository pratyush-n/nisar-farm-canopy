"use strict";
/* Farm radar explorer. Data: data.js, made by build_explorer.py. Metres are east/north of the photo point. */
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const COL = ["#257de0", "#f47230", "#00a888"], NAME = ["A", "B", "C"];
const PASS = { "012": "Morning", "077": "Evening" };
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const nice = d => `${+d.slice(8)} ${MON[d.slice(5, 7) - 1]} ${d.slice(0, 4)}`, month = m => `${MON[m.slice(5) - 1]} ${m.slice(0, 4)}`;
const ms = d => Date.UTC(+d.slice(0, 4), d.slice(5, 7) - 1, +d.slice(8)), DAY = 864e5;
const sign = (v, n = 1) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(n), num = (v, n = 1) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(n);
const median = a => { const s = Float64Array.from(a).sort(); return s.length ? (s[(s.length - 1) >> 1] + s[s.length >> 1]) / 2 : NaN; };
const quant = (s, q) => { const p = (s.length - 1) * q, i = Math.floor(p); return s[i] + (s[Math.min(i + 1, s.length - 1)] - s[i]) * (p - i); };
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;

let F, N, NN, LIN, HHv, HVv, NDV, VHR = null, IDX, memo = new Map();
const S = { layer: "hv", layer2: "photo", pass: "012", mode: "avg", time: { "012": 0, "077": 0 }, photo: 0, smooth: 3, view: "side", split: 55, zoom: 1, cx: 0, cy: 0,
  patch: 5, per: ["2026-06", "2026-08", "2026-11", "2026-12"], alike: false, active: 0, spots: [] };

const unb64 = s => { const b = atob(s), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; };
const toM = (lat, lon) => { const g = F.geo, a = lon - g.lon, b = lat - g.lat; return [a * g.e[0] + b * g.e[1], a * g.n[0] + b * g.n[1]]; };
const toLL = (x, y) => { const g = F.geo, D = g.e[0] * g.n[1] - g.e[1] * g.n[0]; return [g.lat + (g.e[0] * y - g.n[0] * x) / D, g.lon + (g.n[1] * x - g.e[1] * y) / D]; };
const cell = (x, y) => [Math.floor((x - F.grid.x0) / 5), Math.floor((F.grid.y0 - y) / 5)];
const inside = (x, y, margin = 0) => { const [c, r] = cell(x, y); return c >= margin && r >= margin && c < N - margin && r < N - margin; };
const ll = (x, y) => toLL(x, y).map(v => v.toFixed(6)).join(", ");
function cached(key, make) { if (!memo.has(key)) { if (memo.size > 420) memo.clear(); memo.set(key, make()); } return memo.get(key); }

/* ---------- radar maths ---------- */
/* Mean of valid cells in a k x k window, from any per-cell getter (NaN = missing). */
function boxMean(get, k, n = N) {
  const W = n + 1, sum = new Float64Array(W * W), cnt = new Int32Array(W * W), h = k >> 1, out = new Float32Array(n * n);
  for (let r = 0; r < n; r++) for (let c = 0, a = 0, b = 0; c < n; c++) { const v = get(r * n + c); if (v === v) { a += v; b++; } const i = (r + 1) * W + c + 1; sum[i] = sum[i - W] + a; cnt[i] = cnt[i - W] + b; }
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const r0 = Math.max(0, r - h), r1 = Math.min(n, r + h + 1), c0 = Math.max(0, c - h), c1 = Math.min(n, c + h + 1);
    const m = cnt[r1 * W + c1] - cnt[r0 * W + c1] - cnt[r1 * W + c0] + cnt[r0 * W + c0];
    out[r * n + c] = m ? (sum[r1 * W + c1] - sum[r0 * W + c1] - sum[r1 * W + c0] + sum[r0 * W + c0]) / m : NaN;
  }
  return out;
}
const dB = v => 10 * Math.log10(v);
const raw = pol => pol === "HH" ? HHv : HVv;
const smoothDb = (i, pol, k) => cached(`s${i}${pol}${k}`, () => { const a = raw(pol), o = i * NN, m = boxMean(j => LIN[a[o + j]], k); for (let j = 0; j < NN; j++) m[j] = dB(m[j]); return m; });
const standard = pass => IDX[pass].filter(i => F.scenes[i].m === "4005" && !F.scenes[i].ur);
/* Power average over dates, then smoothing: what the eye should look at. */
const averageDb = (list, pol, k) => cached(`a${list.join()}${pol}${k}`, () => {
  const a = raw(pol), sum = new Float64Array(NN), c = new Uint8Array(NN);
  for (const i of list) for (let j = 0, o = i * NN; j < NN; j++) { const v = a[o + j]; if (v) { sum[j] += LIN[v]; c[j]++; } }
  const m = boxMean(j => c[j] ? sum[j] / c[j] : NaN, k); for (let j = 0; j < NN; j++) m[j] = dB(m[j]); return m;
});
/* Average over dates of the smoothed dB maps: the "usual level" used to find similar places. */
const levelDb = (pass, pol, k) => cached(`l${pass}${pol}${k}`, () => { const out = new Float32Array(NN); for (const i of IDX[pass]) { const m = smoothDb(i, pol, k); for (let j = 0; j < NN; j++) out[j] += m[j] / IDX[pass].length; } return out; });
const ndviMap = (t, k) => cached(`n${t}${k}`, () => boxMean(j => { const v = NDV[t * 1e4 + j]; return v ? (v - 1) / 254 * 1.1 - .1 : NaN; }, k, 100));
const within = (d, a, b) => d.slice(0, 7) >= a && d.slice(0, 7) <= b;
const span = (list, part) => list.filter(i => within(F.scenes[i].d, S.per[part * 2], S.per[part * 2 + 1]));

/* Canopy change of every pixel, after removing what the whole planted area did. */
const changeMap = (pass, k) => cached(`c${pass}${k}${S.per}`, () => {
  const green = cached("green", () => { const g = new Float32Array(1e4); F.s2.forEach((_, t) => { const m = ndviMap(t, 1); for (let j = 0; j < 1e4; j++) g[j] += (m[j] || 0) / F.s2.length; }); return g; });
  const planted = []; for (let j = 0; j < NN; j++) { const r = j / N | 0, c = j % N; if (green[(r >> 1) * 100 + (c >> 1)] > .38) planted.push(j); }
  const lists = [span(IDX[pass], 0), span(IDX[pass], 1)]; if (!lists[0].length || !lists[1].length) return null;
  const out = new Float32Array(NN);
  lists.forEach((list, w) => { for (const i of list) { const m = smoothDb(i, "HV", k), mid = median(planted.map(j => m[j]).filter(v => v === v)); for (let j = 0; j < NN; j++) out[j] += (w ? 1 : -1) * (m[j] - mid) / list.length; } });
  return out;
});

/* Everything about one spot: its history, similar places' history, and how its change ranks. */
function study(s) {
  const key = `${s.key}|${S.patch}|${S.per}`;
  if (s.res && s.res.key === key) return s.res;
  const cells = [], [c0, r0] = cell(s.x, s.y); let k = S.patch;
  if (s.pts) {
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) { const x = F.grid.x0 + (c + .5) * 5, y = F.grid.y0 - (r + .5) * 5; if (inPoly(x, y, s.pts)) cells.push(r * N + c); }
    if (!cells.length) cells.push(r0 * N + c0);
    k = Math.max(3, Math.min(15, 2 * Math.round((Math.sqrt(cells.length) - 1) / 2) + 1));
  } else { const h = k >> 1; for (let r = r0 - h; r <= r0 + h; r++) for (let c = c0 - h; c <= c0 + h; c++) if (r >= 0 && c >= 0 && r < N && c < N) cells.push(r * N + c); }
  const res = { key, k, cells, alike: {}, rows: [], n: {} };
  for (const pass in IDX) {
    const idx = IDX[pass], own = {}, lev = {}, mine = {};
    for (const pol of ["HH", "HV"]) {
      const a = raw(pol);
      own[pol] = idx.map(i => { let t = 0, n = 0; for (const j of cells) { const v = a[i * NN + j]; if (v) { t += LIN[v]; n++; } } return n ? dB(t / n) : NaN; });
      lev[pol] = levelDb(pass, pol, k); mine[pol] = mean(own[pol].filter(v => v === v));
    }
    let alike = [];
    for (const tol of [1, 1.5, 2.5]) {
      alike = [];
      for (let r = 10; r < N - 10; r++) for (let c = 10; c < N - 10; c++) { const j = r * N + c; if (Math.abs(lev.HH[j] - mine.HH) < tol && Math.abs(lev.HV[j] - mine.HV) < tol && ((c - c0) ** 2 + (r - r0) ** 2) * 25 > 2500) alike.push(j); }
      if (alike.length >= 200) break;
    }
    res.alike[pass] = alike;
    for (const pol of ["HV", "HH"]) {
      const maps = idx.map(i => smoothDb(i, pol, k)), band = maps.map(m => { const v = Float64Array.from(alike, j => m[j]).filter(x => x === x).sort(); return v.length ? [quant(v, .1), quant(v, .5), quant(v, .9)] : [NaN, NaN, NaN]; });
      const before = idx.flatMap((i, q) => within(F.scenes[i].d, S.per[0], S.per[1]) ? [q] : []), after = idx.flatMap((i, q) => within(F.scenes[i].d, S.per[2], S.per[3]) ? [q] : []);
      const row = { pass, pol, own: own[pol], band, idx, nb: before.length, na: after.length };
      if (before.length && after.length && alike.length > 30) {
        const diff = f => mean(after.map(q => f(q) - band[q][1])) - mean(before.map(q => f(q) - band[q][1]));
        row.change = diff(q => own[pol][q]); const all = alike.map(j => diff(q => maps[q][j])).filter(v => v === v);
        row.rank = 100 * all.filter(v => v < row.change).length / all.length;
      }
      res.rows.push(row);
    }
  }
  /* Greenness, 10 m photos, same idea. */
  const spots = new Set(cells.map(j => ((j / N | 0) >> 1) * 100 + (j % N >> 1))), kk = Math.max(1, 2 * Math.round((k / 2 - 1) / 2) + 1);
  const own = F.s2.map((_, t) => { const m = ndviMap(t, 1), v = [...spots].map(j => m[j]).filter(x => x === x); return v.length ? mean(v) : NaN; });
  const maps = F.s2.map((_, t) => ndviMap(t, kk)), avg = new Float32Array(1e4); for (const m of maps) for (let j = 0; j < 1e4; j++) avg[j] += m[j] / maps.length;
  const me = mean(own.filter(v => v === v)), alike = []; for (let j = 0; j < 1e4; j++) { const r = j / 100 | 0, c = j % 100; if (r > 4 && c > 4 && r < 95 && c < 95 && Math.abs(avg[j] - me) < .03 && ((c - c0 / 2) ** 2 + (r - r0 / 2) ** 2) * 100 > 2500) alike.push(j); }
  const band = maps.map(m => { const v = Float64Array.from(alike, j => m[j]).filter(x => x === x).sort(); return v.length ? [quant(v, .1), quant(v, .5), quant(v, .9)] : [NaN, NaN, NaN]; });
  const g = { own, band }, b = [], a = []; F.s2.forEach((d, t) => { if (within(d, S.per[0], S.per[1])) b.push(t); if (within(d, S.per[2], S.per[3])) a.push(t); });
  g.nb = b.length; g.na = a.length;
  if (b.length && a.length && alike.length > 30) { const diff = f => mean(a.map(t => f(t) - band[t][1])) - mean(b.map(t => f(t) - band[t][1])); g.change = diff(t => own[t]); const all = alike.map(j => diff(t => maps[t][j])).filter(v => v === v); g.rank = 100 * all.filter(v => v < g.change).length / all.length; }
  res.green = g; return s.res = res;
}
function inPoly(x, y, p) { let o = false; for (let i = 0, j = p.length - 1; i < p.length; j = i++) if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) o = !o; return o; }

/* ---------- map layers ---------- */
const lerp = (stops, t) => { t = Math.max(0, Math.min(1, t)) * (stops.length - 1); const i = Math.min(stops.length - 2, t | 0), f = t - i; return stops[i].map((v, q) => v + (stops[i + 1][q] - v) * f); };
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const RAMP = { gray: ["#000000", "#ffffff"], green: ["#f4f1de", "#b9d8a0", "#5fa463", "#1d6b3a", "#063d20"], blue: ["#e3effc", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"], change: ["#c22f30", "#ec8f86", "#e9e9e9", "#7fb0ea", "#1757ac"] };
for (const k in RAMP) RAMP[k] = RAMP[k].map(hex);
const LAYERS = {
  hv: { name: "Canopy (HV radar)", short: "canopy radar", radar: 1, ramp: "gray", lo: -23, hi: -7, unit: "dB", ends: ["Little vegetation", "Dense leaves and branches"], map: () => radarMap("HV") },
  hh: { name: "Trunks, ground and walls (HH radar)", short: "trunks radar", radar: 1, ramp: "gray", lo: -16, hi: 2, unit: "dB", ends: ["Smooth or dry ground", "Trunks, walls, wet rough soil"], map: () => radarMap("HH") },
  ratio: { name: "Canopy share (HV minus HH)", short: "canopy share", radar: 1, ramp: "green", lo: -14, hi: -4, unit: "dB", ends: ["Ground or walls dominate", "Canopy dominates"], map: () => { const a = radarMap("HV"), b = radarMap("HH"); return a.map((v, i) => v - b[i]); } },
  change: { name: "Canopy change between periods", short: "canopy change", passOnly: 1, ramp: "change", lo: -3, hi: 3, unit: "dB", ends: ["Lost canopy signal", "Gained"], map: () => changeMap(S.pass, Math.max(5, S.smooth)) },
  coh: { name: "Stability over 12 days", short: "stability", passOnly: 1, ramp: "blue", lo: .2, hi: .8, unit: "", ends: ["Moves or changes (leaves)", "Fixed (buildings, bare soil)"], map: () => cached("coh" + S.pass, () => Float32Array.from(unb64(F.coh[S.pass]), v => v ? (v - 1) / 254 : NaN)) },
  type: { name: "What the radar bounced off (4 polarizations)", short: "4-pol radar", ends: ["Red: walls and trunks. Green: canopy. Blue: bare soil.", ""], rgb: () => cached("type", pauli) },
  photo: { name: "Photo, 0.5 m (single trees)", short: "photo", image: 1, ends: ["", ""] },
  ndvi: { name: "Greenness (NDVI, 10 m)", short: "greenness", photo: 1, ramp: "green", lo: .15, hi: .85, unit: "", ends: ["Bare or dry", "Very green"], map: () => cached("g" + S.photo, () => { const m = ndviMap(S.photo, 1), o = new Float32Array(NN); for (let j = 0; j < NN; j++) o[j] = m[((j / N | 0) >> 1) * 100 + (j % N >> 1)]; return o; }) }
};
const radarMap = pol => S.mode === "avg" ? averageDb(standard(S.pass), pol, S.smooth) : smoothDb(IDX[S.pass][S.time[S.pass]], pol, S.smooth);
function pauli() {
  const o = new Uint8ClampedArray(NN * 4).fill(255);
  ["double", "hv", "surface"].forEach((key, e) => { const a = unb64(F.quad[key]), m = boxMean(j => LIN[a[j]], 3).map(dB), s = Float64Array.from(m).filter(v => v === v).sort(), lo = quant(s, .03), hi = quant(s, .98); for (let j = 0; j < NN; j++) o[j * 4 + e] = (m[j] - lo) / (hi - lo) * 255; });
  return o;
}
function paint(id) {
  const L = LAYERS[id], c = new OffscreenCanvas(N, N), g = c.getContext("2d"); let px;
  if (L.rgb) px = L.rgb(); else {
    const m = L.map(); if (!m) return null; px = new Uint8ClampedArray(NN * 4);
    const grain = L.radar && S.mode === "one" && S.smooth === 1 ? 4 : 0, lut = Array.from({ length: 256 }, (_, i) => lerp(RAMP[L.ramp], i / 255));
    for (let j = 0; j < NN; j++) { const v = m[j]; if (v !== v) continue; const t = lut[Math.max(0, Math.min(255, (v - L.lo + grain) / (L.hi - L.lo + 2 * grain) * 255 | 0))]; px[j * 4] = t[0]; px[j * 4 + 1] = t[1]; px[j * 4 + 2] = t[2]; px[j * 4 + 3] = 255; }
  }
  g.putImageData(new ImageData(px, N, N), 0, 0); return c;
}
let drawing = null, queued = false;
const redraw = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; draw(); }); } };
const view = (w, h) => { const k = w * S.zoom / 1000, hw = w / k / 2, hh = h / k / 2, lx = Math.max(0, 500 - hw), ly = Math.max(0, 500 - hh); S.cx = Math.max(-lx, Math.min(lx, S.cx)); S.cy = Math.max(-ly, Math.min(ly, S.cy)); return { k, x0: S.cx - hw, y0: S.cy + hh }; };
const painted = {}, picture = id => { const key = [S.pass, S.mode, S.time[S.pass], S.photo, S.smooth, S.per].join("|"); if (painted[id]?.key !== key) painted[id] = { key, c: paint(id) }; return painted[id].c; };
function draw() {
  const over = S.view === "over"; for (const m of ["map", "map2"]) $(m).classList.toggle("zoom", S.zoom > 1);
  for (const b of document.querySelectorAll(".zoomer button")) b.disabled = +b.dataset.z > 1 ? S.zoom >= 16 : S.zoom <= 1;
  if (over) drawPane($("cv"), S.layer2, S.layer); else { drawPane($("cv"), S.layer); drawPane($("cv2"), S.layer2); }
}
/* One map. `top`, if given, is laid over `base` at the fade strength. */
function drawPane(cv, base, top) {
  const w = cv.clientWidth, h = cv.clientHeight; if (!w) return; const dpr = devicePixelRatio || 1; cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d"), v = view(w, h); g.scale(dpr, dpr); g.imageSmoothingEnabled = false;
  const X = x => (x - v.x0) * v.k, Y = y => (v.y0 - y) * v.k, size = 1000 * v.k, put = id => { if (LAYERS[id].image) { if (VHR) { g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high"; g.drawImage(VHR, X(F.vhr.x0), Y(F.vhr.y0), F.vhr.side * v.k, F.vhr.side * v.k); g.imageSmoothingEnabled = false; } else { g.fillStyle = "#cfe6d8"; g.font = "15px sans-serif"; g.fillText("Photo loading", w * .55, 30); } return true; } const c = picture(id); if (c) g.drawImage(c, X(F.grid.x0), Y(F.grid.y0), size, size); return c; };
  let shown = put(base); if (top) { g.globalAlpha = S.split / 100; shown = put(top) && shown; g.globalAlpha = 1; }
  if (!shown) { g.fillStyle = "#fff"; g.font = "16px sans-serif"; g.fillText("No radar dates in one of the two periods.", 16, 30); }
  if (window.drawTrees && [base, top].some(id => id && LAYERS[id].trees)) drawTrees(g, X, Y, v.k);
  const on = S.spots[S.active];
  if (S.alike && on) { g.fillStyle = "rgba(242,166,0,.5)"; const p = 5 * v.k; for (const j of study(on).alike[S.pass]) g.fillRect(X(F.grid.x0 + j % N * 5), Y(F.grid.y0 - (j / N | 0) * 5), p, p); }
  const ring = (x, y, color, r, label) => { g.beginPath(); g.arc(X(x), Y(y), r, 0, 7); g.lineWidth = 5; g.strokeStyle = "#000a"; g.stroke(); g.lineWidth = 3; g.strokeStyle = color; g.stroke(); if (label) text(label, X(x) + (label === "B" ? -r - 17 : r + 5), Y(y) + 5); };
  const text = (t, x, y) => { g.font = "600 15px 'Anek Latin',sans-serif"; g.lineWidth = 4; g.strokeStyle = "#000c"; g.strokeText(t, x, y); g.fillStyle = "#fff"; g.fillText(t, x, y); };
  for (const t of Trees.list) { const [x, y] = toM(t.lat, t.lon); if (!inside(x, y)) continue; const px = X(x), py = Y(y); g.lineWidth = 2; g.strokeStyle = "#000"; g.fillStyle = t.state === "affected" ? "#ec4647" : t.state === "healthy" ? "#7be08a" : "#fff"; g.beginPath(); if (t.state === "affected") { g.moveTo(px, py - 7); g.lineTo(px + 7, py + 6); g.lineTo(px - 7, py + 6); g.closePath(); } else g.rect(px - 5, py - 5, 10, 10); g.fill(); g.stroke(); }
  S.spots.forEach((s, i) => { if (s.pts) { g.beginPath(); s.pts.forEach((p, q) => g[q ? "lineTo" : "moveTo"](X(p[0]), Y(p[1]))); g.closePath(); g.lineWidth = 5; g.strokeStyle = "#000a"; g.stroke(); g.lineWidth = 3; g.strokeStyle = COL[s.c]; g.stroke(); text(NAME[s.c], X(s.x), Y(s.y)); } else ring(s.x, s.y, COL[s.c], Math.max(6, S.patch * 2.5 * v.k), NAME[s.c]); });
  if (drawing) { g.beginPath(); drawing.forEach((p, q) => g[q ? "lineTo" : "moveTo"](X(p[0]), Y(p[1]))); g.lineWidth = 3; g.strokeStyle = "#f2a600"; g.stroke(); g.fillStyle = "#f2a600"; for (const p of drawing) g.fillRect(X(p[0]) - 4, Y(p[1]) - 4, 8, 8); }
  const bar = S.zoom > 10 ? 10 : S.zoom > 3 ? 25 : S.zoom > 1 ? 50 : 100; g.fillStyle = "#000a"; g.fillRect(10, h - 34, bar * v.k + 16, 26); g.fillStyle = "#fff"; g.fillRect(18, h - 14, bar * v.k, 3); g.font = "13px sans-serif"; g.fillText(bar + " m", 18, h - 18);
}
function describe(x, y, pref) {
  const first = pref && LAYERS[pref] ? pref : S.layer, other = first === S.layer ? S.layer2 : S.layer;
  const id = LAYERS[first].map ? first : LAYERS[other].map ? other : first, L = LAYERS[id], [c, r] = cell(x, y), j = r * N + c, head = ll(x, y);
  if ([S.layer, S.layer2].some(q => LAYERS[q].trees)) { const t = treeAt(x, y); if (t) return `${head} · <b>${t.young ? "Young tree, height not known" : `Tree about ${t.h.toFixed(0)} m tall`}</b>, crown ${t.d.toFixed(1)} m wide`; }
  if (!L.map) return head;
  const m = L.map(), v = m && m[j]; if (v == null || v !== v) return head + " · no data";
  return `${head} · <b>${num(v, L.unit ? 1 : 2)} ${L.unit}</b>${id === "change" ? (([lo, hi]) => v < lo ? ", among the strongest 10% of losses in this box" : v > hi ? ", among the strongest 10% of gains in this box" : ", ordinary for this box")(cached(`cq${S.pass}${S.smooth}${S.per}`, () => { const s = Float64Array.from(m).filter(q => q === q).sort(); return [quant(s, .1), quant(s, .9)]; })) : ""}`;
}

/* ---------- controls ---------- */
const photoOn = () => LAYERS[S.layer].photo || (S.layer2 && LAYERS[S.layer2].photo), radarOn = () => LAYERS[S.layer].radar || (S.layer2 && LAYERS[S.layer2].radar), smoothOn = () => [S.layer, S.layer2].some(id => LAYERS[id]?.radar || id === "change");
let timer = null;
const OLDER = "https://livingatlas.arcgis.com/wayback/#mapCenter=77.38039%2C12.76351%2C18&mode=explore";
function rainBefore(d) { const i = Math.round((ms(d) - ms(F.rain.start)) / DAY); return F.rain.mm.slice(Math.max(0, i - 2), i + 1).reduce((a, b) => a + (b || 0), 0); }
function controls() {
  const L = LAYERS[S.layer], radarTime = LAYERS[S.layer].radar || (radarOn() && !LAYERS[S.layer].photo), list = radarTime ? IDX[S.pass].map(i => F.scenes[i].d) : F.s2;
  const topLabel = L.short || L.name.split(" (")[0].toLowerCase();
  $("layer").value = S.layer; $("layer2").value = S.layer2; $("smooth").value = S.smooth; $("panes").classList.toggle("over", S.view === "over"); $("lab1").textContent = S.view === "over" ? "On top" : "First map"; $("lab2").textContent = S.view === "over" ? "Underneath" : "Second map"; $("split").value = S.split; $("fadelab").textContent = `Fade: ${S.split}% ${topLabel}`; for (const b of $("view").children) b.setAttribute("aria-pressed", b.dataset.v === S.view);
  for (const b of $("pass").children) b.setAttribute("aria-pressed", b.dataset.v === S.pass); for (const b of $("mode").children) b.setAttribute("aria-pressed", b.dataset.v === S.mode);
  const showTime = !!(radarOn() || photoOn()), showSmooth = smoothOn();
  $("timebox").hidden = !showTime; $("smoothbox").hidden = !showSmooth; $("times").hidden = !showTime && !showSmooth; $("times").classList.toggle("one", showTime !== showSmooth);
  $("mode").hidden = !radarTime; $("time").hidden = $("play").hidden = radarTime && S.mode === "avg";
  $("time").max = list.length - 1; const at = radarTime ? S.time[S.pass] : S.photo; $("time").value = at; const d = list[at], sc = radarTime && F.scenes[IDX[S.pass][at]];
  $("timelab").textContent = radarTime && S.mode === "avg" ? `${standard(S.pass).length} ${PASS[S.pass].toLowerCase()} dates averaged, which removes most of the grain` : `${nice(d)}: ${rainBefore(d).toFixed(0)} mm of rain in the 3 days up to it${sc && sc.ur ? ". Urgent file, position corrected" : sc && sc.beta ? ". Beta processing" : ""}`;
  const key = id => { const L = LAYERS[id]; return (L.ramp ? `<div class="ramp" style="background:linear-gradient(90deg,${RAMP[L.ramp].map(c => `rgb(${c})`)})"></div>` : "") + `<div class="ends"><span>${L.ends[0]}${L.ramp ? ` (${num(L.lo, L.unit ? 0 : 1)})` : ""}</span><span>${L.ends[1]}${L.ramp ? ` (${num(L.hi, L.unit ? 0 : 1)}${L.unit && " " + L.unit})` : ""}</span></div>` + (id === "photo" ? `<div class="ends" style="margin-top:4px"><span>Photo: ${nice(F.vhr.date)}, WorldView-2. Image: Esri, ${esc(F.vhr.source)}. <a href="${OLDER}" style="color:#fff">See older photos</a></span></div>` : ""); };
  $("ramp").innerHTML = key(S.layer); $("ramp2").innerHTML = key(S.layer2);
  redraw();
}
function setTime(radar, v) { if (radar) { S.time[S.pass] = v; S.mode = "one"; } else S.photo = v; controls(); }
function stopPlay() { clearInterval(timer); timer = null; $("play").textContent = "Play dates"; }

/* ---------- spots ---------- */
function addSpot(s) { if (S.spots.length === 3) S.spots.shift(); const used = S.spots.map(q => q.c); s.c = [0, 1, 2].find(i => !used.includes(i)); s.key = JSON.stringify([s.x, s.y, s.pts]); S.spots.push(s); S.active = S.spots.length - 1; refresh(); }
function addLL(text, msg) {
  const p = (text.match(/-?\d+(\.\d+)?/g) || []).map(Number); if (p.length < 2) { msg.textContent = "Type two numbers: latitude, then longitude."; return null; }
  let [lat, lon] = p; if (lat > 60 && lon < 60) [lat, lon] = [lon, lat]; const [x, y] = toM(lat, lon);
  if (!inside(x, y, 3)) { msg.textContent = `That is ${Math.hypot(x, y) > 5000 ? "far " : ""}outside the 1 km box this page has data for.`; return null; }
  msg.textContent = ""; return { lat, lon, x, y };
}
const COLNAME = { HV: "Canopy", HH: "Trunks, ground" };
function refresh() {
  $("spots").innerHTML = S.spots.map((s, i) => `<button class="chip" data-i="${i}" aria-pressed="${i === S.active}"><span class="dot" style="background:${COL[s.c]}"></span>${NAME[s.c]}: ${esc(s.name || (s.pts ? "plot" : "spot"))}</button>`).join("") || `<span class="note">Click the map, draw a plot, or type a position.</span>`;
  const s = S.spots[S.active]; $("verdict").innerHTML = s ? verdict(s) : ""; $("clear").hidden = !S.spots.length; charts(); redraw();
}
function judge(r) {
  const [m, e] = ["012", "077"].map(p => r.rows.find(q => q.pass === p && q.pol === "HV")), low = q => q.rank < 10 && q.change < -.5, high = q => q.rank > 90 && q.change > .5;
  if (m.rank == null && e.rank == null) return ["Cannot compare these periods", "One of the two periods has no radar dates. Radar covers Nov 2025 to Jan 2026 and Jun to Dec 2026."];
  if (m.rank == null || e.rank == null) return ["Only one pass covers these periods", "Judging needs both passes. Choose periods between June and December 2026."];
  if (low(m) && low(e)) return ["Canopy dropped more than at similar places", "Both passes agree, which is uncommon by chance. Inspect this spot on the ground. Cutting, pruning or harvest would look the same as disease."];
  if (low(m) || low(e)) return ["A weak sign of canopy loss", `Only the ${low(m) ? "morning" : "evening"} pass shows it. One in ten healthy places looks like this by chance, so watch the next few dates.`];
  if (high(m) && high(e)) return ["Canopy grew more than at similar places", "Both passes agree on a stronger canopy signal than its neighbours."];
  return ["Behaves like similar vegetation", "Neither pass shows unusual canopy loss. This does not prove the trees are healthy: holes in a trunk are invisible to this radar."];
}
function strip(label, rank, value) { return `<div class="strip"><span>${label}</span><span class="track" role="img" aria-label="${rank == null ? "no data" : `Percentile ${rank.toFixed(0)}`}"><i></i>${rank == null ? "" : `<u style="left:${Math.max(1, Math.min(99, rank))}%"></u>`}</span><span>${value}</span></div>`; }
function verdict(s) {
  const r = study(s), [h, why] = judge(r), g = r.green, hv = r.rows.find(q => q.pol === "HV" && q.pass === S.pass);
  return `<p class="verdict">${h}</p><p>${why}</p>${canopyLine(s)}<p class="note" style="margin-top:14px">Change from ${month(S.per[0])}–${month(S.per[1])} to ${month(S.per[2])}–${month(S.per[3])}, compared with similar places. Left means it lost more than they did, right means it gained. Coloured ends are unusual.</p>` +
    r.rows.slice().sort((a, b) => a.pol < b.pol ? 1 : a.pol > b.pol ? -1 : 0).map(q => strip(`${COLNAME[q.pol]}, ${PASS[q.pass].toLowerCase()}`, q.rank, q.change == null ? "no dates" : sign(q.change) + " dB")).join("") + strip("Greenness", g.rank, g.change == null ? "no dates" : sign(g.change, 2)) +
    `<p class="note">${ll(s.x, s.y)}. ${s.pts ? `Plot of ${(r.cells.length * 25).toLocaleString("en-IN")} m²` : `Patch of ${r.k * 5} × ${r.k * 5} m`}, judged against ${r.alike[S.pass].length.toLocaleString("en-IN")} similar pixels. Radar dates used: ${hv.nb} before and ${hv.na} after (${PASS[S.pass].toLowerCase()} pass). Greenness dates used: ${g.nb} and ${g.na}${g.nb && g.na && Math.min(g.nb, g.na) < 3 ? ", too few to rely on" : ""}.</p>` +
    `<div class="chips"><button data-do="tree">Log a tree here</button><button data-do="zoom">Zoom to it</button><button data-do="remove">Remove</button></div>`;
}

/* ---------- charts ---------- */
const T0 = Date.UTC(2025, 10, 1); let T1 = Date.UTC(2026, 11, 31);
function chart(host, o) {
  const w = host.clientWidth, h = 190, l = 46, b = 24, t = 8, px = d => l + (d - T0) / (T1 - T0) * (w - l - 8); if (!w) return;
  const vals = [...o.series.flatMap(s => s.pts.map(p => p[1])), ...(o.band || []).flatMap(p => [p[1], p[2]])].filter(v => v === v); if (!vals.length) { host.innerHTML = `<p class="note">No data.</p>`; return; }
  let lo = o.zero ? 0 : Math.min(...vals), hi = Math.max(...vals); const step = [.02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 50].find(s => (hi - lo) / s <= 5) || 100; lo = Math.floor(lo / step + 1e-9) * step; hi = Math.ceil(hi / step - 1e-9) * step; if (hi === lo) hi += step;
  const py = v => t + (hi - v) / (hi - lo) * (h - t - b), runs = p => { const out = [[]]; p.forEach((q, i) => { if (i && q[0] - p[i - 1][0] > (o.gap || 40) * DAY) out.push([]); out.at(-1).push(q); }); return out; }, path = p => p.map((q, i) => (i ? "L" : "M") + px(q[0]).toFixed(1) + " " + py(q[1]).toFixed(1)).join("");
  let s = ""; for (let v = lo; v <= hi + 1e-9; v += step) s += `<line x1="${l}" x2="${w - 8}" y1="${py(v)}" y2="${py(v)}" stroke="var(--line)"/><text x="${l - 7}" y="${py(v) + 4}" text-anchor="end">${num(v, step < .1 ? 2 : step < 1 ? 1 : 0)}</text>`;
  for (let m = 0; m < 14; m += w < 420 ? 4 : 2) { const d = Date.UTC(2025, 10 + m, 1), q = new Date(d); s += `<text x="${px(d)}" y="${h - 6}">${MON[q.getUTCMonth()]}${m === 0 || q.getUTCMonth() === 0 ? " " + q.getUTCFullYear() : ""}</text>`; }
  if (o.band) for (const r of runs(o.band.filter(p => p[1] === p[1]))) if (r.length) s += r.length > 1 ? `<path d="${path(r.map(p => [p[0], p[2]]))}${path(r.map(p => [p[0], p[1]]).reverse()).replace("M", "L")}Z" fill="var(--mute)" opacity=".2"/>` : `<rect x="${px(r[0][0]) - 4}" width="8" y="${py(r[0][2])}" height="${py(r[0][1]) - py(r[0][2])}" fill="var(--mute)" opacity=".2"/>`;
  for (const q of o.series) { const p = q.pts.filter(p => p[1] === p[1]); if (q.bars) { const bw = Math.max(1.5, (w - l - 8) / 430 * (q.width || 1) - .5); s += p.filter(p => p[1]).map(p => `<rect x="${px(p[0])}" y="${py(p[1])}" width="${bw}" height="${py(0) - py(p[1])}" fill="${q.color}"/>`).join(""); continue; } for (const r of runs(p)) s += `<path d="${path(r)}" fill="none" stroke="${q.color}" stroke-width="2"/>`; s += p.map(p => `<circle cx="${px(p[0])}" cy="${py(p[1])}" r="4" fill="${p[2] ? "var(--bg)" : q.color}" stroke="${p[2] ? q.color : "var(--bg)"}" stroke-width="${p[2] ? 2 : 1}"/>`).join(""); }
  host.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(o.label)}">${s}<line class="x" y1="${t}" y2="${h - b}" stroke="var(--ink)" stroke-dasharray="3 3" visibility="hidden"/></svg>`;
  const svg = host.firstChild, x = svg.querySelector(".x"), days = [...new Set(o.series.flatMap(q => q.pts.map(p => p[0])))].sort((a, b) => a - b), near = e => { const m = T0 + (e.clientX - svg.getBoundingClientRect().left - l) / (w - l - 8) * (T1 - T0); return days.reduce((a, d) => Math.abs(d - m) < Math.abs(a - m) ? d : a); };
  svg.onpointermove = e => { const d = near(e); x.setAttribute("x1", px(d)); x.setAttribute("x2", px(d)); x.setAttribute("visibility", "visible"); const day = new Date(d).toISOString().slice(0, 10); tip(e, `<b>${nice(day)}</b>` + o.series.map(q => { const p = q.pts.find(p => p[0] === d); return p && p[1] === p[1] ? `<br>${esc(q.name)}: ${num(p[1], o.dp ?? 1)} ${o.unit}` : ""; }).join("") + (o.band ? (p => p && p[1] === p[1] ? `<br>Similar places: ${num(p[1], o.dp ?? 1)} to ${num(p[2], o.dp ?? 1)}` : "")(o.band.find(p => p[0] === d)) : "") + (o.rain ? `<br>Rain, 3 days: ${rainBefore(day).toFixed(0)} mm` : "")); };
  svg.onpointerleave = () => { x.setAttribute("visibility", "hidden"); $("tip").style.display = "none"; };
  if (o.pick) { svg.style.cursor = "pointer"; svg.onclick = e => o.pick(new Date(near(e)).toISOString().slice(0, 10)); }
}
function tip(e, html) { const t = $("tip"); t.innerHTML = html; t.style.display = "block"; const r = t.getBoundingClientRect(); t.style.left = Math.max(6, Math.min(innerWidth - r.width - 6, e.clientX + 14)) + "px"; t.style.top = Math.max(6, e.clientY - r.height - 12) + "px"; }
const CH = [["HV", "012", "Canopy (HV), morning pass", "Leaves and branches. A lasting drop can mean canopy loss."], ["HV", "077", "Canopy (HV), evening pass", "An independent check of the same thing from the other side."], ["HH", "012", "Trunks and ground (HH), morning pass", "Jumps after rain, so do not read it as tree health."], ["HH", "077", "Trunks and ground (HH), evening pass", "Hollow points are dates in four-polarization mode."], ["ndvi", "", "Greenness (NDVI), Sentinel-2", "The only record for February to May. Cloud hides much of the monsoon."], ["rain", "", "Rain per day, mm", "Weather model, about 10 km cell. HH follows the last three days of rain closely."], ["sm", "", "Soil moisture, m³ of water per m³ of soil", "NASA estimate for the 200 m cell around your photos, not one plot. Filled: morning. Hollow: evening."]];
function charts() {
  if ($("explore").hidden) return; const box = $("charts"); if (!box.children.length) box.innerHTML = CH.map(c => `<div><h3>${c[2]}</h3><p class="note">${c[3]}</p><div class="ch"></div></div>`).join("");
  $("legend").innerHTML = S.spots.map(s => `<span><span class="dot" style="background:${COL[s.c]}"></span>${NAME[s.c]}: ${esc(s.name || (s.pts ? "plot" : "spot"))}</span>`).join("") + (S.spots.length ? `<span><span class="dot" style="background:var(--mute);opacity:.35;border-radius:3px"></span>Similar places to ${NAME[S.spots[S.active].c]}</span>` : "");
  const act = S.spots[S.active];
  CH.forEach(([kind, pass, title], i) => {
    const host = box.children[i].querySelector(".ch"), o = { label: title, unit: "dB", rain: kind !== "rain" };
    if (kind === "rain") chart(host, { ...o, unit: "mm", zero: 1, dp: 0, series: [{ name: "Rain", color: "var(--a)", bars: 1, pts: F.rain.mm.map((v, i) => [ms(F.rain.start) + i * DAY, v ?? NaN]) }] });
    else if (kind === "sm") chart(host, { ...o, unit: "m³/m³", dp: 2, series: [["012", "var(--mute)"], ["077", "var(--ink)"]].map(([p, color]) => ({ name: PASS[p] + " pass", color, pts: IDX[p].filter(i => F.scenes[i].sm != null).map(i => [ms(F.scenes[i].d), F.scenes[i].sm, p === "077"]) })) });
    else if (!act) host.innerHTML = `<p class="note">Choose a spot on the map to see its history.</p>`;
    else if (kind === "ndvi") { const days = F.s2.map(ms), q = study(act).green; chart(host, { ...o, unit: "", dp: 2, gap: 75, band: days.map((d, i) => [d, q.band[i][0], q.band[i][2]]), series: S.spots.map(s => ({ name: NAME[s.c], color: COL[s.c], pts: days.map((d, i) => [d, study(s).green.own[i]]) })), pick: d => { S.layer = "ndvi"; S.photo = F.s2.indexOf(d); controls(); $("map").scrollIntoView({ block: "center" }); } }); }
    else { const row = s => study(s).rows.find(r => r.pass === pass && r.pol === kind), q = row(act), days = IDX[pass].map(i => ms(F.scenes[i].d)); chart(host, { ...o, band: days.map((d, i) => [d, q.band[i][0], q.band[i][2]]), series: S.spots.map(s => ({ name: NAME[s.c], color: COL[s.c], pts: days.map((d, i) => [d, row(s).own[i], F.scenes[IDX[pass][i]].m === "2005"]) })), pick: d => { S.layer = kind.toLowerCase(); S.pass = pass; setTime(true, IDX[pass].findIndex(i => F.scenes[i].d === d)); $("map").scrollIntoView({ block: "center" }); } }); }
  });
}

/* ---------- tree log ---------- */
const Trees = {
  list: [], db: null, kind: "wait", gone: null,
  local() { this.kind = "local"; try { this.list = JSON.parse(localStorage.getItem("farm-trees-v1") || "[]"); } catch { this.list = []; } this.show(); },
  async start() {
    if (!window.claude?.use) return this.local();
    const slow = setTimeout(() => this.kind === "wait" && this.local(), 12000);
    try { const db = await window.claude.use("db"); if (!db) { if (this.kind === "wait") this.local(); return; } if (this.kind === "local") return; db.collection("trees").onSnapshot(q => { clearTimeout(slow); this.db = db; this.kind = "db"; this.list = q.docs.map(d => ({ id: d.id, ...d.data() })).filter(t => isFinite(t.lat) && isFinite(t.lon)); this.show(); }, () => this.kind === "wait" && this.local()); } catch { if (this.kind === "wait") this.local(); }
  },
  async put(t) { const { id, ...body } = t; if (this.db) await this.db.doc("trees/" + id).set(body); else { this.list = this.list.filter(q => q.id !== id).concat(t); this.keep(); } },
  async del(id) { this.gone = this.list.find(t => t.id === id); if (this.db) await this.db.doc("trees/" + id).delete(); else { this.list = this.list.filter(t => t.id !== id); this.keep(); } },
  keep() { try { localStorage.setItem("farm-trees-v1", JSON.stringify(this.list)); } catch { $("tmsg").textContent = "This browser refused to store the tree. Copy the CSV before you close the page."; } this.show(); },
  show() { treeTable(); treeTest(); redraw(); }
};
const newId = () => "t" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6), today = () => { const d = new Date(); return [d.getFullYear(), d.getMonth() + 1, d.getDate()].map(v => String(v).padStart(2, "0")).join("-"); };
const WORD = { affected: "Affected", healthy: "Healthy", unsure: "Not sure" }; let editing = null;
const csv = () => "latitude,longitude,condition,date,note\n" + Trees.list.map(t => [t.lat, t.lon, t.state, t.date || "", `"${(t.note || "").replace(/"/g, '""').replace(/\s+/g, " ").replace(/^([=+\-@])/, "'$1")}"`].join()).join("\n");
function treeTable() {
  const L = Trees.list.slice().sort((a, b) => (b.date || "").localeCompare(a.date || "")); $("tcount").textContent = L.length ? `Your trees (${L.length})` : "Your trees"; $("tundo").hidden = !Trees.gone; $("tcopy").disabled = $("tdown").disabled = !L.length; $("tsave").disabled = Trees.kind === "wait";
  $("tstore").textContent = { wait: "Connecting to your saved trees.", db: "Saved with this page, so your trees appear on your phone and computer when you are signed in.", local: "Saved only in this browser on this device. Copy the CSV to keep a backup." }[Trees.kind];
  $("tlist").innerHTML = L.length ? `<table class="stack"><thead><tr><th>Condition</th><th>Position</th><th>Checked</th><th>What you saw</th><th></th></tr></thead><tbody>${L.map(t => `<tr><td><b>${WORD[t.state] || "Not sure"}</b></td><td>${(+t.lat).toFixed(6)}, ${(+t.lon).toFixed(6)}</td><td>${/^\d{4}-\d\d-\d\d$/.test(t.date || "") ? nice(t.date) : ""}</td><td>${esc(t.note || "")}</td><td><button data-see="${esc(t.id)}">Study</button> <button data-edit="${esc(t.id)}">Edit</button> <button data-del="${esc(t.id)}">Delete</button></td></tr>`).join("")}</tbody></table>` : `<p>No trees yet. Start with the two you photographed on 16 December.</p><button id="seed" ${Trees.kind === "wait" ? "disabled" : ""}>Add my two photographed trees as affected</button>`;
}
/* Trees closer than 25 m share the same radar patch, so they count once. */
function places(state) { const out = []; for (const t of Trees.list) if (t.state === state) { const [x, y] = toM(t.lat, t.lon); if (inside(x, y, 3) && !out.some(p => Math.hypot(p.x - x, p.y - y) < 25)) out.push({ x, y }); } return out; }
function treeTest() {
  const A = places("affected"), H = places("healthy"), need = 5, host = $("test"); if (!F) return;
  const bar = (n, name, c) => `<div class="strip"><span>${name}</span><span class="track" style="background:var(--line)"><b style="display:block;height:100%;width:${Math.min(100, n / need * 100)}%;background:${c};border-radius:3px"></b></span><span>${n} of ${need}</span></div>`;
  if (A.length < need || H.length < need) { host.innerHTML = `<h3>The test needs more places</h3><div style="margin-top:14px">${bar(A.length, "Affected", "var(--soil)")}${bar(H.length, "Healthy", "#2c8a4b")}</div><p>A place is a tree or group at least 25 m from the next one, because closer trees fall in the same radar patch. Your two photographed trees are 9 m apart, so they count as one.</p><p>Ten of each gives a firmer answer. Choose healthy trees of the same kind and age, spread across the same area.</p>`; return; }
  const metric = []; for (const pass in IDX) { const last = IDX[pass].slice(-4); metric.push([`Canopy now, ${PASS[pass].toLowerCase()} (dB)`, r => { const v = r.rows.find(q => q.pass === pass && q.pol === "HV").own.slice(-last.length).filter(x => x === x); return v.length ? mean(v) : NaN; }], [`Canopy change, ${PASS[pass].toLowerCase()} (dB)`, r => r.rows.find(q => q.pass === pass && q.pol === "HV").change]); }
  metric.push(["Greenness now", r => mean(r.green.own.slice(-3).filter(v => v === v))]);
  const look = p => study({ ...p, key: p.x + "," + p.y }), ra = A.map(look), rh = H.map(look), auc = (a, h) => { let s = 0; for (const x of a) for (const y of h) s += x < y ? 1 : x === y ? .5 : 0; return s / a.length / h.length; };
  const M = metric.map(([name, f]) => ({ name, a: ra.map(f), h: rh.map(f) })).filter(m => [...m.a, ...m.h].every(v => v === v && v != null)); for (const m of M) m.auc = auc(m.a, m.h);
  if (!M.length) { host.innerHTML = `<h3>No comparable dates</h3><p>Change the two periods on the Explore view.</p>`; return; }
  /* Shuffle the labels 2,000 times: how often does chance separate any measure this well? */
  const best = Math.max(...M.map(m => Math.abs(m.auc - .5))), pool = M.map(m => [...m.a, ...m.h]), n = A.length + H.length, order = [...Array(n).keys()]; let hits = 0, seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  for (let t = 0; t < 2000; t++) { for (let i = n - 1; i; i--) { const j = rnd() * (i + 1) | 0;[order[i], order[j]] = [order[j], order[i]]; } if (pool.some(p => Math.abs(auc(order.slice(0, A.length).map(i => p[i]), order.slice(A.length).map(i => p[i])) - .5) >= best - 1e-9)) hits++; }
  const p = (hits + 1) / 2001;
  host.innerHTML = `<h3>${p < .05 ? "Yes: they look different from space" : "No: the two groups overlap"}</h3><p>${p < .05 ? `A gap this clear would come from luck about ${Math.max(1, Math.round(p * 100))} time${p >= .015 ? "s" : ""} in 100. Add more trees to confirm it before acting on it.` : `Luck alone gives a gap this big ${Math.round(p * 100)} times in 100. With these trees, the satellites cannot tell affected from healthy.`}</p><p class="note">Red triangles are ${A.length} affected places, green squares ${H.length} healthy ones.</p>` + M.map(m => { const v = [...m.a, ...m.h], lo = Math.min(...v), d = Math.max(...v) - lo || 1, x = q => 3 + (q - lo) / d * 94; return `<p style="margin:12px 0 2px">${m.name}</p><svg viewBox="0 0 400 34" style="width:100%;display:block;overflow:visible" role="img" aria-label="${m.name}"><line x1="0" x2="400" y1="17" y2="17" stroke="var(--line)" stroke-width="2"/>${m.h.map(q => `<rect x="${x(q) * 4 - 4}" y="20" width="9" height="9" fill="#2c8a4b" opacity=".85"/>`).join("")}${m.a.map(q => `<path d="M${x(q) * 4} 3l6 11h-12z" fill="#dc3c3d" opacity=".85"/>`).join("")}</svg><div class="ends" style="color:var(--mute)"><span>${num(lo, 2)}</span><span>${num(lo + d, 2)}</span></div>`; }).join("");
}
function editTree(t) { editing = t.id || null; $("tll").value = `${(+t.lat).toFixed(6)}, ${(+t.lon).toFixed(6)}`; $("tst").value = t.state || "affected"; $("tdt").value = t.date || today(); $("tnt").value = t.note || ""; $("formtitle").textContent = editing ? "Edit tree" : "Add a tree"; $("tcancel").hidden = !editing; $("tll").focus(); }
async function guard(work) { try { await work(); return true; } catch { $("tmsg").textContent = "That did not save. Check your connection and try again."; return false; } }

/* ---------- routes and start ---------- */
const VIEWS = ["explore", "biomass", "trees", "learn", "files"];
function route() { const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "explore"; for (const q of VIEWS) $(q).hidden = q !== v; document.querySelectorAll("nav a").forEach(a => a.hash === "#" + v ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")); if (v === "explore") { controls(); refresh(); } if (v === "learn") learn(); if (v === "files") files(); if (v === "biomass") biomassPage(); if (v === "trees") treeTest(); scrollTo(0, 0); }
const keep = () => ({ S: { ...S, spots: S.spots.map(({ res, ...s }) => s) }, form: ["tll", "tst", "tdt", "tnt", "ll", "tpaste"].map(i => [i, $(i).value]), editing });
function wire() {
  $("layer").innerHTML = Object.entries(LAYERS).map(([k, l]) => `<option value="${k}">${l.name}</option>`).join(""); $("layer2").innerHTML = $("layer").innerHTML;
  const months = [...new Set(F.scenes.map(s => s.d.slice(0, 7)))].sort(); ["p0", "p1", "p2", "p3"].forEach((id, i) => { $(id).innerHTML = months.map(m => `<option value="${m}">${month(m)}</option>`).join(""); $(id).value = S.per[i]; $(id).onchange = e => { S.per[i] = e.target.value; const o = i ^ 1; if (S.per[i & 2] > S.per[i | 1]) { S.per[o] = S.per[i]; $("p" + o).value = S.per[i]; } controls(); refresh(); }; });
  $("patch").value = S.patch; $("alike").checked = S.alike; $("split").value = S.split;
  $("layer").onchange = e => { S.layer = e.target.value; stopPlay(); controls(); }; $("layer2").onchange = e => { S.layer2 = e.target.value; controls(); }; $("smooth").onchange = e => { S.smooth = +e.target.value; controls(); }; $("split").oninput = e => { S.split = +e.target.value; controls(); }; $("view").onclick = e => { const v = e.target.dataset.v; if (v) { S.view = v; controls(); } };
  $("pass").onclick = e => { const v = e.target.dataset.v; if (v) { S.pass = v; controls(); refresh(); } }; $("mode").onclick = e => { const v = e.target.dataset.v; if (v) { S.mode = v; stopPlay(); controls(); } };
  const radarTime = () => LAYERS[S.layer].radar || (radarOn() && !LAYERS[S.layer].photo); $("time").oninput = e => setTime(radarTime(), +e.target.value);
  $("play").onclick = () => { if (timer) return stopPlay(); $("play").textContent = "Stop"; timer = setInterval(() => { const n = +$("time").max + 1; setTime(radarTime(), (+$("time").value + 1) % n); }, 900); };
  $("patch").onchange = e => { S.patch = +e.target.value; refresh(); }; $("alike").onchange = e => { S.alike = e.target.checked; redraw(); };
  $("spots").onclick = e => { const b = e.target.closest("[data-i]"); if (b) { S.active = +b.dataset.i; refresh(); } }; $("clear").onclick = () => { S.spots = []; S.active = 0; refresh(); };
  const endDraw = (cancel = false) => { if (!cancel && drawing && drawing.length > 2) { const p = drawing; drawing = null; addSpot({ x: mean(p.map(q => q[0])), y: mean(p.map(q => q[1])), pts: p }); } drawing = null; $("draw").textContent = "Draw a plot"; $("undoPt").hidden = true; $("read").textContent = "Scroll or pinch to zoom, drag to move, click to study a spot."; redraw(); };
  $("draw").onclick = () => { if (drawing) return endDraw(); drawing = []; $("draw").textContent = "Finish plot"; $("undoPt").hidden = false; $("read").textContent = "Click each corner of the plot on the map, then choose Finish plot (or press Esc to cancel)."; }; $("undoPt").onclick = () => { drawing?.pop(); redraw(); };
  addEventListener("keydown", e => { if (!drawing) return; if (e.key === "Escape") endDraw(true); else if (e.key === "Enter" && drawing.length > 2) endDraw(false); });
  $("verdict").onclick = e => { const s = S.spots[S.active], k = e.target.dataset.do; if (k === "remove") { S.spots.splice(S.active, 1); S.active = Math.max(0, S.spots.length - 1); refresh(); } if (k === "zoom") { S.zoom = 4; S.cx = s.x; S.cy = s.y; redraw(); $("panes").scrollIntoView({ block: "nearest" }); } if (k === "tree") { const [lat, lon] = toLL(s.x, s.y); location.hash = "trees"; setTimeout(() => editTree({ lat, lon }), 60); } };
  $("goto").onsubmit = e => { e.preventDefault(); const p = addLL($("ll").value, $("gotomsg")); if (p) { addSpot({ x: p.x, y: p.y }); $("ll").value = ""; } };
  /* Both maps share one centre and zoom, so every gesture on either moves both. */
  const CV = [$("cv"), $("cv2")], fingers = new Map(); let down = null, pinch = null, tap = null, pane = null;
  const at = e => { const r = e.currentTarget.getBoundingClientRect(), v = view(r.width, r.height); return [v.x0 + (e.clientX - r.left) / v.k, v.y0 - (e.clientY - r.top) / v.k]; };
  const spread = () => { const [p, q] = [...fingers.values()]; return { d: Math.max(20, Math.hypot(p.x - q.x, p.y - q.y)), x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 }; };
  // Zoom to a level while the ground at (px, py) on screen stays under (qx, qy).
  const zoomAt = (cv, level, px, py, qx = px, qy = py) => {
    const r = cv.getBoundingClientRect(), v = view(r.width, r.height), mx = r.left + r.width / 2, my = r.top + r.height / 2, gx = S.cx + (px - mx) / v.k, gy = S.cy - (py - my) / v.k;
    S.zoom = Math.max(1, Math.min(16, level)); if (S.zoom < 1.02) S.zoom = 1;
    const k = r.width * S.zoom / 1000; S.cx = gx - (qx - mx) / k; S.cy = gy + (qy - my) / k; view(r.width, r.height); redraw();
  };
  const cross = e => { for (const [i, c] of CV.entries()) { const x = c.parentElement.querySelector(".cross"); x.hidden = !e || e.pointerType === "touch" || c === e.currentTarget; if (!x.hidden) { const r = e.currentTarget.getBoundingClientRect(); x.style.left = (e.clientX - r.left) / r.width * 100 + "%"; x.style.top = (e.clientY - r.top) / r.height * 100 + "%"; } } };
  const far = () => $("read").textContent = "Choose a spot a little further from the edge.";
  const choose = (x, y) => { if (inside(x, y, 3)) { $("read").innerHTML = describe(x, y); addSpot({ x, y }); } else far(); };
  const lift = e => { fingers.delete(e.pointerId); if (pinch) { if (!fingers.size) pinch = null; down = null; return true; } };
  for (const cv of CV) {
    cv.onpointerdown = e => {
      if (pane !== cv) { fingers.clear(); pinch = null; pane = cv; }
      fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (fingers.size === 2) { down = null; pinch = spread(); return; }
      if (fingers.size < 2) down = { x: e.clientX, y: e.clientY, cx: S.cx, cy: S.cy, moved: 0 };
    };
    cv.onpointermove = e => {
      cross(e); if (fingers.has(e.pointerId)) fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinch) { if (fingers.size === 2) { const n = spread(); zoomAt(cv, S.zoom * n.d / pinch.d, pinch.x, pinch.y, n.x, n.y); pinch = n; } return; }
      if (down) { const dx = e.clientX - down.x, dy = e.clientY - down.y; down.moved = Math.max(down.moved, Math.hypot(dx, dy)); if (down.moved > 5) { cv.setPointerCapture(e.pointerId); const k = cv.clientWidth * S.zoom / 1000; S.cx = down.cx - dx / k; S.cy = down.cy + dy / k; redraw(); } return; }
      if (!drawing) { const [x, y] = at(e); if (inside(x, y)) $("read").innerHTML = describe(x, y, S.view === "side" && cv === $("cv2") ? S.layer2 : S.layer); }
    };
    cv.onpointerup = e => {
      if (lift(e)) return;
      if (down && down.moved <= 5) {
        const [x, y] = at(e);
        if (drawing) { if (inside(x, y, 3)) { drawing.push([x, y]); redraw(); } else far(); }
        else if (tap && tap.cv === cv && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 30) { clearTimeout(tap.timer); tap = null; zoomAt(cv, S.zoom * 2, e.clientX, e.clientY); }
        else { if (tap) { clearTimeout(tap.timer); tap.go(); } const go = () => { tap = null; choose(x, y); }; tap = { cv, x: e.clientX, y: e.clientY, go, timer: setTimeout(go, 280) }; }
      }
      down = null;
    };
    cv.onpointercancel = e => { lift(e); down = null; }; cv.onpointerleave = () => cross(null);
    cv.addEventListener("wheel", e => { if (S.zoom === 1 && e.deltaY > 0) return; e.preventDefault(); const step = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1); zoomAt(cv, S.zoom * Math.exp(-Math.max(-240, Math.min(240, step)) * (e.ctrlKey ? .01 : .0022)), e.clientX, e.clientY); }, { passive: false });
    for (const k of ["touchstart", "touchmove"]) cv.addEventListener(k, e => { if (e.touches.length > 1 && e.cancelable) e.preventDefault(); }, { passive: false });
  }
  $("panes").addEventListener("click", e => { const f = +e.target.dataset.z; if (!f) return; const s = S.spots[S.active]; if (S.zoom === 1 && f > 1 && s) { S.cx = s.x; S.cy = s.y; } S.zoom = Math.max(1, Math.min(16, S.zoom * f)); redraw(); });
  $("tf").onsubmit = async e => { e.preventDefault(); const p = addLL($("tll").value, $("tmsg")); if (!p) return; const t = { id: editing || newId(), lat: +p.lat.toFixed(7), lon: +p.lon.toFixed(7), state: $("tst").value, date: $("tdt").value || today(), note: $("tnt").value.trim().slice(0, 500) }; $("tsave").disabled = true; if (await guard(() => Trees.put(t))) { $("tmsg").textContent = editing ? "Changes saved." : "Tree saved."; $("tcancel").click(); } $("tsave").disabled = false; };
  $("tcancel").onclick = () => { editing = null; $("tll").value = $("tnt").value = $("tdt").value = ""; $("formtitle").textContent = "Add a tree"; $("tcancel").hidden = true; };
  $("tlist").onclick = async e => { const b = e.target.closest("button"); if (!b) return; const find = id => Trees.list.find(t => t.id === id); if (b.id === "seed") { b.disabled = true; for (const [i, q] of [[12.76354, 77.380412], [12.763472, 77.38036]].entries()) await guard(() => Trees.put({ id: newId(), lat: q[0], lon: q[1], state: "affected", date: "2026-12-16", note: "Photo " + (i + 1) })); } if (b.dataset.see) { const t = find(b.dataset.see), [x, y] = toM(t.lat, t.lon); addSpot({ x, y, name: WORD[t.state].toLowerCase() + " tree" }); location.hash = "explore"; } if (b.dataset.edit) editTree(find(b.dataset.edit)); if (b.dataset.del) await guard(() => Trees.del(b.dataset.del)); };
  $("tundo").onclick = async () => { const t = Trees.gone; if (t && await guard(() => Trees.put(t))) { Trees.gone = null; Trees.show(); } };
  $("tcopy").onclick = async () => { try { await navigator.clipboard.writeText(csv()); $("tmsg").textContent = "Copied. Paste it into a message or a spreadsheet."; } catch { $("tpaste").value = csv(); $("tpaste").closest("details").open = true; $("tmsg").textContent = "Copy was blocked, so the CSV is in the box below."; } };
  $("timport").onclick = async () => { let ok = 0, bad = 0; for (const line of $("tpaste").value.split("\n")) { if (!/\d/.test(line)) continue; const p = line.split(","), lat = +p[0], lon = +p[1], w = (p[2] || "").trim().toLowerCase(); if (!p[1] || !Number.isFinite(lat) || !Number.isFinite(lon)) { bad++; continue; } const [x, y] = toM(lat, lon); if (!inside(x, y, 3)) { bad++; continue; } const d = (p[3] || "").trim(); if (await guard(() => Trees.put({ id: newId(), lat, lon, state: WORD[w] ? w : "unsure", date: /^\d{4}-\d\d-\d\d$/.test(d) ? d : today(), note: p.slice(4).join(",").trim().replace(/^"|"$/g, "").replace(/""/g, '"').slice(0, 500) }))) ok++; } $("tmsg").textContent = `${ok} tree${ok === 1 ? "" : "s"} added${bad ? `, ${bad} skipped because the position is missing or outside the box` : ""}.`; if (ok) $("tpaste").value = ""; };
  const downLocal = () => { const u = URL.createObjectURL(new Blob([csv()], { type: "text/csv;charset=utf-8" })), a = Object.assign(document.createElement("a"), { href: u, download: "farm-trees.csv" }); a.click(); setTimeout(() => URL.revokeObjectURL(u), 1000); };
  $("tdown").onclick = downLocal;
  window.claude?.use?.("downloads").then(d => { if (d) $("tdown").onclick = () => d.save({ filename: "farm-trees.csv", data: csv() }).catch(() => { $("tmsg").textContent = "The download was not saved."; }); }).catch(() => { });
  let width = 0; const ro = new ResizeObserver(() => { const w = document.body.clientWidth; if (w === width) return; width = w; redraw(); charts(); if (!$("learn").hidden) learnCharts(); }); ro.observe(document.body); addEventListener("hashchange", route); document.fonts?.ready.then(redraw);
}
async function boot(saved) {
  if (window.EXTRA_LAYERS) Object.assign(LAYERS, window.EXTRA_LAYERS);
  F = window.FARM; N = F.grid.n; NN = N * N; LIN = Float64Array.from({ length: 256 }, (_, i) => i ? 10 ** ((F.db[0] + (i - 1) * F.db[1]) / 10) : NaN); HHv = unb64(F.HH); HVv = unb64(F.HV); NDV = unb64(F.ndvi); IDX = { "012": [], "077": [] }; F.scenes.forEach((s, i) => IDX[s.t].push(i)); for (const p in IDX) { IDX[p].sort((a, b) => F.scenes[a].d < F.scenes[b].d ? -1 : 1); S.time[p] = IDX[p].length - 1; } S.photo = F.s2.length - 1;
  const last = F.scenes.reduce((a, s) => s.d > a ? s.d : a, ""); T1 = Math.max(T1, ms(last) + 10 * DAY);
  const img = new Image(); img.onload = () => { VHR = img; redraw(); }; img.onerror = () => { $("read").textContent = "The photo did not load. The radar maps still work."; }; img.src = "vhr.jpg";
  S.zoom = 2;
  const [a, b] = [[12.76354, 77.380412], [12.763472, 77.38036]].map(p => toM(...p));
  if (saved?.S) { Object.assign(S, saved.S); S.layer2 ||= "photo"; editing = saved.editing; for (const [i, v] of saved.form || []) if ($(i)) $(i).value = v; } else S.spots = [{ x: a[0], y: a[1], c: 0, name: "photo 1", key: "p1" }, { x: b[0], y: b[1], c: 1, name: "photo 2", key: "p2" }];
  $("load").hidden = true; wire(); Trees.start(); Trees.show(); route(); window.claude?.hot?.snapshot?.(keep);
}
{
  const s = document.createElement("script"); s.src = "data.js"; s.onerror = () => { $("loadmsg").textContent = "The data file did not load. Reload the page, or run build_explorer.py again if you opened it from your computer."; };
  s.onload = () => { const go = d => boot(d).catch(e => { $("load").hidden = false; $("loadmsg").textContent = "The page could not start: " + e.message; console.error(e); }); window.claude?.hot?.ready ? window.claude.hot.ready(go) : go(window.claude?.hot?.data); };
  document.head.append(s);
}
