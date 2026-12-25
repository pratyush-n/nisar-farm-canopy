"use strict";
/* Height and biomass: two map layers, a line for each spot, and the "Height & biomass" page. Data: canopy.js, made by export_canopy.py. */
const C = window.CANOPY || null, ACRE = 2.4711;
const unb16 = s => { const b = unb64(s); return new Uint16Array(b.buffer); };
/* Estimates sit every 10 m; spread them smoothly over the 5 m map grid. */
const canopyMap = kind => cached("canopy" + kind, () => {
  const wood = C.wood && C.wood[kind], a = unb16(wood || C[kind]), per = wood ? 1000 : 100, n = C.n, o = new Float32Array(NN);
  for (let j = 0; j < NN; j++) {
    const x = F.grid.x0 + (j % N + .5) * 5, y = F.grid.y0 - ((j / N | 0) + .5) * 5, u = Math.max(0, Math.min(n - 1.001, (x - C.left) / C.px - .5)), v = Math.max(0, Math.min(n - 1.001, (C.top - y) / C.px - .5)), c = u | 0, r = v | 0, p = u - c, q = v - r;
    o[j] = ((a[r * n + c] * (1 - p) + a[r * n + c + 1] * p) * (1 - q) + (a[(r + 1) * n + c] * (1 - p) + a[(r + 1) * n + c + 1] * p) * q) / per;
  }
  return o;
});
if (C) Object.assign(window.EXTRA_LAYERS = {}, {
  height: { name: "Tree height (metres)", short: "tree height", ramp: "green", lo: 0, hi: 20, unit: "m", ends: ["No trees", "Tall trees"], map: () => canopyMap("height") },
  biomass: { name: "Biomass (tonnes per hectare)", short: "biomass", ramp: "green", lo: 0, hi: 60, unit: "t/ha", ends: ["Almost none", "Heavy tree cover"], map: () => canopyMap("biomass") }
});
if (C && C.wood) Object.assign(EXTRA_LAYERS, {
  cover: { name: "Canopy cover (share of ground shaded)", short: "canopy cover", ramp: "green", lo: 0, hi: .6, unit: "", ends: ["Open ground", "60% or more covered"], map: () => canopyMap("cover") },
  pai: { name: "Leaves and wood per square metre", short: "leaf and wood area", ramp: "green", lo: 0, hi: 2, unit: "m²", ends: ["Almost none", "2 m² or more"], map: () => canopyMap("pai") },
  fhd: { name: "Layering of the trees", short: "layering", ramp: "green", lo: 1.6, hi: 2.8, unit: "", ends: ["One layer", "Many layers"], map: () => canopyMap("fhd_normal") }
});
if (C && C.wood && C.wood.wsci) EXTRA_LAYERS.wsci = { name: "Structural complexity (NASA index)", short: "complexity", ramp: "green", lo: 7.5, hi: 10.5, unit: "", ends: ["Simple: open or one layer", "Complex: tall and many-layered"], map: () => canopyMap("wsci") };
/* Share of the 1 km box below a value, 0 to 100. */
const rankIn = (k, v) => { const s = cached(k + "sort", () => Float32Array.from(canopyMap(k)).filter(q => q === q).sort()), i = s.findIndex(q => q >= v); return Math.round((i < 0 ? s.length : i) / s.length * 100); };
const SLICES = ["0 to 5 m", "5 to 10 m", "10 to 15 m", "15 to 20 m", "Over 20 m"];
function woodPart(s) {
  if (!C.wood) return ""; const cells = study(s).cells, at = k => { const m = canopyMap(k); return mean(cells.map(j => m[j])); }, leaf = SLICES.map((_, i) => at("leaf" + i)), sum = leaf.reduce((a, b) => a + b, 0) || 1, top = Math.max(...leaf) || 1, f = at("fhd_normal"), ws = C.woodScores, pc = k => Math.round(ws[k].r2 * 100);
  return `<h3 style="margin-top:34px">How the trees are built</h3><div class="grid2" style="margin-top:12px"><div><p style="margin-top:0"><b>Where the leaves and wood sit, by height</b></p>
<div>${leaf.map((v, i) => [v, i]).reverse().map(([v, i]) => `<div class="strip" style="grid-template-columns:110px minmax(0,1fr) 48px"><span>${SLICES[i]}</span><span style="height:22px"><b style="display:block;height:100%;width:${v / top * 100}%;background:#2c8c4a;border-radius:0 4px 4px 0"></b></span><span>${Math.round(v / sum * 100)}%</span></div>`).join("")}</div></div>
<div><div class="big">${Math.round(at("cover") * 100)}% covered</div><p>Share of the ground that has leaves or branches above it.</p><div class="big" style="margin-top:18px">${at("pai").toFixed(1)} m² of leaf and wood</div><p>One-sided area standing over each square metre of ground.</p><p>Layering is higher than on ${rankIn("fhd_normal", f)}% of the land in this 1 km box.</p>${C.wood.wsci ? `<div class="big" style="margin-top:18px">Complexity ${at("wsci").toFixed(1)}</div><p>NASA's structural complexity index: how varied the canopy is, both up and across. Higher than on ${rankIn("wsci", at("wsci"))}% of the land in this 1 km box. It explained ${pc("wsci")}% of the differences in hidden tests.</p>` : ""}</div></div>
<p class="note">Learned from the shape of NASA laser echoes. In hidden tests it explained ${pc("cover")}% of the differences in cover between single patches, ${pc("pai")}% in leaf and wood area and ${pc("fhd_normal")}% in layering. It is an estimate of the whole patch, and it cannot see cracks or holes in a trunk.</p>`;
}
/* Single trees found on the photo and the 1 m height map: x and y in metres from the farm point, height, crown width. */
let treeList = null;
const trees = () => treeList ||= (() => { const q = C && C.trees; if (!q) return []; const g = k => unb16(q[k]), x = g("x"), y = g("y"), h = g("h"), d = g("d"), n = g("young"); return Array.from(x, (v, i) => ({ x: v / 50 - 520, y: y[i] / 50 - 520, h: h[i] / 100, d: d[i] / 100, young: n[i] })); })();
if (C && C.trees) EXTRA_LAYERS.trees = { name: "Photo with each tree circled", short: "trees photo", image: 1, trees: 1, ends: ["Yellow: height known", "Blue: young or newly planted, seen only on the photo"] };
window.drawTrees = (g, X, Y, k) => { g.lineWidth = k > 3 ? 2 : 1.25; for (const t of trees()) { g.strokeStyle = t.young ? "#5fe0ff" : "#ffd21f"; g.beginPath(); g.arc(X(t.x), Y(t.y), Math.max(1.5, t.d / 2 * k), 0, 7); g.stroke(); } };
window.treeAt = (x, y) => { let best = null, far = 1; for (const t of trees()) { const q = Math.hypot(t.x - x, t.y - y) / Math.max(1.5, t.d / 2); if (q < far) { far = q; best = t; } } return best; };
const spotRad = () => S.patch * 2.5;
const treesIn = s => trees().filter(t => s.pts ? inPoly(t.x, t.y, s.pts) : Math.hypot(t.x - s.x, t.y - s.y) < spotRad());
/* Dry weight above the ground, kg. Palm: CPCRI trunk formula, trunk taken as 3 m shorter than the top of the leaves. Others: Jucker 2017, from height and crown width. */
const palmKg = (trunk, girth) => 41.14142 * trunk * girth * girth, otherKg = t => .016 * (t.h * t.d) ** 2.013 * Math.exp(.204 ** 2 / 2);
const kgOf = (t, kind, girth) => kind === "palm" ? palmKg(Math.max(.5, t.h - 3), girth) : otherKg(t);
let treeKind = "palm", treeGirth = .8;
function treePart(s) {
  const list = treesIn(s), area = s.pts ? study(s).cells.length * 25 / 1e4 : Math.PI * spotRad() ** 2 / 1e4; if (!trees().length) return "";
  if (!list.length) return `<h3 style="margin-top:34px">Tree by tree</h3><p>No single tree was found here. Draw a plot around your trees on the map.</p>`;
  const old = list.filter(t => !t.young), young = list.length - old.length, steps = [[0, 4], [4, 8], [8, 12], [12, 16], [16, 99]], n = steps.map(([a, b]) => list.filter(t => t.h >= a && t.h < b).length), top = Math.max(...n) || 1, kg = list.reduce((a, t) => a + kgOf(t, treeKind, treeGirth), 0), hs = old.map(t => t.h);
  return `<h3 style="margin-top:34px">Tree by tree</h3><div class="grid2" style="margin-top:12px"><div><div class="big">${list.length.toLocaleString("en-IN")} trees seen</div><p>${old.length ? `<b>${old.length.toLocaleString("en-IN")} mature</b> (middle height ${median(hs).toFixed(0)} m, crown ${median(old.map(t => t.d)).toFixed(1)} m)` : ""}${old.length && young ? " · " : ""}${young ? `<b>${young.toLocaleString("en-IN")} young</b> (seen on photo only)` : ""}. ${(list.length / area / ACRE).toFixed(0)} trees per acre.</p>
<div style="margin-top:12px">${steps.map(([a, b], i) => `<div class="strip" style="grid-template-columns:110px minmax(0,1fr) 40px"><span>${b > 50 ? `Over ${a} m` : `${a} to ${b} m`}</span><span style="height:18px"><b style="display:block;height:100%;width:${n[i] / top * 100}%;background:var(--soil);border-radius:0 4px 4px 0"></b></span><span>${n[i]}</span></div>`).join("")}</div></div>
<div><div class="form"><label>What are these trees?<select id="tkind"><option value="palm">Coconut palms</option><option value="other">Mango or other trees</option></select></label><label id="tgirthbox">Palm trunk girth (m)<input id="tgirth" type="number" min="0.3" max="2" step="0.05" value="${treeGirth}" inputmode="decimal"></label></div>
<div class="big" style="margin-top:18px">At least ${(kg / 1000).toFixed(kg < 1e4 ? 1 : 0)} tonnes</div><p>Adding up the ${list.length.toLocaleString("en-IN")} trees one by one: ${(kg / 1000 / area).toFixed(0)} tonnes per hectare. Where crowns touch, several trees get counted as one, so the real number is higher. In open rows it is close.</p><p class="note">You know your trees better than the photo does: software could not reliably tell palms from other trees here, so please choose above.</p></div></div>
<div class="chips" style="margin-top:16px"><a href="#explore" id="tshow" style="display:inline-flex;align-items:center;padding:8px 14px;border:1px solid var(--line);border-radius:10px;text-decoration:none;font-weight:500">See these trees circled on the photo</a><button type="button" id="tcsv">Download these ${list.length.toLocaleString("en-IN")} trees (CSV)</button></div>`;
}
function plotTreesCsv(s) {
  const list = treesIn(s);
  return "latitude,longitude,height_m,crown_diameter_m,status,est_biomass_kg\n" + list.map(t => {
    const [la, lo] = toLL(t.x, t.y);
    return [la.toFixed(6), lo.toFixed(6), t.young ? "" : t.h.toFixed(1), t.d.toFixed(1), t.young ? "young_photo_only" : "mature", kgOf(t, treeKind, treeGirth).toFixed(0)].join(",");
  }).join("\n");
}
function wireTrees(s) {
  if (!$("tkind")) return;
  $("tkind").value = treeKind; $("tgirthbox").hidden = treeKind !== "palm";
  $("tkind").onchange = e => { treeKind = e.target.value; biomassPage(); }; $("tgirth").onchange = e => { const v = +e.target.value; if (v >= .3 && v <= 2) treeGirth = v; biomassPage(); };
  $("tshow").onclick = () => { S.layer = "trees"; $("layer").value = "trees"; };
  $("tcsv").onclick = () => {
    const data = plotTreesCsv(s);
    const u = URL.createObjectURL(new Blob([data], { type: "text/csv;charset=utf-8" }));
    Object.assign(document.createElement("a"), { href: u, download: "plot-trees.csv" }).click();
    setTimeout(() => URL.revokeObjectURL(u), 1000);
  };
}
/* Where the truth fell in 80% of hidden tests, for an estimate of this size. */
function likely(kind, v) {
  const [mid, lo, hi] = C.errors[kind], n = mid.length; let i = 0; while (i < n - 2 && v > mid[i + 1]) i++;
  const t = Math.max(0, Math.min(1, (v - mid[i]) / (mid[i + 1] - mid[i]))), at = a => a[i] + (a[i + 1] - a[i]) * t;
  return [Math.max(0, v + at(lo)), Math.max(0, v + at(hi))];
}
function canopyOf(s) {
  const cells = study(s).cells, out = { area: cells.length * 25 / 1e4 };
  for (const k of ["height", "biomass"]) { const m = canopyMap(k), v = mean(cells.map(j => m[j])); out[k] = { v, range: likely(k, v) }; }
  return out;
}
const rng = (r, d = 0) => `${r[0].toFixed(d)} to ${r[1].toFixed(d)}`;
const canopyLine = s => { if (!C) return ""; const q = canopyOf(s), tc = trees().length ? treesIn(s).length : 0; return `<p style="margin-top:16px"><b>Trees about ${q.height.v.toFixed(0)} m tall</b> (likely ${rng(q.height.range)}), holding about <b>${q.biomass.v.toFixed(0)} tonnes per hectare</b> (likely ${rng(q.biomass.range)})${tc ? `, with <b>${tc.toLocaleString("en-IN")} individual tree${tc === 1 ? "" : "s"}</b> detected` : ""}. <a href="#biomass" style="color:inherit">See how this is worked out</a></p>`; };

function biomassPage() {
  const el = $("biomass"); if (!C) { el.innerHTML = `<section class="band"><div class="wrap"><h2>No height data yet</h2><p>Run <code>export_canopy.py</code>, then reload.</p></div></section>`; return; }
  if (!el.dataset.done) {
    el.dataset.done = 1; const T = C.tables, sc = C.scores;
    const bars = (rows, top, unit) => `<div class="bars">${rows.map(([name, v, own]) => `<div class="strip"><span>${own ? `<b>${name}</b>` : name}</span><span style="height:18px"><b style="display:block;height:100%;width:${Math.min(100, v / top * 100)}%;border-radius:0 4px 4px 0;background:${own ? "#2c8a4b" : "var(--mute)"};${own ? "" : "opacity:.55"}"></b></span><span>${v.toFixed(1)} ${unit}</span></div>`).join("")}</div>`;
    const plots = [["height", "Height", "m", 1], ["biomass", "Biomass", "t/ha", 1]].map(([k, n, u, d]) => `<tr><td><b>${n}</b></td>${[`${k} mix`, `${k} plots 250 m`, `${k} plots 1000 m`].map(q => sc[q] ? `<td>${sc[q].rmse.toFixed(d)} ${u}</td>` : "<td>too few</td>").join("")}<td>${Math.round(sc[`${k} mix`].r2 * 100)}%</td></tr>`).join("");
    el.innerHTML = `
<section class="band"><div class="wrap"><h2>How tall and how heavy your trees are</h2><p>Pick one of your spots, or go to the map and draw a plot around your trees to get its total.</p>
<div class="chips" id="bspots" style="margin:18px 0"></div><div id="bnow"></div></div></section>
<section class="band alt"><div class="wrap grid2"><div><h2>Check it with your own palms</h2><p>This should beat any satellite for your farm, because it uses your own trees. Count the palms on a piece of land and measure a few trunks from the ground to the base of the crown.</p></div>
<div><div class="form"><label>Palms counted<input id="pn" type="number" min="1" value="70" inputmode="numeric"></label><label>Land counted (acres)<input id="pa" type="number" min="0.1" step="0.1" value="1" inputmode="decimal"></label><label>Average trunk height (m)<input id="ph" type="number" min="1" max="35" step="0.5" value="10" inputmode="decimal"></label><label>Average trunk girth (m)<input id="pg" type="number" min="0.3" max="2" step="0.01" value="0.8" inputmode="decimal"></label></div><div class="big" id="pt" style="margin-top:16px"></div><p class="note" id="pw"></p></div></div></section>
<section class="band"><div class="wrap"><h2>How far off it is</h2><p>${T.lead}</p>
<div class="grid2" style="margin-top:20px"><div><h3>Typical height error, metres</h3><div style="margin-top:12px">${bars(T.height, Math.max(...T.height.map(r => r[1])), "m")}</div></div><div><h3>Typical biomass error, tonnes per hectare</h3><div style="margin-top:12px">${bars(T.biomass, Math.max(...T.biomass.map(r => r[1])), "")}</div></div></div>
<p class="note">${T.note}</p>
<div class="scroll"><table style="margin-top:18px"><thead><tr><th>Typical error</th><th>One 25 m patch</th><th>Average of a 250 m block</th><th>Average of a 1 km block</th><th>Differences explained, one patch</th></tr></thead><tbody>${plots}</tbody></table></div></div></section>
<section class="band alt"><div class="wrap grid2"><div><h2>The area used to teach it</h2><p>The method learned from ${T.shots} NASA laser measurements over 196 × 168 km around Bengaluru, Ramanagara and Mandya. This picture shows the 56 × 56 km square around your farm, where it was tested. Your farm is the orange ring.</p><div class="seg" id="rk" role="group" aria-label="Region picture" style="margin-top:14px"><button data-v="height" aria-pressed="true">Height</button><button data-v="biomass" aria-pressed="false">Biomass</button></div><div id="rkey" style="max-width:320px;margin-top:14px"></div>
<h3 style="margin-top:28px">What to be careful about</h3><ul>${T.limits.map(t => `<li>${t}</li>`).join("")}</ul></div>
<div style="position:relative;aspect-ratio:1"><img id="rimg" alt="Map of the 56 km region" style="width:100%;height:100%;display:block;border-radius:6px"><i style="position:absolute;width:22px;height:22px;border:3px solid var(--b);border-radius:50%;box-shadow:0 0 0 2px #000a,inset 0 0 0 2px #000a;left:calc(${C.region.x * 100}% - 11px);top:calc(${C.region.y * 100}% - 11px)"></i></div></div></section>`;
    const region = k => { $("rimg").src = `region_${k}.png`; for (const b of $("rk").children) b.setAttribute("aria-pressed", b.dataset.v === k); $("rkey").innerHTML = `<div class="ramp" style="background:linear-gradient(90deg,${RAMP.green.map(c => `rgb(${c})`)})"></div><div class="ends"><span>0</span><span>${C.region[k]}${k === "height" ? " m" : " t/ha"} or more</span></div>`; };
    $("rk").onclick = e => e.target.dataset.v && region(e.target.dataset.v); region("height");
    const palms = () => {
      const [n, a, h, c] = ["pn", "pa", "ph", "pg"].map(i => +$(i).value); if (!(n > 0 && a > 0 && h > 0 && c > 0)) { $("pt").textContent = "Fill in all four"; $("pw").textContent = ""; return; }
      const each = palmKg(h, c), total = n * each / 1000; $("pt").textContent = `${total.toFixed(1)} tonnes`;
      $("pw").textContent = `About ${each.toFixed(0)} kg of dry weight in each palm, or ${(total / a * ACRE).toFixed(0)} tonnes per hectare. This is the trunk formula that India's coconut research institute in Kasaragod (CPCRI) uses. Height is from the ground to where the leaves start. Girth is the tape measure around the trunk at chest height, 1.5 m up. A formula from height alone gives ${(3.7964 * h ** 1.813).toFixed(0)} kg for the same palm.`;
    };
    for (const i of ["pn", "pa", "ph", "pg"]) $(i).oninput = palms; palms();
    $("bspots").onclick = e => { const b = e.target.closest("[data-i]"); if (b) { S.active = +b.dataset.i; refresh(); biomassPage(); } };
  }
  $("bspots").innerHTML = S.spots.map((s, i) => `<button class="chip" data-i="${i}" aria-pressed="${i === S.active}"><span class="dot" style="background:${COL[s.c]}"></span>${NAME[s.c]}: ${esc(s.name || (s.pts ? "plot" : "spot"))}</button>`).join("");
  const s = S.spots[S.active]; if (!s) { $("bnow").innerHTML = `<p>No spot chosen. <a href="#explore" style="color:inherit">Choose one on the map</a>.</p>`; return; }
  const q = canopyOf(s), B = q.biomass, t = v => (v * q.area), acres = q.area * ACRE, dp = t(B.v) < 10 ? 1 : 0;
  $("bnow").innerHTML = `<div class="tiles"><div class="tile lead"><div class="kicker">Tree height</div><div class="big">${q.height.v.toFixed(1)} m</div><p>Likely ${rng(q.height.range)} m</p></div><div class="tile lead"><div class="kicker">Biomass</div><div class="big">${B.v.toFixed(0)} t/ha</div><p>Likely ${rng(B.range)}. ${(B.v / ACRE).toFixed(0)} tonnes per acre, dry weight above the ground</p></div><div class="tile lead"><div class="kicker">${s.pts ? "In your plot" : "In this patch"}</div><div class="big">${t(B.v).toFixed(dp)} t</div><p>${acres < .3 ? Math.round(q.area * 1e4).toLocaleString("en-IN") + " m²" : acres.toFixed(1) + " acres"}, likely ${rng(B.range.map(t), dp)} t. About ${(t(B.v) * .47).toFixed(dp)} t of it is carbon</p></div></div>
<p class="note">"Likely" means the true value fell inside this range in 8 of 10 tests on places the method had never seen.</p>${woodPart(s)}${treePart(s)}`;
  wireTrees(s);
}
