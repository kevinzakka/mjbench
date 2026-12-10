/* mjbench: reads data.json (analysis/build.py), draws everything in SVG. Speedups are log(time A / time B). */
"use strict";

const NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const k in attrs || {}) {
    const v = attrs[k];
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "style") e.style.cssText = v;
    else if (k === "muted") e.muted = v;  // the attribute alone comes too late to allow autoplay
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(3)) if (c != null && c !== false) e.append(c);
  return e;
}
const put = (el, ...kids) => el.replaceChildren(...kids.flat(3).filter((c) => c != null && c !== false));
function sv(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs || {}) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

const MINUS = "−";
const fx = (l) => { if (l == null) return "–"; const r = Math.exp(l); return r.toFixed(r >= 10 ? 1 : Math.abs(r - 1) < 0.0995 ? 3 : 2) + "×"; };
function fp(l, d) {
  if (l == null || !isFinite(l)) return "–";
  if (Math.abs(l) > 0.693) return fx(l); 
  const p = (Math.exp(l) - 1) * 100, a = Math.abs(p);
  const s = a.toFixed(d != null ? d : a < 9.95 ? 1 : 0);
  return (Number(s) === 0 ? "" : p > 0 ? "+" : MINUS) + s + "%";
}
const fpm = (l) => "±" + ((Math.exp(l) - 1) * 100).toFixed(1) + "%";
function fus(v) {
  if (v == null) return "–";
  if (v >= 1000) return Math.round(v).toLocaleString("en-US");
  return v.toFixed(v >= 100 ? 1 : 2);
}
const fnum = (v) => v == null ? "–" : Number(v.toPrecision(5)).toLocaleString("en-US", { maximumFractionDigits: 4 });
const fday = (iso) => `${MONTHS[+iso.slice(5, 7) - 1]} ${+iso.slice(8, 10)}`;
// Two dates as a span: the year on both ends only when they fall in different years.
const fspan = (d0, d1) => d0.slice(0, 4) === d1.slice(0, 4) ? [fday(d0), fday(d1)] : [`${fday(d0)}, ${d0.slice(0, 4)}`, `${fday(d1)}, ${d1.slice(0, 4)}`];
const SHORT = { kinematics: "Kinematics", collision: "Collision", setup: "Setup", solver: "Solver", velocity: "Velocity", other: "Other" };
// A scene's displayed name: the group heading already says "deformable", so flex_ is dropped.
const nm = (n) => n.replace(/^flex_/, "");
const cut = (s, n) => s.length > n ? s.slice(0, n - 1).trimEnd() + "…" : s;

const DEF = { a: "first", b: "latest", scene: "", mean: "rigid", zoom: "all", machine: "" };
const S = { ...DEF, q: "" };
let D, N, T, SER, MEAN, order, workloads, probes, sceneBy = {};
let GROUPS = [];  
const GLABEL = { rigid: ["Rigid scenes", "Rigid"], deformable: ["Deformable scenes", "Deformable"], probe: ["Engine options: one setting changed (in no mean)", "Engine options"] };
let A = 0, B = 0, I0 = 0, I1 = 0;
let events = [];   
let notable = [];  
let FL = {}, END = {}, UNTIL = {}, CH = {}, GF = {};
const SQ2 = Math.SQRT2;
const NEUTRAL = new Set(["layout", "model", "unverified"]);
const CLS = { code: "code", workload: "work changed", model: "model only", layout: "layout only", unverified: "unverified" };

const idxOf = (p) => p ? D.commits.findIndex((c) => c.sha.startsWith(p)) : -1;
const step = (name, i) => { const u = SER[name].us; return i > 0 && u[i] && u[i - 1] ? Math.log(u[i - 1] / u[i]) : null; };
const rel = (v, a, b) => v[a] > 0 && v[b] > 0 ? Math.log(v[a] / v[b]) : null; 
const baseOf = (m) => m.first == null ? null : Math.max(A, m.first);
// A scene retired at its `until` commit is listed while the window still covers some of its history, and keeps
// its last level after its end, so the group mean neither jumps nor, step by step, reweights the others.
const ended = (n, b) => UNTIL[n] != null && UNTIL[n] <= b;
const gone = (n) => ended(n, A);
const flAt = (n, b) => FL[n][b] != null ? FL[n][b] : UNTIL[n] != null && b > END[n] ? FL[n][END[n]] : null;
// Layout luck is common-mode across scenes: se is the mean per-scene σ·√2, not reduced by √n.
function gfit(key, a, b) {
  const names = D.means[key].scenes.filter((n) => !gone(n) && flAt(n, a) != null && flAt(n, b) != null);
  if (!names.length) return null;
  let l = 0, se = 0;
  for (const n of names) { l += flAt(n, a) - flAt(n, b); se += sceneBy[n].null_sigma * SQ2; }
  return { l: l / names.length, se: a === b ? 0 : se / names.length, n: names.length, ended: names.filter((n) => ended(n, b)).length };
}
const gnoise = (key) => (D.groups[key] && D.groups[key].null_step_sigma) || D.means[key].noise;
const meanStep = (i) => { const g = i > 0 ? gfit(S.mean, i - 1, i) : null; return g ? g.l : null; };
const meanCum = (i) => { const g = MEAN.first == null ? null : gfit(S.mean, baseOf(MEAN), i); return g ? g.l : null; };
const meanBand = (i) => { const g = MEAN.first == null ? null : gfit(S.mean, baseOf(MEAN), i); return g ? 2 * g.se : 0; };
const rawCum = (i) => MEAN.level[i] == null || MEAN.first == null || MEAN.level[baseOf(MEAN)] == null ? null : MEAN.level[i] - MEAN.level[baseOf(MEAN)];
function chain(key, b) {
  const m = D.means[key];
  if (!m || m.first == null) return null;
  const a = baseOf(m);
  const g = gfit(key, a, b);
  if (!g) return { none: true, a, m };
  const raw = m.level[b] != null && m.level[a] != null ? m.level[b] - m.level[a] : null;
  return { l: g.l, ci: 2 * g.se, noise: gnoise(key), n: g.n, ended: g.ended, a, late: a !== A, m, raw };
}
const chOf = (n, i) => CH[n] && CH[n].get(i);

function derive() {
  N = D.commits.length; SER = D.series;
  T = D.commits.map((c) => Date.parse(c.date));
  D.scenes.forEach((s) => { sceneBy[s.name] = s; });
  GROUPS = ["rigid", "deformable", "probe"].filter((k) => D.means[k]).map((key) => ({ key, label: GLABEL[key][0], short: GLABEL[key][1], names: D.means[key].scenes }));
  probes = D.means.probe ? D.means.probe.scenes : [];
  order = GROUPS.flatMap((g) => g.names);
  for (const n of order) {
    const s = SER[n], fl = new Array(N).fill(null);
    for (const seg of s.fit) for (let i = seg.from; i <= seg.to; i++) if (s.us[i]) fl[i] = Math.log(seg.us);
    FL[n] = fl;
    END[n] = fl.findLastIndex((x) => x != null);
    UNTIL[n] = sceneBy[n].until && idxOf(sceneBy[n].until) >= 0 ? idxOf(sceneBy[n].until) : null;  // not yet reached here
    CH[n] = new Map(s.changes.map((c) => [c.i, c]));
    s.flag = s.us.map((_, i) => { const c = CH[n].get(i); return c && c.clear && !NEUTRAL.has(c.class) ? (c.delta > 0 ? 1 : -1) : 0; });
    s.phys = s.us.map((_, i) => { const c = CH[n].get(i); return !!c && (c.class === "workload" || c.class === "model"); });
  }
  for (const g of GROUPS) {
    const f = new Array(N).fill(0), lay = new Array(N).fill(false);
    for (const c of (D.groups[g.key] || { contributors: [] }).contributors) {
      if (!c.clear) continue;
      if (NEUTRAL.has(c.class)) lay[c.i] = true; else f[c.i] = c.log > 0 ? 1 : -1;
    }
    GF[g.key] = { flag: f, lay };
  }
  events = D.commits.map((_, i) => {
    const e = { fast: [], slow: [], phys: [], lay: [], mean: 0 };
    for (const n of order) {
      const f = SER[n].flag[i], c = chOf(n, i);
      if (f > 0) e.fast.push(n); else if (f < 0) e.slow.push(n);
      else if (c && c.clear && NEUTRAL.has(c.class)) e.lay.push(n);
      if (SER[n].phys[i]) e.phys.push(n);
    }
    e.any = e.fast.length || e.slow.length || GROUPS.some((g) => GF[g.key].flag[i]);
    return e;
  });
}
function pickMean() {
  if (!D.means[S.mean] || S.mean === "probe") S.mean = GROUPS[0].key;
  MEAN = D.means[S.mean];
  workloads = MEAN.scenes;
  const mine = new Set(workloads);
  notable = [];
  events.forEach((e, i) => {
    e.mean = GF[S.mean].flag[i];
    const wf = e.fast.filter((n) => mine.has(n)).length, ws = e.slow.filter((n) => mine.has(n)).length;
    if (meanStep(i) != null && (e.mean || Math.max(wf, ws) >= 2)) notable.push(i);
  });
}

function resolve() {
  B = S.b === "latest" ? N - 1 : idxOf(S.b);
  if (B < 0) { B = N - 1; S.b = "latest"; }
  const days = /^(\d+)d$/.exec(S.a);
  if (S.a === "first") A = 0;
  else if (S.a === "prev") A = Math.max(0, B - 1);
  else if (days) {
    const cutoff = T[N - 1] - days[1] * 864e5;
    A = 0;
    for (let i = 0; i < N; i++) if (T[i] <= cutoff) A = i;
  } else {
    A = idxOf(S.a);
    if (A < 0) { A = 0; S.a = "first"; }
  }
  if (S.scene && !sceneBy[S.scene]) S.scene = "";
  pickMean();
  // zoom: "all", the last N days ("30d"), or a span of commits ("c0~c1")
  I0 = 0; I1 = N - 1;
  const span = /^(\w+)~(\w+)$/.exec(S.zoom), back = /^(\d+)d$/.exec(S.zoom);
  if (span && idxOf(span[1]) >= 0 && idxOf(span[2]) > idxOf(span[1])) { I0 = idxOf(span[1]); I1 = idxOf(span[2]); }
  else if (back) { const cutoff = T[N - 1] - back[1] * 864e5; while (I0 < N - 2 && T[I0] < cutoff) I0++; }
  else S.zoom = "all";
}

function readHash() {
  const raw = decodeURIComponent(location.hash.slice(1));
  Object.assign(S, DEF);
  for (const part of raw.split("&")) {
    if (!part) continue;
    const eq = part.indexOf("=");
    if (eq < 0) {
      if (sceneBy[part]) S.scene = part; else if (/^[0-9a-f]{7,40}$/.test(part)) S.b = part;
      continue;
    }
    const k = part.slice(0, eq), v = part.slice(eq + 1);
    if (k in DEF) S[k] = v;
  }
}
function writeHash() {
  const parts = Object.keys(DEF).filter((k) => S[k] !== DEF[k]).map((k) => `${k}=${S[k]}`);
  const next = parts.length ? "#" + parts.join("&") : location.pathname + location.search;
  if ((location.hash || "") !== (parts.length ? next : "")) history.replaceState(null, "", next);
}

function setB(i) { i = clamp(i, 0, N - 1); S.b = i === N - 1 ? "latest" : D.commits[i].short; render(); }
function setA(i) { i = clamp(i, 0, N - 1); S.a = i === 0 ? "first" : D.commits[i].short; render(); }
function setScene(name) { if (!name || sceneBy[name]) { S.scene = name; render(); } }

function xscale(left, pw) {
  const n = I1 - I0 + 1, band = pw / n;
  return { px: (i) => left + (i - I0 + 0.5) * band, bw: () => band, nearest: (x) => clamp(I0 + Math.floor((x - left) / band), I0, I1) };
}
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw - 1e-12);
}
function linTicks(lo, hi, n) {
  if (!(hi > lo)) return { ticks: [lo], dec: 0 };
  const st = niceStep((hi - lo) / n), out = [];
  for (let v = Math.ceil(lo / st - 1e-9) * st; v <= hi + 1e-9; v += st) out.push(v);
  return { ticks: out, dec: Math.max(0, -Math.floor(Math.log10(st) + 1e-9)) };
}
function ratioTicks(lo, hi, n) {
  const r0 = Math.exp(lo), r1 = Math.exp(hi);
  if (r1 / r0 < 1.7) {
    const st = niceStep((r1 - r0) / n), out = [];
    for (let k = Math.ceil((r0 - 1) / st - 1e-9); 1 + k * st <= r1 + 1e-9; k++) out.push(1 + k * st);
    const dec = Math.max(2, -Math.floor(Math.log10(st) + 1e-9));
    return { ticks: out, fmt: (v) => v.toFixed(dec) + "×" };
  }
  let t = [0.1, 0.125, 0.2, 0.25, 0.33, 0.5, 0.67, 1, 1.5, 2, 3, 4, 5, 8, 10, 16, 32, 64, 100].filter((v) => v >= r0 && v <= r1);
  if (t.length > 6) t = t.filter((v) => Number.isInteger(Math.log2(v)));
  return { ticks: t, fmt: (v) => (v < 1 ? v.toFixed(2) : String(+v.toFixed(2))) + "×" };
}
function linePath(i0, i1, xf, yf) {
  let d = "", pen = false;
  for (let i = i0; i <= i1; i++) {
    const y = yf(i);
    if (y == null) { pen = false; continue; }
    d += (pen ? "L" : "M") + xf(i).toFixed(1) + " " + y.toFixed(1);
    pen = true;
  }
  return d;
}
function stepPath(i0, i1, X, yf) {
  let d = "", prev = null;
  for (let i = i0; i <= i1; i++) {
    const y = yf(i);
    if (y == null) { prev = null; continue; }
    const x = X.px(i), hw = X.bw(i) / 2;
    if (prev == null) d += `M${(x - hw).toFixed(1)} ${y.toFixed(1)}`;
    else d += `L${(x - hw).toFixed(1)} ${prev.toFixed(1)}L${(x - hw).toFixed(1)} ${y.toFixed(1)}`;
    if (i === i1 || yf(i + 1) == null) d += `L${(x + hw).toFixed(1)} ${y.toFixed(1)}`;
    prev = y;
  }
  return d;
}
function bandPath(i0, i1, xf, lof, hif) {
  const up = [], dn = [];
  for (let i = i0; i <= i1; i++) {
    const a = lof(i), b = hif(i);
    if (a == null || b == null) continue;
    up.push(xf(i).toFixed(1) + " " + b.toFixed(1)); dn.push(xf(i).toFixed(1) + " " + a.toFixed(1));
  }
  return up.length ? "M" + up.join("L") + "L" + dn.reverse().join("L") + "Z" : "";
}
const mix = (pole, m) => `color-mix(in oklab, var(--${pole}) ${Math.round(clamp(m, 0, 1) * 100)}%, var(--wash-2))`;

const tip = { el: null };
function showTip(ev, nodes) {
  const t = tip.el;
  t.replaceChildren(...nodes);
  t.style.display = "block";
  const r = t.getBoundingClientRect(), pad = 12;
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + r.width > innerWidth - pad) x = ev.clientX - r.width - 14;
  if (y + r.height > innerHeight - pad) y = ev.clientY - r.height - 14;
  t.style.left = clamp(x, 8, Math.max(8, innerWidth - r.width - 8)) + "px";
  t.style.top = Math.max(8, y) + "px";
}
function hideTip() { tip.el.style.display = "none"; }
// Cards share one anatomy: a title (what the card is about), a mono meta line (identifiers), a hairline, then
// label-value rows or a small table. No sentences: no change is "–", a qualifier is a muted word after the value.
const tipTitle = (text) => h("div", { class: "tt" }, text);
const tipMeta = (...parts) => h("div", { class: "tm" }, parts.filter(Boolean).join(" · "));
// A row: label and value; a colour key in front only when the row has one; a mono label for a scene name.
const tipRow = (label, value, key, cls, mono) => h("div", { class: key ? "tr" : "tr nk" }, key ? h("i", { class: "tk", style: `background:${key}` }) : null,
  h("span", { class: mono ? "m" : null }, label), h("b", { class: cls }, value));
// A table: column headers, then rows of [label, ...values]; a row may start with a colour key.
function tipTable(cols, rows) {
  return h("div", { class: "tg", style: `grid-template-columns:auto repeat(${cols.length - 1}, auto)` },
    cols.map((c, k) => h("span", { class: k ? "hd r" : "hd" }, c)),
    rows.map(([label, key, ...vals]) => [h("span", null, key ? h("i", { class: "tk", style: `background:${key}` }) : null, label), vals.map((v) => h("b", { class: "r" }, v))]));
}
// A level change as a value: "–" when none, coloured when beyond noise, with its class when it is not the code's.
function chg(l, flag, cls) {
  if (l == null || Math.abs(l) < 1e-6) return "–";
  return [h("span", { class: flagClass(flag) }, fp(l, 1)), cls && cls !== "code" ? h("span", { class: "q" }, ` ${CLS[cls]}`) : null];
}
function tipHead(i) {
  const c = D.commits[i];
  return [tipTitle(c.subject), tipMeta(`#${i}`, c.short, fday(c.date), c.author), h("hr")];
}
const flagClass = (f) => f > 0 ? "fast" : f < 0 ? "slow" : "";

function stack(host, tracks, o) {
  const W = Math.max(200, Math.floor(host.clientWidth)), narrow = W < 640;
  const gut = narrow ? 46 : 172, right = narrow ? 6 : 14, pw = W - gut - right;
  const X = xscale(gut, pw);
  let y = 16;
  for (const t of tracks) {
    if (narrow && t.title) y += 20;
    t.top = y; y += t.h; t.bottom = y; y += t.gap != null ? t.gap : 18;
  }
  const first = tracks[0].top, last = tracks[tracks.length - 1].bottom, H = last + 24;
  const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": o.label });
  const ctx = { svg, X, gut, pw, W, narrow, right: gut + pw };

  for (const t of tracks) {
    const g = sv("g", null, svg);
    if (t.title) {
      if (narrow) {
        const tx = sv("text", { x: 0, y: t.top - 7, class: "t" }, g, t.title);
        if (t.sub) sv("tspan", { class: "ts", dx: 6 }, tx, t.sub.slice(0, 2).join(" ").replace(/,$/, ""));
      } else {
        if (t.key) sv("rect", { x: 0, y: t.top + 2, width: 8, height: 8, rx: 2, style: `fill:${t.key}` }, g);
        sv("text", { x: t.key ? 13 : 0, y: t.top + 10, class: "t" }, g, t.title);
        (t.sub || []).forEach((s, k) => sv("text", { x: 0, y: t.top + 26 + k * 14, class: "ts" }, g, s));
      }
    }
    t.draw(g, ctx, t);
  }

  const ax = sv("g", null, svg);
  sv("line", { x1: gut, x2: gut + pw, y1: last + 4.5, y2: last + 4.5, class: "g-axis" }, ax);
  // Commits are evenly spaced, so dates are not: label months over a long view, days over a short one.
  const months = (T[I1] - T[I0]) / 864e5 > 60, multi = D.commits[I0].date.slice(0, 4) !== D.commits[I1].date.slice(0, 4);
  const gap = months ? 36 : 58, ticks = [];
  let prev = "";
  for (let i = I0; i <= I1; i++) {
    const d = D.commits[i].date, key = months ? d.slice(0, 7) : d.slice(0, 10);
    if (key === prev) continue;
    prev = key;
    const x = X.px(i) - X.bw(i) / 2;
    if (x > gut + pw - 30) break;
    // a crowded label gives way to the next, so a short first month does not hide a whole one
    if (ticks.length && x - ticks[ticks.length - 1].x < gap) { if (ticks.length === 1) ticks.pop(); else continue; }
    ticks.push({ x, d });
  }
  let lastYr = "";
  for (const { x, d } of ticks) {
    sv("line", { x1: x + 0.5, x2: x + 0.5, y1: last + 4, y2: last + 9, class: "g-axis" }, ax);
    const yr = d.slice(0, 4), label = months ? MONTHS[+d.slice(5, 7) - 1] : fday(d);
    sv("text", { x: x + 3, y: last + 19 }, ax, multi && yr !== lastYr ? `${label} ${yr}` : label);
    lastYr = yr;
  }

  // A and B are handles: drag one, or focus it and use the arrow keys, to set the commits every number compares.
  const mk = sv("g", null, svg);
  const flag = (i, which, dx) => {
    if (i < I0 || i > I1) return;
    const x = Math.round(X.px(i)) + 0.5, g = sv("g", { class: "handle", tabindex: 0, role: "slider", "data-flag": which,
      "aria-label": `Commit ${which.toUpperCase()}`, "aria-valuemin": 0, "aria-valuemax": N - 1, "aria-valuenow": i,
      "aria-valuetext": `#${i} ${D.commits[i].short}, ${fday(D.commits[i].date)}` }, mk);
    for (const t of tracks) for (const [y1, y2] of t.spans ? t.spans(narrow) : [[t.top - 3, t.bottom + 3]]) sv("line", { x1: x, x2: x, y1, y2, class: "g-" + which }, g);
    sv("line", { x1: x, x2: x, y1: last + 3, y2: last + 9, class: "g-" + which }, g);
    sv("rect", { x: x - 7 + dx, y: 0, width: 14, height: 13, rx: 2, class: "f-" + which }, g);
    sv("rect", { x: x - 10 + dx, y: -2, width: 20, height: 17, class: "grip" }, g);
    sv("text", { x: x + dx, y: 10, "text-anchor": "middle", class: "flagtx" }, g, which.toUpperCase());
    const set = (j) => which === "a" ? setA(Math.min(j, B)) : setB(Math.max(j, A));
    g.addEventListener("keydown", (ev) => {
      const step = { ArrowLeft: -1, ArrowRight: 1, PageDown: -10, PageUp: 10 }[ev.key];
      if (!step) return;
      ev.preventDefault(); ev.stopPropagation();
      refocus = [host, which]; set(i + step);
    });
    g.addEventListener("pointerdown", (ev) => {
      ev.stopPropagation(); g.setPointerCapture(ev.pointerId);
      const r = svg.getBoundingClientRect();
      let j = i;
      g.onpointermove = (e) => { j = X.nearest(e.clientX - r.left); g.setAttribute("transform", `translate(${X.px(j) - X.px(i)} 0)`); showTip(e, tipHead(j).slice(0, 3)); };
      g.onpointerup = () => { g.onpointermove = g.onpointerup = null; hideTip(); refocus = [host, which]; set(j); };
    });
  };
  const close = Math.abs(X.px(A) - X.px(B)) < 16;
  flag(A, "a", close ? -8 : 0);
  flag(B, "b", close ? 8 : 0);
  const hair = sv("line", { y1: first - 4, y2: last + 4, class: "g-hair", visibility: "hidden" }, svg);
  const hit = sv("rect", { x: gut, y: first - 4, width: pw, height: last - first + 8, class: "hit" }, svg);

  const locate = (ev) => {
    const r = svg.getBoundingClientRect(), x = ev.clientX - r.left, yy = ev.clientY - r.top;
    const t = tracks.find((t) => yy >= t.top - 3 && yy <= t.bottom + 3);
    return { i: X.nearest(x), t, extra: t && t.hit ? t.hit(yy) : null };
  };
  // A click picks a commit; a drag across commits zooms to them; a double click zooms back out, and unpicks.
  const band = sv("rect", { y: first - 4, height: last - first + 8, class: "zoomband", visibility: "hidden" }, svg);
  let drag = null;
  hit.addEventListener("pointerdown", (ev) => { drag = { x: ev.clientX, i: locate(ev).i }; hit.setPointerCapture(ev.pointerId); });
  hit.addEventListener("pointermove", (ev) => {
    const L = locate(ev), x = Math.round(X.px(L.i)) + 0.5;
    hair.setAttribute("x1", x); hair.setAttribute("x2", x); hair.setAttribute("visibility", "visible");
    if (drag && Math.abs(ev.clientX - drag.x) > 6) {
      const a = X.px(Math.min(drag.i, L.i)) - X.bw() / 2, b = X.px(Math.max(drag.i, L.i)) + X.bw() / 2;
      band.setAttribute("x", a); band.setAttribute("width", b - a); band.setAttribute("visibility", "visible");
      hideTip();
    } else showTip(ev, o.tip(L.i, L.extra));
  });
  hit.addEventListener("pointerleave", () => { hair.setAttribute("visibility", "hidden"); hideTip(); });
  hit.addEventListener("pointerup", (ev) => {
    const L = locate(ev), d = drag;
    drag = null; band.setAttribute("visibility", "hidden"); hideTip();
    if (!d) return;
    const i0 = Math.min(d.i, L.i), i1 = Math.max(d.i, L.i);
    if (Math.abs(ev.clientX - d.x) > 6 && i1 - i0 >= 2) { S.zoom = `${D.commits[i0].short}~${D.commits[i1].short}`; render(); }
    else if (S.zoom !== "all" && ev.timeStamp - clicked.t < 400 && Math.abs(ev.clientX - clicked.x) < 6) { Object.assign(S, clicked.was, { zoom: "all" }); render(); }
    else { clicked = { t: ev.timeStamp, x: ev.clientX, was: { a: S.a, b: S.b, scene: S.scene } }; o.pick(L.i, L.extra); }
  });
  host.replaceChildren(svg);
  if (refocus && refocus[0] === host) { const f = svg.querySelector(`[data-flag="${refocus[1]}"]`); if (f) f.focus({ preventScroll: true }); }
}
let refocus = null, clicked = { t: -Infinity };

function yAxis(g, c, ticks, yf, fmt) {
  for (const v of ticks) {
    const y = Math.round(yf(v)) + 0.5;
    sv("line", { x1: c.gut, x2: c.right, y1: y, y2: y, class: "g-grid" }, g);
    sv("text", { x: c.gut - 6, y: y + 3.5, "text-anchor": "end" }, g, fmt(v));
  }
}
function diamond(g, x, y, r, cls) {
  return sv("path", { d: `M${x} ${y - r}L${x + r} ${y}L${x} ${y + r}L${x - r} ${y}Z`, class: cls || "f-ink" }, g);
}
function chartKeys(host) {
  if (host.dataset.keys) return;
  host.dataset.keys = "1";
  host.addEventListener("keydown", (ev) => {
    const k = ev.key;
    if (k === "ArrowLeft") setB(B - 1); else if (k === "ArrowRight") setB(B + 1);
    else if (k === "Home") setB(I0); else if (k === "End") setB(I1);
    else if (k === "ArrowUp" || k === "ArrowDown") {
      const j = order.indexOf(S.scene) + (k === "ArrowUp" ? -1 : 1);
      if (j < 0 || j >= order.length) return ev.preventDefault();
      setScene(order[j]);
    } else return;
    ev.preventDefault();
  });
}

// What changed in the simulation at commit i, per scene: the counters that moved, parent → this commit.
function workTip(i) {
  const out = tipHead(i), names = { iters: "iterations", ncon: "contacts", nefc: "rows" };
  if (!events[i].phys.length) return out.concat(tipRow("simulation", "unchanged"));
  for (const n of events[i].phys) {  // one small table per scene, headed by its name
    const s = SER[n], moved = ["iters", "ncon", "nefc"].filter((k) => s[k][i - 1] != null && s[k][i] != null && Math.abs(s[k][i - 1] - s[k][i]) > D.rules.phys_tol * Math.max(Math.abs(s[k][i]), 1e-9));
    out.push(tipTable([h("span", { class: "m" }, nm(n)), "parent", "this"], moved.map((k) => [names[k], null, fnum(s[k][i - 1]), fnum(s[k][i])])));
  }
  return out;
}
function drawTimeline() {
  const host = $("c-timeline"), narrow = host.clientWidth < 640;
  const ctxNames = workloads;
  const sel = S.scene;
  let selBase = A;
  while (sel && selBase < N - 1 && SER[sel].us[selBase] == null) selBase++;
  const selCum = (i) => !sel || i < selBase || FL[sel][i] == null || FL[sel][selBase] == null ? null : FL[sel][selBase] - FL[sel][i];

  let lo = 0, hi = 0;
  const see = (v) => { if (v != null) { if (v < lo) lo = v; if (v > hi) hi = v; } };
  for (let i = I0; i <= I1; i++) {
    const mc = meanCum(i);
    if (mc != null) { see(mc - meanBand(i)); see(mc + meanBand(i)); }
    see(selCum(i));
  }
  const span = Math.max(hi - lo, 0.012), mid = (hi + lo) / 2;
  lo = mid - span * 0.56; hi = mid + span * 0.56;
  const marks = notable.filter((i) => i >= I0 && i <= I1 && i > 0)
    .sort((a, b) => Math.abs(meanStep(b)) - Math.abs(meanStep(a))).slice(0, 12).sort((a, b) => a - b);
  const named = new Set([...marks].sort((a, b) => Math.abs(meanStep(b)) - Math.abs(meanStep(a))).slice(0, narrow ? 2 : 3));

  const cum = {
    title: `${GLABEL[S.mean][1]} mean`, sub: null, h: narrow ? 230 : 300,
    draw(g, c, t) {
      // Labels sit in up to three rows above the plot, each with a leader down to its dot. A row is taken only if
      // the label overlaps nothing in it, its leader crosses no label below, and no leader from above crosses it.
      const placed = [], fits = (a, b) => a.x1 + 8 < b.x0 || b.x1 + 8 < a.x0, inside = (x, q) => x > q.x0 - 4 && x < q.x1 + 4;
      for (const i of [...named].sort((a, b) => Math.abs(meanStep(b)) - Math.abs(meanStep(a)))) {  // biggest first
        const cmt = D.commits[i], l1 = cut(cmt.subject, narrow ? 24 : 34), l2 = `${cmt.short}  ${fp(meanStep(i))}`;
        const w = Math.max(l1.length * 5.7, l2.length * 6.4) + 10, px = c.X.px(i), flip = px + w > c.right;
        const q = { i, l1, l2, flip, px, x0: flip ? px - w : px, x1: flip ? px : px + w };
        for (let r = 0; r < 3; r++) {
          const ok = placed.every((p) => p.r === r ? fits(p, q) : p.r > r ? !inside(q.px, p) : !inside(p.px, q));
          if (ok) { q.r = r; placed.push(q); break; }
        }
      }
      const nrows = placed.length ? Math.max(...placed.map((p) => p.r)) + 1 : 0;
      const head = nrows * 30 + (nrows ? 6 : 0);
      const y = (v) => t.top + head + (hi - v) / (hi - lo) * (t.h - head);
      const my = (i) => { const v = meanCum(i); return v == null ? null : y(v); };
      const clip = sv("clipPath", { id: "tl-clip" }, g);
      sv("rect", { x: c.gut, y: t.top + head, width: c.pw, height: t.h - head }, clip);
      const rt = ratioTicks(lo, hi, narrow ? 3 : 5);
      yAxis(g, c, rt.ticks.map(Math.log), y, (l) => rt.fmt(Math.exp(l)));
      const y1 = Math.round(y(0)) + 0.5;
      sv("line", { x1: c.gut, x2: c.right, y1, y2: y1, class: "g-one" }, g);
      for (const n of ctxNames) if (n !== sel) sv("path", { d: linePath(I0, I1, c.X.px, (i) => FL[n][i] == null || FL[n][A] == null ? null : y(FL[n][A] - FL[n][i])), class: "g-ctx", "clip-path": "url(#tl-clip)" }, g);
      sv("path", { d: bandPath(I0, I1, c.X.px, (i) => meanCum(i) == null ? null : y(meanCum(i) - meanBand(i)), (i) => meanCum(i) == null ? null : y(meanCum(i) + meanBand(i))), class: "g-band" }, g);
      sv("path", { d: linePath(I0, I1, c.X.px, (i) => { const v = rawCum(i); return v == null ? null : y(v); }), class: "g-raw", "clip-path": "url(#tl-clip)" }, g);
      sv("path", { d: linePath(I0, I1, c.X.px, (i) => { const v = selCum(i); return v == null ? null : y(v); }), class: "g-sel" }, g);
      sv("path", { d: stepPath(I0, I1, c.X, my), class: "g-mean" }, g);
      if (I1 === I0 && my(I0) != null) sv("circle", { cx: c.X.px(I0), cy: my(I0), r: 4, class: "g-dot f-ink" }, g);
      for (const p of placed) {
        const px = c.X.px(p.i), ty = t.top + p.r * 30;
        const tx = px + (p.flip ? -5 : 5), anchor = p.flip ? "end" : "start";
        sv("line", { x1: px, x2: px, y1: ty + 2, y2: y(meanCum(p.i)) - 5, class: "g-leader" }, g);
        sv("text", { x: tx, y: ty + 11, "text-anchor": anchor, class: "note" }, g, p.l1);
        sv("text", { x: tx, y: ty + 23, "text-anchor": anchor, class: "halo" }, g, p.l2);
        const f = events[p.i].mean || (events[p.i].fast.length > events[p.i].slow.length ? 1 : events[p.i].slow.length > events[p.i].fast.length ? -1 : 0);
        sv("circle", { cx: px, cy: y(meanCum(p.i)), r: 4, class: "g-dot " + (f > 0 ? "f-fast" : f < 0 ? "f-slow" : "f-neutral") }, g);
      }
      for (const i of marks) if (!placed.some((p) => p.i === i) && my(i) != null) {
        const f = events[i].mean || (events[i].fast.length > events[i].slow.length ? 1 : events[i].slow.length > events[i].fast.length ? -1 : 0);
        sv("circle", { cx: c.X.px(i), cy: my(i), r: 3, class: "g-dot " + (f > 0 ? "f-fast" : f < 0 ? "f-slow" : "f-neutral") }, g);
      }
      if (B >= I0 && B <= I1 && my(B) != null) {
        const bx = c.X.px(B), by = my(B);
        sv("circle", { cx: bx, cy: by, r: 4.5, class: "g-dot f-b" }, g);
        const end = bx > c.right - 70;
        sv("text", { x: bx + (end ? -8 : 8), y: clamp(by - 8, t.top + head + 10, t.bottom - 4), "text-anchor": end ? "end" : "start", class: "val" }, g, fx(meanCum(B)));
      }
    },
  };

  const k = D.rules.sigma_k, nb = k * gnoise(S.mean);
  let m = nb * 1.3;
  for (let i = Math.max(1, I0); i <= I1; i++) m = Math.max(m, Math.abs(meanStep(i) || 0) * 1.12);
  const bars = {
    title: "Change per commit", sub: null, h: 62,
    draw(g, c, t) {
      const y = (v) => t.top + (m - v) / (2 * m) * t.h;
      sv("rect", { x: c.gut, y: y(nb), width: c.pw, height: y(-nb) - y(nb), class: "g-noise" }, g);
      let p = Math.log(1 + niceStep((Math.exp(m) - 1) * 0.6));
      if (m > 0.6) p = Math.log([1.5, 2, 3, 5, 10, 20, 50, 100].filter((f) => Math.log(f) <= 0.8 * m).pop() || 1.5);
      const tk = p < 0.85 * m ? [-p, 0, p] : [0];
      for (const v of tk) sv("text", { x: c.gut - 6, y: y(v) + 3.5, "text-anchor": "end" }, g, v === 0 ? "0" : Math.abs(v) > 0.6 ? fx(v) : fp(v, Math.abs(Math.exp(v) - 1) < 0.01 ? 1 : 0));
      const y0 = Math.round(y(0)) + 0.5;
      sv("line", { x1: c.gut, x2: c.right, y1: y0, y2: y0, class: "g-one" }, g);
      for (let i = Math.max(1, I0); i <= I1; i++) {
        const d = meanStep(i), e = events[i];
        if (d == null || Math.abs(d) < 1e-6) continue;
        const bw = clamp(c.X.bw(i) - (c.X.bw(i) > 4 ? 2 : 0), 1, 24), x = c.X.px(i) - bw / 2;
        const yy = y(d), hh = Math.max(1, Math.abs(yy - y(0)));
        sv("rect", { x, y: d > 0 ? y(0) - hh : y(0), width: bw, height: hh, rx: Math.min(2, bw / 2), class: e.mean > 0 ? "f-fast" : e.mean < 0 ? "f-slow" : "f-neutral", opacity: e.mean || GF[S.mean].lay[i] ? 1 : 0.45 }, g);
      }
    },
    gap: 8,
  };
  // Commits where a scene's iterations, contacts or constraint rows changed: the work, not only its speed.
  const work = {
    title: "Simulation changed", sub: null, h: 14, gap: 14,
    hit: () => "◆",
    draw(g, c, t) {
      for (let i = Math.max(1, I0); i <= I1; i++) if (events[i].phys.length) diamond(g, c.X.px(i), t.top + 8, 3.5);
    },
  };

  let cl = 0.03;
  for (const n of order) for (let i = Math.max(1, I0); i <= I1; i++) if (SER[n].flag[i]) cl = Math.max(cl, Math.abs(chOf(n, i).delta));
  cl = [0.03, 0.05, 0.1, 0.2].find((v) => v >= cl - 1e-9) || 0.2;
  const rowH = narrow ? 27 : 17, cellH = narrow ? 12 : 15, hdrH = 20;
  const rows = [];
  let ry = 0;
  for (const { key, label, names } of GROUPS) {
    if (!names.length || key === "probe") continue;
    rows.push({ hdr: label, y: ry }); ry += hdrH;
    for (const n of names) if (!ended(n, I0)) { rows.push({ name: n, y: ry }); ry += rowH; }
    ry += 6;
  }
  const heat = {
    h: ry - 6,
    spans(nar) { return nar ? rows.filter((r) => r.name).map((r) => [this.top + r.y + rowH - cellH - 2, this.top + r.y + rowH]) : [[this.top + hdrH - 3, this.bottom + 3]]; },
    hit(yy) { const r = rows.find((r) => r.name && yy >= this.top + r.y && yy < this.top + r.y + rowH); return r ? r.name : null; },
    draw(g, c, t) {
      for (const r of rows) {
        const y = t.top + r.y;
        if (r.hdr) { sv("text", { x: 0, y: y + 13, class: "t" }, g, r.hdr); continue; }
        const on = r.name === sel, cy = y + rowH - cellH - 1;
        const lab = sv("text", narrow ? { x: 0, y: y + 10, class: "row" + (on ? " on" : "") } : { x: c.gut - 9, y: cy + 11, "text-anchor": "end", class: "row" + (on ? " on" : "") }, g, nm(r.name));
        lab.addEventListener("click", () => setScene(r.name));
        if (on) sv("rect", { x: c.gut - 5, y: cy, width: 3, height: cellH, class: "g-rowsel" }, g);
        sv("rect", { x: c.gut, y: cy, width: c.pw, height: cellH, class: "g-noise", opacity: 0.45 }, g);
        const s = SER[r.name];
        for (let i = Math.max(1, I0); i <= I1; i++) {
          const ch = chOf(r.name, i);
          if (!ch || !(s.flag[i] || ch.clear)) continue;
          const d = ch.delta, mag = Math.abs(d) / cl, f = s.flag[i];
          const band = c.X.bw(i), w = clamp(band - (band >= 5 ? 1 : 0), 1, 40);
          const fill = NEUTRAL.has(ch.class) ? "var(--muted)" : mix(d > 0 ? "fast" : "slow", f ? 0.35 + 0.65 * mag : 0.25 + mag);
          sv("rect", { x: c.X.px(i) - w / 2, y: cy, width: w, height: cellH, style: `fill:${fill}` }, g);
        }
        if (on && B >= I0 && B <= I1 && B > 0) {
          const w = clamp(c.X.bw(B), 3, 40);
          sv("rect", { x: c.X.px(B) - w / 2, y: cy - 0.5, width: w, height: cellH + 1, class: "g-cellsel" }, g);
        }
      }
    },
  };

  stack(host, [cum, bars, work, heat], {
    label: `Speedup of each commit over baseline ${D.commits[A].short}, change per commit, and change per commit and scene.`,
    pick(i, scene) { if (scene && scene !== "◆") S.scene = scene; setB(i); },
    tip(i, scene) {
      if (scene === "◆") return workTip(i);
      const e = events[i], d = meanStep(i), out = tipHead(i), mname = GLABEL[S.mean][1];
      const clsOf = e.mean ? "code" : GF[S.mean].lay[i] ? "layout" : null;
      if (meanCum(i) == null) out.push(tipRow(`${mname} mean`, "not loaded"));
      else out.push(tipRow(`${mname} mean vs ${baseOf(MEAN) === A ? "A" : D.commits[baseOf(MEAN)].short}`, `${fx(meanCum(i))} ${fpm(meanBand(i))}`));
      if (d != null) out.push(tipRow("this commit", Math.abs(d) > nb || e.mean ? chg(d, e.mean, clsOf) : "–"));
      if (scene && step(scene, i) != null) {
        const s = SER[scene], ch = chOf(scene, i);
        out.push(h("hr"), tipRow(nm(scene), ch && ch.clear ? chg(ch.delta, s.flag[i], ch.class) : "–", null, null, true),
          tipRow("build vs parent", fp(step(scene, i), 1)));
      } else if (e.fast.length + e.slow.length + e.lay.length) {
        out.push(h("hr"));
        for (const n of [...e.fast, ...e.slow, ...e.lay].slice(0, 8)) out.push(tipRow(nm(n), chg(chOf(n, i).delta, SER[n].flag[i], chOf(n, i).class), null, null, true));
      }
      if (e.phys.length) out.push(tipRow("simulation", "changed"));
      if (D.commits[i].engine_same) out.push(tipRow("engine code", "identical"));
      return out;
    },
  });
  chartKeys(host);
}

// A scene's change at one commit: how much, and what the engine hash and fingerprint say about it.
function chipTip(n, ch, f) {
  const same = ["layout", "model", "unverified"].includes(ch.class);
  return [tipTitle(nm(n)), h("hr"),
    tipRow("speed", chg(ch.delta, f, ch.class)),
    tipRow("engine code", same ? "identical" : "changed"),
    ch.class === "model" ? tipRow("model", "changed") : null,
    tipRow("results", ch.class === "unverified" ? "not fingerprinted" : ch.bitexact || ch.class === "layout" ? "bit-identical" : "changed"),
    ch.clear ? null : tipRow("beyond noise", "no")].filter(Boolean);
}
function sceneChip(n, i) {
  const f = SER[n].flag[i], ch = chOf(n, i);
  return h("button", { class: "chip " + (f > 0 ? "cf" : f < 0 ? "cs" : "cn"), onclick: (ev) => { ev.stopPropagation(); hideTip(); setScene(n); },
    onpointermove: (ev) => showTip(ev, chipTip(n, ch, f)), onpointerleave: hideTip },
    nm(n), h("b", null, fp(ch.delta)), ch.class !== "code" ? h("span", { class: "cl" }, CLS[ch.class]) : null);
}

function drawSummary() {
  // Each group's speedup from A to B as one number; its uncertainty and per-scene spread on hover.
  // The group the timeline shows is underlined; clicking another shows it instead.
  const cb = D.commits[B];
  const card = (grp, c) => {
    if (!c || c.none) return [tipTitle(grp.short), h("hr"), tipRow("speedup", "not measured at B")];
    const per = grp.names.map((s) => { let a = A; while (a < B && FL[s][a] == null) a++; return { s, l: FL[s][a] != null && flAt(s, B) != null ? FL[s][a] - flAt(s, B) : null }; }).filter((x) => x.l != null).sort((x, y) => y.l - x.l);
    // Only what the big number hides: its interval, the scenes it covers if not all (the rest have no data at its
    // start), and its spread over the scenes (two columns, best first).
    const half = Math.ceil(per.length / 2), listed = grp.names.filter((n) => !gone(n)).length;
    return [
      h("div", { class: "tt split" }, h("span", null, grp.short), h("span", { class: "q" }, `${fpm(c.ci)} · 95%${c.n < listed ? ` · ${c.n} of ${listed} scenes` : ""}${c.ended ? ` · ${c.ended} ended` : ""}`)), h("hr"),
      h("div", { class: "cols" }, per.map((x, k) => h("div", { class: "tr nk", style: `grid-column:${k < half ? 1 : 2};grid-row:${(k % half) + 1}` },
        h("span", { class: "m" }, nm(x.s)), h("b", null, fx(x.l))))),
    ];
  };
  // The group's fitted speedup from A to B, as a bare step line ending at B.
  const spark = (grp) => {
    const m = D.means[grp.key], W = 220, H = 48, pad = 4;
    const svg = sv("svg", { class: "spark", viewBox: `0 0 ${W} ${H}`, width: W, height: H, "aria-hidden": "true" });
    if (!m || m.first == null) return h("span", { class: "sparkbox" }, svg);
    const base = baseOf(m), v = [];
    const s0 = Math.min(A, B), s1 = Math.max(A, B);
    for (let i = s0; i <= s1; i++) { const g = gfit(grp.key, base, i); v.push(g ? g.l : null); }
    const ok = v.filter((x) => x != null);
    if (ok.length < 2) return h("span", { class: "sparkbox" }, svg);
    const lo = Math.min(0, ...ok), hi = Math.max(...ok, lo + 1e-6);
    const x = (k) => pad + k / (v.length - 1) * (W - 2 * pad), y = (l) => H - pad - (l - lo) / (hi - lo) * (H - 2 * pad);
    let d = "", pen = false, py = 0;
    v.forEach((l, k) => { if (l == null) { pen = false; return; } d += pen ? `H${x(k).toFixed(1)}V${y(l).toFixed(1)}` : `M${x(k).toFixed(1)} ${y(l).toFixed(1)}`; pen = true; py = y(l); });
    sv("path", { d, class: "spark-line" }, svg);
    const kb = B - s0;
    if (kb >= 0 && kb < v.length && v[kb] != null) sv("circle", { cx: x(kb), cy: y(v[kb]), r: 3, class: "spark-dot" }, svg);
    return h("span", { class: "sparkbox" }, svg);
  };
  const stat = (grp) => {
    const c = chain(grp.key, B), probe = grp.key === "probe", on = S.mean === grp.key;
    const body = [h("span", { class: "fig" }, h("span", { class: "num" }, c && !c.none ? fx(c.l) : "–"), h("span", { class: "name" }, grp.short),
      c && !c.none ? h("span", { class: "span" }, fspan(D.commits[c.a].date, cb.date).join(" → ")) : null), spark(grp)];
    // The card appears after a short rest on the number, not the instant the pointer crosses it.
    const at = (ev) => ev.clientX != null ? { clientX: ev.clientX, clientY: ev.clientY } : { clientX: ev.target.getBoundingClientRect().right, clientY: ev.target.getBoundingClientRect().bottom };
    const tipOn = (ev) => {
      const p = at(ev);
      if (tip.el.style.display === "block") return showTip(p, card(grp, c));
      clearTimeout(tip.wait);
      tip.wait = setTimeout(() => showTip(p, card(grp, c)), 400);
    };
    const tipOff = () => { clearTimeout(tip.wait); hideTip(); };
    const attrs = { onpointermove: tipOn, onpointerleave: tipOff, onfocus: tipOn, onblur: tipOff, "aria-label": `${grp.short}: ${c && !c.none ? fx(c.l) : "not measured"}` };
    return probe
      ? h("div", { class: "stat", tabindex: "0", ...attrs }, body)
      : h("button", { class: "stat" + (on ? " on" : ""), type: "button", "aria-pressed": String(on), onclick: () => { S.mean = grp.key; render(); }, ...attrs }, body);
  };
  put($("summary"), h("div", { class: "stats" }, GROUPS.filter((g) => g.key !== "probe").map(stat)));
}

// Stage times at a commit, as fitted levels: each stage averaged over the commit's fitted segment, scaled so the
// stages sum to the fitted time per step. Single builds are too noisy to compare stage by stage.
function stagesAt(n, i) {
  const s = SER[n], seg = s.fit.find((f) => i >= f.from && i <= f.to);
  if (!seg) return null;
  const avg = {};
  let tot = 0;
  for (const st of D.stages) {
    let sum = 0, k = 0;
    for (let j = seg.from; j <= seg.to; j++) { const v = s.stages[st.key][j]; if (v > 0) { sum += v; k++; } }
    avg[st.key] = k ? sum / k : 0; tot += avg[st.key];
  }
  if (!(tot > 0)) return null;
  for (const st of D.stages) avg[st.key] *= seg.us / tot;
  return avg;
}
const dark = () => document.documentElement.dataset.theme === "dark" || (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
let MEDIA = {}, MACHINES = [];
const OPTION = { humanoid: "default", humanoid_elliptic: "elliptic", humanoid_pgs: "PGS", humanoid_cg: "CG", humanoid_implicitfast: "implicitfast", humanoid_rk4: "RK4", humanoid100: "1 thread", humanoid100_threads: "thread pool" };
function thumb(n) {
  if (MEDIA[n] !== n) return h("span", { class: "thumb none" });
  const t = dark() ? "dark" : "light";
  return h("video", { class: "thumb", poster: `media/${n}.${t}.jpg`, "data-src": `media/${n}.${t}.mp4`, muted: true, loop: true, playsinline: true, preload: "none", "aria-hidden": "true" });
}
const play = (row, on) => {
  const v = row.querySelector("video.thumb");
  if (!v) return;
  if (on) { if (!v.src) v.src = v.dataset.src; v.muted = true; v.play().catch(() => {}); } else { v.pause(); v.currentTime = 0; }
};
function bars(n, a) {
  const sa = stagesAt(n, a), sb = stagesAt(n, B), W = 300, H = 22;
  const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", class: "bars", "aria-hidden": "true" });
  if (!sa || !sb) return svg;
  const ta = D.stages.reduce((t, st) => t + sa[st.key], 0);
  [[sa, 2], [sb, 12]].forEach(([v, y]) => {
    let x = 0;
    for (const st of D.stages) {
      const w = v[st.key] / ta * W;
      if (w > 0.3) sv("rect", { x, y, width: Math.max(0, w - 0.6), height: 8, style: `fill:var(--st-${st.key})` }, svg);
      x += w;
    }
  });
  return svg;
}
function barTip(n, a) {
  const sa = stagesAt(n, a), sb = stagesAt(n, B);
  const out = [tipTitle(nm(n)), tipMeta("µs per step"), h("hr")];
  if (!sa || !sb) return out;
  return out.concat(tipTable(["", "A", "B", ""], D.stages.map((st) => [SHORT[st.key] || st.label, `var(--st-${st.key})`,
    fus(sa[st.key]), fus(sb[st.key]), fp(Math.log(sa[st.key] / sb[st.key]), 0)])));
}
function endTip(n) {
  const sc = sceneBy[n], c = D.commits[UNTIL[n]];
  return [tipTitle(nm(n)), tipMeta(sc.ended), h("hr"),
    tipRow("ended at", `${c.short} · ${c.date.slice(0, 10)}`),
    sc.replaced_by ? tipRow("replaced by", nm(sc.replaced_by)) : null];
}
function drawScenes() {
  const k = D.rules.sigma_k;
  const rowOf = (n) => {
    const s = SER[n];
    let a = A;
    while (a < B && s.us[a] == null) a++;
    const l = FL[n][a] != null && flAt(n, B) != null ? FL[n][a] - flAt(n, B) : null;
    return { n, s, a, l, nz: k * sceneBy[n].null_sigma * SQ2 };
  };
  const names = { iters: "iterations", ncon: "contacts", nefc: "constraint rows" };
  const body = [];
  const base = (n) => MEDIA[n] && SER[MEDIA[n]] ? MEDIA[n] : n;
  for (const g of GROUPS) {
    if (g.key === "probe") continue;
    const rows = g.names.filter((n) => !gone(n)).map(rowOf).sort((x, y) => (y.l == null ? -9 : y.l) - (x.l == null ? -9 : x.l));
    const gm = g.key === "probe" ? null : chain(g.key, B);
    body.push(h("tr", { class: "grp" }, h("th", { scope: "rowgroup", colspan: 2 }, g.short, h("span", { class: "n" }, String(rows.length))),
      h("td", { class: "b" }), h("td", { class: "num" }, gm && !gm.none ? fx(gm.l) : ""), h("td")));
    for (const r of rows) {
      const on = !!S.scene && base(S.scene) === r.n, sig = r.l != null && Math.abs(r.l) > r.nz;
      const sim = ["iters", "ncon", "nefc"].filter((key) => { const x = r.s[key][r.a], y = r.s[key][B]; return x != null && y != null && Math.abs(x - y) > D.rules.phys_tol * Math.max(Math.abs(x), Math.abs(y), 1e-9); });
      const tr = h("tr", { class: "pick" + (on ? " on" : ""), onclick: () => { setScene(on ? "" : r.n); }, onpointerenter: (ev) => play(ev.currentTarget, true), onpointerleave: (ev) => play(ev.currentTarget, false) },
        h("td", { class: "tcell" }, thumb(r.n)),
        h("th", { scope: "row" }, h("button", { class: "scn", "aria-expanded": String(on), title: sceneBy[r.n].covers }, nm(r.n))),
        h("td", { class: "num b" }, ended(r.n, B) ? null : [fus(FL[r.n][B] == null ? null : Math.exp(FL[r.n][B])), h("span", { class: "unit" }, " µs")]),
        h("td", { class: "num" }, h("span", { class: "strong " + (sig ? (r.l > 0 ? "fast" : "slow") : "") }, fx(r.l)),
          sim.length ? h("span", { class: "sim", onpointermove: (ev) => showTip(ev, [tipTitle("Simulation changed"), tipMeta(nm(r.n)), h("hr"),
            tipTable(["", "A", "B"], sim.map((key) => [names[key], null, fnum(r.s[key][r.a]), fnum(r.s[key][B])]))]), onpointerleave: hideTip }, " ◆") : null),
        ended(r.n, B) ? h("td", { class: "bcell muted", onpointermove: (ev) => showTip(ev, endTip(r.n)), onpointerleave: hideTip }, `ended at ${sceneBy[r.n].until.slice(0, 9)}`)
          : h("td", { class: "bcell", onpointermove: (ev) => showTip(ev, barTip(r.n, r.a)), onpointerleave: hideTip }, bars(r.n, r.a)));
      body.push(tr);
      if (on) body.push(h("tr", { class: "open" }, h("td", { colspan: 5, id: "detail-cell" })));
    }
  }
  $("sec-scenes").append($("scene-detail"));  // out of the old table before it is replaced
  const swatches = () => D.stages.map((st) => h("span", null, h("i", { style: `background:var(--st-${st.key})` }), SHORT[st.key] || st.label));
  put($("stage-key"), swatches());  // on phones, where the table has no room for it
  put($("scenes"), h("caption", { class: "sr" }, `Time per step at B and speedup from ${D.commits[A].short} to ${D.commits[B].short}, by scene, with time per stage at A (upper bar) and B (lower bar)`),
    h("thead", null, h("tr", null, h("th", { scope: "col", colspan: 2 }, "Scene"), h("th", { scope: "col", class: "num b" }, "B"), h("th", { scope: "col", class: "num" }, "A → B"), h("th", { scope: "col", class: "bcell" }, h("span", { class: "stagekey" }, swatches())))),
    h("tbody", null, body));
  const cell = $("detail-cell"), det = $("scene-detail");
  if (cell) cell.append(det);
  det.hidden = !cell;
}

function drawScene() {
  if (!S.scene) return;
  const name = S.scene, sc = sceneBy[name], s = SER[name];
  const host = $("c-scene"), narrow = host.clientWidth < 640;
  let a = A;
  while (a < B && s.us[a] == null) a++;
  const at = (i) => FL[name][i] == null ? null : Math.exp(FL[name][i]);
  const l = at(a) != null && at(B) != null ? FL[name][a] - FL[name][B] : null;
  const clip = MEDIA[name], t = dark() ? "dark" : "light";
  const variants = Object.keys(MEDIA).filter((n) => MEDIA[n] === clip && n !== clip && SER[n]);
  const vl = (n) => { let j = A; while (j < B && SER[n].us[j] == null) j++; return FL[n][j] != null && FL[n][B] != null ? FL[n][j] - FL[n][B] : null; };
  put($("scene-meta"),
    clip ? h("video", { class: "hero", poster: `media/${clip}.${t}.jpg`, src: `media/${clip}.${t}.mp4`, muted: true, loop: true, autoplay: true, playsinline: true, "aria-label": `${clip}: the benchmark run` }) : null,
    h("div", { class: "facts" },
      h("div", { class: "big" }, fx(l)),
      h("div", { class: "ab mono" }, h("span", { class: "tag a" }, "A"), ` ${fus(at(a))}  `, h("span", { class: "tag b" }, "B"), ` ${fus(at(B))} µs`),
      variants.length ? h("div", { class: "segmented options", role: "group", "aria-label": "Engine option" },
        [clip, ...variants].map((n) => h("button", { "aria-pressed": String(n === name), onclick: () => setScene(n), title: sceneBy[n].covers },
          OPTION[n] || (n.startsWith(clip + "_") ? n.slice(clip.length + 1) : n), h("b", null, fx(vl(n)))))) : null,
      h("div", { class: "run mono", title: sc.covers }, `${sc.path.replace(/^mj:/, "mujoco/").replace(/^menagerie:/, "menagerie/")}${sc.args.length ? " " + sc.args.join(" ") : ""} · nv ${sc.nv} · ${sc.nstep.toLocaleString("en-US")} steps · σ ${fpm(sc.null_sigma)}`)));

  // One chart: each build's time per step, split into stages; the fitted level traces the top edge.
  let smax = 0;
  for (let i = I0; i <= I1; i++) if (s.us[i] != null) smax = Math.max(smax, s.us[i], at(i) || 0);
  smax *= 1.06;
  const chart = {
    title: "µs per step", sub: null, h: narrow ? 220 : 300,
    draw(g, c, t) {
      const y = (v) => t.top + (smax - v) / smax * t.h, tk = linTicks(0, smax, narrow ? 3 : 4);
      yAxis(g, c, tk.ticks, y, (v) => v >= 1000 ? Math.round(v).toLocaleString("en-US") : v.toFixed(tk.dec));
      const idx = []; for (let i = I0; i <= I1; i++) if (s.us[i] != null) idx.push(i);
      const base = idx.map(() => 0);
      for (const st of D.stages) {
        const v = s.stages[st.key], up = [], dn = [];
        idx.forEach((i, j) => {
          const b0 = base[j], b1 = b0 + (v[i] || 0); base[j] = b1;
          for (const x of [c.X.px(i) - c.X.bw(i) / 2, c.X.px(i) + c.X.bw(i) / 2]) { up.push(`${x.toFixed(1)} ${y(b1).toFixed(1)}`); dn.push(`${x.toFixed(1)} ${y(b0).toFixed(1)}`); }
        });
        if (up.length) sv("path", { d: "M" + up.join("L") + "L" + dn.reverse().join("L") + "Z", style: `fill:var(--st-${st.key})`, class: "g-stage" }, g);
      }
      sv("path", { d: stepPath(I0, I1, c.X, (i) => at(i) == null ? null : y(at(i))), class: "g-mean" }, g);
      for (let i = I0; i <= I1; i++) {
        const ch = chOf(name, i);
        if (ch && ch.clear) sv("circle", { cx: c.X.px(i), cy: y(at(i)), r: 4, class: "g-dot " + (s.flag[i] > 0 ? "f-fast" : s.flag[i] < 0 ? "f-slow" : "f-neutral") }, g);
        if (s.phys[i]) diamond(g, c.X.px(i), t.bottom + 8, 3.5);
      }
    },
  };
  stack(host, [chart], {
    label: `Scene ${name}: time per step of each build by stage, and its fitted level, per commit.`,
    pick(i) { setB(i); },
    tip(i) {
      const out = tipHead(i);
      if (s.us[i] == null) return out.concat(tipRow("µs per step", "not measured"));
      const ch = chOf(name, i);
      out.push(tipRow("µs per step", `${fus(at(i))}`), tipRow("vs A", at(a) != null ? fx(FL[name][a] - FL[name][i]) : "–"),
        tipRow("this commit", ch && ch.clear ? chg(ch.delta, s.flag[i], ch.class) : "–"), tipRow("this build", fus(s.us[i])));
      if (s.pairs && s.pairs[i] === 1) out.push(tipRow("pairs", "1"));
      out.push(h("hr"), tipTable(["", "µs", "vs A"], [...D.stages].reverse().map((st) => [SHORT[st.key] || st.label, `var(--st-${st.key})`,
        fus(s.stages[st.key][i]), fp(rel(s.stages[st.key], a, i), 0)])));
      out.push(h("hr"), tipRow("iterations", fnum(s.iters[i])), tipRow("contacts", fnum(s.ncon[i])), tipRow("constraint rows", fnum(s.nefc[i])));
      return out;
    },
  });
  chartKeys(host);
  if ($("scene-alt").open) drawSceneTable();
}
function drawSceneTable() {
  const s = SER[S.scene], rows = [];
  for (let i = I1; i >= I0; i--) {
    rows.push(h("tr", { class: i === B ? "on" : i === A ? "isa" : null },
      h("td", { class: "num muted" }, i), h("td", { class: "mono" }, D.commits[i].short),
      h("td", { class: "num" }, fus(s.us[i])), h("td", { class: "num muted" }, s.us[i] == null ? "" : `${fus(s.lo[i])}–${fus(s.hi[i])}`),
      h("td", { class: "num " + flagClass(s.flag[i]) }, fp(step(S.scene, i))), h("td", { class: "num" }, FL[S.scene][i] == null || FL[S.scene][A] == null ? "–" : fx(FL[S.scene][A] - FL[S.scene][i])),
      D.stages.map((st) => h("td", { class: "num" }, fus(s.stages[st.key][i]))),
      h("td", { class: "num" }, fnum(s.iters[i])), h("td", { class: "num" }, fnum(s.ncon[i])), h("td", { class: "num" }, fnum(s.nefc[i]))));
  }
  const th = (t, num) => h("th", { scope: "col", class: num ? "num" : null }, t);
  put($("scene-table"), 
    h("caption", { class: "sr" }, `Per-commit measurements for ${S.scene}`),
    h("thead", null, h("tr", null, th("#", 1), th("Commit"), th("µs/step", 1), th("Rep range", 1), th("vs parent", 1), th("Fitted vs A", 1), D.stages.map((st) => th(st.label.split(" ")[0] + " µs", 1)), th("Iterations", 1), th("Contacts", 1), th("Rows", 1))),
    h("tbody", null, rows));
}

// Changes: the commits between A and B that moved something beyond noise, newest first; a search covers every
// commit. With a scene open, only the commits that moved it.
function drawLedger() {
  const q = S.q.trim().toLowerCase(), lo = Math.min(A, B) + 1, hi = Math.max(A, B), sc = S.scene;
  const moved = (i) => sc ? !!(SER[sc].flag[i] || (chOf(sc, i) && chOf(sc, i).clear)) : !!(events[i].any || events[i].lay.length);
  const idx = [];
  for (let i = hi; i >= lo; i--) {
    const c = D.commits[i];
    if (q ? !(c.subject.toLowerCase().includes(q) || c.author.toLowerCase().includes(q) || c.sha.startsWith(q)) : !moved(i)) continue;
    idx.push(i);
  }
  const rows = idx.map((i) => {
    const c = D.commits[i], e = events[i], d = sc ? (chOf(sc, i) ? chOf(sc, i).delta : step(sc, i)) : meanStep(i);
    const f = sc ? SER[sc].flag[i] : e.mean;
    const chips = sc ? [] : [...e.fast, ...e.slow, ...e.lay].map((n) => sceneChip(n, i));
    return h("tr", { class: "pick" + (i === B ? " on" : ""), onclick: (ev) => { if (!ev.target.closest("a,button")) setB(i); } },
      h("td", null, h("a", { class: "sha", href: `${D.repo}/commit/${c.sha}`, target: "_blank", rel: "noopener", title: "Open on GitHub" }, c.short)),
      h("td", { class: "subj" }, c.subject, h("span", { class: "who" }, c.author)),
      h("td", { class: "r muted" }, fday(c.date)),
      h("td", { class: "num" }, h("span", { class: f ? "strong " + flagClass(f) : "muted" }, d == null || Math.abs(d) < 1e-6 ? "–" : fp(d, 1))),
      h("td", null, h("div", { class: "chips" }, chips, e.phys.length ? h("span", { class: "chip", title: `Iterations, contacts or constraint rows changed: ${e.phys.join(", ")}` }, "◆") : null)));
  });
  put($("ledger"), h("caption", { class: "sr" }, q ? "Commits matching the search" : `Commits from ${D.commits[lo - 1].short} to ${D.commits[hi].short} that moved ${sc || "a scene"} beyond noise`),
    h("thead", null, h("tr", null, h("th", { scope: "col" }, "Commit"), h("th", { scope: "col" }, "Subject"), h("th", { scope: "col", class: "r" }, "Date"),
      h("th", { scope: "col", class: "num" }, sc || `${GLABEL[S.mean][1]} mean`), h("th", { scope: "col" }, sc ? "" : "Scenes"))),
    h("tbody", null, rows.length ? rows : h("tr", null, h("td", { colspan: 5, class: "empty" }, q ? "No commits match." : "Nothing moved beyond noise."))));
  $("ledger-count").textContent = `${idx.length} of ${hi - lo + 1}`;
}

function seg(id, key, after) {
  const el = $(id);
  el.addEventListener("click", (ev) => { const b = ev.target.closest("button"); if (!b) return; S[key] = b.dataset.v; (after || render)(); });
  return () => el.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === S[key])));
}
const segSync = [];
function syncControls() {
  segSync.forEach((f) => f());
}
function wire() {
  segSync.push(seg("seg-zoom", "zoom"));
  $("q").addEventListener("input", (e) => { S.q = e.target.value; drawLedger(); });
  $("scene-alt").addEventListener("toggle", (e) => { if (e.target.open) drawSceneTable(); });
  addEventListener("hashchange", () => { readHash(); render(); });
  const retheme = () => { drawScenes(); drawScene(); };  // the clips and posters come in a light and a dark cut
  new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", retheme);
  let raf = 0, lastW = innerWidth;
  addEventListener("resize", () => { if (innerWidth === lastW) return; lastW = innerWidth; cancelAnimationFrame(raf); raf = requestAnimationFrame(() => { drawTimeline(); drawScene(); }); });
}
// The machine the numbers come from: its name in the bar, its hardware and method in a card. With more machines
// (machines.json), the name becomes a switch.
function machineCard() {
  const m = D.machine, gcc = ((m.toolchain || {}).gcc || "").match(/(\d+\.\d+)\.\d+\s*$/);
  return [
    tipTitle(m.name), tipMeta(m.arch), h("hr"),
    tipRow("cores", m.cpu), tipRow("OS", m.os), tipRow("compiler", gcc ? `gcc ${gcc[1]}` : "gcc"),
    tipRow("pinned", `${(m.cores || []).length} cores`), tipRow("pairs", `${D.reps} / commit`), tipRow("reference", D.reference),
  ];
}
function drawStatic() {
  const last = D.commits[N - 1], card = (ev) => { const r = ev.currentTarget.getBoundingClientRect(); showTip({ clientX: r.left, clientY: r.bottom + 4 }, machineCard()); };
  const name = (m, on) => h("button", { class: "link" + (on ? " on" : ""), type: "button", onclick: on ? null : () => loadMachine(m), onpointerenter: on ? card : null, onpointerleave: hideTip, onfocus: on ? card : null, onblur: hideTip }, MACHINES.length > 1 ? (m.arch === "x86-64" ? "x86" : "ARM") : m.name);
  put($("status"),
    MACHINES.length > 1 ? MACHINES.map((m, k) => [k ? " · " : "", name(m, m.id === D.machine.id)]) : name(D.machine, true),
    " · Updated ", fday(D.generated), " · ", h("a", { href: `${D.repo}/commit/${last.sha}`, target: "_blank", rel: "noopener", title: last.subject }, last.short));
}

function render() {
  resolve();
  queueMicrotask(() => { refocus = null; });
  syncControls();
  drawSummary();
  drawTimeline();
  drawScenes();
  drawScene();
  drawLedger();
  writeHash();
}

// Each machine's numbers are one data file; machines.json lists them ([{id, name, arch, file}]) when there is more
// than one. The machine shown is in the URL (machine=id), else the first.
async function fetchData(file) {
  const r = await fetch(file, { cache: "no-cache" });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const d = await r.json();
  if (!d.commits || !d.commits.length || !d.groups) throw new Error("no fitted data");
  return d;
}
async function loadMachine(m) {
  D = await fetchData(m.file); sceneBy = {}; FL = {}; END = {}; UNTIL = {}; CH = {}; GF = {};
  S.machine = m.id; derive(); drawStatic(); render();
}
function slideBar() {
  const bar = $("topbar");
  let lastY = scrollY;
  addEventListener("scroll", () => {
    const y = scrollY;
    if (Math.abs(y - lastY) <= 4) return;
    bar.classList.toggle("is-hidden", y > lastY && y > bar.offsetHeight);
    lastY = y;
  }, { passive: true });
}
async function boot() {
  tip.el = $("tip");
  slideBar();
  try { const r = await fetch("machines.json", { cache: "no-cache" }); if (r.ok) MACHINES = await r.json(); } catch {}
  try { const r = await fetch("media/index.json", { cache: "no-cache" }); if (r.ok) MEDIA = await r.json(); } catch {}
  const want = new URLSearchParams(location.hash.slice(1)).get("machine"), alt = new URLSearchParams(location.search).get("data");
  const pick = MACHINES.find((m) => m.id === want) || MACHINES[0];
  try {
    D = await fetchData(alt && /^[\w.-]+\.json$/.test(alt) ? alt : pick ? pick.file : "data.json");
  } catch (err) {
    $("loading").textContent = `Could not load the data (${err.message}). Run analysis/build.py, then serve this directory over HTTP.`;
    return;
  }
  derive();
  readHash();
  if (pick) S.machine = pick.id;
  wire();
  $("loading").hidden = true;
  for (const s of document.querySelectorAll("main > section")) s.hidden = false;
  drawStatic();
  render();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { drawTimeline(); drawScene(); });
}
boot();
