// Mirror app page: polls /api/state, sends /api/cmd.
// Hands: "both", or one hand alone (the other holds its pose and is hidden); Follow / Hold / Park act on the shown
// hands, E-Stop always on both.
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
let config = null, logAfter = 0, failures = 0, camera = null, selection = "both";
const cards = {}, exteros = {};

async function api(path, body) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok || data.ok === false) throw new Error(data.error || r.statusText);
  return data;
}

function toast(text, error = false) {
  const t = $("#toast");
  t.textContent = text;
  t.className = "toast" + (error ? " error" : "");
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), error ? 6000 : 2500);
}

async function cmd(body) {
  try { await api("/api/cmd", body); } catch (e) { toast(e.message, true); }
}

const fmt = (v, d = 0) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
const active = () => (selection === "both" ? config.layout : [selection]);
const each = (c, extra = {}) => active().forEach(hand => cmd({ cmd: c, hand, ...extra }));

// ---------------------------------------------------------------------------------------------------- selection
function buildSelect() {
  const box = $("#select");
  if (config.layout.length < 2) { box.hidden = true; return; }
  const items = [["both", "Both", ""], ...config.layout.map(n => [n, config.hands[n].label.replace(/ hand$/i, ""), config.hands[n].color])];
  for (const [key, label, color] of items) {
    const b = document.createElement("button");
    b.className = "tab " + color;
    b.dataset.key = key;
    b.textContent = label;
    b.onclick = () => select(key);
    box.append(b);
  }
}

function select(key) {
  if (key !== "both" && !config.layout.includes(key)) return;
  selection = key;
  localStorage.setItem("mirror.selection", key);
  for (const b of $("#select").children) b.classList.toggle("active", b.dataset.key === key);
  // the hands not shown hold still
  for (const n of config.layout) if (!active().includes(n)) cmd({ cmd: "stop", hand: n });
  layout();
}

function layout() {
  // webcam top left (small), the shown hands' stand cameras below it (large), their 3D models on the right
  const shown = active();
  const ext = document.createElement("div");
  ext.className = "extero-box";
  const cams = shown.filter(n => exteros[n]).map(n => exteros[n]);
  if (cams.length) ext.append(...cams);
  else {
    const e = document.createElement("div");
    e.className = "empty";
    e.textContent = "No stand camera (mirror_app.yaml: extero, camera_id)";
    ext.append(e);
  }
  const models = document.createElement("div");
  models.className = "model-box";
  models.append(...shown.map(n => cards[n].el));
  $("#stage").replaceChildren(camera, ext, models);
  for (const n of shown) cards[n].viewer.draw();
}

function buildExtero(name, info) {
  const el = $("#extero-template").content.firstElementChild.cloneNode(true);
  el.classList.add(info.color);
  $(".stream", el).src = `/stream/extero_${name}.mjpg`;
  return el;
}

function renderExtero(status) {
  for (const [n, el] of Object.entries(exteros)) {
    const s = (status || {})[n] || {};
    const label = config.hands[n].label;
    $(".overlay-state", el).innerHTML = "";
    const b = document.createElement("b");
    b.textContent = label;
    $(".overlay-state", el).append(b, document.createTextNode(` · ${s.error ? "no camera" : fmt(s.hz) + " Hz"}`));
    const banner = $(".overlay-banner", el);
    banner.hidden = !s.error;
    banner.textContent = s.error || "";
  }
}

// ---------------------------------------------------------------------------------------------------- panes
function buildCamera() {
  const el = $("#camera-template").content.firstElementChild.cloneNode(true);
  $(".stream", el).src = "/stream/camera.mjpg";
  return el;
}

function buildHand(name, info) {
  const el = $("#hand-template").content.firstElementChild.cloneNode(true);
  el.classList.add(info.color);
  $("h2", el).textContent = info.label;
  $(".act-settings", el).onclick = e => {
    const s = $(".settings", el);
    s.hidden = !s.hidden;
    e.currentTarget.classList.toggle("on", !s.hidden);
  };
  $(".act-follow", el).onclick = () => cmd({ cmd: "follow", hand: name });
  $(".act-stop", el).onclick = () => cmd({ cmd: "stop", hand: name });
  $(".act-park", el).onclick = () => cmd({ cmd: "park", hand: name });
  $(".act-restart", el).onclick = () => {
    if (confirm(`Restart the ${info.label} controller? The hand moves to its neutral pose.`)) cmd({ cmd: "restart_controller", hand: name });
  };
  $(".act-reload", el).onclick = () => cmd({ cmd: "reload_mapping", hand: name });
  for (const key of ["min_cutoff", "beta", "max_speed", "wrist_deg"]) {
    const input = $(".f-" + key, el);
    input.onchange = () => {
      const raw = input.value.trim();
      const value = raw === "" ? null : Number(raw);
      if (key !== "wrist_deg" && (value === null || !isFinite(value))) return;
      cmd({ cmd: "set", hand: name, [key]: value });
    };
  }
  const colors = { yellow: [0.988, 0.843, 0.224, 1], turq: [0.0, 0.788, 0.859, 1] };
  const viewer = new HandViewer($(".view3d canvas", el), colors[info.color] || colors.yellow);
  if (viewer.failed) $(".message", el).textContent = viewer.failed;
  viewer.load(name).catch(e => toast(`3D model ${name}: ${e.message}`, true));
  $(".show-command", el).onchange = e => { viewer.show.command = e.target.checked; viewer.draw(); };
  $(".show-measured", el).onchange = e => { viewer.show.measured = e.target.checked; viewer.draw(); };
  return { el, built: false, name, viewer };
}

function buildJoints(card, s) {
  const box = $(".joints", card.el);
  box.innerHTML = "";
  card.rows = s.joints.map((j, i) => {
    const n = document.createElement("span");
    n.className = "n";
    n.textContent = j.replace("_", " ");
    const bar = document.createElement("div");
    bar.className = "bar-j";
    const span = s.high[i] - s.low[i];
    const zero = document.createElement("i");
    zero.className = "zero";
    zero.style.left = (100 * (0 - s.low[i]) / span) + "%";
    const c = document.createElement("i");
    c.className = "cmd";
    const m = document.createElement("i");
    m.className = "meas";
    bar.append(zero, c, m);
    const v = document.createElement("span");
    v.className = "v";
    box.append(n, bar, v);
    return { c, m, v, low: s.low[i], span };
  });
  card.built = true;
}

function renderHand(card, s) {
  const el = card.el;
  if (s.joints && !card.built) buildJoints(card, s);
  const preview = !s.following;
  if (card.viewer.preview !== preview) { card.viewer.preview = preview; card.viewer.draw(); }
  if (s.poses !== undefined) card.viewer.setPoses(s.poses);
  $(".preview-note", el).hidden = !preview || !["holding", "idle", "stopped"].includes(s.state);
  const st = $(".state", el);
  st.textContent = s.state || "";
  st.className = "state " + (s.state || "");
  const bad = ["error", "stopped", "hot", "dead"].includes(s.state);
  const msg = $(".message", el);
  msg.textContent = bad || s.state === "starting" || s.state === "parking" ? s.message || "" : "";
  msg.classList.toggle("bad", bad);

  const modes = $(".modes", el);
  const available = s.modes || [];
  if (modes.dataset.k !== available.join()) {
    modes.dataset.k = available.join();
    modes.innerHTML = "";
    for (const m of ["angles", "fingertips"]) {
      const b = document.createElement("button");
      b.className = "tab";
      b.dataset.mode = m;
      b.textContent = m === "angles" ? "Joint angles" : "Fingertips";
      b.disabled = !available.includes(m);
      b.onclick = () => cmd({ cmd: "set", hand: card.name, mode: m });
      modes.append(b);
    }
  }
  for (const b of modes.children) b.classList.toggle("active", b.dataset.mode === s.mode);
  for (const key of ["min_cutoff", "beta", "max_speed", "wrist_deg"]) {
    const input = $(".f-" + key, el);
    if (document.activeElement !== input) input.value = s[key] === null || s[key] === undefined ? "" : s[key];
  }
  $(".mapping", el).textContent = s.mode === "angles" ? `mapping ${s.mapping || "–"}` : `adjustments ${s.adjustments || "–"}`;
  $(".act-reload", el).hidden = s.mode !== "angles";
  const live = s.state && !["starting", "error", "dead", "off", "parking"].includes(s.state);
  $(".act-follow", el).disabled = !live || s.following || s.state === "hot";
  $(".act-stop", el).disabled = !s.following;
  $(".act-park", el).disabled = !live;

  let err = 0, n = 0;
  if (card.rows && s.command !== undefined) {
    card.rows.forEach((r, i) => {
      const c = s.command ? s.command[i] : null, m = s.measured ? s.measured[i] : null;
      if (c !== null && c !== undefined) {
        const a = Math.min(0, c), b = Math.max(0, c);
        r.c.style.left = Math.max(0, 100 * (a - r.low) / r.span) + "%";
        r.c.style.width = Math.min(100, 100 * (b - a) / r.span) + "%";
      } else r.c.style.width = "0";
      if (m !== null && m !== undefined) {
        r.m.hidden = false;
        r.m.style.left = Math.min(100, Math.max(0, 100 * (m - r.low) / r.span)) + "%";
      } else r.m.hidden = true;
      r.v.textContent = `${fmt(c)} / ${fmt(m)}`;
      if (c !== null && c !== undefined && m !== null && m !== undefined) { err += Math.abs(c - m); n++; }
    });
  }
  $(".metrics", el).textContent = `hottest motor ${fmt(s.temp_max)} °C · tracking error ${n ? fmt(err / n, 1) : "–"}° · `
    + `${fmt(s.loop_hz)} Hz, solve ${fmt(s.solve_ms, 1)} ms` + (s.pinch ? ` · pinch assist ${s.pinch[0]} ${Math.round(s.pinch[1] * 100)}%` : "");
}

function renderCamera(c, hands) {
  camera.classList.toggle("seen", !!c.hand_seen);
  $(".overlay-state", camera).textContent = `${c.source} · ${c.hand_seen ? `${fmt(c.hz)} Hz` : "no hand"}`;
  const banner = $(".overlay-banner", camera);
  const following = active().some(n => hands[n] && hands[n].following);
  if (c.error) { banner.hidden = false; banner.className = "overlay-banner red"; banner.textContent = c.error; }
  else if (following && !c.hand_seen) { banner.hidden = false; banner.className = "overlay-banner"; banner.textContent = "Show your right hand: holding the pose"; }
  else banner.hidden = true;
  const df = $("#depth-fix");
  if (document.activeElement !== df) df.checked = !!c.depth_fix;
}

function renderLog(entries) {
  const box = $("#log");
  const stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 4;
  for (const e of entries) {
    logAfter = Math.max(logAfter, e.seq);
    const d = document.createElement("div");
    d.className = e.level;
    const t = document.createElement("span");
    t.className = "muted";
    t.textContent = e.t + " ";
    d.append(t);
    if (e.hand) {
      const h = document.createElement("span");
      h.className = "st " + (config.hands[e.hand] ? config.hands[e.hand].color : "");
      h.textContent = e.hand + " ";
      d.append(h);
    }
    d.append(document.createTextNode(e.text));
    box.append(d);
    if (e.level === "error") toast(`${e.hand ? e.hand + ": " : ""}${e.text.split("\n")[0]}`, true);
  }
  while (box.children.length > 400) box.firstChild.remove();
  if (stick) box.scrollTop = box.scrollHeight;
}

async function poll() {
  try {
    const s = await api(`/api/state?log_after=${logAfter}`);
    failures = 0;
    $("#conn").textContent = "";
    $("#conn").className = "conn";
    for (const [name, st] of Object.entries(s.hands)) if (cards[name]) renderHand(cards[name], st);
    renderCamera(s.camera, s.hands);
    renderExtero(s.extero);
    renderLog(s.log);
  } catch (e) {
    if (++failures > 2) { $("#conn").textContent = "app not running"; $("#conn").className = "conn bad"; }
  }
  setTimeout(poll, 50);
}

async function init() {
  config = await api("/api/config");
  camera = buildCamera();
  for (const n of config.layout) cards[n] = buildHand(n, config.hands[n]);
  for (const n of config.extero || []) exteros[n] = buildExtero(n, config.hands[n]);
  buildSelect();
  // ?hands=baby|big|both in the address wins over the last choice
  const saved = new URLSearchParams(location.search).get("hands") || localStorage.getItem("mirror.selection");
  selection = saved && (saved === "both" || config.layout.includes(saved)) ? saved : "both";
  if (config.layout.length < 2) selection = "both";
  if (selection === "both") {
    for (const b of $("#select").children) b.classList.toggle("active", b.dataset.key === selection);
    layout();
  } else select(selection);  // the other hand holds still
  if (config.mock) document.title += " (mock)";
  $("#btn-follow").onclick = () => each("follow");
  $("#btn-stop").onclick = () => each("stop");
  $("#btn-park").onclick = () => each("park");
  $("#btn-estop").onclick = () => cmd({ cmd: "estop" });
  $("#btn-log").onclick = () => { const l = $("#log"); l.hidden = !l.hidden; l.scrollTop = l.scrollHeight; };
  $("#depth-fix").onchange = e => cmd({ cmd: "depth_fix", on: e.target.checked });
  document.addEventListener("keydown", e => {
    if (e.target.tagName === "INPUT") return;
    const k = e.key.toLowerCase();
    if (k === "e") cmd({ cmd: "estop" });
    else if (k === " ") { e.preventDefault(); each("follow"); }
    else if (k === "s") each("stop");
    else if (k === "p") each("park");
    else if (k === "1") select("both");
    else if (k === "2" && config.layout[0]) select(config.layout[0]);
    else if (k === "3" && config.layout[1]) select(config.layout[1]);
    else if (k === "f") document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  });
  poll();
}

init();
