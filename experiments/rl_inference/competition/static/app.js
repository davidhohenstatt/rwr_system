"use strict";
// ORCA hand competition page: polls /api/state, sends commands to /api/cmd, shows /stream/<station>.mjpg.

const POLL_MS = 200;
const RUN_STATES = ["armed", "running", "finishing"];
const BUSY_STATES = ["starting", "preparing", "armed", "running", "finishing"];
const STATE_LABEL = {
  offline: "offline", starting: "starting", idle: "idle", preparing: "preparing", ready: "ready",
  armed: "countdown", running: "running", paused: "paused", cooling: "cooling", stopped: "stopped",
  finishing: "finishing", finished: "finished", error: "error",
};

const S = { config: null, state: null, logAfter: 0, offset: 0, st: {}, keys: {}, failures: 0 };
const $ = (sel, root = document) => root.querySelector(sel);
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const sign = (d) => (d > 0 ? "+" : "−");
const isGoals = (mode) => mode && mode.task === "goals";
// the score of a run: goals reached (orientation) or turns
const scoreOf = (mode, x) => (x ? (isGoals(mode) ? x.goals : x.turns) : null);
const fmtScore = (mode, v) => (v === null || v === undefined ? "–" : isGoals(mode) ? String(Math.round(v)) : fmt(v, 1));

// ------------------------------------------------------------------------------------------------ server
async function send(body) {
  try {
    const r = await fetch("/api/cmd", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!j.ok && j.error) toast(j.error, "error");
    poll(true);
    return j;
  } catch (e) {
    toast(`No connection to the app (${e})`, "error");
    return { ok: false };
  }
}

let toastTimer = null;
function toast(text, kind = "") {
  const t = $("#toast");
  t.textContent = text;
  t.className = `toast ${kind}`;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 5000);
}

// ------------------------------------------------------------------------------------------------ set-up
async function init() {
  S.config = await (await fetch("/api/config")).json();
  if (S.config.mock) $("#subtitle").textContent += " · rehearsal (mock hardware)";
  $("#btn-log").onclick = () => { const l = $("#log"); l.hidden = !l.hidden; l.scrollTop = l.scrollHeight; };
  buildModes();
  buildStations();
  $("#duration").addEventListener("change", (e) => send({ cmd: "set_duration", duration: Number(e.target.value) }));
  $("#btn-prepare").onclick = () => send({ cmd: "prepare" });
  $("#btn-start").onclick = start;
  $("#btn-pause").onclick = () => send({ cmd: "pause" });
  $("#btn-resume").onclick = () => send({ cmd: "resume" });
  $("#btn-end").onclick = () => { if (confirm("End the round now? The runs are saved as they are.")) send({ cmd: "end" }); };
  $("#btn-estop").onclick = () => send({ cmd: "estop" });
  document.addEventListener("keydown", onKey);
  loop();
}

function buildModes() {
  const box = $("#modes");
  Object.entries(S.config.modes).forEach(([key, m], i) => {
    const b = document.createElement("button");
    b.className = "tab mode";
    b.dataset.mode = key;
    b.title = m.subtitle || "";
    b.innerHTML = `<span class="n">${i + 1}</span>${esc(m.title)}`;
    b.onclick = () => send({ cmd: "set_mode", mode: key });
    box.appendChild(b);
  });
}

function buildStations() {
  const main = $("#stations");
  for (const name of S.config.order) {
    const meta = S.config.stations[name];
    const node = $("#station-template").content.firstElementChild.cloneNode(true);
    node.classList.add(meta.color);
    node.dataset.station = name;
    $("h2", node).textContent = meta.label;
    node.title = meta.description || "";
    const el = {
      root: node, select: $(".model", node), settings: $(".settings", node), stream: $(".stream", node),
      expected: $(".expected", node), note: $(".note", node), chips: $(".chips", node), warnings: $(".warnings", node),
      state: $(".state", node), cube: $(".cube", node), overlay: $(".overlay-state", node),
      banner: $(".overlay-banner", node), winner: $(".winner", node), temps: $(".temps", node), health: $(".health", node),
      turns: $(".metric.turns .v", node), speed: $(".metric.speed .v", node),
      turnsKey: $(".metric.turns .k", node), speedKey: $(".metric.speed .k", node),
      temp: $(".metric.temp .v", node), tempBox: $(".metric.temp", node), toggle: $(".settings-toggle", node),
      tempKey: $(".metric.temp .k", node), trained: $(".settings .trained", node),
    };
    el.select.onchange = () => send({ cmd: "select", station: name, model: el.select.value });
    const showSettings = (on) => {
      el.settings.hidden = !on;
      el.toggle.classList.toggle("on", on);
      if (on) { fillSettings(name, true); loadDevices(); }
    };
    el.showSettings = showSettings;
    el.devPort = $(".dev-port", node);
    el.devCam = $(".dev-cam", node);
    el.devNote = $(".dev-note", node);
    $(".dev-refresh", node).onclick = () => loadDevices();
    el.devPort.onchange = () => choosePort(name);
    el.devCam.onchange = () => chooseCamera(name);
    el.toggle.onclick = () => showSettings(el.settings.hidden);
    $(".close", node).onclick = () => showSettings(false);
    el.startTemp = $(".start-temp", node);
    el.startTemp.addEventListener("change", () => {
      const v = Number(el.startTemp.value);
      send({ cmd: "set_start_temp", station: name, value: v }).then((r) => {
        if (r.ok) toast(`${meta.label}: start temperature ${v} °C`);
        el.startTemp.blur();
      });
    });
    $(".apply", node).onclick = () => applySettings(name);
    $(".reset", node).onclick = () => { send({ cmd: "select", station: name, overrides: {} }).then(() => fillSettings(name, true)); };
    el.settings.querySelectorAll("[data-k]").forEach((inp) => inp.addEventListener("input", () => markSettings(name)));
    $(".s-prepare", node).onclick = () => send({ cmd: "prepare", station: name });
    $(".s-pause", node).onclick = () => send({ cmd: "pause", station: name });
    $(".s-resume", node).onclick = () => send({ cmd: "resume", station: name });
    $(".s-end", node).onclick = () => { if (confirm(`End the ${meta.label.toLowerCase()}'s run now?`)) send({ cmd: "end", station: name }); };
    $(".s-park", node).onclick = () => send({ cmd: "park", station: name });
    $(".s-restart", node).onclick = () => {
      if (confirm(`Restart the ${meta.label.toLowerCase()}'s controller? The hand moves to its neutral pose.`)) send({ cmd: "restart_controller", station: name });
    };
    $(".s-estop", node).onclick = () => send({ cmd: "estop", station: name });
    startStream(el, name);
    S.st[name] = el;
    main.appendChild(node);
  }
}

function startStream(el, name) {
  el.stream.onerror = () => setTimeout(() => { el.stream.src = `/stream/${name}.mjpg?t=${Date.now()}`; }, 2000);
  el.stream.src = `/stream/${name}.mjpg?t=${Date.now()}`;
}

// ------------------------------------------------------------------------------------------------ polling
async function loop() {
  await poll();
  setTimeout(loop, POLL_MS);
}

// ------------------------------------------------------------------------------------------------ devices
// Each hand's USB board and camera are chosen in its Settings panel (two hands: nothing is guessed); the app
// remembers the choice (devices.json).
async function loadDevices() {
  if (S.devLoading) return;
  S.devLoading = true;
  try {
    S.devices = await (await fetch("/api/devices")).json();
    renderDevices();
  } catch (e) {
    /* the next refresh */
  } finally {
    S.devLoading = false;
  }
}

function renderDevices() {
  const d = S.devices, s = S.state;
  if (!d || !s) return;
  const label = (n) => S.config.stations[n]?.label || n;
  for (const name of S.config.order) {
    const el = S.st[name];
    const mine = (s.devices || {})[name] || {};
    if (document.activeElement !== el.devPort) {
      let html = `<option value="">— no hand chosen —</option>`;
      for (const h of d.hands) {
        const other = h.assigned && h.assigned !== name;
        const why = other ? ` · the ${label(h.assigned).toLowerCase()}'s` : h.busy ? ` · open in ${h.busy}` : h.missing ? " · not found" : "";
        html += `<option value="${esc(h.port)}"${other || (h.busy && h.port !== mine.port) ? " disabled" : ""}>` +
          `${esc(h.description.includes("ORCA") ? "ORCA hand board" : h.description || "USB serial")} ${esc(h.serial)} · ${esc(h.device || "")}${esc(why)}</option>`;
      }
      el.devPort.innerHTML = html;
      el.devPort.value = mine.port || "";
    }
    if (document.activeElement !== el.devCam) {
      let html = `<option value="">— no camera chosen —</option>`;
      for (const c of d.cameras) {
        if (!c.id) continue;
        const other = c.assigned && c.assigned !== name;
        html += `<option value="${esc(c.id)}"${other ? " disabled" : ""}>OAK ${esc(c.id)}${c.assigned === name ? " · this hand's" : other ? ` · the ${label(c.assigned).toLowerCase()}'s` : ""}</option>`;
      }
      el.devCam.innerHTML = html;
      el.devCam.value = mine.camera_id || "";
    }
    const notes = [];
    const busyHands = d.hands.filter((h) => h.busy && !h.assigned);
    if (busyHands.length) notes.push(`Hand board ${busyHands.map((h) => `${h.serial} is open in ${h.busy}`).join("; ")}: close that program to use it.`);
    if (d.cameras_elsewhere.length) notes.push(`Camera(s) open in ${d.cameras_elsewhere.join(", ")}: close that program to use them.`);
    if (!d.hands.length) notes.push("No hand board on USB.");
    if (mine.need_port && !mine.port) notes.push("Choose this hand's USB: its controller starts and the hand moves to its start pose.");
    if (mine.need_camera && !mine.camera_id) notes.push("Choose this hand's camera: its video shows which stand it is.");
    el.devNote.textContent = notes.join(" ");
  }
}

function choosePort(name) {
  const el = S.st[name];
  const port = el.devPort.value;
  const meta = S.config.stations[name];
  const h = (S.devices?.hands || []).find((x) => x.port === port);
  if (port && !confirm(`Drive the hand on USB board ${h ? h.serial : port} as the ${meta.label.toUpperCase()}?\n\n` +
      `Its controller starts with the ${meta.label.toLowerCase()}'s settings and THE HAND MOVES to its start pose. ` +
      `Confirm only if this board is the ${meta.label.toLowerCase()}'s. If the other hand moves: E-stop, then choose the other board.`)) {
    el.devPort.value = (S.state?.devices?.[name] || {}).port || "";
    el.devPort.blur();
    return;
  }
  el.devPort.blur();
  send({ cmd: "assign", station: name, port }).then(() => setTimeout(loadDevices, 800));
}

function chooseCamera(name) {
  const el = S.st[name];
  el.devCam.blur();
  send({ cmd: "assign", station: name, camera_id: el.devCam.value }).then(() => setTimeout(loadDevices, 3000));
}

async function poll() {
  try {
    const r = await fetch(`/api/state?log_after=${S.logAfter}`);
    const s = await r.json();
    S.state = s;
    // a hand without its USB or camera chosen: its Settings open by themselves (once); devices refreshed meanwhile
    for (const name of S.config.order) {
      const d = (s.devices || {})[name] || {};
      const missing = (d.need_port && !d.port) || (d.need_camera && !d.camera_id);
      if (missing && !S.keys[`dev-open-${name}`]) { S.keys[`dev-open-${name}`] = true; S.st[name].showSettings(true); }
    }
    const open = S.config.order.some((n) => !S.st[n].settings.hidden);
    if (open && Date.now() - (S.devTime || 0) > 4000) { S.devTime = Date.now(); loadDevices(); }
    S.offset = s.time - Date.now() / 1000;
    S.failures = 0;
    $("#conn").textContent = "connected";
    $("#conn").className = "conn";
    render(s);
  } catch (e) {
    console.error("poll:", e);
    S.failures += 1;
    if (S.failures > 3) {
      $("#conn").textContent = "NO CONNECTION to the app";
      $("#conn").className = "conn bad";
    }
  }
}

const now = () => Date.now() / 1000 + S.offset;
const anyState = (s, states) => Object.values(s.stations).some((st) => states.includes(st.state));
const hasRun = (st) => st.run !== null && st.run !== undefined;

// ------------------------------------------------------------------------------------------------ render
function render(s) {
  const mode = S.config.modes[s.mode];
  const axis = mode.axis;
  const running = anyState(s, ["armed", "running", "finishing", "paused", "cooling"]) ||
    Object.values(s.stations).some((st) => st.state === "stopped" && hasRun(st));

  document.querySelectorAll(".mode").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === s.mode);
    b.disabled = running && b.dataset.mode !== s.mode;
  });
  $("#direction").hidden = isGoals(mode);
  const dirKey = `${axis}${s.direction}${running}`;
  if (S.keys.dir !== dirKey) {
    S.keys.dir = dirKey;
    const box = $("#direction");
    box.innerHTML = "";
    for (const d of [1, -1]) {
      const b = document.createElement("button");
      b.className = "tab";
      b.innerHTML = `${sign(d)}${axis}<small>${d > 0 ? "↺ counter-clockwise" : "↻ clockwise"}</small>`;
      b.classList.toggle("active", s.direction === d);
      b.disabled = running;
      b.onclick = () => send({ cmd: "set_direction", direction: d });
      box.appendChild(b);
    }
  }
  if (document.activeElement !== $("#duration")) $("#duration").value = s.duration;
  $("#duration").disabled = running;

  // global buttons: only the ones that apply now
  const sts = Object.values(s.stations);
  const canResume = sts.some((st) => ["paused", "cooling"].includes(st.state) || (st.state === "stopped" && hasRun(st)));
  $("#btn-prepare").hidden = running;
  $("#btn-prepare").disabled = anyState(s, ["starting", "preparing"]);
  $("#btn-start").hidden = running;
  $("#btn-start").disabled = !sts.some((st) => ["ready", "finished"].includes(st.state));
  $("#btn-pause").hidden = !anyState(s, ["armed", "running"]);
  $("#btn-resume").hidden = !canResume;
  $("#btn-end").hidden = !running;

  for (const name of S.config.order) renderStation(name, s, mode, axis, running);
  renderScoreboard(s, mode, axis);
  renderCountdown(s);
  renderHistory(s);
  renderLogs(s.logs);
}

function entryDefaults(entry) {
  // the settings a model runs with unless changed (as app.run_spec computes them)
  const t = entry.trained || {};
  const mode = (S.state && S.config.modes[S.state.mode]) || {};
  return {
    speed: entry.speed ?? t.speed_top ?? 1.0,
    action_alpha: entry.action_alpha ?? t.action_alpha ?? 0.2,
    servo_acc: entry.servo_acc ?? null,
    max_current: entry.max_current ?? null,
    goal_mode: entry.goal_mode ?? mode.goal_mode ?? t.goal_mode ?? "uniform",
    goal_tolerance_deg: entry.goal_tolerance_deg ?? mode.goal_tolerance_deg ?? 23,
    goal_hold_s: entry.goal_hold_s ?? mode.goal_hold_s ?? 2,
  };
}

// a settings field's value: goal_mode is text, the others numbers (empty: null)
const fieldValue = (inp) => (inp.dataset.k === "goal_mode" ? inp.value : inp.value === "" ? null : Number(inp.value));
const sameValue = (v, d) => v === d || (typeof v === "number" && typeof d === "number" && Math.abs(v - d) < 1e-9);
const fieldShown = (inp) => !(inp.closest("[data-task]") && inp.closest("[data-task]").hidden);

function renderStation(name, s, mode, axis, running) {
  const el = S.st[name];
  const st = s.stations[name] || {};
  const sel = s.selection[name] || {};
  const entry = s.entries[name] || {};
  const spec = s.specs[name] || {};
  const meta = S.config.stations[name];
  const dir = sign(s.direction);
  const ctl = st.controller || {};

  // header
  const cube = mode.cube[name];
  el.cube.textContent = `${cube} cube · ${fmt(S.config.cubes[cube] * 1000, 1)} mm`;
  el.state.className = `state ${st.state || "offline"}`;
  el.state.textContent = STATE_LABEL[st.state] || st.state || "offline";
  el.root.classList.toggle("live", st.state === "running");

  // model list
  const models = mode.models[name] || [];
  const key = `${s.mode}|${s.direction}|${sel.model}|${models.length}`;
  if (S.keys[`sel-${name}`] !== key && document.activeElement !== el.select) {
    S.keys[`sel-${name}`] = key;
    const curated = new Set(models.map((m) => m.model));
    let html = `<optgroup label="Best for this competition">`;
    for (const m of models) {
      const res = (m.results || {})[s.direction > 0 || isGoals(mode) ? "+" : "-"] || "";
      const what = isGoals(mode) ? "" : esc(dir + axis) + ": ";
      html += `<option value="${esc(m.model)}"${m.exists ? "" : " disabled"}>${esc(m.name)}${res ? "  ·  " + what + esc(res) : ""}${m.exists ? "" : "  (missing)"}</option>`;
    }
    html += `</optgroup><optgroup label="All models of the ${esc(meta.label.toLowerCase())}">`;
    for (const p of meta.others) if (!curated.has(p)) html += `<option value="${esc(p)}">${esc(p.split("/").pop().replace(/_policy\.pt$/, ""))}</option>`;
    html += "</optgroup>";
    el.select.innerHTML = html;
    el.select.value = sel.model;
  }
  el.select.disabled = running || BUSY_STATES.includes(st.state);

  // what is known about it, the settings it runs with
  const res = (entry.results || {})[s.direction > 0 || isGoals(mode) ? "+" : "-"];
  const changed = Object.keys(sel.overrides || {}).length;
  el.expected.innerHTML = (entry.curated
    ? `Real hand${isGoals(mode) ? "" : `, ${dir}${axis}`}: ${esc(res || "no result")}` +
      (isGoals(mode) ? "" : `<span class="muted">per 60 s</span>`)
    : `<span class="muted">Not in this competition's list: no measured result.</span>`) +
    (changed ? `<span class="chg">changed settings</span>` : "");
  el.note.textContent = entry.note || "";
  const def = entryDefaults(entry);
  const over = sel.overrides || {};
  const chip = (label, changed) => `<span class="chip${changed ? " changed" : ""}">${label}</span>`;
  const acc = spec.servo_acc ?? `config ${ctl.config?.servo_acc ?? ""}`;
  const cur = spec.max_current ? `${spec.max_current} mA` : `config ${ctl.config?.max_current ?? ""} mA`;
  let chips = (isGoals(mode)
    ? chip(`${spec.goal_mode} goals`, "goal_mode" in over) + chip(`within ${fmt(spec.goal_tolerance_deg, 0)}°`, "goal_tolerance_deg" in over) +
      chip(`hold ${fmt(spec.goal_hold_s, 1)} s`, "goal_hold_s" in over)
    : chip(`${fmt(spec.speed, 2)} rad/s`, "speed" in over)) + chip(`α ${spec.action_alpha}`, "action_alpha" in over) +
    chip(`servo ramp ${acc}`, "servo_acc" in over) + chip(`current ${cur}`, "max_current" in over);
  if (s.prepared[name]) chips += chip("prepared", false);
  else chips += `<span class="chip changed">prepare needed</span>`;
  const warn = [...new Set([...(spec.warnings || []), ...(s.prepared[name] ? st.warnings || [] : [])])];
  chips += warn.map((w) => `<span class="chip warn">! ${esc(w)}</span>`).join("");
  el.chips.innerHTML = chips;
  el.warnings.textContent = warn.length ? `! ${warn.join("  ·  ")}` : "";
  const t = entry.trained || {};
  el.trained.textContent = isGoals(mode)
    ? `Training: α ${t.action_alpha ?? "?"}, ${t.goal ? `${t.goal_mode || "uniform"} goals` : "not the goal task"}. ` +
      `Tested with: ${def.goal_mode} goals, within ${fmt(def.goal_tolerance_deg, 0)}°, hold ${fmt(def.goal_hold_s, 1)} s, ` +
      `α ${def.action_alpha}, ramp ${def.servo_acc ?? "config"}, ${def.max_current ?? "config"} mA.`
    : `Training: α ${t.action_alpha ?? "?"}, speed range ${t.range ? t.range.join(" / ") : "?"} (x / y / z), ` +
    `${t.direction === 1 ? "+ direction only" : t.direction === 0 ? "both directions" : "direction not recorded"}` +
    (t.axis_probs ? `, axis shares ${t.axis_probs.join(" / ")}` : ", z only") +
    `. Tested with: ${fmt(def.speed, 2)} rad/s, α ${def.action_alpha}, ramp ${def.servo_acc ?? "config"}, ${def.max_current ?? "config"} mA.`;
  el.settings.querySelectorAll("[data-task]").forEach((f) => { f.hidden = f.dataset.task !== (isGoals(mode) ? "goals" : "spin"); });
  if (!el.settings.hidden) fillSettings(name, false);
  const startTemp = (s.start_temps || {})[name] ?? S.config.start_temp;
  if (document.activeElement !== el.startTemp) el.startTemp.value = startTemp;
  el.startTemp.max = s.temp_limit ?? 65;
  $(".start-temp-note", el.root).textContent = `Start asks to confirm while a motor is warmer. ` +
    `Now ${fmt(st.temp_max, 0)} °C; a run stops at ${fmt(s.temp_limit ?? 65, 0)} °C.`;

  // video overlay
  const cam = st.camera || {};
  const parts = [];
  if (cam.error) parts.push(`camera: ${cam.error}`);
  else if (cam.ok) parts.push(`cube ${fmt(cam.det_hz, 0)} poses/s`);
  else parts.push("camera starting …");
  if (st.cube && st.cube.offset_mm) parts.push(`cube vs goal ${st.cube.offset_mm.map((v) => fmt(v, 0)).join(" / ")} mm`);
  el.overlay.textContent = parts.join("   ·   ");
  let banner = null, red = false, green = false;
  if (st.state === "running" && st.run && st.run.holding) { banner = `Goal reached: holding ${fmt(st.run.hold_s, 0)} s`; green = true; }
  else if (st.state === "error") { banner = st.message; red = true; }
  else if (st.state === "stopped") { banner = st.message || "E-STOP: torque off"; red = true; }
  else if (st.state === "cooling") { banner = st.message; red = true; }
  else if (["starting", "preparing", "paused", "finishing", "idle", "offline"].includes(st.state)) banner = st.message;
  else if (st.state === "ready") banner = "Put the cube in the palm, then Start";
  else if (st.state === "finished" && st.result) {
    const r = st.result;
    const what = isGoals(mode) ? `${r.goals ?? 0} goal${r.goals === 1 ? "" : "s"}` : r.turns === null ? "no camera, no turn count" : `${fmt(r.turns, 2)} turns`;
    banner = `Finished: ${what} in ${fmt(r.active_s, 0)} s (${r.outcome})`;
  }
  el.banner.hidden = !banner;
  el.banner.textContent = banner || "";
  el.banner.className = `overlay-banner${red ? " red" : green ? " green" : ""}`;
  const last = s.rounds.length ? s.rounds[s.rounds.length - 1] : null;
  el.winner.hidden = !(last && s.current && last.round === s.current.round && s.current.done && last.winner === name &&
    st.state === "finished");

  // metrics
  const run = st.run;
  const result = st.state === "finished" ? st.result : null;
  if (isGoals(mode)) {
    const goals = run ? run.goals : result ? result.goals : null;
    el.turns.textContent = goals === null || goals === undefined ? "–" : String(goals);
    el.turnsKey.textContent = "goals";
    el.speed.textContent = run && run.goal_error_deg !== null && run.goal_error_deg !== undefined ? `${fmt(run.goal_error_deg, 0)}°` :
      result && result.s_per_goal ? `${fmt(result.s_per_goal, 1)} s` : "–";
    el.speedKey.textContent = run ? "to the goal" : "per goal";
  } else {
    const turns = run ? run.turns : result ? result.turns : null;
    el.turns.textContent = turns === null || turns === undefined ? "–" : fmt(turns, 2);
    el.turnsKey.textContent = "turns";
    el.speed.textContent = run ? fmt(run.speed, 2) : result && result.mean_speed !== null ? fmt(result.mean_speed, 2) : "–";
    el.speedKey.textContent = "rad/s";
  }
  el.temp.textContent = st.temp_max === null || st.temp_max === undefined ? "–" : `${fmt(st.temp_max, 0)} °C`;
  el.tempKey.textContent = st.hottest ? `hottest: ${st.hottest.replace("_", " ")}` : "hottest motor";
  el.tempBox.classList.toggle("hot", st.temp_max !== null && st.temp_max >= (st.temp_limit || 65) - 5);

  // per-joint temperatures
  const temps = st.temps || [];
  if (el.temps.children.length !== temps.length) {
    el.temps.innerHTML = temps.map(() => `<div class="t"><i></i></div>`).join("");
  }
  temps.forEach((v, i) => {
    const box = el.temps.children[i];
    const lim = st.temp_limit || 65;
    const frac = v === null ? 0 : Math.max(0.04, Math.min(1, (v - 25) / (lim - 25)));
    box.firstChild.style.height = `${frac * 100}%`;
    box.className = `t${v !== null && v >= lim - 5 ? " hot" : v !== null && v > startTemp ? " warm" : ""}`;
    box.title = `${(st.joint_names || [])[i] || i}: ${fmt(v, 0)} °C`;
  });

  // health line
  const h = [];
  const loop = st.loop;
  if (loop) h.push(`<span class="${loop.hz < 18 ? "bad" : ""}">loop ${fmt(loop.hz, 1)} Hz</span>`);
  if (st.track_err_deg !== null && st.track_err_deg !== undefined) h.push(`tracking ${fmt(st.track_err_deg, 1)}°`);
  h.push(`<span class="${ctl.running ? "" : "bad"}">controller ${ctl.running ? "on" : "off"}${ctl.mock ? " (mock)" : ""}: ramp ${ctl.servo_acc ?? "config"}, ${ctl.max_current ? ctl.max_current + " mA" : "config mA"}</span>`);
  h.push(`torque ${st.torque === true ? "on" : st.torque === false ? "off" : "?"}`);
  if (st.voltage) h.push(`supply ${fmt(st.voltage, 1)} V`);
  if (!st.joints_ok && st.state !== "offline") h.push(`<span class="bad">no joint data</span>`);
  if (st.spec && st.policy) h.push(`${st.policy.obs} inputs${st.policy.cube_pose ? " (cube pose)" : ""}`);
  if (st.calibration) h.push(`calibration ${String(st.calibration).split("/").pop()}`);
  el.health.innerHTML = h.map((x) => (x.startsWith("<span") ? x : `<span>${x}</span>`)).join("");

  // station buttons
  const q = (c) => $(c, el.root);
  q(".s-prepare").disabled = running || BUSY_STATES.includes(st.state);
  q(".s-pause").disabled = !["armed", "running"].includes(st.state);
  q(".s-resume").disabled = !(["paused", "cooling"].includes(st.state) || (st.state === "stopped" && hasRun(st)));
  q(".s-end").disabled = !(hasRun(st) && !["finishing"].includes(st.state));
  q(".s-park").disabled = ["armed", "running", "starting", "preparing", "finishing"].includes(st.state);
  q(".s-restart").disabled = ["armed", "running", "starting", "preparing", "finishing"].includes(st.state);
}

function fillSettings(name, force) {
  const el = S.st[name];
  const s = S.state;
  if (!s) return;
  const spec = s.specs[name] || {};
  for (const inp of el.settings.querySelectorAll("[data-k]")) {
    if (!force && (document.activeElement === inp || inp.dataset.dirty === "1")) continue;
    const k = inp.dataset.k;
    const v = k === "speed" ? Math.abs(spec.speed ?? 0) : spec[k];
    inp.value = v === null || v === undefined ? "" : v;
    inp.dataset.dirty = "0";
  }
  markSettings(name);
}

function markSettings(name) {
  const el = S.st[name];
  const entry = (S.state && S.state.entries[name]) || {};
  const def = entryDefaults(entry);
  for (const inp of el.settings.querySelectorAll("[data-k]")) {
    if (document.activeElement === inp) inp.dataset.dirty = "1";
    inp.classList.toggle("changed", !sameValue(fieldValue(inp), def[inp.dataset.k]));
  }
}

function applySettings(name) {
  const el = S.st[name];
  const entry = S.state.entries[name] || {};
  const def = entryDefaults(entry);
  const overrides = {};
  for (const inp of el.settings.querySelectorAll("[data-k]")) {
    const k = inp.dataset.k;
    if (!fieldShown(inp)) continue;   // a field of the other task (speed in the orientation competition)
    const v = fieldValue(inp);
    if (["speed", "action_alpha", "goal_tolerance_deg", "goal_hold_s"].includes(k) && v === null) continue;
    if (!sameValue(v, def[k])) overrides[k] = v;
    inp.dataset.dirty = "0";
  }
  send({ cmd: "select", station: name, overrides }).then(() => {
    toast(Object.keys(overrides).length ? "Changed settings saved: press Prepare" : "Trained settings: press Prepare");
  });
}

function renderScoreboard(s, mode, axis) {
  const [a, b] = S.config.order;
  const score = (n) => {
    const st = s.stations[n] || {};
    if (st.run) return scoreOf(mode, st.run);
    if (st.state === "finished" && st.result) return scoreOf(mode, st.result);
    return null;
  };
  const unitOf = (t) => (isGoals(mode) ? (t === 1 ? "goal" : "goals") : "turns");
  const ta = score(a), tb = b ? score(b) : null;
  const side = (n, t, right) => {
    const meta = S.config.stations[n];
    const other = n === a ? tb : ta;
    const lead = t !== null && other !== null && t - other > (isGoals(mode) ? 0.5 : 0.05);
    return `<div class="score ${meta.color}${right ? " right" : ""}${lead ? " lead" : ""}">` +
      (right ? `<span class="num">${fmtScore(mode, t)}</span><span class="unit">${unitOf(t)}</span><span class="who">${esc(meta.label)}</span>`
        : `<span class="who">${esc(meta.label)}</span><span class="num">${fmtScore(mode, t)}</span><span class="unit">${unitOf(t)}</span>`) + `</div>`;
  };
  const els = Object.values(s.stations).map((st) => (st.run ? st.run.elapsed : st.state === "finished" && st.result ? st.result.active_s : 0) || 0);
  const elapsed = Math.max(0, ...els);
  const cur = s.current;
  const title = cur ? `Round ${cur.round} · ${S.config.modes[cur.mode].title}` + (cur.direction ? ` · ${cur.direction}${S.config.modes[cur.mode].axis}` : "")
    : mode.title + (isGoals(mode) ? "" : ` · ${sign(s.direction)}${axis}`);
  let what = title;
  const last = s.rounds.length ? s.rounds[s.rounds.length - 1] : null;
  if (cur && cur.done && last && last.round === cur.round) {
    what += last.winner === "tie" ? " · tie" : last.winner ? ` · winner: ${S.config.stations[last.winner].label}` : "";
  }
  const pa = Math.max(0, ta || 0), pb = Math.max(0, tb || 0), tot = pa + pb;
  const race = b ? `<div class="race"><i class="${S.config.stations[a].color}" style="width:${tot ? (100 * pa) / tot : 50}%"></i>` +
    `<i class="${S.config.stations[b].color}" style="width:${tot ? (100 * pb) / tot : 50}%"></i></div>` : "";
  $("#scoreboard").innerHTML = side(a, ta, false) +
    `<div class="centre"><div class="clock">${fmt(elapsed, 0)} / ${fmt(s.duration, 0)} s</div><div class="what">${esc(what)}</div>${race}</div>` +
    (b ? side(b, tb, true) : "<div></div>");
}

function renderCountdown(s) {
  const box = $("#countdown");
  const armed = anyState(s, ["armed"]);
  const left = s.countdown_t0 ? s.countdown_t0 - now() : -1;
  if (armed && left > 0) {
    box.hidden = false;
    box.textContent = Math.ceil(left);
  } else {
    box.hidden = true;
  }
}

function renderHistory(s) {
  const key = JSON.stringify(s.rounds.map((r) => r.round));
  if (S.keys.hist === key) return;
  S.keys.hist = key;
  const names = S.config.order;
  $("#history").hidden = !s.rounds.length;
  $("#history thead").innerHTML = `<tr><th>#</th><th>Competition</th>${names.map((n) => `<th>${esc(S.config.stations[n].label)}</th><th>score</th>`).join("")}<th>Winner</th></tr>`;
  $("#history tbody").innerHTML = [...s.rounds].reverse().map((r) => {
    const m = S.config.modes[r.mode];
    const cells = names.map((n) => {
      const res = r.results[n] || {};
      const spec = r.specs[n] || {};
      const sc = isGoals(m) ? (res.goals === null || res.goals === undefined ? "–" : `${res.goals} goal${res.goals === 1 ? "" : "s"}`)
        : res.turns === null || res.turns === undefined ? "–" : `${fmt(res.turns, 2)} turns`;
      return `<td>${esc(spec.model_name || "–")}</td><td class="${r.winner === n ? "win" : ""}">${sc}${res.outcome && res.outcome !== "completed" ? " (" + esc(res.outcome) + ")" : ""}</td>`;
    }).join("");
    return `<tr><td>${r.round}</td><td>${esc(m.title)}${r.direction ? `, ${r.direction}${m.axis}` : ""}</td>${cells}<td>${r.winner === "tie" ? "tie" : r.winner ? esc(S.config.stations[r.winner].label) : "–"}</td></tr>`;
  }).join("");
}

function renderLogs(lines) {
  if (!lines || !lines.length) return;
  const box = $("#log");
  const atBottom = box.scrollTop + box.clientHeight >= box.scrollHeight - 20;
  for (const l of lines) {
    S.logAfter = Math.max(S.logAfter, l.id);
    const d = document.createElement("div");
    d.className = l.level;
    const color = l.station ? S.config.stations[l.station]?.color || "" : "";
    d.innerHTML = `${esc(l.time)}  <span class="st ${color}">${esc(l.station ? S.config.stations[l.station]?.label.split(" ")[0] : "")}</span> ${esc(l.text)}`;
    box.appendChild(d);
  }
  while (box.children.length > 400) box.removeChild(box.firstChild);
  if (atBottom) box.scrollTop = box.scrollHeight;
}

// ------------------------------------------------------------------------------------------------ actions
async function start() {
  const s = S.state;
  const limitOf = (n) => (s.start_temps || {})[n] ?? S.config.start_temp;
  const hot = Object.entries(s.stations).filter(([n, st]) => ["ready", "finished"].includes(st.state) && st.temp_max > limitOf(n));
  if (hot.length) {
    const text = hot.map(([n, st]) => `${S.config.stations[n].label}: ${fmt(st.temp_max, 0)} °C (${st.hottest}), start limit ${fmt(limitOf(n), 0)} °C`).join("; ");
    if (!confirm(`Motors warmer than the start temperature: ${text}.\nThe run may stop for heat. Start anyway?`)) return;
  }
  const r = await send({ cmd: "start" });
  if (r.confirm && confirm(r.confirm)) await send({ cmd: "start", force: true });
  else if (r.stale) toast(`${r.error}`, "error");
}

function onKey(e) {
  const tag = (document.activeElement && document.activeElement.tagName) || "";
  if (["INPUT", "SELECT", "TEXTAREA"].includes(tag)) return;
  const s = S.state;
  if (!s) return;
  if (e.key === " ") {
    e.preventDefault();
    if (!$("#btn-resume").disabled) send({ cmd: "resume" });
    else if (!$("#btn-start").disabled) start();
  } else if (e.key === "p" || e.key === "P") {
    send({ cmd: "pause" });
  } else if (e.key === "e" || e.key === "E" || e.key === "Escape") {
    send({ cmd: "estop" });
  } else if (e.key === "f" || e.key === "F") {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen();
  }
}

init();
