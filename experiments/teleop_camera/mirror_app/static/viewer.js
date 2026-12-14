// A small WebGL viewer for one hand (no libraries): the URDF's link meshes placed with the link transforms the app
// sends. Commanded pose: solid, in the hand's colour; measured pose: white, see-through, drawn over it.
// Drag: turn; wheel: zoom; right-drag or shift-drag: move; double click: the starting view.
"use strict";

const M4 = {
  identity: () => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  // row-major 4x4, p' = M p
  mul(a, b) {
    const o = new Array(16);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[i * 4 + k] * b[k * 4 + j];
      o[i * 4 + j] = s;
    }
    return o;
  },
  transpose(a) {
    const o = new Array(16);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) o[j * 4 + i] = a[i * 4 + j];
    return o;
  },
  perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, 2 * far * near * nf, 0, 0, -1, 0];
  },
  lookAt(eye, target, up) {
    const z = norm(sub(eye, target)), x = norm(cross(up, z)), y = cross(z, x);
    return [x[0], x[1], x[2], -dot(x, eye), y[0], y[1], y[2], -dot(y, eye), z[0], z[1], z[2], -dot(z, eye), 0, 0, 0, 1];
  },
};
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => scale(a, 1 / (Math.hypot(a[0], a[1], a[2]) || 1));

const VS = `
attribute vec3 aPos; attribute vec3 aNormal;
uniform mat4 uModel; uniform mat4 uViewProj;
varying vec3 vNormal;
void main() {
  vNormal = mat3(uModel) * aNormal;
  gl_Position = uViewProj * uModel * vec4(aPos, 1.0);
}`;
const FS = `
precision mediump float;
varying vec3 vNormal;
uniform vec4 uColor; uniform vec3 uLight1; uniform vec3 uLight2;
void main() {
  vec3 n = normalize(vNormal);
  if (!gl_FrontFacing) n = -n;
  float d = 0.35 + 0.55 * max(dot(n, uLight1), 0.0) + 0.25 * max(dot(n, uLight2), 0.0);
  gl_FragColor = vec4(uColor.rgb * d, uColor.a);
}`;

class HandViewer {
  constructor(canvas, color) {
    this.canvas = canvas;
    this.color = color;
    this.show = { command: true, measured: true };
    this.gl = canvas.getContext("webgl", { antialias: true, alpha: false });
    this.meshes = {};        // visual id -> {buf, count}
    this.visuals = [];       // {id, link, origin}
    this.poses = null;
    this.view = null;        // {yaw, pitch, dist, target}
    if (!this.gl) { this.failed = "WebGL is not available"; return; }
    const gl = this.gl;
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    this.prog = p;
    this.loc = {
      pos: gl.getAttribLocation(p, "aPos"), normal: gl.getAttribLocation(p, "aNormal"),
      model: gl.getUniformLocation(p, "uModel"), viewProj: gl.getUniformLocation(p, "uViewProj"),
      color: gl.getUniformLocation(p, "uColor"), l1: gl.getUniformLocation(p, "uLight1"), l2: gl.getUniformLocation(p, "uLight2"),
    };
    this.mouse();
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  async load(hand) {
    if (!this.gl) return;
    let desc;
    for (;;) {  // the app simplifies the meshes once at start (a few seconds)
      desc = await (await fetch(`/api/model/${hand}`)).json();
      if (!desc.loading) break;
      await new Promise(r => setTimeout(r, 1000));
    }
    this.visuals = desc.visuals;
    const gl = this.gl;
    await Promise.all(desc.visuals.map(async v => {
      const data = await (await fetch(`/mesh/${hand}/${v.id}.bin`)).arrayBuffer();
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      this.meshes[v.id] = { buf, count: data.byteLength / 24 };
    }));
    this.draw();
  }

  setPoses(poses) {
    this.poses = poses;
    if (!this.view && poses && poses.command) this.resetView();
    this.draw();
  }

  resetView() {
    const p = this.poses && (this.poses.command || this.poses.measured);
    if (!p) return;
    const at = l => (p[l] ? [p[l][3], p[l][7], p[l][11]] : null);
    // the hand's own frame at this pose: up = palm -> middle finger, side = index -> pinky, out of the palm = up x side
    const palm = at("palm"), mid = at("middle_pp") || at("middle_ap"), index = at("index_pp"), pinky = at("pinky_pp");
    if (palm && mid && index && pinky) {
      const up = norm(sub(mid, palm));
      let side = sub(pinky, index);
      side = norm(sub(side, scale(up, dot(side, up))));
      this.basis = { up, out: cross(up, side), side };
    } else this.basis = { up: [0, 0, 1], out: [1, 0, 0], side: [0, 1, 0] };
    this.up = this.basis.up;
    // centre: the hand's links (not the wrist mount); size: their spread
    const pts = Object.entries(p).filter(([l]) => !/tower|wrist|forearm|mount|root/.test(l)).map(([, m]) => [m[3], m[7], m[11]]);
    const c = scale(pts.reduce(add, [0, 0, 0]), 1 / pts.length);
    const r = Math.max(...pts.map(q => Math.hypot(...sub(q, c))));
    this.home = { yaw: 0.45, pitch: 0.3, dist: Math.max(0.1, r * 4.2), target: add(c, scale(this.basis.up, r * 0.2)) };
    this.view = { ...this.home, target: [...c] };
    this.draw();
  }

  mouse() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener("contextmenu", e => e.preventDefault());
    c.addEventListener("mousedown", e => { drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }; });
    window.addEventListener("mouseup", () => (drag = null));
    window.addEventListener("mousemove", e => {
      if (!drag || !this.view) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.pan) {
        const { right, up } = this.axes();
        const s = this.view.dist * 0.0015;
        this.view.target = add(this.view.target, add(scale(right, -dx * s), scale(up, dy * s)));
      } else {
        this.view.yaw -= dx * 0.01;
        this.view.pitch = Math.max(-1.5, Math.min(1.5, this.view.pitch + dy * 0.01));
      }
      this.draw();
    });
    c.addEventListener("wheel", e => {
      if (!this.view) return;
      e.preventDefault();
      this.view.dist *= Math.exp(e.deltaY * 0.001);
      this.draw();
    }, { passive: false });
    c.addEventListener("dblclick", () => { if (this.home) { this.view = { ...this.home, target: [...this.home.target] }; this.draw(); } });
  }

  // orbit about the hand's frame (resetView): yaw 0 = looking at the palm
  eye() {
    const v = this.view, b = this.basis || { up: [0, 0, 1], out: [1, 0, 0], side: [0, 1, 0] };
    const d = add(add(scale(b.out, Math.cos(v.pitch) * Math.cos(v.yaw)), scale(b.side, Math.cos(v.pitch) * Math.sin(v.yaw))),
                  scale(b.up, Math.sin(v.pitch)));
    // a narrow pane: further away, so the hand fits its width too
    return add(v.target, scale(d, v.dist / Math.min(1, this.aspect || 1)));
  }

  axes() {
    const f = norm(sub(this.view.target, this.eye()));
    const right = norm(cross(f, this.up || [0, 0, 1]));
    return { right, up: cross(right, f) };
  }

  draw() {
    if (this.pending || !this.gl) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; this.render(); });
  }

  render() {
    const gl = this.gl, c = this.canvas;
    const w = Math.round(c.clientWidth * devicePixelRatio), h = Math.round(c.clientHeight * devicePixelRatio);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h);
    this.aspect = w / Math.max(1, h);
    gl.clearColor(0.067, 0.086, 0.114, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.poses || !this.view || !this.visuals.length) return;
    gl.useProgram(this.prog);
    const eye = this.eye();
    const viewProj = M4.mul(M4.perspective(0.7, w / h, 0.005, 5), M4.lookAt(eye, this.view.target, this.up || [0, 0, 1]));
    gl.uniformMatrix4fv(this.loc.viewProj, false, M4.transpose(viewProj));
    const { right, up } = this.axes();
    const toEye = norm(sub(eye, this.view.target));
    gl.uniform3fv(this.loc.l1, norm(add(add(toEye, scale(up, 0.6)), scale(right, 0.3))));
    gl.uniform3fv(this.loc.l2, norm(add(scale(toEye, -0.4), scale(up, -0.8))));
    gl.enable(gl.DEPTH_TEST);
    gl.enableVertexAttribArray(this.loc.pos);
    gl.enableVertexAttribArray(this.loc.normal);

    const pass = (pose, color, ghost) => {
      if (!pose) return;
      if (ghost) {
        gl.enable(gl.POLYGON_OFFSET_FILL);  // in front where it coincides with the commanded pose
        gl.polygonOffset(-1, -2);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
      } else {
        gl.disable(gl.POLYGON_OFFSET_FILL);
        gl.disable(gl.BLEND);
        gl.depthMask(true);
      }
      gl.uniform4fv(this.loc.color, color);
      for (const v of this.visuals) {
        const T = pose[v.link], mesh = this.meshes[v.id];
        if (!T || !mesh) continue;
        gl.uniformMatrix4fv(this.loc.model, false, M4.transpose(M4.mul(T, v.origin)));
        gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buf);
        gl.vertexAttribPointer(this.loc.pos, 3, gl.FLOAT, false, 24, 0);
        gl.vertexAttribPointer(this.loc.normal, 3, gl.FLOAT, false, 24, 12);
        gl.drawArrays(gl.TRIANGLES, 0, mesh.count);
      }
    };
    // not following: the camera's pose as a grey preview (nothing is sent to the hand)
    const cmdColor = this.preview ? [0.42, 0.45, 0.5, 1] : this.color;
    if (this.show.command) pass(this.poses.command, cmdColor, false);
    if (this.show.measured) pass(this.poses.measured, this.show.command ? [1, 1, 1, 0.33] : [0.85, 0.87, 0.9, 1], this.show.command);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.disable(gl.POLYGON_OFFSET_FILL);
  }
}

window.HandViewer = HandViewer;
