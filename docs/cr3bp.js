// this file essentially implements another cr3bp simulator with RK4
// for creating the background animation

const canvas = document.getElementById("cr3bp-canvas");
const ctx = canvas.getContext("2d");

// exaggerated mass ratio for clear visual balance across the screen
const MU = 0.08;
const VIEW_X = 1.65; // Half-width in dimensionless synodic units

let width, height, scale, cx, cy;
let bgBuffer = document.createElement("canvas");
let bgCtx = bgBuffer.getContext("2d");

// coordinate transforms (synodic <-> screen pixels)
const toScreenX = (x) => cx + x * scale;
const toScreenY = (y) => cy - y * scale;

// effective potential Omega(x, y)
function omega(x, y) {
  const r1 = Math.hypot(x + MU, y);
  const r2 = Math.hypot(x - (1 - MU), y);
  return 0.5 * (x * x + y * y) + (1 - MU) / r1 + MU / r2;
}

// rotating-frame accelerations (ddx, ddy)
function accel(x, y, vx, vy) {
  const dx1 = x + MU;
  const dx2 = x - (1 - MU);
  const r1_3 = Math.pow(dx1 * dx1 + y * y, 1.5);
  const r2_3 = Math.pow(dx2 * dx2 + y * y, 1.5);

  const ax = 2 * vy + x - ((1 - MU) * dx1) / r1_3 - (MU * dx2) / r2_3;
  const ay = -2 * vx + y - ((1 - MU) * y) / r1_3 - (MU * y) / r2_3;
  return [ax, ay];
}

// 4th-Order Runge-Kutta step
function rk4Step(p, dt) {
  const { x, y, vx, vy } = p;

  const [ax1, ay1] = accel(x, y, vx, vy);
  const [ax2, ay2] = accel(x + 0.5 * dt * vx, y + 0.5 * dt * vy, vx + 0.5 * dt * ax1, vy + 0.5 * dt * ay1);
  const [ax3, ay3] = accel(x + 0.5 * dt * (vx + 0.5 * dt * ax1), y + 0.5 * dt * (vy + 0.5 * dt * ay1), vx + 0.5 * dt * ax2, vy + 0.5 * dt * ay2);
  const [ax4, ay4] = accel(x + dt * (vx + 0.5 * dt * ax2), y + dt * (vy + 0.5 * dt * ay2), vx + dt * ax3, vy + dt * ay3);

  p.x += (dt / 6) * (vx + 2 * (vx + 0.5 * dt * ax1) + 2 * (vx + 0.5 * dt * ax2) + (vx + dt * ax3));
  p.y += (dt / 6) * (vy + 2 * (vy + 0.5 * dt * ay1) + 2 * (vy + 0.5 * dt * ay2) + (vy + dt * ay3));
  p.vx += (dt / 6) * (ax1 + 2 * ax2 + 2 * ax3 + ax4);
  p.vy += (dt / 6) * (ay1 + 2 * ay2 + 2 * ay3 + ay4);
}

// find collinear Lagrange point x-coordinate via bisection
function findCollinearL(a, b) {
  const f = (x) =>
    x - ((1 - MU) * (x + MU)) / Math.pow(Math.abs(x + MU), 3) - (MU * (x - (1 - MU))) / Math.pow(Math.abs(x - (1 - MU)), 3);
  for (let i = 0; i < 60; i++) {
    const m = 0.5 * (a + b);
    f(a) * f(m) <= 0 ? (b = m) : (a = m);
  }
  return 0.5 * (a + b);
}

const L1_X = findCollinearL(0.2, 1 - MU - 0.05);
const L2_X = findCollinearL(1 - MU + 0.05, 1.6);
const L3_X = findCollinearL(-1.5, -0.5);
const L4_X = 0.5 - MU;
const L4_Y = Math.sqrt(3) / 2;

// pre-render static zero-velocity curves and lagrange markers onto offscreen buffer
function renderStaticBackdrop() {
  bgBuffer.width = width;
  bgBuffer.height = height;
  bgCtx.clearRect(0, 0, width, height);

  const wL1 = omega(L1_X, 0);
  const wL2 = omega(L2_X, 0);
  const wL3 = omega(L3_X, 0);
  const wL4 = omega(L4_X, L4_Y);

  const levels = [
    wL4 + 0.01,
    0.5 * (wL4 + wL3),
    wL3,
    wL2,
    wL1,
    wL1 + 0.05,
    wL1 + 0.14,
    wL1 + 0.28,
  ];

  // marching-squares style segment extraction on a lightweight grid
  const cols = 180;
  const rows = Math.round(cols * (height / width));
  const xMax = VIEW_X;
  const yMax = VIEW_X * (height / width);
  const dx = (2 * xMax) / cols;
  const dy = (2 * yMax) / rows;

  const grid = Array.from({ length: rows + 1 }, (_, r) =>
    Array.from({ length: cols + 1 }, (_, c) => omega(-xMax + c * dx, yMax - r * dy))
  );

  levels.forEach((lvl) => {
    const isCritical = Math.abs(lvl - wL1) < 1e-4 || Math.abs(lvl - wL2) < 1e-4;
    bgCtx.strokeStyle = isCritical ? "rgba(125, 211, 252, 0.24)" : "rgba(56, 189, 248, 0.11)";
    bgCtx.lineWidth = isCritical ? 1.15 : 0.8;
    bgCtx.beginPath();

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v0 = grid[r][c] - lvl;
        const v1 = grid[r][c + 1] - lvl;
        const v2 = grid[r + 1][c + 1] - lvl;
        const v3 = grid[r + 1][c] - lvl;

        const pts = [];
        const x0 = -xMax + c * dx;
        const y0 = yMax - r * dy;

        if (v0 * v1 < 0) pts.push([x0 + (dx * Math.abs(v0)) / (Math.abs(v0) + Math.abs(v1)), y0]);
        if (v1 * v2 < 0) pts.push([x0 + dx, y0 - (dy * Math.abs(v1)) / (Math.abs(v1) + Math.abs(v2))]);
        if (v2 * v3 < 0) pts.push([x0 + (dx * Math.abs(v3)) / (Math.abs(v2) + Math.abs(v3)), y0 - dy]);
        if (v3 * v0 < 0) pts.push([x0, y0 - (dy * Math.abs(v0)) / (Math.abs(v0) + Math.abs(v3))]);

        if (pts.length === 2) {
          bgCtx.moveTo(toScreenX(pts[0][0]), toScreenY(pts[0][1]));
          bgCtx.lineTo(toScreenX(pts[1][0]), toScreenY(pts[1][1]));
        }
      }
    }
    bgCtx.stroke();
  });

  // draw Lagrange crosshairs (L1 - L5)
  const lagrangePts = [
    [L1_X, 0],
    [L2_X, 0],
    [L3_X, 0],
    [L4_X, L4_Y],
    [L4_X, -L4_Y],
  ];

  bgCtx.strokeStyle = "rgba(251, 191, 36, 0.35)";
  bgCtx.lineWidth = 1;
  lagrangePts.forEach(([lx, ly]) => {
    const sx = toScreenX(lx);
    const sy = toScreenY(ly);
    bgCtx.beginPath();
    bgCtx.moveTo(sx - 4, sy);
    bgCtx.lineTo(sx + 4, sy);
    bgCtx.moveTo(sx, sy - 4);
    bgCtx.lineTo(sx, sy + 4);
    bgCtx.stroke();
  });

  // draw Primaries (m1, m2) with subtle halos
  const primaries = [
    { x: -MU, r: 5.5, halo: 18 },
    { x: 1 - MU, r: 3.2, halo: 11 },
  ];
  primaries.forEach((body) => {
    const sx = toScreenX(body.x);
    const sy = toScreenY(0);
    bgCtx.fillStyle = "rgba(56, 189, 248, 0.12)";
    bgCtx.beginPath();
    bgCtx.arc(sx, sy, body.halo, 0, Math.PI * 2);
    bgCtx.fill();

    bgCtx.fillStyle = "rgba(125, 211, 252, 0.55)";
    bgCtx.beginPath();
    bgCtx.arc(sx, sy, body.r, 0, Math.PI * 2);
    bgCtx.fill();
  });
}

// spawn a test particle near interesting orbital regimes (halo/lyapunov/horseshoe)
function spawnParticle() {
  const mode = Math.random();
  let x, y, vx, vy;

  if (mode < 0.45) {
    // near L1 / L2 gateway trajectories
    const nearL1 = Math.random() < 0.5;
    x = (nearL1 ? L1_X : L2_X) + (Math.random() - 0.5) * 0.08;
    y = (Math.random() - 0.5) * 0.16;
    vx = (Math.random() - 0.5) * 0.12;
    vy = (nearL1 ? 1 : -1) * (0.18 + Math.random() * 0.18);
  } else if (mode < 0.75) {
    // tadpole / Horseshoe orbits near L4/L5
    const sign = Math.random() < 0.5 ? 1 : -1;
    x = L4_X + (Math.random() - 0.5) * 0.25;
    y = sign * (L4_Y + (Math.random() - 0.5) * 0.2);
    vx = sign * (0.04 + Math.random() * 0.06);
    vy = (Math.random() - 0.5) * 0.06;
  } else {
    // retrograde / Prograde orbits around primary m1
    const r = 0.28 + Math.random() * 0.38;
    const theta = Math.random() * Math.PI * 2;
    const vCircular = Math.sqrt((1 - MU) / r) - r; // Synodic tangential speed
    x = -MU + r * Math.cos(theta);
    y = r * Math.sin(theta);
    vx = -vCircular * Math.sin(theta) + (Math.random() - 0.5) * 0.08;
    vy = vCircular * Math.cos(theta) + (Math.random() - 0.5) * 0.08;
  }

  return {
    x,
    y,
    vx,
    vy,
    trail: [],
    maxTrail: 55 + Math.floor(Math.random() * 45),
    life: 0,
    maxLife: 500 + Math.floor(Math.random() * 400),
    isAmber: Math.random() < 0.22,
  };
}

const particles = Array.from({ length: 42 }, spawnParticle);

function resize() {
  width = canvas.width = window.innerWidth;
  height = canvas.height = window.innerHeight;
  cx = width * 0.52; // Slight shift so the two primaries sit balanced on screen
  cy = height * 0.5;
  scale = Math.max(width / (2 * VIEW_X), height / (1.55 * VIEW_X));
  renderStaticBackdrop();
}

function animate() {
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(bgBuffer, 0, 0);

  const dt = 0.0045;

  particles.forEach((p, idx) => {
    // advance physics 2 sub-steps per frame for smooth curves
    for (let s = 0; s < 2; s++) {
      rk4Step(p, dt);
    }

    p.trail.push([p.x, p.y]);
    if (p.trail.length > p.maxTrail) p.trail.shift();
    p.life++;

    // respawn if particle escapes frame, collides with a primary, or expires
    const r1 = Math.hypot(p.x + MU, p.y);
    const r2 = Math.hypot(p.x - (1 - MU), p.y);
    if (r1 < 0.045 || r2 < 0.025 || Math.abs(p.x) > 2.2 || Math.abs(p.y) > 1.6 || p.life > p.maxLife) {
      particles[idx] = spawnParticle();
      return;
    }

    // draw fading trajectory trail
    if (p.trail.length > 1) {
      for (let i = 1; i < p.trail.length; i++) {
        const alpha = (i / p.trail.length) * (p.isAmber ? 0.32 : 0.28);
        ctx.strokeStyle = p.isAmber
          ? `rgba(251, 191, 36, ${alpha})`
          : `rgba(56, 189, 248, ${alpha})`;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(toScreenX(p.trail[i - 1][0]), toScreenY(p.trail[i - 1][1]));
        ctx.lineTo(toScreenX(p.trail[i][0]), toScreenY(p.trail[i][1]));
        ctx.stroke();
      }
    }

    // draw glowing particle head
    const hx = toScreenX(p.x);
    const hy = toScreenY(p.y);
    ctx.fillStyle = p.isAmber ? "rgba(251, 191, 36, 0.7)" : "rgba(125, 211, 252, 0.75)";
    ctx.beginPath();
    ctx.arc(hx, hy, 1.6, 0, Math.PI * 2);
    ctx.fill();
  });

  requestAnimationFrame(animate);
}

window.addEventListener("resize", resize);
resize();
animate();
