"""Interactive 3D Hologram Viewer (Human & Mouse) — self-contained HTML5 Canvas 3D engine.

Zero external CDN dependencies: works instantaneously online or offline with
drag-to-orbit, scroll-to-zoom, live scanline sweep, beating heart, glowing
liver/kidneys colored by toxicity risk, and projected HUD callouts.
"""

from __future__ import annotations

import json


def build_hologram_html(
    species: str,
    liver_score: float,
    heart_score: float,
    kidney_score: float,
    compound_count: int = 1,
    has_ddi: bool = False,
    height_px: int = 470,
) -> str:
    payload = {
        "species": species,
        "liver": round(float(liver_score), 1),
        "heart": round(float(heart_score), 1),
        "kidney": round(float(kidney_score), 1),
        "compoundCount": int(compound_count),
        "hasDDI": bool(has_ddi),
    }
    data_json = json.dumps(payload)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%; overflow: hidden;
    background: radial-gradient(circle at 50% 42%, #0d1b32 0%, #070d1a 58%, #040812 100%);
    font-family: Inter, system-ui, -apple-system, sans-serif;
    color: #e2e8f0;
  }}
  .wrap {{
    position: relative;
    width: 100%;
    height: {height_px}px;
    border: 1px solid rgba(34, 211, 238, 0.28);
    border-radius: 16px;
    overflow: hidden;
    box-shadow: inset 0 0 42px rgba(34, 211, 238, 0.08), 0 0 24px rgba(2, 6, 23, 0.65);
  }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .hud-top {{
    position: absolute; top: 12px; left: 14px; right: 14px;
    display: flex; justify-content: space-between; align-items: center;
    pointer-events: none;
  }}
  .badge {{
    font-size: 11px; letter-spacing: 0.09em; text-transform: uppercase;
    font-weight: 700; padding: 5px 10px; border-radius: 999px;
    background: rgba(6, 15, 30, 0.72);
    border: 1px solid rgba(34, 211, 238, 0.35);
    color: #67e8f9;
    backdrop-filter: blur(8px);
  }}
  .badge.ddi {{
    border-color: rgba(244, 63, 94, 0.6);
    color: #fda4af;
    background: rgba(76, 5, 25, 0.55);
  }}
  .hud-bottom {{
    position: absolute; bottom: 10px; left: 14px; right: 14px;
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11px; color: #94a3b8;
  }}
  .controls {{ display: flex; gap: 6px; }}
  .btn {{
    pointer-events: auto;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: rgba(15, 23, 42, 0.78);
    color: #cbd5e1;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 11px;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .btn:hover {{ border-color: #22d3ee; color: #67e8f9; }}
  .btn.active {{ border-color: #22d3ee; background: rgba(34, 211, 238, 0.16); color: #67e8f9; }}
  .scanlines {{
    pointer-events: none; position: absolute; inset: 0;
    background: repeating-linear-gradient(
      to bottom,
      rgba(255,255,255,0.015) 0px,
      rgba(255,255,255,0.015) 1px,
      transparent 1px,
      transparent 4px
    );
  }}
</style>
</head>
<body>
<div class="wrap">
  <canvas id="holo"></canvas>
  <div class="scanlines"></div>
  <div class="hud-top">
    <div class="badge" id="titleBadge">3D BIO-HOLOGRAM • {species.upper()}</div>
    <div class="badge {'ddi' if has_ddi else ''}" id="statusBadge">
      {'⚠ DDI SYNERGY ACTIVE' if has_ddi else f'{compound_count} AGENT(S) LOADED'}
    </div>
  </div>
  <div class="hud-bottom">
    <span>Drag to rotate • Scroll to zoom</span>
    <div class="controls">
      <button class="btn {'active' if species.lower() == 'human' else ''}" id="btnHuman">Human</button>
      <button class="btn {'active' if species.lower() == 'mouse' else ''}" id="btnMouse">Mouse</button>
      <button class="btn active" id="btnSpin">Auto-Spin</button>
    </div>
  </div>
</div>

<script>
(() => {{
  const DATA = {data_json};
  const canvas = document.getElementById('holo');
  const ctx = canvas.getContext('2d');
  const titleBadge = document.getElementById('titleBadge');
  const btnHuman = document.getElementById('btnHuman');
  const btnMouse = document.getElementById('btnMouse');
  const btnSpin = document.getElementById('btnSpin');

  let mode = DATA.species.toLowerCase() === 'mouse' ? 'mouse' : 'human';
  let yaw = mode === 'mouse' ? 0.55 : 0.25;
  let pitch = -0.14;
  let zoom = 1.0;
  let autoSpin = true;
  let dragging = false;
  let lastX = 0, lastY = 0;

  function resize() {{
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }}
  window.addEventListener('resize', resize);
  resize();

  function riskColor(score) {{
    if (score < 35) return {{ rgb: '16, 185, 129', hex: '#10b981', label: 'LOW' }};
    if (score < 65) return {{ rgb: '245, 158, 11', hex: '#f59e0b', label: 'MOD' }};
    return {{ rgb: '244, 63, 94', hex: '#f43f5e', label: 'HIGH' }};
  }}

  function setMode(m) {{
    mode = m;
    btnHuman.classList.toggle('active', m === 'human');
    btnMouse.classList.toggle('active', m === 'mouse');
    titleBadge.textContent = '3D BIO-HOLOGRAM • ' + m.toUpperCase();
    yaw = m === 'mouse' ? 0.55 : 0.25;
  }}
  btnHuman.onclick = () => setMode('human');
  btnMouse.onclick = () => setMode('mouse');
  btnSpin.onclick = () => {{
    autoSpin = !autoSpin;
    btnSpin.classList.toggle('active', autoSpin);
  }};

  canvas.addEventListener('pointerdown', (e) => {{
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  }});
  canvas.addEventListener('pointermove', (e) => {{
    if (!dragging) return;
    yaw += (e.clientX - lastX) * 0.011;
    pitch = Math.max(-0.8, Math.min(0.8, pitch + (e.clientY - lastY) * 0.008));
    lastX = e.clientX; lastY = e.clientY;
  }});
  canvas.addEventListener('pointerup', () => dragging = false);
  canvas.addEventListener('wheel', (e) => {{
    e.preventDefault();
    zoom = Math.max(0.68, Math.min(1.55, zoom - e.deltaY * 0.0008));
  }}, {{ passive: false }});

  // Projection helper
  function project(x, y, z, w, h) {{
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const fov = 4.6;
    const scale = (Math.min(w, h) * 0.34 * zoom) * (fov / (fov + z2 + 2.2));
    return {{ x: w / 2 + x1 * scale, y: h * 0.52 - y2 * scale, s: scale, z: z2 }};
  }}

  function buildRing(cy, rx, rz, segs = 28, cx = 0, cz = 0) {{
    const pts = [];
    for (let i = 0; i <= segs; i++) {{
      const a = (i / segs) * Math.PI * 2;
      pts.push([cx + Math.cos(a) * rx, cy, cz + Math.sin(a) * rz]);
    }}
    return pts;
  }}

  function buildSphereLines(cx, cy, cz, rx, ry, rz, latN = 5, lonN = 8) {{
    const lines = [];
    for (let i = 1; i < latN; i++) {{
      const phi = (i / latN) * Math.PI - Math.PI / 2;
      const rr = Math.cos(phi), yy = cy + Math.sin(phi) * ry;
      lines.push(buildRing(yy, rx * rr, rz * rr, 20, cx, cz));
    }}
    for (let j = 0; j < lonN; j++) {{
      const th = (j / lonN) * Math.PI * 2;
      const pts = [];
      for (let i = 0; i <= 16; i++) {{
        const phi = (i / 16) * Math.PI - Math.PI / 2;
        pts.push([cx + Math.cos(phi) * Math.cos(th) * rx, cy + Math.sin(phi) * ry, cz + Math.cos(phi) * Math.sin(th) * rz]);
      }}
      lines.push(pts);
    }}
    return lines;
  }}

  // Build Human geometry
  function humanGeometry() {{
    const lines = [];
    // Head
    lines.push(...buildSphereLines(0, 1.48, 0, 0.25, 0.30, 0.26, 5, 8));
    // Neck
    lines.push(buildRing(1.16, 0.12, 0.12, 16));
    lines.push(buildRing(1.04, 0.14, 0.13, 16));
    // Torso slices
    const torso = [
      [0.98, 0.44, 0.20], [0.80, 0.41, 0.22], [0.58, 0.37, 0.21],
      [0.36, 0.33, 0.19], [0.16, 0.30, 0.18], [-0.04, 0.34, 0.20],
      [-0.22, 0.38, 0.21], [-0.36, 0.34, 0.19],
    ];
    torso.forEach(([y, rx, rz]) => lines.push(buildRing(y, rx, rz, 24)));
    // Vertical meridian ribs on torso
    for (let a of [0, Math.PI / 3, (2 * Math.PI) / 3, Math.PI, (4 * Math.PI) / 3, (5 * Math.PI) / 3]) {{
      lines.push(torso.map(([y, rx, rz]) => [Math.cos(a) * rx, y, Math.sin(a) * rz]));
    }}
    // Arms (L & R)
    [-1, 1].forEach(side => {{
      const pts = [
        [side * 0.44, 0.96, 0], [side * 0.57, 0.62, 0.02],
        [side * 0.66, 0.24, 0.05], [side * 0.72, -0.14, 0.09],
      ];
      lines.push(pts);
      lines.push(buildRing(0.62, 0.09, 0.09, 12, side * 0.57, 0.02));
      lines.push(buildRing(0.24, 0.075, 0.075, 12, side * 0.66, 0.05));
      lines.push(buildRing(-0.14, 0.06, 0.05, 10, side * 0.72, 0.09));
    }});
    // Legs (L & R)
    [-1, 1].forEach(side => {{
      const lpts = [
        [side * 0.20, -0.34, 0], [side * 0.22, -0.82, 0.03],
        [side * 0.21, -1.32, 0], [side * 0.22, -1.52, 0.09],
      ];
      lines.push(lpts);
      lines.push(buildRing(-0.62, 0.13, 0.13, 12, side * 0.21, 0.02));
      lines.push(buildRing(-1.05, 0.10, 0.10, 12, side * 0.21, 0.01));
      lines.push(buildRing(-1.38, 0.075, 0.075, 10, side * 0.21, 0));
    }});
    const organs = [
      {{ name: 'Heart (hERG)', score: DATA.heart, pos: [0.08, 0.66, 0.06], rx: 0.12, ry: 0.14, rz: 0.11, labelOff: [0.95, 0.85, 0] }},
      {{ name: 'Liver (DILI)', score: DATA.liver, pos: [-0.14, 0.34, 0.08], rx: 0.20, ry: 0.12, rz: 0.12, labelOff: [-1.05, 0.36, 0] }},
      {{ name: 'Kidneys (PK)', score: DATA.kidney, pos: [0.0, 0.10, -0.06], dual: true, rx: 0.08, ry: 0.12, rz: 0.07, labelOff: [0.95, 0.02, 0] }},
    ];
    return {{ lines, organs, baseY: -1.56 }};
  }}

  // Build Mouse geometry (horizontal quadrupedal stylized hologram)
  function mouseGeometry() {{
    const lines = [];
    // Body ellipsoid rings along Z (front-to-back)
    const slices = [
      [1.05, 0.04, 0.04, -0.08],   // snout tip
      [0.86, 0.14, 0.13, -0.06],   // nose
      [0.64, 0.24, 0.22, -0.01],   // head
      [0.42, 0.28, 0.25, 0.02],    // neck
      [0.18, 0.38, 0.34, 0.05],    // chest
      [-0.12, 0.48, 0.42, 0.06],   // mid torso
      [-0.44, 0.50, 0.43, 0.04],   // abdomen
      [-0.72, 0.38, 0.34, -0.02],  // rump
      [-0.90, 0.18, 0.16, -0.08],  // tail base
    ];
    slices.forEach(([z, rx, ry, cy]) => {{
      const ring = [];
      for (let i = 0; i <= 22; i++) {{
        const a = (i / 22) * Math.PI * 2;
        ring.push([Math.cos(a) * rx, cy + Math.sin(a) * ry, z]);
      }}
      lines.push(ring);
    }});
    // Spine & belly longitudinal ribs
    for (let a of [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2]) {{
      lines.push(slices.map(([z, rx, ry, cy]) => [Math.cos(a) * rx, cy + Math.sin(a) * ry, z]));
    }}
    // Rounded Ears (L & R)
    [-1, 1].forEach(side => {{
      lines.push(...buildSphereLines(side * 0.24, 0.24, 0.58, 0.14, 0.17, 0.05, 3, 4));
    }});
    // Whiskers
    [-1, 1].forEach(side => {{
      lines.push([[side * 0.08, -0.07, 0.94], [side * 0.36, -0.04, 1.00]]);
      lines.push([[side * 0.08, -0.09, 0.92], [side * 0.36, -0.14, 0.96]]);
    }});
    // Curved sweeping tail
    const tail = [];
    for (let i = 0; i <= 24; i++) {{
      const t = i / 24;
      tail.push([Math.sin(t * 2.8) * 0.32, -0.10 - Math.sin(t * Math.PI) * 0.18, -0.88 - t * 1.15]);
    }}
    lines.push(tail);
    // 4 short limbs
    [[-0.26, 0.22], [0.26, 0.22], [-0.30, -0.50], [0.30, -0.50]].forEach(([x, z]) => {{
      lines.push([[x, -0.22, z], [x * 1.08, -0.44, z + 0.04], [x * 1.12, -0.46, z + 0.18]]);
    }});

    const organs = [
      {{ name: 'Heart (hERG)', score: DATA.heart, pos: [0.06, 0.04, 0.20], rx: 0.11, ry: 0.10, rz: 0.11, labelOff: [0.82, 0.55, 0.22] }},
      {{ name: 'Liver (DILI)', score: DATA.liver, pos: [-0.08, -0.02, -0.10], rx: 0.20, ry: 0.12, rz: 0.16, labelOff: [-0.88, 0.30, -0.10] }},
      {{ name: 'Kidneys (PK)', score: DATA.kidney, pos: [0.0, -0.02, -0.42], dual: true, rx: 0.08, ry: 0.09, rz: 0.10, labelOff: [0.82, -0.12, -0.42] }},
    ];
    return {{ lines, organs, baseY: -0.52 }};
  }}

  const particles = Array.from({{ length: 44 }}, () => ({{
    x: (Math.random() - 0.5) * 2.8,
    y: (Math.random() - 0.5) * 2.8,
    z: (Math.random() - 0.5) * 2.8,
    v: 0.002 + Math.random() * 0.005,
    r: 1 + Math.random() * 1.6,
  }}));

  function drawPolyline(pts, w, h, stroke, width = 1.0) {{
    ctx.beginPath();
    pts.forEach((p, idx) => {{
      const pr = project(p[0], p[1], p[2], w, h);
      if (idx === 0) ctx.moveTo(pr.x, pr.y);
      else ctx.lineTo(pr.x, pr.y);
    }});
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    ctx.stroke();
  }}

  function frame(ts) {{
    const t = ts * 0.001;
    if (autoSpin && !dragging) yaw += 0.0065;

    const w = canvas.getBoundingClientRect().width;
    const h = canvas.getBoundingClientRect().height;
    ctx.clearRect(0, 0, w, h);

    const geom = mode === 'mouse' ? mouseGeometry() : humanGeometry();

    // Holographic pedestal grid rings
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (let r = 0.55; r <= 1.55; r += 0.34) {{
      drawPolyline(buildRing(geom.baseY, r, r, 48), w, h, 'rgba(34, 211, 238, 0.14)', 1.0);
    }}
    for (let i = 0; i < 8; i++) {{
      const a = (i / 8) * Math.PI * 2;
      drawPolyline([[0, geom.baseY, 0], [Math.cos(a) * 1.55, geom.baseY, Math.sin(a) * 1.55]], w, h, 'rgba(34, 211, 238, 0.10)', 1.0);
    }}

    // Floating bio-particles
    particles.forEach(p => {{
      p.y += p.v;
      if (p.y > 1.7) p.y = -1.6;
      const pr = project(p.x, p.y, p.z, w, h);
      ctx.fillStyle = 'rgba(103, 232, 249, 0.25)';
      ctx.beginPath();
      ctx.arc(pr.x, pr.y, p.r, 0, Math.PI * 2);
      ctx.fill();
    }});

    // Wireframe body silhouette
    geom.lines.forEach(pts => {{
      drawPolyline(pts, w, h, 'rgba(34, 211, 238, 0.26)', 1.05);
    }});

    // Animated vertical holographic scan ring
    const scanSpan = mode === 'mouse' ? 0.65 : 1.55;
    const scanY = Math.sin(t * 1.15) * scanSpan;
    const scanR = mode === 'mouse' ? 0.92 : 0.72;
    drawPolyline(buildRing(scanY, scanR, scanR, 42), w, h, 'rgba(103, 232, 249, 0.42)', 1.8);

    // Draw glowing organs
    const callouts = [];
    geom.organs.forEach(org => {{
      const rc = riskColor(org.score);
      const isHeart = org.name.includes('Heart');
      const pulse = isHeart ? 1 + 0.12 * Math.pow(Math.max(0, Math.sin(t * (org.score > 60 ? 6.5 : 4.0))), 4)
                            : 1 + 0.04 * Math.sin(t * 2.2 + org.pos[0] * 3);

      const centers = org.dual
        ? [[org.pos[0] - (mode === 'mouse' ? 0.17 : 0.15), org.pos[1], org.pos[2]],
           [org.pos[0] + (mode === 'mouse' ? 0.17 : 0.15), org.pos[1], org.pos[2]]]
        : [org.pos];

      centers.forEach(c => {{
        const pr = project(c[0], c[1], c[2], w, h);
        const rad = Math.max(8, org.rx * pr.s * 1.55 * pulse);
        const g = ctx.createRadialGradient(pr.x, pr.y, rad * 0.1, pr.x, pr.y, rad * 1.9);
        g.addColorStop(0, `rgba(${{rc.rgb}}, 0.85)`);
        g.addColorStop(0.45, `rgba(${{rc.rgb}}, 0.32)`);
        g.addColorStop(1, `rgba(${{rc.rgb}}, 0)`);
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(pr.x, pr.y, rad * 1.9, 0, Math.PI * 2);
        ctx.fill();

        // Crisp organ wireframe shell
        const shell = buildSphereLines(c[0], c[1], c[2], org.rx * pulse, org.ry * pulse, org.rz * pulse, 4, 5);
        shell.forEach(spts => drawPolyline(spts, w, h, `rgba(${{rc.rgb}}, 0.80)`, 1.1));
      }});

      const anchor = project(org.pos[0], org.pos[1], org.pos[2], w, h);
      const lbl = project(org.labelOff[0], org.labelOff[1], org.labelOff[2], w, h);
      callouts.push({{ anchor, lbl, org, rc }});
    }});
    ctx.restore();

    // Draw HUD callouts (normal blending so text is razor-sharp)
    callouts.forEach(({{ anchor, lbl, org, rc }}) => {{
      const lx = Math.max(66, Math.min(w - 66, lbl.x));
      const ly = Math.max(58, Math.min(h - 52, lbl.y));

      ctx.beginPath();
      ctx.moveTo(anchor.x, anchor.y);
      ctx.lineTo(lx, ly);
      ctx.strokeStyle = `rgba(${{rc.rgb}}, 0.65)`;
      ctx.lineWidth = 1.1;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      const bw = 114, bh = 38;
      const bx = lx - bw / 2, by = ly - bh / 2;
      ctx.fillStyle = 'rgba(6, 12, 24, 0.82)';
      ctx.strokeStyle = `rgba(${{rc.rgb}}, 0.80)`;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 8);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#e2e8f0';
      ctx.font = '700 10.5px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(org.name, lx, ly - 3);

      ctx.fillStyle = rc.hex;
      ctx.font = '700 11px Inter, system-ui, sans-serif';
      ctx.fillText(`${{org.score.toFixed(1)}}% • ${{rc.label}}`, lx, ly + 12);
    }});

    requestAnimationFrame(frame);
  }}
  requestAnimationFrame(frame);
}})();
</script>
</body>
</html>
"""
