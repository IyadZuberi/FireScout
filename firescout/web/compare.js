// Side-by-side: what the robot knows (built live from its own sensors) vs the real building (hidden from the robot).
// Plain 2D canvas, no dependencies. app.js feeds it scene + state; it only reads, never commands.
(() => {
  const css = getComputedStyle(document.documentElement);
  const V = (n, d) => css.getPropertyValue(n).trim() || d;
  const col = { robot: V('--robot', '#5fd3ff'), person: V('--person', '#ffc93c'), crew: V('--crew', '#43d675'),
    fire: V('--fire', '#ff4d3d'), voice: V('--voice', '#c08cff'), text: V('--text', '#ecebe8'), text2: V('--text-2', '#b9b7b1') };
  const root = document.getElementById('compare');
  const kc = document.getElementById('cmp-know'), tc = document.getElementById('cmp-truth');
  const statsEl = document.getElementById('cmp-stats');
  const stale = document.getElementById('cmp-stale');
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let sc = null, last = null, frozen = null, shown = false, raf = 0, trail = [];
  const found = new Map();            // thing index -> sim time first matched by a track
  const firstSeen = new Map();        // track id -> wall time (for the ping when something new is found)
  let know = null, knowOk = false, fetchedAt = 0, loading = false;
  function refreshKnow() {   // load into a fresh Image and swap on load, so drawing never sees a half-loaded picture
    if (loading) return; loading = true; fetchedAt = performance.now();
    const nxt = new Image();
    nxt.onload = () => { know = nxt; knowOk = true; loading = false; };
    nxt.onerror = () => { loading = false; };
    nxt.src = `/feed/know.png?${Date.now()}`;
  }
  const mmss = (t) => `${String(Math.floor(t / 60)).padStart(2, '0')}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

  function fit(c) {
    const dpr = devicePixelRatio || 1, r = c.getBoundingClientRect();
    const w = Math.max(10, Math.round(r.width * dpr)), h = Math.max(10, Math.round(r.height * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    return [w, h, dpr];
  }
  function xf(w, h) {
    const m = 10, s = Math.min((w - 2 * m) / sc.width, (h - 2 * m) / sc.height);
    const ox = (w - sc.width * s) / 2, oy = (h - sc.height * s) / 2;
    return { s, X: (x) => ox + x * s, Y: (y) => oy + (sc.height - y) * s, ox, oy };
  }
  function robotShape(g, T, r, dpr, t, withCone) {
    const x = T.X(r.x), y = T.Y(r.y), a = -r.yaw;
    if (withCone) {
      g.save(); g.translate(x, y); g.rotate(a);
      g.fillStyle = 'rgba(95,211,255,.13)'; g.beginPath(); g.moveTo(0, 0);
      g.arc(0, 0, 4 * T.s, -0.497, 0.497); g.closePath(); g.fill();
      if (!calm) {   // radar ping: a ring leaving the robot every 1.6 s, out to its 6 m range
        const k = (t % 1.6) / 1.6; g.strokeStyle = `rgba(95,211,255,${0.28 * (1 - k)})`; g.lineWidth = 1.5 * dpr;
        g.beginPath(); g.arc(0, 0, 6 * T.s * k, 0, 7); g.stroke();
      }
      g.restore();
    }
    g.save(); g.translate(x, y); g.rotate(a); g.fillStyle = col.robot; g.strokeStyle = '#08080a'; g.lineWidth = 1.5 * dpr;
    const q = Math.max(6 * dpr, 0.35 * T.s);
    g.beginPath(); g.moveTo(q, 0); g.lineTo(-q * 0.8, q * 0.7); g.lineTo(-q * 0.8, -q * 0.7); g.closePath(); g.fill(); g.stroke(); g.restore();
  }
  function tag(g, text, x, y, color, dpr) {
    g.font = `600 ${11 * dpr}px IBM Plex Sans, system-ui, sans-serif`; g.textBaseline = 'middle';
    const w = g.measureText(text).width + 8 * dpr;
    g.fillStyle = 'rgba(8,8,10,.82)'; g.fillRect(x - w / 2, y - 8 * dpr, w, 16 * dpr);
    g.fillStyle = color; g.textAlign = 'center'; g.fillText(text, x, y + 0.5);
  }
  function fireGlow(g, T, f, t, dpr) {
    const x = T.X(f[0]), y = T.Y(f[1]), r = (0.55 + (calm ? 0 : 0.06 * Math.sin(t * 7 + f[0]))) * T.s;
    const gr = g.createRadialGradient(x, y, 0, x, y, r * 1.9);
    gr.addColorStop(0, 'rgba(255,120,40,.95)'); gr.addColorStop(0.5, 'rgba(255,77,61,.45)'); gr.addColorStop(1, 'rgba(255,77,61,0)');
    g.fillStyle = gr; g.beginPath(); g.arc(x, y, r * 1.9, 0, 7); g.fill();
    g.strokeStyle = col.fire; g.lineWidth = 1.5 * dpr; g.setLineDash([4 * dpr, 3 * dpr]);
    g.beginPath(); g.arc(x, y, 1.2 * T.s, 0, 7); g.stroke(); g.setLineDash([]);   // no-go ring
  }

  function drawKnow(t) {
    const st = frozen || last; if (!st) return;
    const [w, h, dpr] = fit(kc), g = kc.getContext('2d'), T = xf(w, h);
    g.clearRect(0, 0, w, h); g.fillStyle = '#0b0c0f'; g.fillRect(0, 0, w, h);
    if (knowOk) { g.imageSmoothingEnabled = true; g.drawImage(know, T.X(0), T.Y(sc.height), sc.width * T.s, sc.height * T.s); }
    g.strokeStyle = '#2c2c31'; g.lineWidth = dpr; g.strokeRect(T.X(0), T.Y(sc.height), sc.width * T.s, sc.height * T.s);
    // where it has been
    if (trail.length > 1) {
      g.strokeStyle = 'rgba(95,211,255,.35)'; g.lineWidth = 2 * dpr; g.beginPath();
      trail.forEach((p, i) => (i ? g.lineTo(T.X(p[0]), T.Y(p[1])) : g.moveTo(T.X(p[0]), T.Y(p[1])))); g.stroke();
    }
    // where it is going: marching dashes along its planned path (the flow shows direction and speed)
    if (st.path && st.path.length > 1) {
      g.strokeStyle = col.robot; g.lineWidth = 2.2 * dpr; g.setLineDash([7 * dpr, 6 * dpr]); g.lineDashOffset = calm ? 0 : -t * 22 * dpr;
      g.beginPath(); st.path.forEach((p, i) => (i ? g.lineTo(T.X(p[0]), T.Y(p[1])) : g.moveTo(T.X(p[0]), T.Y(p[1])))); g.stroke(); g.setLineDash([]);
    }
    for (const f of st.fires || []) fireGlow(g, T, f, t, dpr);
    // entry
    g.fillStyle = col.text; g.fillRect(T.X(sc.start[0]) - 5 * dpr, T.Y(sc.start[1]) - 5 * dpr, 10 * dpr, 10 * dpr);
    tag(g, 'Entry', T.X(sc.start[0]), T.Y(sc.start[1]) + 16 * dpr, col.text, dpr);
    // people the robot has found, as the crew would see them
    const now = performance.now();
    for (const tr of st.tracks || []) {
      if (tr.state === 'rejected') continue;
      if (!firstSeen.has(tr.id)) firstSeen.set(tr.id, now);
      const x = T.X(tr.xy[0]), y = T.Y(tr.xy[1]), age = (now - firstSeen.get(tr.id)) / 1000;
      const evac = tr.prio === 'EVAC', pinned = tr.state === 'pinned', c = evac ? col.crew : col.person;
      if (age < 1.6 && !calm) { g.strokeStyle = c; g.globalAlpha = 1 - age / 1.6; g.lineWidth = 2 * dpr; g.beginPath(); g.arc(x, y, (6 + 26 * age) * dpr, 0, 7); g.stroke(); g.globalAlpha = 1; }
      g.beginPath(); g.arc(x, y, 6.5 * dpr, 0, 7);
      if (pinned || evac) { g.fillStyle = c; g.fill(); } else { g.setLineDash([3 * dpr, 2 * dpr]); g.strokeStyle = c; g.lineWidth = 2 * dpr; g.stroke(); g.setLineDash([]); }
      tag(g, evac ? 'walking out' : pinned ? `${tr.prio}${tr.rank ? ' · rescue ' + tr.rank : ''}` : 'possible', x, y - 15 * dpr, c, dpr);
    }
    if (st.voice) {   // a voice with no body seen yet: bearing line
      g.strokeStyle = col.voice; g.setLineDash([2 * dpr, 4 * dpr]); g.lineWidth = 2 * dpr; g.beginPath();
      g.moveTo(T.X(st.voice[0]), T.Y(st.voice[1])); g.lineTo(T.X(st.voice[0] + 3 * Math.cos(st.voice[2])), T.Y(st.voice[1] + 3 * Math.sin(st.voice[2]))); g.stroke(); g.setLineDash([]);
    }
    robotShape(g, T, st.robot, dpr, t, true);
    if (frozen) { g.fillStyle = 'rgba(8,8,10,.35)'; g.fillRect(0, 0, w, h); }
  }

  function drawTruth(t) {
    const st = last; if (!st) return;
    const [w, h, dpr] = fit(tc), g = tc.getContext('2d'), T = xf(w, h);
    g.clearRect(0, 0, w, h); g.fillStyle = '#0b0c0f'; g.fillRect(0, 0, w, h);
    g.fillStyle = '#17181d';
    for (const r of sc.rooms) { const [x0, y0, x1, y1] = r.box; g.fillRect(T.X(x0), T.Y(y1), (x1 - x0) * T.s, (y1 - y0) * T.s); }
    g.strokeStyle = '#cfc9bd'; g.lineCap = 'round'; g.lineWidth = Math.max(2 * dpr, 0.16 * T.s); g.beginPath();
    for (const [x0, y0, x1, y1] of sc.walls) { g.moveTo(T.X(x0), T.Y(y0)); g.lineTo(T.X(x1), T.Y(y1)); } g.stroke();
    for (const p of sc.props || []) { g.fillStyle = 'rgba(150,108,70,.55)'; g.fillRect(T.X(p.xy[0]) - 0.25 * T.s, T.Y(p.xy[1]) - 0.25 * T.s, 0.5 * T.s, 0.5 * T.s); }
    const fires = st.fires || [];
    for (const f of fires) fireGlow(g, T, f, t, dpr);
    const ppl = (st.tracks || []).filter((x) => x.state !== 'rejected');
    let n = 0, nf = 0, nc = 0;
    const live = new Map((st.things || []).map((q) => [q.i, q]));   // people move (walk out), so use live positions
    for (const th0 of sc.things) {
      const lv = live.get(th0.i), pos = lv ? lv.xy : th0.xy, th = { ...th0, xy: pos };
      const x = T.X(pos[0]), y = T.Y(pos[1]);
      if (th.kind === 'decoy') {
        g.fillStyle = '#6a6a70'; g.beginPath(); g.arc(x, y, 4 * dpr, 0, 7); g.fill();
        if (ppl.some((q) => Math.hypot(q.xy[0] - th.xy[0], q.xy[1] - th.xy[1]) <= 1.6)) tag(g, 'not a person · robot flagged it', x, y - 14 * dpr, col.person, dpr);
        continue;
      }
      if (th.kind === 'shelf') { g.fillStyle = '#7d7466'; g.fillRect(x - 0.4 * T.s, y - 0.18 * T.s, 0.8 * T.s, 0.36 * T.s); continue; }
      if (th.kind !== 'casualty') continue;
      n++;
      if (lv && lv.mode === 'out') {   // walked out and handed to the crew: counted as found, no longer in the building
        if (!found.has(th.i)) found.set(th.i, st.t); nf++; continue;
      }
      const m = ppl.find((q) => Math.hypot(q.xy[0] - th.xy[0], q.xy[1] - th.xy[1]) <= 1.6);
      if (m && !found.has(th.i)) found.set(th.i, st.t);
      const isFound = found.has(th.i);
      if (isFound) { nf++; if (m && m.state === 'pinned') nc++; }
      const c = th.awake ? col.crew : col.person;
      g.beginPath(); g.arc(x, y, 7 * dpr, 0, 7);
      if (isFound) {
        g.fillStyle = c; g.fill(); g.strokeStyle = '#fff'; g.lineWidth = 1.5 * dpr; g.stroke();
        tag(g, `found ${mmss(found.get(th.i))}`, x, y - 16 * dpr, c, dpr);
      } else {   // still undiscovered: hollow, breathing slowly so the eye goes to who has not been reached
        const pulse = calm ? 0 : 0.5 + 0.5 * Math.sin(t * 3 + th.i);
        g.strokeStyle = col.fire; g.lineWidth = 2 * dpr; g.setLineDash([3 * dpr, 3 * dpr]); g.globalAlpha = 0.6 + 0.4 * pulse; g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
        tag(g, th.awake ? 'not found · conscious' : 'not found · silent', x, y - 16 * dpr, col.fire, dpr);
      }
    }
    robotShape(g, T, st.robot, dpr, t, false);
    const total = Number(st.metrics?.truth?.n ?? n) || 0;
    const first = st.metrics?.first == null ? null : Number(st.metrics.first);
    const cov = Number(st.metrics.coverage) || 0;
    statsEl.innerHTML = `<b>${nf} of ${total}</b> people found <span>·</span> <b>${nc}</b> confirmed with two sensors <span>·</span> floor searched <b>${cov}%</b>` +
      `<span>·</span> first person ${first == null ? '<b>not yet</b>' : `<b>T+${Math.round(first)} s</b> (a crew crawling in would take about 220 s)`}`;
  }

  function loop(ms) {
    if (!shown || !sc) { raf = 0; return; }
    const t = ms / 1000;
    if (!frozen && performance.now() - fetchedAt > 300) refreshKnow();
    drawKnow(t); drawTruth(t);
    raf = requestAnimationFrame(loop);
  }
  window.FSCompare = {
    setScene(s) { sc = s; kc.style.aspectRatio = tc.style.aspectRatio = `${s.width} / ${s.height}`; trail = []; found.clear(); firstSeen.clear(); frozen = null; knowOk = false; },
    update(st) {
      last = st;
      if (st.obs.comms) {
        frozen = null;
        const p = trail[trail.length - 1];
        if (!p || Math.hypot(p[0] - st.robot.x, p[1] - st.robot.y) > 0.2) { trail.push([st.robot.x, st.robot.y]); if (trail.length > 900) trail.shift(); }
      } else if (!frozen) { frozen = last; }
      stale.hidden = !!st.obs.comms;
      if (!st.obs.comms && frozen) stale.textContent = `RADIO LOST - this side shows the last upload (${mmss(frozen.t)}); the robot is still searching`;
    },
    show(on) { shown = on; root.hidden = !on; if (on && !raf) raf = requestAnimationFrame(loop); },
  };
  document.getElementById('cmp-close').onclick = () => document.querySelector('.viewbar [data-v="over"]').click();
  addEventListener('keydown', (e) => { if (e.key === 'Escape' && shown) document.getElementById('cmp-close').click(); });
})();
