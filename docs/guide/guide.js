// Interactive demos for the whydrift guide. Plain canvas, no libraries.
{
  // resolve a CSS variable (which may use light-dark()) to a plain rgb() string a canvas understands
  const probe = document.createElement('i');
  probe.style.display = 'none';
  document.body.appendChild(probe);
  const css = n => { probe.style.color = `var(${n})`; return getComputedStyle(probe).color; };
  const $ = id => document.getElementById(id);

  function fit(cv) {
    const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    cv.width = Math.max(1, Math.round(r.width * d));
    cv.height = Math.max(1, Math.round(r.height * d));
    const g = cv.getContext('2d');
    g.setTransform(d, 0, 0, d, 0, 0);
    return [g, r.width, r.height];
  }

  // seeded random so the picture does not jump when you move a slider
  function rng(seed) {
    let s = seed >>> 0;
    return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  }
  function gauss(r) { const u = Math.max(r(), 1e-12), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  // ---------- Demo 1: bias vs noise ----------
  const bS = $('b-slider'), sS = $('s-slider'), nS = $('n-slider');
  function demo1() {
    const cv = $('walk');
    if (!cv) return;
    const [g, W, H] = fit(cv);
    const b = +bS.value * 1e-4, s = +sS.value * 1e-4, N = +nS.value;
    $('b-val').textContent = (b * 1e4).toFixed(1) + ' × 10⁻⁴';
    $('s-val').textContent = (s * 1e4).toFixed(1) + ' × 10⁻⁴';
    $('n-val').textContent = N.toLocaleString();
    const runs = 12, paths = [];
    let lo = 0, hi = 0;
    for (let k = 0; k < runs; k++) {
      const r = rng(7 + k * 101), p = [0];
      let e = 0;
      for (let i = 1; i <= N; i++) { e += b + s * gauss(r); p.push(e); }
      paths.push(p);
      for (const v of p) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    }
    const env = n => [n * b - Math.sqrt(n) * s, n * b + Math.sqrt(n) * s];
    lo = Math.min(lo, env(N)[0], N * b); hi = Math.max(hi, env(N)[1], N * b);
    const pad = (hi - lo) * 0.08 || 1e-4; lo -= pad; hi += pad;
    const L = 52, R = 12, T = 14, B = 30;
    const X = i => L + (W - L - R) * i / N, Y = v => T + (H - T - B) * (hi - v) / (hi - lo);
    g.clearRect(0, 0, W, H);
    g.font = '12px Inter, system-ui, sans-serif';
    g.fillStyle = css('--muted'); g.strokeStyle = css('--line'); g.lineWidth = 1;
    g.beginPath(); g.moveTo(L, Y(0)); g.lineTo(W - R, Y(0)); g.stroke();
    g.fillText('0', L - 14, Y(0) + 4);
    g.fillText('steps →', W - R - 50, H - 8);
    g.save(); g.translate(14, T + 70); g.rotate(-Math.PI / 2); g.fillText('energy error', 0, 0); g.restore();
    // random-only envelope
    g.fillStyle = css('--band');
    g.beginPath();
    for (let i = 0; i <= N; i += Math.max(1, N / 200 | 0)) g.lineTo(X(i), Y(env(i)[1]));
    for (let i = N; i >= 0; i -= Math.max(1, N / 200 | 0)) g.lineTo(X(i), Y(env(i)[0]));
    g.closePath(); g.fill();
    // paths
    g.strokeStyle = css('--ink'); g.globalAlpha = 0.35; g.lineWidth = 1;
    const st = Math.max(1, N / 400 | 0);
    for (const p of paths) { g.beginPath(); for (let i = 0; i <= N; i += st) g.lineTo(X(i), Y(p[i])); g.stroke(); }
    g.globalAlpha = 1;
    // n*b line
    g.strokeStyle = css('--accent'); g.lineWidth = 2.5;
    g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(N), Y(N * b)); g.stroke();
    // crossover
    const nc = b > 0 ? (s / b) ** 2 : Infinity;
    const out = $('walk-read');
    if (b === 0) out.textContent = 'No bias: the runs wander but stay centred on zero. Their typical size grows only like √n · s.';
    else if (nc >= N) out.textContent = `Noise still dominates: bias wins only after n > (s/b)² ≈ ${Math.round(nc).toLocaleString()} steps. Raise n or b.`;
    else {
      g.strokeStyle = css('--muted'); g.setLineDash([4, 4]); g.lineWidth = 1;
      g.beginPath(); g.moveTo(X(nc), T); g.lineTo(X(nc), H - B); g.stroke(); g.setLineDash([]);
      g.fillStyle = css('--muted'); g.fillText('(s/b)²', X(nc) + 4, T + 12);
      out.textContent = `After about (s/b)² ≈ ${Math.round(nc).toLocaleString()} steps the pink line n·b leaves the grey noise band, and every run drifts the same way. At step ${N.toLocaleString()}: bias part ${(N * b).toExponential(1)}, noise part ±${(Math.sqrt(N) * s).toExponential(1)}.`;
    }
  }
  [bS, sS, nS].forEach(e => e && e.addEventListener('input', demo1));

  // ---------- Demo 2: integrators on the mass-spring ----------
  const dtS = $('dt-slider');
  let method = 'euler';
  const steps = {
    euler: (q, p, h) => [q + h * p, p - h * q],
    rk4: (q, p, h) => {
      const f = (q, p) => [p, -q];
      const k1 = f(q, p), k2 = f(q + h / 2 * k1[0], p + h / 2 * k1[1]);
      const k3 = f(q + h / 2 * k2[0], p + h / 2 * k2[1]), k4 = f(q + h * k3[0], p + h * k3[1]);
      return [q + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), p + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])];
    },
    leapfrog: (q, p, h) => { const ph = p - h / 2 * q, qn = q + h * ph; return [qn, ph - h / 2 * qn]; },
    biased: (q, p, h) => { // a "learned" RK4 model whose spring constant is 0.3% off and slightly anti-damped
      const f = (q, p) => [p, -0.997 * q + 0.004 * p];
      const k1 = f(q, p), k2 = f(q + h / 2 * k1[0], p + h / 2 * k1[1]);
      const k3 = f(q + h / 2 * k2[0], p + h / 2 * k2[1]), k4 = f(q + h * k3[0], p + h * k3[1]);
      return [q + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), p + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])];
    }
  };
  document.querySelectorAll('[data-m]').forEach(bt => bt.addEventListener('click', () => {
    method = bt.dataset.m;
    document.querySelectorAll('[data-m]').forEach(o => o.setAttribute('aria-pressed', o === bt));
    demo2();
  }));
  function demo2() {
    const a = $('phase'), c = $('energy');
    if (!a) return;
    const h = +dtS.value / 100;
    $('dt-val').textContent = h.toFixed(2);
    const N = 1000;
    let q = 1, p = 0;
    const tr = [[q, p]], E = [0.5];
    for (let i = 0; i < N; i++) {
      [q, p] = steps[method](q, p, h);
      tr.push([q, p]); E.push(0.5 * (q * q + p * p));
    }
    // phase plane
    const [g, W, H] = fit(a);
    g.clearRect(0, 0, W, H);
    const S = Math.min(W, H) / 2 - 12, cx = W / 2, cy = H / 2;
    let m = 1;
    for (const [x, y] of tr) if (isFinite(x) && isFinite(y)) m = Math.max(m, Math.abs(x), Math.abs(y));
    m = Math.min(m, 6);
    const k = S / (m * 1.05);
    g.strokeStyle = css('--line'); g.lineWidth = 1;
    g.beginPath(); g.moveTo(cx - S, cy); g.lineTo(cx + S, cy); g.moveTo(cx, cy - S); g.lineTo(cx, cy + S); g.stroke();
    g.strokeStyle = css('--muted'); g.setLineDash([3, 3]);
    g.beginPath(); g.arc(cx, cy, k, 0, 2 * Math.PI); g.stroke(); g.setLineDash([]);
    g.strokeStyle = css('--accent'); g.lineWidth = 1.2; g.globalAlpha = 0.8;
    g.beginPath();
    for (const [x, y] of tr) { if (!isFinite(x)) break; g.lineTo(cx + k * x, cy - k * y); }
    g.stroke(); g.globalAlpha = 1;
    g.fillStyle = css('--muted'); g.font = '12px Inter, system-ui, sans-serif';
    g.fillText('q (position) →', W - 92, cy - 6); g.fillText('↑ p (momentum)', cx + 6, 14);
    // energy plot
    const [g2, W2, H2] = fit(c);
    g2.clearRect(0, 0, W2, H2);
    const rel = E.map(e => Math.abs(e - 0.5) / 0.5);
    const lg = rel.map(v => Math.log10(Math.max(v, 1e-12)));
    let mx = -12, mn = 0;
    for (const v of lg) if (isFinite(v)) { mx = Math.max(mx, v); mn = Math.min(mn, v); }
    mx = Math.max(Math.ceil(mx), -2); mn = Math.max(Math.floor(Math.min(...lg.slice(1).filter(isFinite))), mx - 10);
    const L = 44, R = 10, T = 10, B = 26;
    const X = i => L + (W2 - L - R) * i / N, Y = v => T + (H2 - T - B) * (mx - v) / (mx - mn || 1);
    g2.font = '12px Inter, system-ui, sans-serif';
    g2.strokeStyle = css('--line'); g2.fillStyle = css('--muted'); g2.lineWidth = 1;
    for (let d = mn; d <= mx; d += Math.max(1, Math.round((mx - mn) / 5))) {
      g2.beginPath(); g2.moveTo(L, Y(d)); g2.lineTo(W2 - R, Y(d)); g2.stroke();
      g2.fillText('1e' + d, 4, Y(d) + 4);
    }
    g2.fillText('step 1,000', W2 - R - 62, H2 - 6);
    g2.strokeStyle = css('--ink'); g2.lineWidth = 1.5;
    g2.beginPath();
    for (let i = 1; i <= N; i++) { const v = Math.max(lg[i], mn); if (!isFinite(v)) break; g2.lineTo(X(i), Y(Math.min(v, mx))); }
    g2.stroke();
    const fin = rel[N];
    const words = {
      euler: 'Euler pumps energy in every single step: ×(1 + Δt²) each time. That is a pure bias, so it compounds. The orbit spirals outward.',
      rk4: 'RK4 is very accurate per step but still loses a tiny bit of energy every step, in the same direction. Small Δt hides it; try Δt = 0.4.',
      leapfrog: 'Leapfrog makes a slightly wrong energy each step, but the error goes up and down and never accumulates: it stays bounded forever. That is what "symplectic" buys.',
      biased: 'This imitates a learned model: RK4 with a field that is 0.3% wrong in a systematic way. The per-step error has a sign, so it adds up like n·b, just like a trained network with energy bias.'
    };
    $('int-read').textContent = `${words[method]} Relative energy error after 1,000 steps: ${isFinite(fin) ? fin.toExponential(1) : 'blew up'}.`;
  }
  dtS && dtS.addEventListener('input', demo2);

  // ---------- copy buttons ----------
  document.querySelectorAll('pre').forEach(pre => {
    const b = document.createElement('button');
    b.className = 'copy'; b.type = 'button'; b.textContent = 'Copy';
    b.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(pre.querySelector('code').innerText); b.textContent = 'Copied'; }
      catch { b.textContent = 'Select and copy'; }
      setTimeout(() => (b.textContent = 'Copy'), 1500);
    });
    pre.before(b);
  });

  // ---------- quiz progress ----------
  const qs = [...document.querySelectorAll('details.qa')];
  const prog = $('qa-prog');
  const upd = () => prog && (prog.textContent = `${qs.filter(d => d.open).length} of ${qs.length} answers opened`);
  qs.forEach(d => d.addEventListener('toggle', upd)); upd();
  $('qa-open')?.addEventListener('click', () => { qs.forEach(d => (d.open = true)); upd(); });
  $('qa-close')?.addEventListener('click', () => { qs.forEach(d => (d.open = false)); upd(); });

  const draw = () => { demo1(); demo2(); };
  const ro = new ResizeObserver(draw);
  ['walk', 'phase', 'energy'].forEach(id => $(id) && ro.observe($(id)));
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
  new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  // KaTeX, if it loaded
  const km = () => window.renderMathInElement && renderMathInElement(document.body, {
    delimiters: [{ left: '\\[', right: '\\]', display: true }, { left: '\\(', right: '\\)', display: false }],
    throwOnError: false
  });
  if (window.renderMathInElement) km(); else addEventListener('load', km);
  draw();
}
