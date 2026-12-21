/*
 * AIR-MoE: interactive 2-D toy illustration of two-stage inverted-index routing.
 *
 * Geometry (model space = unit disk):
 *   - expert centroids w_e live on the unit circle (they are normalised in AIR-MoE)
 *   - codewords c_g and token states h live inside the disk
 *   - router logits use a latent scale: z_e(h) = <SCALE * h, w_e>
 */
(() => {
  'use strict';

  const root = document.getElementById('air-demo');
  if (!root) return;

  // ---------- configuration ----------
  const E = 48, G = 6, M = 12, K = 4;
  const SCALE = 3;                 // model space -> latent units
  // R: radius of the unit sphere (experts). Tokens and codewords are NOT normalised
  // and typically have norm > 1, so they live outside the ring, up to OUTER.
  const R = 132, OUTER = 290, CX = 300, CY = 300;
  const RMAX = (OUTER - 8) / R;
  const BAND0 = R - 14, BAND_STEP = -6;   // posting lists drawn inside the ring
  const N_BATCH = 150, KM_ITERS = 8, EMA = 0.8, TAU = 1.0;
  const DUR = [4200, 13000, 2200, 5200, 3400, 4800, 3400, 4600, 6400, 7400];
  const HOLD = 0.74;               // fraction of a step spent animating; rest is hold
  const NSTEPS = DUR.length;

  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = root.querySelector('svg');
  const $ = (sel) => root.querySelector(sel);

  // ---------- small utilities ----------
  let seed = 7;
  const rand = () => {             // mulberry32
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const randn = () => {
    const u = 1 - rand(), v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
  const ph = (p, a, b) => ease(clamp((p - a) / (b - a)));
  const lerp = (a, b, t) => a + (b - a) * t;
  const dot = (a, b) => a.x * b.x + a.y * b.y;
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const X = (x) => CX + R * x;
  const Y = (y) => CY - R * y;
  const polar = (r, a) => [CX + r * Math.cos(a), CY - r * Math.sin(a)];
  const el = (tag, attrs = {}, parent = svg) => {
    const n = document.createElementNS(svgNS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    parent.appendChild(n);
    return n;
  };
  const set = (n, attrs) => { for (const k in attrs) n.setAttribute(k, attrs[k]); };
  const fmt = (v, d = 2) => (v >= 0 ? '' : '−') + Math.abs(v).toFixed(d);
  const softmax = (zs) => {
    const m = Math.max(...zs);
    const ex = zs.map((z) => Math.exp(z - m));
    const s = ex.reduce((a, b) => a + b, 0);
    return ex.map((v) => v / s);
  };
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---------- world state ----------
  const expertAngle = Array.from({ length: E }, (_, e) =>
    (2 * Math.PI * e) / E + 0.35 * (rand() - 0.5) * ((2 * Math.PI) / E));
  let experts = expertAngle.map((a) => ({ x: Math.cos(a), y: Math.sin(a), a }));

  let clusters = [
    [0.35, 1.72], [1.45, 1.6], [2.6, 1.82], [3.6, 1.62], [4.7, 1.78], [5.65, 1.66],
  ].map(([a, r]) => ({ x: r * Math.cos(a), y: r * Math.sin(a) }));

  let codewords = clusters.map((c) => ({ x: c.x + 0.15 * randn(), y: c.y + 0.15 * randn() }));
  // EMA k-means statistics (counts n_g and sums m_g)
  let kmN = codewords.map(() => 20);
  let kmM = codewords.map((c) => ({ x: 20 * c.x, y: 20 * c.y }));

  const computeShortlists = (cws, exps) => cws.map((c) =>
    exps.map((w, e) => [dot(c, w), e]).sort((a, b) => b[0] - a[0]).slice(0, M).map((t) => t[1]));
  let shortlists = computeShortlists(codewords, experts);

  const sampleToken = (cl = clusters) => {
    const c = cl[Math.floor(rand() * cl.length)];
    let t;
    do { t = { x: c.x + 0.18 * randn(), y: c.y + 0.18 * randn() }; }
    while (Math.hypot(t.x, t.y) > RMAX - 0.05 || Math.hypot(t.x, t.y) < 1.35);
    return t;
  };
  let token = sampleToken();
  let route = null;

  function computeRoute() {
    const hl = { x: SCALE * token.x, y: SCALE * token.y };
    const d = codewords.map((c) => SCALE * dist(token, c));
    const g = d.indexOf(Math.min(...d));
    const L = shortlists[g];
    const zAll = experts.map((w) => dot(hl, w));
    const scored = L.map((e) => ({ e, z: zAll[e] })).sort((a, b) => b.z - a.z);
    const T = scored.slice(0, K).map((s) => s.e);
    const gam = softmax(T.map((e) => zAll[e]));
    const gamma = {};
    T.forEach((e, i) => { gamma[e] = gam[i]; });
    const exact = zAll.map((z, e) => [z, e]).sort((a, b) => b[0] - a[0]).slice(0, K).map((t) => t[1]);
    const pi = softmax(zAll);
    const inL = new Set(L);
    const massRecall = L.reduce((s, e) => s + pi[e], 0);
    const cl = { x: SCALE * codewords[g].x, y: SCALE * codewords[g].y };
    const piC = softmax(experts.map((w) => dot(cl, w)));
    const rho = L.reduce((s, e) => s + piC[e], 0);
    const eps = d[g];
    const bound = rho / (rho + (1 - rho) * Math.exp(2 * eps));   // Prop. 1
    const overlap = exact.filter((e) => T.includes(e)).length;
    const zL = scored.map((s) => s.z);
    route = {
      d, g, L, inL, zAll, scored, T, Tset: new Set(T), gamma, exact, exactSet: new Set(exact),
      massRecall, rho, eps, bound, overlap, zMin: Math.min(...zL), zMax: Math.max(...zL),
    };
  }

  // ---------- training step (bi-level: gradients move h & w, EMA k-means moves C) ----------
  let train = null;
  function prepareTraining() {
    // representation drift (gradient updates on token states and expert centroids)
    const newClusters = clusters.map((c) => {
      const a = Math.atan2(c.y, c.x) + 0.32 * (rand() - 0.5);
      const r = clamp(Math.hypot(c.x, c.y) * (0.9 + 0.2 * rand()), 1.5, 1.88);
      return { x: r * Math.cos(a), y: r * Math.sin(a) };
    });
    const newExperts = experts.map((w, e) => {
      const a = w.a + 0.35 * (expertAngle[e] - w.a) + 0.025 * randn();   // small drift, no clumping
      return { x: Math.cos(a), y: Math.sin(a), a };
    });
    const batch = Array.from({ length: N_BATCH }, () => sampleToken(newClusters));
    // EMA k-means with dead-code reset (Algorithm 2)
    let n = kmN.slice(), m = kmM.map((v) => ({ ...v }));
    let c = codewords.map((v) => ({ ...v }));
    const traj = [c.map((v) => ({ ...v }))];
    const assign = [];
    for (let it = 0; it < KM_ITERS; it++) {
      const sub = batch.filter(() => rand() < 0.6);
      const nb = c.map(() => 0), mb = c.map(() => ({ x: 0, y: 0 }));
      const a = batch.map((h) => {
        let best = 0;
        for (let g = 1; g < G; g++) if (dist(h, c[g]) < dist(h, c[best])) best = g;
        return best;
      });
      assign.push(a);
      for (const h of sub) {
        let best = 0;
        for (let g = 1; g < G; g++) if (dist(h, c[g]) < dist(h, c[best])) best = g;
        nb[best] += 1; mb[best].x += h.x; mb[best].y += h.y;
      }
      for (let g = 0; g < G; g++) {
        n[g] = EMA * n[g] + (1 - EMA) * nb[g];
        m[g] = { x: EMA * m[g].x + (1 - EMA) * mb[g].x, y: EMA * m[g].y + (1 - EMA) * mb[g].y };
        if (n[g] < TAU) {               // dead code: re-seed at a random batch token
          const u = sub[Math.floor(rand() * sub.length)] || batch[0];
          m[g] = { x: u.x, y: u.y }; n[g] = 1;
        }
        c[g] = { x: m[g].x / n[g], y: m[g].y / n[g] };
      }
      traj.push(c.map((v) => ({ ...v })));
    }
    train = {
      newClusters, newExperts, batch, traj, assign, n, m,
      oldExperts: experts, oldShortlists: shortlists,
      newShortlists: computeShortlists(traj[traj.length - 1], newExperts),
    };
  }
  function commitTraining() {
    if (!train) return;
    clusters = train.newClusters;
    experts = train.newExperts;
    codewords = train.traj[train.traj.length - 1];
    kmN = train.n; kmM = train.m;
    shortlists = train.newShortlists;
    train = null;
  }

  // ---------- build SVG ----------
  const defs = el('defs');
  const clip = el('clipPath', { id: 'air-disk' }, defs);
  el('circle', { cx: CX, cy: CY, r: OUTER }, clip);
  const glow = el('filter', { id: 'air-glow', x: '-100%', y: '-100%', width: '300%', height: '300%' }, defs);
  el('feGaussianBlur', { stdDeviation: 4, result: 'b' }, glow);
  const fm = el('feMerge', {}, glow);
  el('feMergeNode', { in: 'b' }, fm);
  el('feMergeNode', { in: 'SourceGraphic' }, fm);

  const gCells = el('g', { 'clip-path': 'url(#air-disk)' });
  const cellEls = codewords.map(() => el('path', { class: 'cell' }, gCells));
  el('circle', { cx: CX, cy: CY, r: R, class: 'sphere' });
  const sphereLabel = el('text', { x: CX, y: CY - 4, class: 'svg-note', 'text-anchor': 'middle' });
  sphereLabel.textContent = 'unit sphere';
  const sphereLabel2 = el('text', { x: CX, y: CY + 12, class: 'svg-note', 'text-anchor': 'middle' });
  sphereLabel2.textContent = '‖wₑ‖ = 1';

  const gBands = el('g');
  const bandEls = codewords.map((_, g) => experts.map(() => el('path', { class: 'band' }, gBands)));

  const gBatch = el('g');
  const batchLines = Array.from({ length: N_BATCH }, () => el('line', { class: 'assign' }, gBatch));
  const batchDots = Array.from({ length: N_BATCH }, () => el('circle', { r: 2.6, class: 'batch-token' }, gBatch));

  const gIndexRays = el('g');
  const indexRays = experts.map(() => el('line', { class: 'index-ray' }, gIndexRays));
  const gDist = el('g');
  const distLines = codewords.map(() => el('line', { class: 'dist-line' }, gDist));
  const distLabels = codewords.map(() => el('text', { class: 'dist-label', 'text-anchor': 'middle' }, gDist));
  const gRays = el('g');
  const rays = experts.map(() => el('line', { class: 'ray' }, gRays));
  const gParticles = el('g');
  const particles = Array.from({ length: K * 3 }, () => el('circle', { class: 'particle', r: 3 }, gParticles));

  const gExperts = el('g');
  const exactRings = experts.map(() => el('circle', { class: 'exact-ring', r: 12 }, gExperts));
  const expertEls = experts.map(() => el('circle', { class: 'expert', r: 5.5 }, gExperts));
  const expertLabels = experts.map((_, e) => {
    const t = el('text', { class: 'expert-label', 'text-anchor': 'middle', 'dominant-baseline': 'central' }, gExperts);
    t.textContent = `e${e}`;
    return t;
  });

  const gCode = el('g');
  const cwEls = codewords.map(() => el('path', { class: 'codeword', d: 'M0,-10 L10,0 L0,10 L-10,0 Z' }, gCode));
  const cwLabels = codewords.map((_, g) => {
    const t = el('text', { class: 'cw-label', 'text-anchor': 'middle' }, gCode);
    t.textContent = `c${g + 1}`;
    return t;
  });

  const tokenHalo = el('circle', { class: 'token-halo', r: 10 });
  const tokenEl = el('circle', { class: 'token', r: 8 });
  const tokenLabel = el('text', { class: 'token-label', 'text-anchor': 'middle' });
  tokenLabel.textContent = 'h';

  // ---------- geometry helpers ----------
  function cellPolygon(g, cws) {
    let poly = [[-3, -3], [3, -3], [3, 3], [-3, 3]];
    const cg = cws[g];
    for (let h = 0; h < cws.length && poly.length; h++) {
      if (h === g) continue;
      const ch = cws[h];
      const nx = 2 * (ch.x - cg.x), ny = 2 * (ch.y - cg.y);
      const off = ch.x * ch.x + ch.y * ch.y - cg.x * cg.x - cg.y * cg.y;
      const f = (p) => nx * p[0] + ny * p[1] - off;     // inside iff f <= 0
      const out = [];
      for (let i = 0; i < poly.length; i++) {
        const a = poly[i], b = poly[(i + 1) % poly.length];
        const fa = f(a), fb = f(b);
        if (fa <= 0) out.push(a);
        if ((fa <= 0) !== (fb <= 0)) {
          const t = fa / (fa - fb);
          out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        }
      }
      poly = out;
    }
    return poly.length ? 'M' + poly.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('L') + 'Z' : '';
  }
  const halfWidth = (Math.PI / E) * 0.9;
  function arcPath(r, a, frac = 1) {
    const a0 = a - halfWidth, a1 = a - halfWidth + 2 * halfWidth * frac;
    const [x0, y0] = polar(r, a0), [x1, y1] = polar(r, a1);
    return `M${x0.toFixed(1)},${y0.toFixed(1)} A${r},${r} 0 0 0 ${x1.toFixed(1)},${y1.toFixed(1)}`;
  }

  // ---------- panel ----------
  const stepTexts = Array.from(root.querySelectorAll('.step-text'));
  const stepNum = $('.step-num'), stepStage = $('.step-stage');
  const dotsBox = $('.step-dots');
  const playBtn = $('[data-act="play"]');
  const costExact = $('.cost-exact .cost-fill'), costAir = $('.cost-air .cost-fill');
  const costExactN = $('.cost-exact .cost-n'), costAirN = $('.cost-air .cost-n');
  const scoresBox = $('.scores'), scoresTitle = $('.scores-title'), metricsBox = $('.metrics');
  const STAGES = ['Setup', 'Offline index', 'Input', 'Stage 1 · coarse', 'Stage 1 · coarse',
    'Stage 2 · fine', 'Stage 2 · fine', 'Stage 2 · fine', 'Approximation', 'Training'];
  const dots = DUR.map((_, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'step-dot';
    b.setAttribute('aria-label', `Go to step ${i + 1}: ${stepTexts[i].dataset.title}`);
    b.addEventListener('click', () => { goTo(i); setPlaying(false); });
    dotsBox.appendChild(b);
    return b;
  });
  const ix = { g: -1, sub: 0, lists: shortlists };
  const ixBox = $('.index-table');
  const ixRows = Array.from({ length: G }, (_, g) => {
    const el = document.createElement('div');
    el.className = 'ix-row';
    el.innerHTML = `<span class="ix-label">c${g + 1}</span><span class="ix-cells"></span>`;
    const cellsBox = el.children[1];
    const cells = Array.from({ length: E }, () => {
      const c = document.createElement('span');
      c.className = 'ix-cell';
      cellsBox.appendChild(c);
      return c;
    });
    ixBox.appendChild(el);
    return { el, cells };
  });
  const scoreRows = Array.from({ length: M }, () => {
    const row = document.createElement('div');
    row.className = 'score-row';
    row.innerHTML = '<span class="s-name"></span><span class="s-track"><span class="s-fill"></span></span><span class="s-val"></span>';
    scoresBox.appendChild(row);
    return { row, name: row.children[0], fill: row.children[1].firstChild, val: row.children[2] };
  });

  // ---------- animation state ----------
  let step = 0, u = 0, playing = !reducedMotion, visible = false, last = null, dirty = true;

  function goTo(i, opts = {}) {
    if (i === step && !opts.force) return;
    if (step === 9 && i !== 9) {
      if (opts.commit) commitTraining(); else train = null;
    }
    if (i === 9 && !train) prepareTraining();
    step = i;
    u = opts.full ? HOLD : 0;
    computeRoute();
    stepTexts.forEach((t, k) => t.classList.toggle('active', k === i));
    dots.forEach((d, k) => { d.classList.toggle('active', k === i); d.classList.toggle('done', k < i); });
    stepNum.textContent = `Step ${i + 1} / ${NSTEPS}`;
    stepStage.textContent = STAGES[i];
    stepStage.dataset.stage = STAGES[i].split(' ')[0].toLowerCase();
    dirty = true;
  }
  function next() {
    if (step === NSTEPS - 1) {
      goTo(2, { commit: true, force: true });
      token = sampleToken();
      computeRoute();
    } else goTo(step + 1);
  }
  function prev() { if (step > 0) goTo(step - 1); }
  function setPlaying(v) {
    playing = v;
    playBtn.classList.toggle('is-playing', v);
    playBtn.setAttribute('aria-label', v ? 'Pause' : 'Play');
    last = null;
  }

  // ---------- rendering ----------
  function render() {
    const p = Math.min(1, u / HOLD);
    const r = route;
    const training = step === 9 && train;
    const s = step;

    // codewords / experts positions (training interpolates along trajectories)
    let cws = codewords, exps = experts, kmT = 0;
    if (training) {
      const tw = ph(p, 0.18, 0.55);
      exps = train.oldExperts.map((w, e) => {
        const a = lerp(w.a, train.newExperts[e].a, tw);
        return { x: Math.cos(a), y: Math.sin(a), a };
      });
      const tk = clamp((p - 0.3) / 0.5) * KM_ITERS;
      kmT = Math.min(KM_ITERS, Math.floor(tk) + (tk > 0 ? 1 : 0));
      const i0 = Math.min(KM_ITERS - 1, Math.floor(tk)), f = ease(clamp(tk - i0));
      cws = train.traj[i0].map((c, g) => ({
        x: lerp(c.x, train.traj[i0 + 1][g].x, f), y: lerp(c.y, train.traj[i0 + 1][g].y, f),
      }));
    }

    // --- Voronoi cells
    const cellIn = s === 0 ? ph(p, 0.45, 0.8) : 1;
    cws.forEach((c, g) => {
      let op = 0.07 * cellIn;
      if (s === 1) op = 0.05;
      if (s >= 3 && s <= 8) {
        const t = s === 3 ? ph(p, 0.55, 0.8) : 1;
        op = g === r.g ? lerp(0.07, s >= 5 ? 0.1 : 0.2, t) : lerp(0.07, 0.03, t);
      }
      set(cellEls[g], { d: cellPolygon(g, cws), opacity: op.toFixed(3) });
    });

    // --- posting-list bands
    const lists = training ? (p > 0.82 ? train.newShortlists : train.oldShortlists) : shortlists;
    // step 1 processes one codeword after another: score all experts -> keep top-M -> store
    const pg = s === 1 ? clamp(p / 0.97) * G : 0;
    const activeG = s === 1 ? Math.min(G - 1, Math.floor(pg)) : -1;
    const sub = s === 1 ? pg - activeG : 0;
    ix.g = activeG; ix.sub = sub; ix.lists = lists;
    for (let g = 0; g < G; g++) {
      const L = lists[g], inL = new Set(L), rad = BAND0 + BAND_STEP * g;
      for (let e = 0; e < E; e++) {
        const b = bandEls[g][e];
        let op = 0, frac = 1;
        if (inL.has(e)) {
          if (s === 2) op = 0.18 * (1 - p);
          else if (s === 4 || (s >= 5 && s <= 8)) {
            if (g === r.g) {
              const k = L.indexOf(e);
              op = s === 4 ? ph(p, 0.05 + (0.5 * k) / M, 0.12 + (0.5 * k) / M) * 0.95 : 0.8;
            }
          } else if (training) {
            op = p < 0.82 ? 0.25 * (1 - ph(p, 0.05, 0.2)) : 0.32 * ph(p, 0.84, 1);
          }
        }
        if (op > 0.001) set(b, { d: arcPath(rad, exps[e].a, frac), opacity: op.toFixed(3) });
        else if (b.getAttribute('opacity') !== '0') b.setAttribute('opacity', '0');
      }
    }

    // --- offline index rays (step 1): codeword -> its posting-list experts
    for (let e = 0; e < E; e++) {
      const line = indexRays[e];
      if (s === 1) {
        const c = cws[activeG], w = exps[e];
        const sc = exps.map((v) => dot(c, v));
        const lo = Math.min(...sc), hi = Math.max(...sc);
        const n = (sc[e] - lo) / (hi - lo || 1);
        const keep = lists[activeG].includes(e);
        const grow = ease(clamp(sub / 0.3));
        const decide = ph(sub, 0.38, 0.55);
        const base = (0.14 + 0.6 * n * n) * grow;
        const op = keep ? lerp(base, 0.85, decide) : base * (1 - decide);
        const fade = 1 - ph(sub, 0.88, 1);                   // clear before the next codeword
        set(line, {
          x1: X(c.x), y1: Y(c.y), x2: X(lerp(c.x, w.x, grow)), y2: Y(lerp(c.y, w.y, grow)),
          opacity: (op * fade).toFixed(3), class: keep && decide > 0.5 ? 'index-ray keep' : 'index-ray',
        });
      } else line.setAttribute('opacity', 0);
    }

    // --- token
    const showTok = s >= 2 && s <= 8;
    const tokIn = s === 2 ? ph(p, 0, 0.35) : showTok ? 1 : 0;
    set(tokenEl, { cx: X(token.x), cy: Y(token.y), opacity: tokIn, r: 8 * (s === 2 ? lerp(0.2, 1, ph(p, 0, 0.35)) : 1) });
    set(tokenLabel, { x: X(token.x), y: Y(token.y) - 14, opacity: tokIn });
    const pulse = s === 2 ? p : (performance.now() / 1800) % 1;
    set(tokenHalo, { cx: X(token.x), cy: Y(token.y), r: 10 + 22 * pulse, opacity: showTok ? (0.45 * (1 - pulse) * tokIn).toFixed(3) : 0 });

    // --- stage 1: distance lines to all codewords
    for (let g = 0; g < G; g++) {
      const c = cws[g], line = distLines[g], lab = distLabels[g];
      if (s >= 3 && s <= 8) {
        const grow = s === 3 ? ph(p, 0.02 + 0.05 * g, 0.3 + 0.05 * g) : 1;
        const win = g === r.g;
        const decided = s === 3 ? ph(p, 0.6, 0.85) : 1;
        const op = win ? 0.9 : lerp(0.75, 0, s === 3 ? decided : 1);
        set(line, {
          x1: X(token.x), y1: Y(token.y),
          x2: X(lerp(token.x, c.x, grow)), y2: Y(lerp(token.y, c.y, grow)),
          opacity: op.toFixed(3), class: win && decided > 0.5 ? 'dist-line win' : 'dist-line',
        });
        const mx = (token.x + c.x) / 2, my = (token.y + c.y) / 2;
        set(lab, {
          x: X(mx), y: Y(my) - 5,
          opacity: s === 3 ? (ph(p, 0.25, 0.4) * (win ? 1 : 1 - decided)).toFixed(3) : 0,
          class: win ? 'dist-label win' : 'dist-label',
        });
        lab.textContent = r.d[g].toFixed(2);
      } else { line.setAttribute('opacity', 0); lab.setAttribute('opacity', 0); }
    }

    // --- stage 2: score rays + particles
    const rankOf = {};
    r.scored.forEach((o, i) => { rankOf[o.e] = i; });
    for (let e = 0; e < E; e++) {
      const line = rays[e], w = exps[e];
      let op = 0, width = 1.5, cls = 'ray';
      if (s >= 5 && s <= 8 && r.inL.has(e)) {
        const k = rankOf[e];
        const norm = (r.zAll[e] - r.zMin) / (r.zMax - r.zMin || 1);
        const grow = s === 5 ? ph(p, 0.04 * ((e * 7) % M) / 1.6, 0.04 * ((e * 7) % M) / 1.6 + 0.35) : 1;
        if (s === 5) { op = (0.2 + 0.7 * norm) * Math.min(1, grow * 2); width = 1 + 2 * norm; }
        else if (r.Tset.has(e)) {
          cls = 'ray top';
          op = 0.95;
          width = s >= 7 ? 1.5 + 9 * r.gamma[e] * ph(s === 7 ? p : 1, 0, 0.4) : 3;
        } else {
          op = s === 6 ? (0.2 + 0.7 * norm) * (1 - ph(p, 0.1, 0.5)) : 0;
        }
        set(line, {
          x1: X(token.x), y1: Y(token.y), x2: X(lerp(token.x, w.x, grow)), y2: Y(lerp(token.y, w.y, grow)),
          opacity: op.toFixed(3), 'stroke-width': width.toFixed(2), class: cls,
        });
        if (k === undefined) line.setAttribute('opacity', 0);
      } else if (line.getAttribute('opacity') !== '0') line.setAttribute('opacity', 0);
    }
    const flow = s === 7 || s === 8;
    particles.forEach((pt, i) => {
      if (!flow) { pt.setAttribute('opacity', 0); return; }
      const e = r.T[i % K], w = exps[e];
      const t = ((performance.now() / 1400) + Math.floor(i / K) / 3) % 1;
      const fade = s === 7 ? ph(p, 0.3, 0.6) : 1;
      set(pt, {
        cx: X(lerp(w.x, token.x, t)), cy: Y(lerp(w.y, token.y, t)),
        r: (2 + 6 * r.gamma[e]).toFixed(2), opacity: (fade * Math.sin(Math.PI * t) * 0.9).toFixed(3),
      });
    });

    // --- experts
    for (let e = 0; e < E; e++) {
      const w = exps[e], c = expertEls[e];
      let op = 1, rad = 5.5, cls = 'expert';
      if (s === 0) { op = ph(p, (e / E) * 0.45, (e / E) * 0.45 + 0.12); rad = 5.5 * op; }
      if (s === 1 && lists[activeG].includes(e) && sub > 0.45 && sub < 0.95) cls = 'expert listed';
      if (s === 4) {
        const t = ph(p, 0.45, 0.8);
        if (r.inL.has(e)) cls = 'expert listed';
        else op = lerp(1, 0.18, t);
      }
      if (s >= 5 && s <= 8) {
        if (r.Tset.has(e) && s >= 6) {
          cls = 'expert top';
          rad = s === 6 ? lerp(5.5, 8.5, ph(p, 0.2, 0.5))
            : lerp(8.5, 5 + 12 * r.gamma[e], s === 7 ? ph(p, 0, 0.4) : 1);
        } else if (r.inL.has(e)) { cls = 'expert listed'; if (s >= 6) op = s === 6 ? lerp(1, 0.4, ph(p, 0.1, 0.5)) : 0.4; }
        else op = s === 8 ? 0.35 : 0.18;
      }
      if (training) op = 1;
      set(c, { cx: X(w.x), cy: Y(w.y), r: rad.toFixed(2), opacity: op.toFixed(3), class: cls });
      if (cls === 'expert top') c.setAttribute('filter', 'url(#air-glow)'); else c.removeAttribute('filter');

      const ring = exactRings[e];
      const showRing = s === 8 && r.exactSet.has(e);
      set(ring, { cx: X(w.x), cy: Y(w.y), r: (rad + 6).toFixed(1), opacity: showRing ? ph(p, 0.05, 0.3) : 0 });

      const lab = expertLabels[e];
      const showLab = (s >= 6 && s <= 8 && r.Tset.has(e)) || (s === 8 && r.exactSet.has(e));
      const [lx, ly] = polar(R + 20, w.a);
      set(lab, { x: lx.toFixed(1), y: ly.toFixed(1), opacity: showLab ? (s === 6 ? ph(p, 0.3, 0.5) : 1) : 0 });
    }

    // --- codewords
    cws.forEach((c, g) => {
      let op = s === 0 ? ph(p, 0.5, 0.8) : 1, sc = 1, cls = 'codeword';
      if (s === 1 && g === activeG) { sc = 1.35; cls = 'codeword active'; }
      if (s >= 3 && s <= 8 && g === r.g) {
        const t = s === 3 ? ph(p, 0.6, 0.85) : 1;
        sc = 1 + 0.35 * t; if (t > 0.5) cls = 'codeword active';
      } else if (s >= 4 && s <= 8) op = 0.45;
      set(cwEls[g], { transform: `translate(${X(c.x).toFixed(1)},${Y(c.y).toFixed(1)}) scale(${sc})`, opacity: op, class: cls });
      set(cwLabels[g], { x: X(c.x), y: Y(c.y) + 24, opacity: op });
    });

    // --- training batch
    if (training) {
      const inB = ph(p, 0, 0.2) * (1 - ph(p, 0.9, 1));
      const ai = train.assign[Math.max(0, Math.min(KM_ITERS - 1, kmT - 1))];
      train.batch.forEach((h, i) => {
        set(batchDots[i], { cx: X(h.x), cy: Y(h.y), opacity: (inB * 0.85).toFixed(3) });
        const c = cws[ai[i]];
        set(batchLines[i], {
          x1: X(h.x), y1: Y(h.y), x2: X(c.x), y2: Y(c.y),
          opacity: (kmT > 0 ? 0.22 * inB : 0).toFixed(3),
        });
      });
    } else if (batchDots[0].getAttribute('opacity') !== '0') {
      batchDots.forEach((d) => d.setAttribute('opacity', 0));
      batchLines.forEach((d) => d.setAttribute('opacity', 0));
    }
    sphereLabel.setAttribute('opacity', s <= 1 ? 1 : 0.5);
    sphereLabel2.setAttribute('opacity', s <= 1 ? 1 : 0.5);

    renderPanel(p, kmT);
  }

  function renderPanel(p, kmT) {
    const s = step, r = route;
    // inverted-index table: one row per codeword, one cell per expert
    const showIx = (s >= 1 && s <= 4) || s === 9;
    ixBox.classList.toggle('visible', showIx);
    if (showIx) {
      ixRows.forEach((row, g) => {
        const L = ix.lists[g];
        let fill = 1, rowCls = 'ix-row';
        if (s === 1) {
          fill = g < ix.g ? 1 : g > ix.g ? 0 : ph(ix.sub, 0.55, 0.85);
          if (g === ix.g) rowCls += ' active';
        }
        if (s === 4) rowCls += g === r.g ? ' active' : (p > 0.15 ? ' dim' : '');
        if (s === 9 && p > 0.82 && p < 0.98) rowCls += ' fresh';
        if (row.el.className !== rowCls) row.el.className = rowCls;
        const on = new Set(L.slice(0, Math.round(fill * M)));
        row.cells.forEach((cell, e) => {
          const want = on.has(e) ? 'ix-cell on' : 'ix-cell';
          if (cell.className !== want) cell.className = want;
        });
      });
    }
    // cost meter
    const dists = s < 3 || s === 9 ? 0 : s === 3 ? Math.round(G * ph(p, 0, 0.45)) : G;
    const ips = s < 5 || s === 9 ? 0 : s === 5 ? Math.round(M * ph(p, 0, 0.6)) : M;
    const air = dists + ips;
    costExact.style.width = s >= 2 && s !== 9 ? '100%' : '0%';
    costExactN.textContent = s >= 2 && s !== 9 ? `${E} inner products` : '—';
    costAir.style.width = `${(100 * air) / E}%`;
    costAirN.textContent = s >= 2 && s !== 9
      ? `${dists} distances + ${ips} inner products = ${air}` : '—';

    // score list
    const showScores = s >= 5 && s <= 8;
    scoresBox.classList.toggle('visible', showScores);
    scoresTitle.textContent = s >= 7 ? 'Gate weights γₑ (top-K) · logits zₑ (rest)' : 'Router logits zₑ on the shortlist';
    if (showScores) {
      r.scored.forEach((o, i) => {
        const row = scoreRows[i];
        const isTop = r.Tset.has(o.e);
        const norm = (o.z - r.zMin) / (r.zMax - r.zMin || 1);
        const grow = s === 5 ? ph(p, (0.04 * ((o.e * 7) % M)) / 1.6 + 0.15, (0.04 * ((o.e * 7) % M)) / 1.6 + 0.45) : 1;
        let width = (8 + 92 * norm) * grow, val = fmt(o.z);
        if (s >= 7 && isTop) {
          const t = s === 7 ? ph(p, 0, 0.4) : 1;
          width = lerp(8 + 92 * norm, 100 * r.gamma[o.e] / Math.max(...Object.values(r.gamma)), t);
          val = t > 0.5 ? `γ = ${r.gamma[o.e].toFixed(2)}` : fmt(o.z);
        }
        row.name.textContent = `e${o.e}`;
        row.fill.style.width = `${width}%`;
        row.val.textContent = grow > 0.05 ? val : '';
        row.row.className = 'score-row' +
          (s >= 6 && isTop ? ' top' : '') + (s >= 6 && !isTop ? ' dropped' : '') +
          (s === 8 && r.exactSet.has(o.e) ? ' exact' : '');
      });
    }

    // metrics
    let html = '';
    if (s === 8) {
      const missed = r.exact.filter((e) => !r.Tset.has(e));
      html = `<div class="metric"><span>Overlap with exact top-K</span><b>${r.overlap} / ${K}</b></div>` +
        `<div class="metric"><span>Mass recall (shortlist)</span><b>${r.massRecall.toFixed(3)}</b></div>` +
        `<div class="metric"><span>Prop. 1 lower bound</span><b>${r.bound.toFixed(3)}</b></div>` +
        `<div class="metric sub"><span>quantization error ε = ${r.eps.toFixed(2)}, ρ<sub>M</sub> = ${r.rho.toFixed(3)}</span></div>` +
        (missed.length ? `<div class="metric sub"><span>missed: ${missed.map((e) => 'e' + e).join(', ')} — drag the token toward a cell boundary to see this happen more often</span></div>`
          : '<div class="metric sub"><span>All exact top-K experts recovered. Try dragging the token near a cell boundary.</span></div>');
    } else if (s === 9 && train) {
      html = `<div class="metric"><span>EMA k-means iteration</span><b>${kmT} / ${KM_ITERS}</b></div>` +
        `<div class="metric"><span>Gradient to codebook</span><b>none</b></div>` +
        `<div class="metric"><span>Posting lists</span><b>${p > 0.82 ? 'rebuilt ✓' : 'stale'}</b></div>`;
    }
    if (metricsBox.dataset.html !== html) { metricsBox.innerHTML = html; metricsBox.dataset.html = html; }
  }

  // ---------- main loop ----------
  function frame(ts) {
    if (playing && visible) {
      if (last !== null) {
        u += (ts - last) / DUR[step];
        if (u >= 1) { u = 0; next(); }
      }
      last = ts;
      dirty = true;
    } else last = null;
    // continuous ambient animation (token pulse, gate particles) while visible
    if (visible && step >= 2 && step <= 8) dirty = true;
    if (dirty) { render(); dirty = false; }
    requestAnimationFrame(frame);
  }

  // ---------- interaction ----------
  root.querySelector('[data-act="next"]').addEventListener('click', () => { setPlaying(false); next(); u = HOLD; dirty = true; });
  root.querySelector('[data-act="prev"]').addEventListener('click', () => { setPlaying(false); prev(); u = HOLD; dirty = true; });
  playBtn.addEventListener('click', () => setPlaying(!playing));
  root.querySelector('[data-act="token"]').addEventListener('click', () => {
    if (step === 9) goTo(2, { commit: true, force: true });
    token = sampleToken();
    goTo(step < 2 ? 2 : step, { force: true });
    if (!playing) u = HOLD;
    dirty = true;
  });
  root.querySelector('[data-act="restart"]').addEventListener('click', () => { goTo(0, { force: true }); setPlaying(true); });

  const toModel = (evt) => {
    const pt = svg.createSVGPoint();
    pt.x = evt.clientX; pt.y = evt.clientY;
    const q = pt.matrixTransform(svg.getScreenCTM().inverse());
    return { x: (q.x - CX) / R, y: (CY - q.y) / R };
  };
  let dragging = false;
  const placeToken = (evt) => {
    const m = toModel(evt);
    const n = Math.hypot(m.x, m.y);
    if (n > RMAX) { m.x *= RMAX / n; m.y *= RMAX / n; }
    token = m;
    if (step === 9) goTo(2, { commit: true, force: true });
    const target = step >= 3 && step <= 8 ? step : 5;
    setPlaying(false);
    goTo(target, { force: true, full: true });
    computeRoute();
    dirty = true;
  };
  svg.addEventListener('pointerdown', (evt) => {
    const m = toModel(evt);
    if (Math.hypot(m.x, m.y) > OUTER / R) return;
    dragging = true;
    svg.setPointerCapture(evt.pointerId);
    placeToken(evt);
    root.classList.add('touched');
  });
  svg.addEventListener('pointermove', (evt) => { if (dragging) placeToken(evt); });
  svg.addEventListener('pointerup', () => { dragging = false; });
  svg.addEventListener('pointercancel', () => { dragging = false; });

  root.addEventListener('keydown', (evt) => {
    if (evt.target.closest('button') && (evt.key === ' ' || evt.key === 'Enter')) return;
    if (evt.key === 'ArrowRight') { setPlaying(false); next(); u = HOLD; dirty = true; }
    else if (evt.key === 'ArrowLeft') { setPlaying(false); prev(); u = HOLD; dirty = true; }
    else if (evt.key === ' ') { evt.preventDefault(); setPlaying(!playing); }
  });

  new IntersectionObserver((entries) => {
    visible = entries[0].isIntersecting;
    dirty = true;
  }, { threshold: 0.15 }).observe(root);

  // ---------- go ----------
  computeRoute();
  // deep link: ?step=N (1-based) opens the demo paused on that step
  const deep = parseInt(new URLSearchParams(location.search).get('step'), 10);
  if (deep >= 1 && deep <= NSTEPS) {
    if (deep - 1 === 9) goTo(8, { force: true });
    goTo(deep - 1, { force: true, full: true });
    const t = parseFloat(new URLSearchParams(location.search).get('t'));   // optional progress 0..1
    if (t >= 0 && t <= 1) u = t * HOLD;
    playing = false;
  } else {
    goTo(0, { force: true });
    if (reducedMotion) u = HOLD;
  }
  setPlaying(playing);
  requestAnimationFrame(frame);
})();
