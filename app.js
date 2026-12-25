"use strict";
/* ============================================================
   Mandelbrot explorer — arbitrary-precision, progressive rendering.

   Coordinates are BigInt fixed-point: the view center is an exact
   integer scaled by 2^S (S fractional bits, rescaled as the view
   zooms), keeping deep-zoom orbits exact far past float64's limits.
   The main thread and the worker pool run the same escape math —
   the two kernels must stay bit-identical.

   Rendering is spatially progressive: a pool of workers refines
   16px tiles through block passes (16 -> 4 -> 1), compositing
   results as they stream back so structure appears within ~10-20ms
   of any view change.

   Scheduler: one `pending` array holds unfinished tiles in dispatch
   order. Dispatch splices chunks off the front; a chunk that runs
   out of budget mid-tile is unshifted back for immediate retry; a
   phase ends only when pending is empty AND no chunks are in
   flight. View changes bump `epoch`; stale results are dropped and
   their workers immediately serve the new queue.

   Interaction stays instant: zoom/pan repaint from a float64
   preview sampler (interior color at extreme depth) while the exact
   render follows in the background; pans from an exact state only
   re-render the exposed edge strips.
   ============================================================ */

const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d', { alpha: false });
let W, H, img, buf32;

const SPAN = 3.2;
let zoom = 0;
// Fixed-point scale. Hard constraint: the per-pixel step must stay >= 1
// fixed-point unit (pixelFp ~ 2^(S - zoom - 8.5)), i.e. S >= zoom + ~11,
// so neighboring pixels keep distinct coordinates. The extra ~37 bits
// bound truncation noise at maxIter*2^-S ~ 2^-25 of a pixel — orders of
// magnitude below any escape decision. (The old 64 + 2*zoom carried
// ~2x the bits this needs; BigInt multiply cost scales with bits^2, so
// the slack was paid for on every iteration at every depth.)
let S = 48;
let centerX = 0n, centerY = 0n;
let maxIter = 100;
let BG = 0xFF1F1814;   // interior + exposed-strip color, set by the theme

const TILE = 16;
const BLOCKS = [16, 4, 1];
let tileCols, tileRows, tileCount, tileCost;

let dirtyX = [], dirtyY = [];
let raf = null, idleTimer = null, dragging = false, stripJob = null;
let epoch = 0;
let flushPending = false;

/* ---------------- palettes / themes ----------------
   Each theme is a cyclic list of RGB stops; the 4096-entry LUT
   is built by smoothstep-interpolating between neighboring
   stops. `bg` tints the interior (non-escaping) pixels and the
   exposed strips during pans. */
const THEMES = [
  { id: 'spectrum', label: 'Spectrum', bg: 0xFF1F1814, stops: (() => {
      // the original cosine rainbow, sampled as stops
      const s = [];
      for (let k = 0; k < 12; k++) {
        const t = k / 12;
        s.push([
          Math.round(255 * (0.5 + 0.5 * Math.cos(6.2831853 * (t + 0.00)))),
          Math.round(255 * (0.5 + 0.5 * Math.cos(6.2831853 * (t + 0.15)))),
          Math.round(255 * (0.5 + 0.5 * Math.cos(6.2831853 * (t + 0.20)))),
        ]);
      }
      return s;
    })() },
  { id: 'nebula', label: 'Nebula', bg: 0xFF141008, stops: [
      // Pillars-of-Creation palette: the wrap zone (far field and the
      // mid-escape bands) is night-teal space, teal gas and turquoise
      // mist climb to a gold ridgeline peak, then rust and dusty
      // crimson fall back through shadow into the night
      [10, 26, 38], [24, 66, 84], [52, 118, 128], [110, 182, 172], [196, 214, 164],
      [230, 192, 116], [224, 156, 88], [186, 108, 72], [158, 74, 62], [26, 40, 48] ] },
  { id: 'earth', label: 'Earth tones', bg: 0xFF140F08, stops: [
      [46, 30, 18], [102, 68, 38], [158, 110, 62], [198, 160, 104],
      [126, 134, 86], [72, 86, 50], [142, 92, 52], [92, 62, 36] ] },
  { id: 'cyberpunk', label: 'Cyberpunk', bg: 0xFF05030F, stops: [
      [8, 4, 24], [255, 20, 147], [0, 229, 255], [12, 6, 32],
      [157, 78, 221], [255, 230, 0], [24, 10, 48], [0, 180, 200] ] },
  { id: 'greyscale', label: 'Greyscale', bg: 0xFF000000, stops: [
      [0, 0, 0], [90, 90, 90], [200, 200, 200], [255, 255, 255],
      [200, 200, 200], [90, 90, 90] ] },
  { id: 'inferno', label: 'Inferno', bg: 0xFF050208, stops: [
      [4, 2, 8], [70, 10, 74], [170, 32, 84], [237, 112, 24],
      [252, 230, 160], [237, 112, 24], [120, 24, 64], [24, 6, 20] ] },
  { id: 'ocean', label: 'Ocean', bg: 0xFF020818, stops: [
      [2, 10, 40], [12, 64, 128], [28, 140, 176], [120, 220, 214],
      [235, 250, 244], [64, 160, 182], [14, 72, 132], [6, 24, 70] ] },
];

function buildLut(stops) {
  const lut = new Uint32Array(4096);
  const n = stops.length;
  for (let i = 0; i < 4096; i++) {
    const t = i / 4096 * n;
    const i0 = t | 0;
    let f = t - i0;
    f = f * f * (3 - 2 * f);                  // smoothstep
    const a = stops[i0 % n], b = stops[(i0 + 1) % n];
    const r = Math.round(a[0] + (b[0] - a[0]) * f);
    const g = Math.round(a[1] + (b[1] - a[1]) * f);
    const bl = Math.round(a[2] + (b[2] - a[2]) * f);
    // soften: pull each color partway toward its luminance so the
    // palette reads calmer (less chroma swing between neighbors)
    const lum = 0.299 * r + 0.587 * g + 0.114 * bl;
    const k = 0.35;
    lut[i] = (0xFF << 24) |
      (Math.round(bl + (lum - bl) * k) << 16) |
      (Math.round(g + (lum - g) * k) << 8) |
      Math.round(r + (lum - r) * k);
  }
  return lut;
}

let LUT = buildLut(THEMES[0].stops);
BG = THEMES[0].bg;

/* Cyclic color scale: the index is keyed to the absolute smooth
   iteration count, so a pixel's color is zoom-invariant. The cycles
   are log-spaced (local period grows with the iteration count), so
   fine high-iteration detail at deep zooms gets gentle hue steps
   while low-iteration views still sweep the whole palette. The
   palette is cyclic, so the wrap is seamless. */
const COL_M = 3200, COL_P0 = 40;

/* ============================================================
   WORKER KERNEL (stringified; must be self-contained)
   ============================================================ */
function mandelWorker() {
  const TILE = 16, SPAN = 3.2, COL_M = 3200, COL_P0 = 40;
  // fallback palette (cosine rainbow); the main thread overrides
  // LUT + INTERIOR with the active theme in every view message
  let LUT = new Uint32Array(4096);
  for (let i = 0; i < 4096; i++) {
    const t = i / 4096;
    const r = Math.round(255 * (0.5 + 0.5 * Math.cos(6.2831853 * (t + 0.00))));
    const g = Math.round(255 * (0.5 + 0.5 * Math.cos(6.2831853 * (t + 0.15))));
    const b = Math.round(255 * (0.5 + 0.5 * Math.cos(6.2831853 * (t + 0.20))));
    LUT[i] = (0xFF << 24) | (b << 16) | (g << 8) | r;
  }
  let INTERIOR = 0xFF1F1814;
  let V = null, lastSmooth = 0;
  // BigInt constants hoisted once per view message: rebuilding them per
  // sample meant ~6 BigInt allocations per pixel on the hottest path
  let KP = 0n, KSb = 0n, KBail = 0n, KSh40 = 0n, KFSh = 0n;

  function fpToFloat(v) { return Number(v >> KFSh) / Math.pow(2, 40); }

  function sampleColor(px, py) {
    if (V.zoom < 150) {
      // per-pixel step in complex units (span across W pixels, not span itself)
      const stepF = SPAN / (Math.pow(2, Math.min(V.zoom, 1000)) * V.W);
      const xf = fpToFloat(V.centerX) + (px - V.W / 2) * stepF;
      const yf = fpToFloat(V.centerY) + (py - V.H / 2) * stepF;
      const y2f = yf * yf;
      const qx = xf - 0.25, q = qx * qx + y2f;
      if (q * (q + qx) < 0.25 * y2f || (xf + 1) * (xf + 1) + y2f < 0.0625) {
        lastSmooth = V.maxIter; return INTERIOR;
      }
    }
    const cx = V.centerX + BigInt(px - (V.W >> 1)) * KP;
    const cy = V.centerY + BigInt(py - (V.H >> 1)) * KP;
    let zx = 0n, zy = 0n, i = 0, escaped = false, mag = 0n;
    // Exact orbit repetition under the truncated arithmetic is a proof of
    // boundedness: every future iterate equals an already-checked value,
    // so the bailout can never trigger and the answer is the same
    // INTERIOR a full maxIter run would give — bit-identical, at a
    // fraction of the cost. This is what makes interior-heavy views
    // (bulbs, cardioid) cheap at depth. pzx/pzy = z[i-1], ppzx/ppzy =
    // z[i-2]; the 0n seeds double as z[0] = (0,0), which is harmless.
    let pzx = 0n, pzy = 0n, ppzx = 0n, ppzy = 0n;
    for (; i < V.maxIter; i++) {
      const x2 = zx * zx, y2 = zy * zy;
      mag = x2 + y2;
      if (mag > KBail) { escaped = true; break; }
      // (zx+zx)*zy is the same exact product as 2n*zx*zy with one BigInt mul
      // fewer (~9% on the hot path); both are exact, so results are identical
      const t = ((zx + zx) * zy) >> KSb;
      const nzx = ((x2 - y2) >> KSb) + cx;
      const nzy = t + cy;
      if ((nzx === pzx && nzy === pzy) || (nzx === ppzx && nzy === ppzy)) break;
      ppzx = pzx; ppzy = pzy; pzx = nzx; pzy = nzy;
      zx = nzx; zy = nzy;
    }
    if (!escaped) { lastSmooth = V.maxIter; return INTERIOR; }
    const v = Number(mag >> KSh40) / Math.pow(2, 40);
    lastSmooth = i + 1 - Math.log2(Math.log2(Math.sqrt(v)));
    // log-spaced cyclic scale keyed to the absolute escape count
    return LUT[Math.floor(Math.log(lastSmooth + COL_P0) * COL_M) & 4095];
  }

  function renderTile(tx, ty, out, off, block) {
    const x0 = tx * TILE, y0 = ty * TILE;
    const xEnd = Math.min(x0 + TILE, V.W), yEnd = Math.min(y0 + TILE, V.H);
    let sum = 0;
    for (let by = y0; by < yEnd; by += block) {
      for (let bx = x0; bx < xEnd; bx += block) {
        const c = sampleColor(bx + (block >> 1), by + (block >> 1));
        sum += lastSmooth;
        const xe = Math.min(bx + block, xEnd), ye = Math.min(by + block, yEnd);
        for (let yy = by; yy < ye; yy++) {
          const ro = off + (yy - y0) * TILE;
          for (let xx = bx; xx < xe; xx++) out[ro + (xx - x0)] = c;
        }
      }
    }
    return sum;
  }

  self.onmessage = (e) => {
    const m = e.data;
    V = m.view;
    KP = (16n << BigInt(V.S - V.zoom)) / (5n * BigInt(V.W));
    KSb = BigInt(V.S);
    KBail = 256n << BigInt(2 * V.S);
    KSh40 = BigInt(2 * V.S - 40);
    KFSh = BigInt(V.S - 40);
    if (m.view.lut) LUT = m.view.lut;
    if (typeof m.view.bg === 'number') INTERIOR = m.view.bg;
    const tiles = m.tiles, N = tiles.length;
    const out = new Uint32Array(m.buf);
    const costs = new Float32Array(N);
    const tileCols = Math.ceil(V.W / TILE);
    const t0 = performance.now();
    let done = 0;
    for (; done < N; done++) {
      if (done > 0 && performance.now() - t0 >= (m.budget || 10)) break;
      const ti = tiles[done];
      costs[done] = renderTile(ti % tileCols, (ti / tileCols) | 0, out, done * TILE * TILE, V.block);
    }
    self.postMessage(
      { epoch: m.epoch, buf: m.buf, done, costs: costs.subarray(0, done) }, [m.buf]);
  };
}

/* ---------------- worker pool ---------------- */
let workers = [], nActive = 0;
let freeWorkers = [];
let workerJobs = [];      // per worker: { tiles, epoch } | null
let inFlight = 0;         // outstanding dispatches (never reset; every
                          // dispatch +1, every return/onerror -1)
const pool = [];

function startWorkers() {
  const hc = navigator.hardwareConcurrency || 4;
  nActive = Math.max(1, Math.min(hc - 1, 8));
  workerJobs = new Array(nActive).fill(null);
  try {
    const src = '(' + mandelWorker.toString() + ')()';
    const url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
    for (let i = 0; i < nActive; i++) {
      const w = new Worker(url);
      w.onmessage = (e) => onWorkerMsg(i, e);
      w.onerror = () => onWorkerError(i);
      workers.push(w);
      freeWorkers.push(i);
    }
  } catch (err) {
    nActive = 0;
  }
}

function onWorkerError(idx) {
  inFlight--;
  const it = workerJobs[idx];
  workerJobs[idx] = null;
  // re-queue only if the work still belongs to the current view
  if (it && it.epoch === epoch) pending.unshift(...it.tiles);
  if (!freeWorkers.includes(idx)) freeWorkers.push(idx);
  checkPhaseEnd();
  if (active) dispatchMore();
}

/* ---------------- scheduler ----------------
   pending: tiles not yet completed, in dispatch order.
   Dispatch splices from the front; a partial return unshifts
   the remainder back to the front so it is retried at once.
   ------------------------------------------------- */
let pending = [];
let curPhase = -1;
let doneCount = 0, totalItems = 0, active = false;
const CHUNK = 16;

/* Refine modes. `pristine` is true when every pixel on screen is an
   exact BigInt render (or was shifted there exactly by a pan). A pan
   from that state only needs its exposed strips re-rendered — the
   shifted interior is already exact — so refine can be restricted to
   the dirty tiles with a short phase list instead of redoing the
   whole canvas. */
let pristine = false;
let refinePhases = BLOCKS;     // [16, 4, 1] full | [4, 1] strip-only
let tileFilter = null;         // Set of tile indices to refine | null = all

/* Fisher-Yates: shuffles in place, returns the list */
function shuffle(list) {
  for (let i = list.length - 1; i > 0; i--) {
    const j = (Math.random() * (i + 1)) | 0;
    const t = list[i]; list[i] = list[j]; list[j] = t;
  }
  return list;
}

function shuffledIndices(n) {
  const a = new Int32Array(n);
  for (let i = 0; i < n; i++) a[i] = i;
  return shuffle(Array.from(a));
}

function buildQueue(phase) {
  let list;
  if (tileFilter) list = shuffle(Array.from(tileFilter));
  else list = shuffledIndices(tileCount);
  if (phase === refinePhases.length - 1) {
    // final phase: most expensive tiles first so the tail isn't slow
    const keys = new Float32Array(tileCount);
    for (let i = 0; i < tileCount; i++) keys[i] = tileCost[i] * (0.5 + Math.random());
    list.sort((a, b) => keys[b] - keys[a]);
  }
  return list;
}

function currentView() {
  // lut + bg ride along so workers render with the active theme
  return { centerX, centerY, S, zoom, W, H, maxIter, block: refinePhases[curPhase], lut: LUT, bg: BG };
}

function computeMaxIter() {
  return Math.min(3000, 80 + 25 * Math.max(0, zoom));
}

function beginRefine(items) {
  curPhase = 0;
  pending = buildQueue(0);
  doneCount = 0;
  totalItems = items;
  active = true;
  dispatchMore();
  requestFlush();
}

function startRefine() {
  maxIter = computeMaxIter();
  clearTimeout(idleTimer);
  refinePhases = BLOCKS;
  tileFilter = null;
  beginRefine(refinePhases.length * tileCount);
}

function startStripRefine() {
  clearTimeout(idleTimer);
  // tiles overlapping the exposed strips; everything else is exact
  const set = new Set();
  for (const [a, b] of dirtyX) {
    const t0 = (a / TILE) | 0, t1 = ((b - 1) / TILE) | 0;
    for (let t = t0; t <= t1; t++)
      for (let r = 0; r < tileRows; r++) set.add(r * tileCols + t);
  }
  for (const [a, b] of dirtyY) {
    const r0 = (a / TILE) | 0, r1 = ((b - 1) / TILE) | 0;
    for (let r = r0; r <= r1; r++)
      for (let t = 0; t < tileCols; t++) set.add(r * tileCols + t);
  }
  if (set.size === 0) {                        // nothing exposed: still exact
    pristine = true; dirtyX = []; dirtyY = []; updateHud(); return;
  }
  if (set.size === tileCount) { startRefine(); return; }   // no savings
  refinePhases = [4, 1];
  tileFilter = set;
  beginRefine(refinePhases.length * set.size);
}

function dispatchMore() {
  if (nActive === 0) { pump(); return; }   // fallback: frame() drives rendering
  while (active && pending.length > 0 && freeWorkers.length > 0) {
    const wi = freeWorkers.pop();
    const N = Math.min(CHUNK, pending.length);
    const tiles = pending.splice(0, N);    // remove from pending
    workerJobs[wi] = { tiles, epoch };
    inFlight++;
    let buf = pool.pop();
    if (!buf || buf.byteLength < N * TILE * TILE * 4) buf = new ArrayBuffer(N * TILE * TILE * 4);
    workers[wi].postMessage(
      { epoch, view: currentView(), tiles: Int32Array.from(tiles), buf, budget: 10 }, [buf]);
  }
}

function onWorkerMsg(idx, e) {
  inFlight--;
  if (!freeWorkers.includes(idx)) freeWorkers.push(idx);
  const m = e.data;
  const it = workerJobs[idx];
  workerJobs[idx] = null;
  if (m.buf) pool.push(m.buf);

  if (m.epoch !== epoch || !it) {
    // stale view: discard tiles, but the freed worker may serve
    // the new pending list immediately
    if (active) dispatchMore();
    // the discarded job may have been the LAST outstanding one, and this
    // path has no tiles to composite — so the phase-end/completion check
    // the fresh path would have run must happen here too. Without it, a
    // refine whose queue drains while stale jobs are still in flight
    // freezes on "refining phase X/Y" until the next view change.
    checkPhaseEnd();
    return;
  }
  const tiles = it.tiles;
  compositeTiles(tiles, m.done, m.buf);
  if (curPhase === 0) {
    for (let k = 0; k < m.done; k++) tileCost[tiles[k]] = m.costs[k];
  }
  doneCount += m.done;

  if (m.done < tiles.length) pending.unshift(...tiles.slice(m.done));

  checkPhaseEnd();
  requestFlush();
  if (active) dispatchMore();
}

function checkPhaseEnd() {
  if (!active) return;
  if (pending.length === 0 && inFlight === 0) {
    if (curPhase < refinePhases.length - 1) {
      curPhase++;
      pending = buildQueue(curPhase);
      dispatchMore();
    } else {
      active = false;
      pristine = true;      // every pixel is now an exact render
      dirtyX = []; dirtyY = [];
      updateHud();
    }
  }
}

function compositeTiles(tiles, done, srcBuf) {
  const src = new Uint32Array(srcBuf);
  for (let k = 0; k < done; k++) {
    const ti = tiles[k];
    const x0 = (ti % tileCols) * TILE, y0 = ((ti / tileCols) | 0) * TILE;
    const xEnd = Math.min(x0 + TILE, W), yEnd = Math.min(y0 + TILE, H);
    let so = k * TILE * TILE;
    for (let y = y0; y < yEnd; y++) {
      const o = y * W;
      for (let x = x0; x < xEnd; x++) buf32[o + x] = src[so + (y - y0) * TILE + (x - x0)];
    }
  }
}

function requestFlush() {
  if (flushPending) return;
  flushPending = true;
  requestAnimationFrame(() => {
    flushPending = false;
    ctx.putImageData(img, 0, 0);
    updateHud();
  });
}

/* ---------------- main-thread sample + fallback ---------------- */
let lastSmooth = 0;
function fpToFloat(v) { return Number(v >> BigInt(S - 40)) / Math.pow(2, 40); }
function pixelFp() { return (16n << BigInt(S - zoom)) / (5n * BigInt(W)); }
function initCenter() { centerX = (-3n * (1n << BigInt(S))) / 5n; centerY = 0n; }
function rescaleCenter(oldS) {
  const d = BigInt(S - oldS);
  if (d >= 0n) { centerX <<= d; centerY <<= d; }
  else { centerX >>= -d; centerY >>= -d; }
}

function sampleColor(px, py) {
  if (zoom < 150) {
    // per-pixel step in complex units (span across W pixels, not span itself)
    const stepF = SPAN / (Math.pow(2, Math.min(zoom, 1000)) * W);
    const xf = fpToFloat(centerX) + (px - W / 2) * stepF;
    const yf = fpToFloat(centerY) + (py - H / 2) * stepF;
    const y2f = yf * yf;
    const qx = xf - 0.25, q = qx * qx + y2f;
    if (q * (q + qx) < 0.25 * y2f || (xf + 1) * (xf + 1) + y2f < 0.0625) {
      lastSmooth = maxIter; return BG;
    }
  }
  const p = pixelFp(), Sb = BigInt(S), Sb2 = BigInt(2 * S);
  const bailout = 256n << Sb2;
  const cx = centerX + BigInt(px - (W >> 1)) * p;
  const cy = centerY + BigInt(py - (H >> 1)) * p;
  let zx = 0n, zy = 0n, i = 0, escaped = false, mag = 0n;
  // must mirror the worker kernel exactly — see its cycle-detection note
  let pzx = 0n, pzy = 0n, ppzx = 0n, ppzy = 0n;
  for (; i < maxIter; i++) {
    const x2 = zx * zx, y2 = zy * zy;
    mag = x2 + y2;
    if (mag > bailout) { escaped = true; break; }
    const t = ((zx + zx) * zy) >> Sb; // same exact product as 2n*zx*zy, one mul fewer
    const nzx = ((x2 - y2) >> Sb) + cx;
    const nzy = t + cy;
    if ((nzx === pzx && nzy === pzy) || (nzx === ppzx && nzy === ppzy)) break;
    ppzx = pzx; ppzy = pzy; pzx = nzx; pzy = nzy;
    zx = nzx; zy = nzy;
  }
  if (!escaped) { lastSmooth = maxIter; return BG; }
  const v = Number(mag >> BigInt(2 * S - 40)) / Math.pow(2, 40);
  lastSmooth = i + 1 - Math.log2(Math.log2(Math.sqrt(v)));
  // log-spaced cyclic scale keyed to the absolute escape count
  return LUT[Math.floor(Math.log(lastSmooth + COL_P0) * COL_M) & 4095];
}

function renderTileMain(tx, ty, b) {
  const x0 = tx * TILE, y0 = ty * TILE;
  const xEnd = Math.min(x0 + TILE, W), yEnd = Math.min(y0 + TILE, H);
  let sum = 0;
  for (let by = y0; by < yEnd; by += b) {
    for (let bx = x0; bx < xEnd; bx += b) {
      const c = sampleColor(bx + (b >> 1), by + (b >> 1));
      sum += lastSmooth;
      const xe = Math.min(bx + b, xEnd), ye = Math.min(by + b, yEnd);
      for (let yy = by; yy < ye; yy++) {
        const o = yy * W;
        for (let xx = bx; xx < xe; xx++) buf32[o + xx] = c;
      }
    }
  }
  if (b === 16) tileCost[ty * tileCols + tx] = sum;
}

function dispatchSync(budgetMs) {
  const t0 = performance.now();
  const b = refinePhases[curPhase];
  while (active && pending.length > 0 && performance.now() - t0 < budgetMs) {
    const ti = pending.shift();
    renderTileMain(ti % tileCols, (ti / tileCols) | 0, b);
    doneCount++;
  }
  checkPhaseEnd();
}

function frame() {
  raf = null;
  if (nActive === 0 && active) {
    dispatchSync(16);
    requestFlush();
    if (active) pump();
  }
}
function pump() { if (!raf) raf = requestAnimationFrame(frame); }

/* ---------------- float64 preview sampler ----------------
   Same math as sampleColor but in double precision: ~100x faster and
   plenty accurate for transient preview passes (coarse preview, pan
   strip fill) that the exact BigInt render immediately refines.
   Below FLOAT_ZOOM_MAX the view span stays comfortably representable
   in float64 (pixel step >> coordinate ULP), so previews are instant.
   At/above it, per-pixel structure would collapse onto the center's
   ULP grid AND exact samples get too slow (maxIter grows with zoom),
   so the UI switches strategy instead: zooms paint the interior color
   and let workers reveal exact phase-0 blocks progressively; pans keep
   the instant shift + BG strips and sharpen via strip refine after
   mouseup. (sampleColorFast still defers to the exact path when it is
   called directly at depth.) */
const FLOAT_ZOOM_MAX = 40;
function sampleColorFast(px, py) {
  if (zoom >= FLOAT_ZOOM_MAX) return sampleColor(px, py);
  const stepF = SPAN / (Math.pow(2, zoom) * W);
  // interior early-out uses the same float offsets as the exact path
  const xfC = fpToFloat(centerX) + (px - W / 2) * stepF;
  const yfC = fpToFloat(centerY) + (py - H / 2) * stepF;
  const y2c = yfC * yfC;
  const qxc = xfC - 0.25, qc = qxc * qxc + y2c;
  if (qc * (qc + qxc) < 0.25 * y2c || (xfC + 1) * (xfC + 1) + y2c < 0.0625) {
    lastSmooth = maxIter; return BG;
  }
  // the iteration must center exactly like the BigInt kernels
  // (W>>1 / H>>1, not W/2 / H/2 — a half-pixel shift diverges chaotically).
  // Center via Number(bigint) * 2^-S: the power-of-2 scale is exact, so
  // the only rounding is the bigint->double conversion (~1e-16 relative),
  // far tighter than fpToFloat's 2^-40 truncation.
  const inv = 1 / Math.pow(2, S);
  const xf = Number(centerX) * inv + (px - (W >> 1)) * stepF;
  const yf = Number(centerY) * inv + (py - (H >> 1)) * stepF;
  let zx = 0, zy = 0, i = 0, m = 0, escaped = false;
  for (; i < maxIter; i++) {
    const x2 = zx * zx, yi = zy * zy;
    m = x2 + yi;
    if (m > 256) { escaped = true; break; }   // same bailout as the BigInt kernel
    zy = 2 * zx * zy + yf;
    zx = x2 - yi + xf;
  }
  if (!escaped) { lastSmooth = maxIter; return BG; }
  lastSmooth = i + 1 - Math.log2(Math.log2(Math.sqrt(m)));
  return LUT[Math.floor(Math.log(lastSmooth + COL_P0) * COL_M) & 4095];
}

/* ---------------- synchronous coarse preview ---------------- */
function coarsePreview() {
  let b = 16;
  while ((W * H) / (b * b) > 1500) b *= 2;
  for (let y = 0; y < H; y += b) {
    const ye = Math.min(y + b, H);
    for (let x = 0; x < W; x += b) {
      const xe = Math.min(x + b, W);
      const c = sampleColorFast(x + (b >> 1), y + (b >> 1));
      for (let yy = y; yy < ye; yy++) {
        const o = yy * W;
        for (let xx = x; xx < xe; xx++) buf32[o + xx] = c;
      }
    }
  }
}

/* ---------------- instant pan ---------------- */
function mergeIv(list) {
  const s = list.slice().sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const iv of s) {
    const l = out[out.length - 1];
    if (l && iv[0] <= l[1]) l[1] = Math.max(l[1], iv[1]);
    else out.push([iv[0], iv[1]]);
  }
  return out;
}
function shiftIv(list, d, lim) {
  const out = [];
  for (const iv of list) {
    const a = Math.max(0, iv[0] + d), b = Math.min(lim, iv[1] + d);
    if (b > a) out.push([a, b]);
  }
  return out;
}

function invalidateRefine() {
  epoch++;
  active = false;
  pending = [];
  doneCount = 0;
  // NOTE: workerJobs/inFlight/freeWorkers are intentionally NOT reset.
  // Stale worker results arrive within ~10ms, are discarded by the
  // epoch check, release their workers, and trigger dispatchMore so
  // freed workers serve the new pending list.
}

function panPixels(dx, dy) {
  if (!dx && !dy) return;
  const p = pixelFp();
  centerX -= BigInt(dx) * p;
  centerY -= BigInt(dy) * p;
  invalidateRefine();
  clearTimeout(idleTimer);

  if (Math.abs(dx) >= W || Math.abs(dy) >= H) {
    dirtyX = []; dirtyY = [];
    if (zoom < FLOAT_ZOOM_MAX) coarsePreview(); else buf32.fill(BG);
    ctx.putImageData(img, 0, 0); startRefine(); return;
  }
  for (let y = 0; y < H; y++) {
    const o = y * W;
    if (dx > 0)      buf32.copyWithin(o + dx, o, o + W - dx);
    else if (dx < 0) buf32.copyWithin(o, o - dx, o + W);
  }
  if (dy > 0) buf32.copyWithin(dy * W, 0, (H - dy) * W);
  else if (dy < 0) buf32.copyWithin(0, -dy * W, H * W);

  dirtyX = shiftIv(dirtyX, dx, W);
  dirtyY = shiftIv(dirtyY, dy, H);
  if (dx > 0) { for (let y = 0; y < H; y++) buf32.fill(BG, y * W, y * W + dx); dirtyX.push([0, dx]); }
  else if (dx < 0) { for (let y = 0; y < H; y++) buf32.fill(BG, y * W + W + dx, y * W + W); dirtyX.push([W + dx, W]); }
  // exposed-strip side must match where the shift leaves garbage:
  // dy>0 moves content down (garbage at top), dy<0 moves it up (garbage at bottom)
  if (dy > 0) { buf32.fill(BG, 0, dy * W); dirtyY.push([0, dy]); }
  else if (dy < 0) { buf32.fill(BG, (H + dy) * W, H * W); dirtyY.push([H + dy, H]); }
  dirtyX = mergeIv(dirtyX); dirtyY = mergeIv(dirtyY);

  if (zoom >= FLOAT_ZOOM_MAX) {
    // deep zoom: exact strip samples are far too slow to crawl during a
    // drag (they would stall the frame loop for many frames per move).
    // keep the instant shift + BG strips; strip-refine workers sharpen
    // the edges exactly after the drag ends.
    stripJob = null;
    ctx.putImageData(img, 0, 0);
    updateHud();          // dirty strips pending -> "fixing edges", not stale "fully refined"
    scheduleIdleRefine();
    return;
  }
  const rects = [];
  for (const [a, b] of dirtyX) rects.push({ x0: a, y0: 0, x1: b, y1: H });
  for (const [a, b] of dirtyY) rects.push({ x0: 0, y0: a, x1: W, y1: b });
  stripJob = { rects, pos: 0 };
  ctx.putImageData(img, 0, 0);
  pumpStrips();
}

function pumpStrips() {
  cancelAnimationFrame(raf);
  raf = requestAnimationFrame(() => {
    const t0 = performance.now();
    while (stripJob && stripJob.pos < stripJob.rects.length && performance.now() - t0 < 15) {
      const r = stripJob.rects[stripJob.pos];
      if (r.by === undefined) {
        // coarse block fill (same idea as coarsePreview): exposed edges get
        // structured content within a frame or two instead of the old
        // per-pixel exact sampling that crawled row by row, top to bottom
        let b = 4;
        while ((r.x1 - r.x0) * (r.y1 - r.y0) / (b * b) > 1000) b *= 2;
        r.b = b; r.by = r.y0;
      }
      while (r.by < r.y1 && performance.now() - t0 < 15) {
        const ye = Math.min(r.by + r.b, r.y1);
        for (let bx = r.x0; bx < r.x1; bx += r.b) {
          const xe = Math.min(bx + r.b, r.x1);
          const c = sampleColorFast(bx + (r.b >> 1), r.by + (r.b >> 1));
          for (let yy = r.by; yy < ye; yy++) {
            const o = yy * W;
            for (let xx = bx; xx < xe; xx++) buf32[o + xx] = c;
          }
        }
        r.by = ye;
      }
      if (r.by >= r.y1) stripJob.pos++;
    }
    ctx.putImageData(img, 0, 0);
    // NB: updateHud runs while stripJob is still set on purpose — the
    // "fixing edges" label must stay up through the idle gap until the
    // strip refine actually takes over (clearing it first would briefly
    // claim "fully refined" over unfixed strips).
    updateHud();
    if (stripJob && stripJob.pos < stripJob.rects.length) pumpStrips();
    // release the rAF slot: this callback has fired, and a stale id here
    // would block pump() from scheduling the worker-less fallback frames
    else { stripJob = null; raf = null; scheduleIdleRefine(); }
  });
}

function scheduleIdleRefine() {
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => {
    if (active) return;                                    // already refining
    if (stripJob || dragging) { scheduleIdleRefine(); return; }  // busy: poll again
    // from an exact state only the exposed strips need re-rendering
    if (pristine) startStripRefine(); else startRefine();
  }, 80);
}

/* ---------------- view change ---------------- */
function newViewPreview() {
  invalidateRefine();
  stripJob = null;
  clearTimeout(idleTimer);
  dirtyX = []; dirtyY = [];
  pristine = false;   // coarse preview is not exact; full refine will follow
  // preview samplers need THIS view's iteration budget (colors depend
  // on escape counts)
  maxIter = computeMaxIter();
  // shallow zoom: the float sampler paints a full coarse preview in 1-2ms.
  // deep zoom: exact samples are ~100-300us each (maxIter grows with zoom),
  // so a synchronous coarse pass would freeze the UI 100ms+ per wheel tick;
  // fill with the interior color instead and let the workers paint phase-0
  // blocks progressively (first chunks land within ~10-20ms).
  if (zoom < FLOAT_ZOOM_MAX) coarsePreview();
  else buf32.fill(BG);
  ctx.putImageData(img, 0, 0);
  startRefine();
}

function anchorZoom(mx, my, dir) {
  const nz = Math.max(-6, Math.min(800, zoom + dir));
  if (nz === zoom) return;
  const p = pixelFp();
  const ax = centerX + BigInt(mx - (W >> 1)) * p;
  const ay = centerY + BigInt(my - (H >> 1)) * p;
  let nax, nay;
  if (dir > 0) { nax = ax + ((centerX - ax) >> 1n); nay = ay + ((centerY - ay) >> 1n); }
  else { nax = ax + (centerX - ax) * 2n; nay = ay + (centerY - ay) * 2n; }
  const oldS = S;
  zoom = nz;
  S = Math.max(48, 48 + zoom);
  centerX = nax; centerY = nay;
  rescaleCenter(oldS);
  newViewPreview();
}

/* ---------------- interaction ---------------- */
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  const r = canvas.getBoundingClientRect();
  anchorZoom(e.clientX - r.left, e.clientY - r.top, e.deltaY < 0 ? 1 : -1);
}, { passive: false });
canvas.addEventListener('dblclick', e => {
  const r = canvas.getBoundingClientRect();
  anchorZoom(e.clientX - r.left, e.clientY - r.top, 1);
});
let lx = 0, ly = 0;
canvas.addEventListener('mousedown', e => { dragging = true; lx = e.clientX; ly = e.clientY; });
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  // round deltas with the remainder carried forward: clientX can be
  // fractional under browser zoom, and panPixels needs integers (BigInt)
  const ix = Math.round(e.clientX - lx), iy = Math.round(e.clientY - ly);
  lx += ix; ly += iy;
  panPixels(ix, iy);
});

/* ---------------- touch (mobile) ----------------
   One finger pans through the same path as a mouse drag; two fingers
   pinch-zoom anchored at the gesture midpoint (and pan while they
   move); a quick second tap zooms in. preventDefault on touchstart
   also suppresses the synthetic mouse events, so gestures are never
   double-handled. */
let touchMode = null;                 // null | 'pan' | 'pinch'
let touchLastX = 0, touchLastY = 0;
let pinchDist0 = 0, pinchSteps = 0;
let pinchMidX = 0, pinchMidY = 0;
let lastTapTime = 0, lastTapX = 0, lastTapY = 0;

function touchDist(t) {
  const dx = t[0].clientX - t[1].clientX, dy = t[0].clientY - t[1].clientY;
  return Math.sqrt(dx * dx + dy * dy);
}

canvas.addEventListener('touchstart', e => {
  e.preventDefault();
  if (e.touches.length === 1) {
    const t = e.touches[0];
    const now = performance.now();
    if (now - lastTapTime < 350 &&
        Math.abs(t.clientX - lastTapX) < 40 && Math.abs(t.clientY - lastTapY) < 40) {
      // double tap: zoom in at the tap point; consume the tap so the
      // same finger can't also start a pan (a third tap re-arms)
      lastTapTime = 0;
      touchMode = null; dragging = false;
      const r = canvas.getBoundingClientRect();
      anchorZoom(t.clientX - r.left, t.clientY - r.top, 1);
      return;
    }
    lastTapTime = now; lastTapX = t.clientX; lastTapY = t.clientY;
    touchMode = 'pan'; dragging = true;
    touchLastX = t.clientX; touchLastY = t.clientY;
  } else if (e.touches.length === 2) {
    touchMode = 'pinch'; dragging = true;
    lastTapTime = 0;
    pinchDist0 = Math.max(24, touchDist(e.touches));
    pinchMidX = (e.touches[0].clientX + e.touches[1].clientX) / 2;
    pinchMidY = (e.touches[0].clientY + e.touches[1].clientY) / 2;
    pinchSteps = 0;
  }
}, { passive: false });

window.addEventListener('touchmove', e => {
  if (!touchMode) return;
  e.preventDefault();
  if (touchMode === 'pan' && e.touches.length === 1) {
    const t = e.touches[0];
    const ix = Math.round(t.clientX - touchLastX), iy = Math.round(t.clientY - touchLastY);
    touchLastX += ix; touchLastY += iy;   // carry the remainder: no drift
    panPixels(ix, iy);
  } else if (touchMode === 'pinch' && e.touches.length >= 2) {
    const mx = (e.touches[0].clientX + e.touches[1].clientX) / 2;
    const my = (e.touches[0].clientY + e.touches[1].clientY) / 2;
    // two-finger drag pans as well as zooms
    const px = Math.round(mx - pinchMidX), py = Math.round(my - pinchMidY);
    pinchMidX += px; pinchMidY += py;
    panPixels(px, py);
    // absolute scale control: target step count = log2(now / at-gesture-start)
    const want = Math.round(Math.log2(touchDist(e.touches) / pinchDist0));
    let delta = want - pinchSteps;
    if (delta > 3) delta = 3; else if (delta < -3) delta = -3;   // cap per event
    if (delta !== 0) {
      const r = canvas.getBoundingClientRect();
      const dir = delta > 0 ? 1 : -1;
      for (let k = 0; k < (delta > 0 ? delta : -delta); k++)
        anchorZoom(mx - r.left, my - r.top, dir);
      pinchSteps += delta;
    }
  }
}, { passive: false });

function touchEndHandler(e) {
  if (e.touches.length === 0) { touchMode = null; dragging = false; }
  else if (touchMode === 'pinch' && e.touches.length === 1) {
    // one finger lifted mid-pinch: keep panning from the remaining one
    touchMode = 'pan';
    lastTapTime = 0;
    touchLastX = e.touches[0].clientX; touchLastY = e.touches[0].clientY;
  }
}
window.addEventListener('touchend', touchEndHandler);
window.addEventListener('touchcancel', touchEndHandler);

const themeSel = document.getElementById('theme');
for (const th of THEMES) {
  const o = document.createElement('option');
  o.value = th.id; o.textContent = th.label;
  themeSel.appendChild(o);
}
themeSel.onchange = () => {
  const th = THEMES.find(t => t.id === themeSel.value);
  LUT = buildLut(th.stops);
  BG = th.bg;
  newViewPreview();
};
window.addEventListener('keydown', e => {
  if (e.key === '+' || e.key === '=') anchorZoom(W >> 1, H >> 1, 1);
  if (e.key === '-' || e.key === '_') anchorZoom(W >> 1, H >> 1, -1);
  if (e.key === 'r' || e.key === 'R') { zoom = 0; S = 48; initCenter(); newViewPreview(); }
});

/* ---------------- HUD ---------------- */
const hud = document.getElementById('hud');
const bar = document.getElementById('bar');
function updateHud() {
  const mag = Math.pow(2, zoom);
  let label = 'fully refined', pct = 100;
  if (active) {
    pct = Math.min(100, doneCount / totalItems * 100);
    label = `refining phase ${curPhase + 1}/${refinePhases.length} ${pct.toFixed(0)}%`;
  } else if (stripJob || dirtyX.length || dirtyY.length) label = 'fixing edges';
  bar.style.width = pct.toFixed(1) + '%';
  // only what the user acts on: where they are, how deep, how far along
  hud.textContent =
    `zoom:   ${mag >= 1e5 ? mag.toExponential(2) : mag.toFixed(1)}x\n` +
    `center: ${fpToFloat(centerX).toPrecision(14)}, ${fpToFloat(centerY).toPrecision(14)}\n` +
    label;
}

/* ---------------- setup ---------------- */
function initTiles() {
  tileCols = Math.ceil(W / TILE);
  tileRows = Math.ceil(H / TILE);
  tileCount = tileCols * tileRows;
  tileCost = new Float32Array(tileCount);
}
function resize() {
  W = canvas.width = window.innerWidth;
  H = canvas.height = window.innerHeight;
  img = ctx.createImageData(W, H);
  buf32 = new Uint32Array(img.data.buffer);
  initTiles();
  newViewPreview();
}
window.addEventListener('resize', resize);

startWorkers();
initCenter();
resize();
