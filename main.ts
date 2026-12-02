// Nonogram solver: exact line solving (prefix/suffix placement DP) iterated to a
// fixpoint, full probing of unknown cells, and depth-first search that branches
// on whole clue-blocks (placing a block at one of its feasible starts) with
// deterministic randomized restarts.
// Original work, written for the make.fun nonogram-solver-01 competition.
// Node 22+: plain JavaScript, no dependencies, no I/O outside /input and /output,
// no clock reads, no randomness from the environment: a fixed-seed PRNG drives
// every restart, so the same input always produces the same bytes. Work is
// budgeted by counting line solves and search nodes, never by wall time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.NG_DEBUG === '1';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work budget (deterministic: counts line solves, never wall time).
// ---------------------------------------------------------------------------
const budget = { used: 0, limit: Number(process.env.NG_BUDGET_LIMIT ?? 1000000), perPuzzle: Number(process.env.NG_PER_PUZZLE ?? 180000), puzzleLimit: 0 };
const BRANCH_MODE = process.env.NG_BRANCH_MODE ?? 'block'; // 'block' | 'cell'
const PROBE_ROUNDS = Number(process.env.NG_PROBE_ROUNDS ?? 3);
const PROBE_MAX = Number(process.env.NG_PROBE_MAX ?? 600);
function budgetLeft() { return Math.min(budget.limit, budget.puzzleLimit) - budget.used; }

// Search statistics (debug only).
const stats = { nodes: 0, attempts: 0 };

// Fixed-seed PRNG (mulberry32): every restart is deterministic.
function makeRng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Scratch buffers reused by every line DP (avoids per-call allocation).
// NOTE: the reuse test must cover maxN as well as need: emp/canFill/
// canEmpty are sized by maxN alone, while need=(maxM+1)*(maxN+1) can
// SHRINK when a later puzzle has a longer side but shorter clues — reusing
// the old buffers then leaves canFill/canEmpty too short, and lineSolve
// reads undefined past their end and reports false contradictions (this
// silently failed fresh2/i004 when it followed i003: need 341 < 348 but
// maxN 30 > 28).
let scratch = null;
function getScratch(maxN, maxM) {
  const need = (maxM + 1) * (maxN + 1);
  if (!scratch || scratch.size < need || scratch.maxN < maxN) {
    scratch = {
      size: need,
      maxN,
      pref: new Uint8Array(need),
      suff: new Uint8Array(need),
      emp: new Uint16Array(maxN + 1),
      canFill: new Uint8Array(maxN),
      canEmpty: new Uint8Array(maxN),
    };
  }
  return scratch;
}

// ---------------------------------------------------------------------------
// Line DP.
//
// pref[k][i] = the first k blocks can be placed inside cells [0..i), covering
//              every known-filled cell in [0..i).
// suff[t][i] = the last t blocks can be placed inside cells [i..n), covering
//              every known-filled cell in [i..n).
// Fills sc.pref / sc.suff. Returns false when no placement is consistent.
// ---------------------------------------------------------------------------
function computeDP(cells, clue, sc) {
  const n = cells.length;
  const m = clue.length;
  const W = n + 1;
  const pref = sc.pref;
  const suff = sc.suff;

  pref[0] = 1;
  for (let i = 1; i <= n; i++) pref[i] = (pref[i - 1] && cells[i - 1] !== FILLED) ? 1 : 0;
  for (let k = 1; k <= m; k++) {
    pref[k * W] = 0;
    const b = clue[k - 1];
    const row = k * W;
    const prev = (k - 1) * W;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (cells[i - 1] !== FILLED && pref[row + i - 1]) ok = 1;
      else if (i >= b) {
        const s = i - b;
        let blockOk = 1;
        for (let j = s; j < i; j++) {
          if (cells[j] === EMPTY) { blockOk = 0; break; }
        }
        if (blockOk) {
          if (k === 1) {
            if (pref[s]) ok = 1;
          } else if (s >= 1 && cells[s - 1] !== FILLED && pref[prev + s - 1]) {
            ok = 1;
          }
        }
      }
      pref[row + i] = ok;
    }
  }
  if (!pref[m * W + n]) return false;

  suff[n] = 1;
  for (let i = n - 1; i >= 0; i--) suff[i] = (suff[i + 1] && cells[i] !== FILLED) ? 1 : 0;
  for (let t = 1; t <= m; t++) {
    suff[t * W + n] = 0;
    const b = clue[m - t];
    const row = t * W;
    const prev = (t - 1) * W;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== FILLED && suff[row + i + 1]) ok = 1;
      else if (i + b <= n) {
        let blockOk = 1;
        for (let j = i; j < i + b; j++) {
          if (cells[j] === EMPTY) { blockOk = 0; break; }
        }
        if (blockOk) {
          if (t === 1) {
            if (suff[i + b]) ok = 1;
          } else if (i + b < n && cells[i + b] !== FILLED && suff[prev + i + b + 1]) {
            ok = 1;
          }
        }
      }
      suff[row + i] = ok;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact line solver: decides every cell forced by the line's placements.
// Returns -1 on contradiction, -2 on budget exhaustion, otherwise the number
// of cells it newly decided. Mutates cells in place.
// ---------------------------------------------------------------------------
function lineSolve(cells, clue, sc) {
  const n = cells.length;
  const m = clue.length;
  const W = n + 1;
  budget.used++;
  if (budget.used > budget.limit || budget.used > budget.puzzleLimit) return -2;
  if (!computeDP(cells, clue, sc)) return -1;

  const pref = sc.pref;
  const suff = sc.suff;
  const emp = sc.emp;
  const canFill = sc.canFill;
  const canEmpty = sc.canEmpty;

  emp[0] = 0;
  for (let i = 0; i < n; i++) emp[i + 1] = emp[i] + (cells[i] === EMPTY ? 1 : 0);

  canFill.fill(0, 0, n);
  canEmpty.fill(0, 0, n);
  for (let j = 0; j < n; j++) {
    if (cells[j] === FILLED) { canFill[j] = 1; continue; }
    if (cells[j] === EMPTY) { canEmpty[j] = 1; continue; }
    // Empty: blocks split around j.
    let ce = 0;
    for (let k = 0; k <= m; k++) {
      if (pref[k * W + j] && suff[(m - k) * W + j + 1]) { ce = 1; break; }
    }
    canEmpty[j] = ce;
  }
  // Filled: some block covers j in a placement consistent on both sides.
  for (let k = 0; k < m; k++) {
    const b = clue[k];
    for (let s = 0; s + b <= n; s++) {
      if (emp[s + b] - emp[s] !== 0) continue;
      let preOk;
      if (k === 0) preOk = pref[s] === 1;
      else preOk = s >= 1 && cells[s - 1] !== FILLED && pref[k * W + s - 1] === 1;
      if (!preOk) continue;
      let sufOk;
      if (k === m - 1) sufOk = suff[s + b] === 1;
      else sufOk = cells[s + b] !== FILLED && suff[(m - k - 1) * W + s + b + 1] === 1;
      if (!sufOk) continue;
      for (let j = s; j < s + b; j++) canFill[j] = 1;
    }
  }

  let changed = 0;
  for (let j = 0; j < n; j++) {
    if (cells[j] !== UNKNOWN) continue;
    if (!canFill[j] && !canEmpty[j]) return -1;
    if (!canEmpty[j]) { cells[j] = FILLED; changed++; }
    else if (!canFill[j]) { cells[j] = EMPTY; changed++; }
  }
  return changed;
}

// ---------------------------------------------------------------------------
// Feasible start positions of every block of a line, from the DP tables.
// Returns an array (one list per block) or null on contradiction.
// ---------------------------------------------------------------------------
function blockOptions(cells, clue, sc) {
  const n = cells.length;
  const m = clue.length;
  const W = n + 1;
  budget.used++;
  if (budget.used > budget.limit || budget.used > budget.puzzleLimit) return null;
  if (!computeDP(cells, clue, sc)) return null;
  const pref = sc.pref;
  const suff = sc.suff;
  const emp = sc.emp;
  emp[0] = 0;
  for (let i = 0; i < n; i++) emp[i + 1] = emp[i] + (cells[i] === EMPTY ? 1 : 0);
  const out = [];
  for (let k = 0; k < m; k++) {
    const b = clue[k];
    const starts = [];
    for (let s = 0; s + b <= n; s++) {
      if (emp[s + b] - emp[s] !== 0) continue;
      let preOk;
      if (k === 0) preOk = pref[s] === 1;
      else preOk = s >= 1 && cells[s - 1] !== FILLED && pref[k * W + s - 1] === 1;
      if (!preOk) continue;
      let sufOk;
      if (k === m - 1) sufOk = suff[s + b] === 1;
      else sufOk = cells[s + b] !== FILLED && suff[(m - k - 1) * W + s + b + 1] === 1;
      if (!sufOk) continue;
      starts.push(s);
    }
    out.push(starts);
  }
  return out;
}

// Count feasible placements of a line (float, capped), optionally restricted
// by per-cell allowed values (allowed[j] bitmask: 1=FILLED ok, 2=EMPTY ok).
// Returns the count, or 0 when no placement is consistent.
function countPlacements(cells, clue, allowed) {
  const n = cells.length;
  const m = clue.length;
  const W = n + 1;
  const pref = new Float64Array((m + 1) * W);
  const canF = (j, v) => {
    if (cells[j] !== UNKNOWN) return cells[j] === v;
    if (!allowed) return true;
    return (allowed[j] & (v === FILLED ? 1 : 2)) !== 0;
  };
  pref[0] = 1;
  for (let i = 1; i <= n; i++) pref[i] = canF(i - 1, EMPTY) ? pref[i - 1] : 0;
  for (let k = 1; k <= m; k++) {
    const b = clue[k - 1];
    const row = k * W, prev = (k - 1) * W;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (canF(i - 1, EMPTY)) v += pref[row + i - 1];
      if (i >= b) {
        const s = i - b;
        let ok = true;
        for (let j = s; j < i; j++) if (!canF(j, FILLED)) { ok = false; break; }
        if (ok) {
          if (k === 1) v += pref[s];
          else if (s >= 1 && canF(s - 1, EMPTY)) v += pref[prev + s - 1];
        }
      }
      pref[row + i] = Math.min(v, 1e18);
    }
  }
  return pref[m * W + n];
}

// Debug: after phase 1, print per-row placement counts (raw, and restricted
// by column canFill/canEmpty). Enabled with NG_COUNT=1.
function debugPlacementCounts(grid, W, H, rowClues, colClues, sc) {
  const line = new Int8Array(Math.max(W, H));
  // column allowed values from lineSolve canFill/canEmpty
  const colAllowed = [];
  for (let c = 0; c < W; c++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + c];
    const sub = line.subarray(0, H);
    // reuse computeDP + derive canFill/canEmpty like lineSolve does
    budget.used++;
    if (!computeDP(sub, colClues[c], sc)) { colAllowed.push(null); continue; }
    const n = H, m = colClues[c].length, Wd = n + 1;
    const pref = sc.pref, suff = sc.suff, emp = sc.emp;
    emp[0] = 0;
    for (let i = 0; i < n; i++) emp[i + 1] = emp[i] + (sub[i] === EMPTY ? 1 : 0);
    const canFill = new Uint8Array(n), canEmpty = new Uint8Array(n);
    for (let j = 0; j < n; j++) {
      if (sub[j] === FILLED) { canFill[j] = 1; continue; }
      if (sub[j] === EMPTY) { canEmpty[j] = 1; continue; }
      let ce = 0;
      for (let k = 0; k <= m; k++) if (pref[k * Wd + j] && suff[(m - k) * Wd + j + 1]) { ce = 1; break; }
      canEmpty[j] = ce;
    }
    for (let k = 0; k < m; k++) {
      const b = colClues[c][k];
      for (let s = 0; s + b <= n; s++) {
        if (emp[s + b] - emp[s] !== 0) continue;
        let preOk;
        if (k === 0) preOk = pref[s] === 1;
        else preOk = s >= 1 && sub[s - 1] !== FILLED && pref[k * Wd + s - 1] === 1;
        if (!preOk) continue;
        let sufOk;
        if (k === m - 1) sufOk = suff[s + b] === 1;
        else sufOk = sub[s + b] !== FILLED && suff[(m - k - 1) * Wd + s + b + 1] === 1;
        if (!sufOk) continue;
        for (let j = s; j < s + b; j++) canFill[j] = 1;
      }
    }
    const allowed = new Uint8Array(n);
    for (let j = 0; j < n; j++) allowed[j] = (canFill[j] ? 1 : 0) | (canEmpty[j] ? 2 : 0);
    colAllowed.push(allowed);
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    const raw = countPlacements(line.subarray(0, W), rowClues[y], null);
    const allowed = new Uint8Array(W);
    let colOk = true;
    for (let x = 0; x < W; x++) {
      if (!colAllowed[x]) { colOk = false; break; }
      allowed[x] = colAllowed[x][y];
    }
    const filt = colOk ? countPlacements(line.subarray(0, W), rowClues[y], allowed) : -1;
    console.error(`  row ${y}: raw=${raw.toExponential(2)} colFiltered=${filt < 0 ? '?' : filt.toExponential(2)}`);
  }
}

// ---------------------------------------------------------------------------
// Propagation: line-solve lines from a seed set until a fixpoint.
// seed: line ids to start from (rows 0..H-1, columns H..H+W-1); null = all.
// unknown: number of unknown cells on entry.
// changedOut: optional array collecting [index, value] pairs decided here.
// Returns { status: 'solved'|'stalled'|'contradiction'|'budget', unknown }.
// ---------------------------------------------------------------------------
function propagate(grid, W, H, rowClues, colClues, sc, seed, unknown, changedOut) {
  const totalLines = H + W;
  const inQueue = new Uint8Array(totalLines);
  const queue = [];
  if (seed === null) {
    for (let i = 0; i < totalLines; i++) { queue.push(i); inQueue[i] = 1; }
  } else {
    for (const id of seed) {
      if (!inQueue[id]) { queue.push(id); inQueue[id] = 1; }
    }
  }
  const line = new Int8Array(Math.max(W, H));
  let head = 0;

  while (head < queue.length) {
    const id = queue[head++];
    inQueue[id] = 0;
    let n, clue;
    if (id < H) {
      n = W; clue = rowClues[id];
      for (let x = 0; x < W; x++) line[x] = grid[id * W + x];
    } else {
      const c = id - H;
      n = H; clue = colClues[c];
      for (let y = 0; y < H; y++) line[y] = grid[y * W + c];
    }
    const sub = line.subarray(0, n);
    const r = lineSolve(sub, clue, sc);
    if (r === -1) { contraLine = id; return { status: 'contradiction', unknown }; }
    if (r === -2) return { status: 'budget', unknown };
    if (r > 0) {
      unknown -= r;
      if (id < H) {
        for (let x = 0; x < W; x++) {
          if (grid[id * W + x] !== line[x]) {
            grid[id * W + x] = line[x];
            if (recActive) { reasonLine[id * W + x] = id; fixKind[id * W + x] = recKind; }
            if (changedOut) changedOut.push(id * W + x, line[x]);
            const cid = H + x;
            if (!inQueue[cid]) { queue.push(cid); inQueue[cid] = 1; }
          }
        }
      } else {
        const c = id - H;
        for (let y = 0; y < H; y++) {
          if (grid[y * W + c] !== line[y]) {
            grid[y * W + c] = line[y];
            if (recActive) { reasonLine[y * W + c] = id; fixKind[y * W + c] = recKind; }
            if (changedOut) changedOut.push(y * W + c, line[y]);
            if (!inQueue[y]) { queue.push(y); inQueue[y] = 1; }
          }
        }
      }
    }
  }
  // A seeded propagation only visits the seed lines and their cascade. When it
  // drains with no unknown cells left, lines outside the seed were never
  // re-checked after the decisions that settled them, so verify them all
  // before declaring the grid solved (a fully assigned but inconsistent grid
  // is a dead end, not a solution).
  if (unknown === 0 && seed !== null) {
    for (let id = 0; id < totalLines; id++) {
      let n, clue;
      if (id < H) {
        n = W; clue = rowClues[id];
        for (let x = 0; x < W; x++) line[x] = grid[id * W + x];
      } else {
        const c = id - H;
        n = H; clue = colClues[c];
        for (let y = 0; y < H; y++) line[y] = grid[y * W + c];
      }
      const r = lineSolve(line.subarray(0, n), clue, sc);
      if (r === -1) {
        if (DEBUG) console.error(`  VERIFY caught inconsistent line ${id} in a 'solved' grid`);
        contraLine = id;
        return { status: 'contradiction', unknown };
      }
      if (r === -2) return { status: 'budget', unknown };
      if (r > 0) {
        // The tally said no unknowns, but a line just decided cells: the
        // tally was wrong; recount and keep searching instead of stopping.
        let real = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) real++;
        return { status: 'stalled', unknown: real };
      }
    }
  }
  return { status: unknown === 0 ? 'solved' : 'stalled', unknown };
}

// ---------------------------------------------------------------------------
// Probing: for one unknown cell, try both values with propagation.
// ---------------------------------------------------------------------------
function probeCell(grid, W, H, rowClues, colClues, sc, idx, unknown) {
  const y = (idx / W) | 0;
  const x = idx % W;
  const seed = [y, H + x];
  const out = { contraFill: false, contraEmpty: false, forcedFill: null, forcedEmpty: null };
  // Trial propagations run on copies: never record their reasons.
  const savedRec = recActive;
  recActive = false;
  for (const [value, key] of [[FILLED, 'Fill'], [EMPTY, 'Empty']]) {
    const trial = grid.slice();
    trial[idx] = value;
    const changed = [];
    const st = propagate(trial, W, H, rowClues, colClues, sc, seed, unknown - 1, changed);
    if (st.status === 'budget') { recActive = savedRec; return null; }
    if (st.status === 'contradiction') out['contra' + key] = true;
    else out['forced' + key] = changed;
  }
  recActive = savedRec;
  return out;
}

// One probing round over the unknown cells, most-constrained lines first.
// Returns { applied, unknown }: applied -1 = contradiction, -2 = budget.
// ---------------------------------------------------------------------------
function probeRound(grid, W, H, rowClues, colClues, sc, unknown, maxProbes) {
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { rowUnk[y]++; colUnk[x]++; }
    }
  }
  const cells = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) {
      const y = (i / W) | 0, x = i % W;
      cells.push([Math.min(rowUnk[y], colUnk[x]), i]);
    }
  }
  cells.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const forced = new Map();
  let probed = 0;
  for (const [, idx] of cells) {
    if (probed >= maxProbes) break;
    if (grid[idx] !== UNKNOWN) continue;
    if (forced.has(idx)) continue;
    probed++;
    const r = probeCell(grid, W, H, rowClues, colClues, sc, idx, unknown);
    if (r === null) return { applied: -2, unknown };
    if (r.contraFill && r.contraEmpty) return { applied: -1, unknown };
    if (r.contraFill) forced.set(idx, EMPTY);
    else if (r.contraEmpty) forced.set(idx, FILLED);
    else {
      const a = r.forcedFill, b = r.forcedEmpty;
      if (a && b && a.length && b.length) {
        const bMap = new Map();
        for (let k = 0; k < b.length; k += 2) bMap.set(b[k], b[k + 1]);
        for (let k = 0; k < a.length; k += 2) {
          if (bMap.get(a[k]) === a[k + 1]) forced.set(a[k], a[k + 1]);
        }
      }
    }
    if (budgetLeft() <= 0) return { applied: -2, unknown };
  }
  let applied = 0;
  for (const [idx, v] of forced) {
    if (grid[idx] === UNKNOWN) { grid[idx] = v; applied++; unknown--; fixKind[idx] = 1; reasonLine[idx] = -1; }
    else if (grid[idx] !== v) return { applied: -1, unknown };
  }
  return { applied, unknown };
}

// Single-cell branch: pick the unknown cell in the most-constrained line
// (fewest unknowns in its row or column); break ties by the smallest
// row+column unknown sum, then by index. Value order FILLED first, shuffled
// per restart attempt when shuffle is on.
function chooseCellBranch(grid, W, H, rng, shuffle) {
  if (BRANCH_MODE === 'marg' && margPref) {
    // Most-confident unknown cell first; value order = marginal preference,
    // occasionally flipped on shuffled restarts for diversity.
    let best = -1;
    let bestScore = -Infinity;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const score = margConf[i] + (shuffle ? rng() * 0.15 : 0);
      if (score > bestScore) { bestScore = score; best = i; }
    }
    if (best < 0) return null;
    const starts = [margPref[best], margPref[best] === FILLED ? EMPTY : FILLED];
    if (shuffle && rng() < 0.25) starts.reverse();
    return { isCell: true, idx: best, starts };
  }
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { rowUnk[y]++; colUnk[x]++; }
    }
  }
  let best = -1;
  let bestScore = Infinity;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const y = (i / W) | 0, x = i % W;
    const score = Math.min(rowUnk[y], colUnk[x]) * 100000 + (rowUnk[y] + colUnk[x]);
    if (score < bestScore) { bestScore = score; best = i; }
  }
  if (best < 0) return null;
  const starts = [FILLED, EMPTY];
  if (shuffle && rng() < 0.5) starts.reverse();
  return { isCell: true, idx: best, starts };
}

// ---------------------------------------------------------------------------
// Branch choice: among the lines with the fewest unknown cells, find the
// (line, block) with the fewest feasible starts. Falls back to every line,
// then to a block with a single feasible start (a forced placement the line
// solver has not applied yet), then to a single unknown cell, so it only
// reports "solved" (null) when the grid really has no unknown cells left.
// Returns null when solved, 'contradiction' when a line is inconsistent.
// ---------------------------------------------------------------------------
function chooseBranch(grid, W, H, rowClues, colClues, sc, rng, shuffle) {
  if (BRANCH_MODE === 'cell' || BRANCH_MODE === 'marg') return chooseCellBranch(grid, W, H, rng, shuffle);
  const pickBest = (list) => {
    if (list.length === 1 || !shuffle) return list[0];
    return list[(rng() * list.length) | 0];
  };
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { rowUnk[y]++; colUnk[x]++; }
    }
  }
  let minUnk = Infinity;
  for (let y = 0; y < H; y++) if (rowUnk[y] > 0 && rowUnk[y] < minUnk) minUnk = rowUnk[y];
  for (let x = 0; x < W; x++) if (colUnk[x] > 0 && colUnk[x] < minUnk) minUnk = colUnk[x];
  if (minUnk === Infinity) return null;

  const line = new Int8Array(Math.max(W, H));
  let bestLen = Infinity;
  let bestList = []; // branches tied at the fewest feasible starts
  let single = null; // a block with exactly one feasible start
  const consider = (isRow, idx, n, clue, minStarts) => {
    for (let i = 0; i < n; i++) line[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
    const opts = blockOptions(line.subarray(0, n), clue, sc);
    if (opts === null) return 'contradiction';
    for (let k = 0; k < opts.length; k++) {
      const starts = opts[k];
      if (starts.length === 1) {
        if (!single) single = { isRow, lineIdx: idx, block: k, len: clue[k], starts };
      } else if (starts.length > 1 && starts.length >= minStarts) {
        if (starts.length < bestLen) {
          bestLen = starts.length;
          bestList = [{ isRow, lineIdx: idx, block: k, len: clue[k], starts }];
        } else if (starts.length === bestLen) {
          bestList.push({ isRow, lineIdx: idx, block: k, len: clue[k], starts });
        }
      }
    }
    return null;
  };
  const scan = (onlyMin) => {
    for (let y = 0; y < H; y++) {
      if (onlyMin && rowUnk[y] !== minUnk) continue;
      if (rowUnk[y] === 0) continue;
      if (consider(true, y, W, rowClues[y], 2) === 'contradiction') return 'contradiction';
    }
    for (let x = 0; x < W; x++) {
      if (onlyMin && colUnk[x] !== minUnk) continue;
      if (colUnk[x] === 0) continue;
      if (consider(false, x, H, colClues[x], 2) === 'contradiction') return 'contradiction';
    }
    return null;
  };
  if (scan(true) === 'contradiction') return 'contradiction';
  if (bestList.length > 0) return pickBest(bestList);
  if (scan(false) === 'contradiction') return 'contradiction';
  if (bestList.length > 0) return pickBest(bestList);
  if (single) return single;
  // Last resort: branch on one unknown cell (FILLED first, then EMPTY).
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { isCell: true, idx: i, starts: [FILLED, EMPTY] };
  }
  return null;
}

// Apply one block placement (or one single-cell value, for a cell branch) to
// a grid copy and return the seed lines for the propagation that follows
// (the line itself plus every crossing line touched).
function applyBlock(grid, W, H, branch, start) {
  const next = grid.slice();
  const seed = [];
  if (branch.isCell) {
    const idx = branch.idx;
    const y = (idx / W) | 0;
    const x = idx % W;
    next[idx] = start; // start is FILLED or EMPTY here
    seed.push(y, H + x);
    return { next, seed };
  }
  const s = start, b = branch.len;
  if (branch.isRow) {
    const y = branch.lineIdx;
    seed.push(y);
    for (let x = s; x < s + b; x++) { next[y * W + x] = FILLED; seed.push(H + x); }
    if (s > 0) { next[y * W + s - 1] = EMPTY; seed.push(H + s - 1); }
    if (s + b < W) { next[y * W + s + b] = EMPTY; seed.push(H + s + b); }
  } else {
    const x = branch.lineIdx;
    seed.push(H + x);
    for (let y = s; y < s + b; y++) { next[y * W + x] = FILLED; seed.push(y); }
    if (s > 0) { next[(s - 1) * W + x] = EMPTY; seed.push(s - 1); }
    if (s + b < H) { next[(s + b) * W + x] = EMPTY; seed.push(s + b); }
  }
  return { next, seed };
}

// ---------------------------------------------------------------------------
// Depth-first search with an explicit stack (recursion depth would exceed
// Node's call stack: a solution needs hundreds of block placements).
// state = { nodes, nodeLimit, aborted, rng, shuffle }.
// Returns the solved grid, or null (exhausted / aborted / budget).
// ---------------------------------------------------------------------------
function dfs(rootGrid, W, H, rowClues, colClues, sc, unknown, state) {
  // Root propagation only; the caller probes once per puzzle before restarting.
  const st = propagate(rootGrid, W, H, rowClues, colClues, sc, null, unknown, null);
  if (st.status === 'contradiction' && dfsFirstContra < 0) dfsFirstContra = contraLine;
  if (st.status === 'solved') return rootGrid;
  if (st.status === 'budget') { state.aborted = true; return null; }
  if (st.status !== 'stalled') return null;
  unknown = st.unknown;

  const rootBranch = chooseBranch(rootGrid, W, H, rowClues, colClues, sc, state.rng, state.shuffle);
  if (rootBranch === 'contradiction') return null;
  if (rootBranch === null) {
    // No unknown cells left: verify the whole grid before accepting it.
    const v = propagate(rootGrid, W, H, rowClues, colClues, sc, null, 0, null);
    if (v.status === 'solved') return rootGrid;
    return null;
  }
  const stack = [makeFrame(rootGrid, rootBranch, unknown, state)];
  if (stack[0] === null) return null;

  while (stack.length > 0) {
    if (state.aborted) return null;
    if (budgetLeft() <= 0) { state.aborted = true; return null; }
    const frame = stack[stack.length - 1];
    if (frame.nextIdx >= frame.starts.length) { stack.pop(); continue; }
    const start = frame.starts[frame.nextIdx++];
    const { next, seed } = applyBlock(frame.grid, W, H, frame.branch, start);
    stats.nodes++;
    state.nodes++;
    if (state.nodes > state.nodeLimit) { state.aborted = true; return null; }
    const st2 = propagate(next, W, H, rowClues, colClues, sc, seed, frame.unknown - frame.decided.get(start), null);
    if (st2.status === 'contradiction' && dfsFirstContra < 0) dfsFirstContra = contraLine;
    if (st2.status === 'solved') return next;
    if (st2.status !== 'stalled') continue;
    const branch = chooseBranch(next, W, H, rowClues, colClues, sc, state.rng, state.shuffle);
    if (branch === 'contradiction') continue;
    if (branch === null) {
      // No unknown cells left: verify the whole grid before accepting it.
      const v = propagate(next, W, H, rowClues, colClues, sc, null, 0, null);
      if (v.status === 'solved') return next;
      continue; // inconsistent or out of budget: dead end, try the next start
    }
    const f = makeFrame(next, branch, st2.unknown, state);
    if (f === null) return null;
    stack.push(f);
  }
  return null;
}

// One search frame: a node whose propagation is done, with its branch options
// and the index of the next option to try. decided[start] = how many unknown
// cells the placement of `start` itself settles (for the unknown tally).
function makeFrame(grid, branch, unknown, state) {
  const starts = branch.starts.slice();
  if (state.shuffle) {
    for (let i = starts.length - 1; i > 0; i--) {
      const j = (state.rng() * (i + 1)) | 0;
      [starts[i], starts[j]] = [starts[j], starts[i]];
    }
  }
  const decided = new Map();
  for (const s of starts) decided.set(s, countDecided(grid, branch, s));
  return { grid, branch, starts, nextIdx: 0, unknown, decided };
}

function countDecided(grid, branch, start) {
  const W = gridW;
  if (branch.isCell) return grid[branch.idx] === UNKNOWN ? 1 : 0;
  let n = 0;
  if (branch.isRow) {
    const y = branch.lineIdx;
    for (let x = start; x < start + branch.len; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (start > 0 && grid[y * W + start - 1] === UNKNOWN) n++;
    if (start + branch.len < W && grid[y * W + start + branch.len] === UNKNOWN) n++;
  } else {
    const x = branch.lineIdx;
    for (let y = start; y < start + branch.len; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (start > 0 && grid[(start - 1) * W + x] === UNKNOWN) n++;
    if (start + branch.len < gridH && grid[(start + branch.len) * W + x] === UNKNOWN) n++;
  }
  return n;
}

// The line (row 0..H-1, column H..H+W-1) whose lineSolve most recently
// returned a contradiction inside propagate. -1 when none.
let contraLine = -1;
// First contradicting line seen by the current dfsFinish call (for repair:
// it names the line whose BP-fixed cells are implicated in the poison).
let dfsFirstContra = -1;

// Reason tracking for the conflict-core repair (CDCL-lite): for each cell,
// which line's propagation decided it, and how it was decided. Only
// propagations on a "real" grid record reasons (recActive); trial grids in
// probe/dfs do not, and dfsFinish saves/restores the flag around its work.
// fixKind: 0 unset, 1 entailed by phase-1 propagation, 2 fixed directly by
// a BP batch (an assumption), 3 derived by post-phase-1 propagation.
let reasonLine = null; // Int32Array(N), -1 = direct fix / unset
let fixKind = null;    // Int8Array(N)
let recActive = false;
let recKind = 1;

// Grid dimensions of the puzzle currently being searched (set by solvePuzzle).
let gridW = 0;
let gridH = 0;

// Marginal guidance for 'marg' branch mode: per-cell preferred value
// (FILLED/EMPTY) and confidence |belief-0.5|, from one fresh marginal sweep
// (uniform weights) after phase 1. Recomputed per puzzle.
let margPref = null;
let margConf = null;
function computeMarginalsOnce(grid, W, H, rowClues, colClues) {
  const N = W * H;
  const rowMsg = new Float64Array(N);
  const colMsg = new Float64Array(N);
  const belief = new Float64Array(N).fill(0.5);
  for (let r = 0; r < 12; r++) {
    const ch = bpSweep(grid, W, H, rowClues, colClues, rowMsg, colMsg, belief);
    if (ch < 0.003) break;
    if (budgetLeft() <= 0) break;
  }
  margPref = new Int8Array(N);
  margConf = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    margPref[i] = belief[i] >= 0.5 ? FILLED : EMPTY;
    margConf[i] = Math.abs(belief[i] - 0.5);
  }
}



// ---------------------------------------------------------------------------
// Belief-propagation decimation (experimental, NG_BP=1).
//
// countMarginals: weighted placement counting for one line. cells holds
// UNKNOWN/FILLED/EMPTY; wF/wE are the per-cell weights for filled/empty.
// Returns { Z, marg } where marg[j] = P(cell j filled) under the weighted
// placement distribution. Verified against brute force on 300 random lines.
// ---------------------------------------------------------------------------
// Shared scratch for countMarginals: reused across calls (single-threaded;
// callers consume `marg` before the next call, so sharing is safe).
let cmPref = new Float64Array(0), cmSuff = new Float64Array(0), cmMarg = new Float64Array(0);
function countMarginals(cells, clue, wF, wE) {
  const n = cells.length, m = clue.length;
  const W = n + 1;
  const need = (m + 1) * W;
  if (cmPref.length < need) { cmPref = new Float64Array(need * 2); cmSuff = new Float64Array(need * 2); }
  if (cmMarg.length < n) cmMarg = new Float64Array(n * 2);
  const pref = cmPref, suff = cmSuff, marg = cmMarg;
  // The DP loops never write pref[k*W] (k>=1) or suff[row+n]; a fresh array
  // has 0 there, but a reused buffer holds stale values — zero them.
  pref.fill(0, 0, need); suff.fill(0, 0, need);
  const w = (j, v) => {
    if (cells[j] !== UNKNOWN) return cells[j] === v ? 1 : 0;
    return v === FILLED ? wF[j] : wE[j];
  };
  pref[0] = 1;
  for (let i = 1; i <= n; i++) pref[i] = pref[i - 1] * w(i - 1, EMPTY);
  for (let k = 1; k <= m; k++) {
    const b = clue[k - 1], row = k * W, prev = (k - 1) * W;
    for (let i = 1; i <= n; i++) {
      let v = pref[row + i - 1] * w(i - 1, EMPTY);
      if (i >= b) {
        const s = i - b;
        let prod = 1;
        for (let j = s; j < i; j++) prod *= w(j, FILLED);
        if (k === 1) v += pref[s] * prod;
        else if (s >= 1) v += pref[prev + s - 1] * w(s - 1, EMPTY) * prod;
      }
      pref[row + i] = v;
    }
  }
  const Z = pref[m * W + n];
  suff[n] = 1;
  for (let i = n - 1; i >= 0; i--) suff[i] = suff[i + 1] * w(i, EMPTY);
  for (let t = 1; t <= m; t++) {
    const b = clue[m - t], row = t * W, prev = (t - 1) * W;
    for (let i = n - 1; i >= 0; i--) {
      let v = suff[row + i + 1] * w(i, EMPTY);
      if (i + b <= n) {
        let prod = 1;
        for (let j = i; j < i + b; j++) prod *= w(j, FILLED);
        if (t === 1) v += suff[i + b] * prod;
        else if (i + b < n) v += suff[prev + i + b + 1] * w(i + b, EMPTY) * prod;
      }
      suff[row + i] = v;
    }
  }
  marg.fill(0, 0, n);
  for (let k = 0; k < m; k++) {
    const b = clue[k];
    for (let s = 0; s + b <= n; s++) {
      let pre;
      if (k === 0) pre = pref[s];
      else if (s >= 1) pre = pref[k * W + s - 1] * w(s - 1, EMPTY);
      else continue;
      if (pre === 0) continue;
      let prod = 1;
      for (let j = s; j < s + b; j++) prod *= w(j, FILLED);
      let suf;
      if (k === m - 1) suf = suff[s + b];
      else if (s + b < n) suf = suff[(m - k - 1) * W + s + b + 1] * w(s + b, EMPTY);
      else continue;
      if (suf === 0) continue;
      const wt = pre * prod * suf;
      for (let j = s; j < s + b; j++) marg[j] += wt;
    }
  }
  if (Z > 0) for (let j = 0; j < n; j++) marg[j] /= Z;
  return { Z, marg };
}

// Message-passing BP sweep (v2): loopy belief propagation with message
// subtraction in log-odds, so a factor's message to a cell excludes that
// cell's own incoming message (prevents the feedback polarization that
// killed the naive iterative version). rowMsg/colMsg persist across rounds
// within one decimation step. belief[i] = sigmoid(rowMsg+colMsg).
// damping d: message = (1-d)*old + d*new (0.5 default; lower = slower,
// more stable convergence; higher = faster, more oscillation-prone).
// Verified: on i005 the top-25 most-biased cells are 25/25 correct vs the
// planted grid, top-100 99-100/100, and beliefs sharpen gradually.
function bpSweep(grid, W, H, rowClues, colClues, rowMsg, colMsg, belief, damping = 0.5) {
  const line = new Int8Array(Math.max(W, H));
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  const sig = (x) => 1 / (1 + Math.exp(-x));
  const logit = (p) => Math.log(p / (1 - p));
  const keep = 1 - damping;
  let maxChange = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      line[x] = grid[y * W + x];
      const b = sig(colMsg[y * W + x]);
      wF[x] = b; wE[x] = 1 - b;
    }
    const { marg } = countMarginals(line.subarray(0, W), rowClues[y], wF, wE);
    for (let x = 0; x < W; x++) {
      const m = Math.min(0.999999, Math.max(0.000001, marg[x]));
      const nw = logit(m) - colMsg[y * W + x];
      rowMsg[y * W + x] = keep * rowMsg[y * W + x] + damping * nw;
    }
    budget.used++;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      line[y] = grid[y * W + x];
      const b = sig(rowMsg[y * W + x]);
      wF[y] = b; wE[y] = 1 - b;
    }
    const { marg } = countMarginals(line.subarray(0, H), colClues[x], wF, wE);
    for (let y = 0; y < H; y++) {
      const m = Math.min(0.999999, Math.max(0.000001, marg[y]));
      const nw = logit(m) - rowMsg[y * W + x];
      colMsg[y * W + x] = keep * colMsg[y * W + x] + damping * nw;
    }
    budget.used++;
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) { belief[i] = grid[i] === FILLED ? 1 : 0; continue; }
    const nb = sig(rowMsg[i] + colMsg[i]);
    const ch = Math.abs(nb - belief[i]);
    if (ch > maxChange) maxChange = ch;
    belief[i] = nb;
  }
  return maxChange;
}


// Bounded DFS feasibility check on a (partial) grid: 'solved' with the grid,
// 'unsat' if the search tree was exhausted (no solution exists under this
// partial assignment), 'unknown' if the node limit or budget ran out.
function dfsFeasible(baseGrid, baseUnknown, W, H, rowClues, colClues, sc, nodeLimit) {
  const state = { nodes: 0, nodeLimit, aborted: false, rng: makeRng(0x51ed), shuffle: false };
  const g = baseGrid.slice();
  const r = dfs(g, W, H, rowClues, colClues, sc, baseUnknown, state);
  if (r) return { result: 'solved', grid: r };
  if (state.aborted) return { result: 'unknown', grid: null };
  return { result: 'unsat', grid: null };
}


// Static-ranking BP decimation: compute message-passing beliefs ONCE on the
// clean phase-1 grid, rank all unknown cells by |belief-0.5|, and fix them
// in that fixed order in batches. Recomputing beliefs after every batch
// lets one wrong fix distort all later beliefs (the cascade that poisons
// fresh puzzles); a fixed ranking computed on the clean grid cannot drift.
// A batch that contradicts is skipped (its cells are left for the DFS).
// Returns { grid, unknown, solved } like bpSolve.
function bpSolveStatic(grid0, W, H, rowClues, colClues, sc, unknown0, maxBatches) {
  recActive = true; recKind = 3;
  const N = W * H;
  const rowMsg = new Float64Array(N);
  const colMsg = new Float64Array(N);
  const belief = new Float64Array(N).fill(0.5);
  for (let r = 0; r < 12; r++) {
    const ch = bpSweep(grid0, W, H, rowClues, colClues, rowMsg, colMsg, belief);
    if (ch < 0.003) break;
    if (budgetLeft() <= 0) return { grid: grid0.slice(), unknown: unknown0, solved: false };
  }
  // Rank unknown cells by bias (desc), index (asc) for determinism.
  const order = [];
  for (let i = 0; i < N; i++) {
    if (grid0[i] === UNKNOWN) order.push([Math.abs(belief[i] - 0.5), i]);
  }
  order.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const grid = grid0.slice();
  let unknown = unknown0;
  const BATCH = 50;
  const THRESH = 0.15;
  let batch = 0;
  for (let start = 0; start < order.length && batch < maxBatches; start += BATCH) {
    // Stop once the remaining cells are near coin-flips; the DFS finishes those.
    if (order[start][0] < THRESH) break;
    batch++;
    const slice = order.slice(start, start + BATCH);
    // Skip cells already decided by propagation; fix the rest to belief.
    const fixed = [];
    for (const [, i] of slice) {
      if (grid[i] === UNKNOWN) {
        grid[i] = belief[i] > 0.5 ? FILLED : EMPTY;
        fixed.push(i);
        unknown--;
        fixKind[i] = 2; reasonLine[i] = -1;
      }
    }
    if (fixed.length === 0) continue;
    const st = propagate(grid, W, H, rowClues, colClues, sc, null, unknown, null);
    if (st.status === 'solved') return { grid, unknown: 0, solved: true };
    if (st.status === 'budget') return { grid, unknown, solved: false };
    if (st.status === 'stalled') { unknown = st.unknown; continue; }
    // Contradiction: undo this batch (its cells were the suspect ones) and
    // continue with the next batch; the undone cells stay for the DFS.
    for (const i of fixed) { grid[i] = UNKNOWN; unknown++; fixKind[i] = 0; reasonLine[i] = -1; }
    const st2 = propagate(grid, W, H, rowClues, colClues, sc, null, unknown, null);
    if (st2.status === 'solved') return { grid, unknown: 0, solved: true };
    if (st2.status === 'stalled') unknown = st2.unknown;
    if (budgetLeft() <= 0) return { grid, unknown, solved: false };
  }
  return { grid, unknown, solved: false };
}

// BP decimation: iterate BP, fix a batch of the most-biased unknown cells,
// propagate, repeat. Returns { grid, unknown, solved } — on stall it returns
// the best partial grid reached (fewest unknown), so the caller can finish
// the small remainder by DFS instead of discarding the work. A small
// backtracking stack of (grid, unknown) snapshots recovers contradictions.
//
// Warm start (NG_BP_WARM=1, default): messages persist across steps instead
// of being reset to zero each step, so after a small batch the beliefs
// re-converge in a few sweeps instead of ten. This makes small batches
// affordable and lets beliefs correct themselves more often.
function bpSolve(grid0, W, H, rowClues, colClues, sc, unknown0, maxSteps, opts = {}) {
  // This solver works on the real (per-config) grid: record reasons so the
  // conflict-core repair can trace a contradiction back to the BP fixes.
  recActive = true; recKind = 3;
  const bpThreshold = opts.threshold ?? 0.1;
  const bpBatch = opts.batchSize ?? 50;
  const warm = process.env.NG_BP_WARM !== '0';
  const warmSweeps = Number(process.env.NG_BP_SWEEPS ?? 4);
  const damping = opts.damping ?? 0.5;
  // Diversity knobs for restarts (all deterministic, fixed-seed):
  // initNoise: amplitude of seeded noise on the initial messages (changes
  // which BP fixed point is reached); rankNoise: seeded jitter added to
  // each candidate's bias before ranking (changes the decimation path).
  const initNoise = opts.initNoise ?? 0;
  const rankNoise = opts.rankNoise ?? 0;
  const noiseRng = makeRng((opts.noiseSeed ?? 0xB9E155) >>> 0);
  const N = W * H;
  const rowMsg = new Float64Array(N);
  const colMsg = new Float64Array(N);
  const belief = new Float64Array(N).fill(0.5);
  // stack of { grid, unknown, tried } for backtracking; tried = set of
  // "idx=value" already attempted at that level (as a string key).
  const stack = [];
  let grid = grid0;
  let unknown = unknown0;
  let steps = 0;
  let flips = 0;
  let bestGrid = grid.slice();
  let bestUnknown = unknown;
  // Set when the grid was restored from the backtrack stack: the carried
  // messages were computed under a different (more fixed) grid and must be
  // reset, or they poison the beliefs for the restored grid.
  let resetNext = true;
  const note = (g, u) => { if (u < bestUnknown) { bestUnknown = u; bestGrid = g.slice(); } };
  while (steps < maxSteps) {
    steps++;
    // Fresh message-passing BP each step: reset messages, iterate to
    // convergence (or round cap). Message subtraction keeps beliefs
    // calibrated (top-25 cells ~100% correct on i005). With warm start the
    // messages carry over and only a few sweeps are needed after step 1.
    if (!warm || resetNext) {
      rowMsg.fill(0); colMsg.fill(0); belief.fill(0.5);
      if (initNoise > 0) {
        for (let i = 0; i < N; i++) {
          rowMsg[i] = (noiseRng() * 2 - 1) * initNoise;
          colMsg[i] = (noiseRng() * 2 - 1) * initNoise;
        }
      }
    }
    const didReset = !warm || resetNext;
    resetNext = false;
    const sweepCap = warm && !didReset && steps > 1 ? warmSweeps : 10;
    for (let r = 0; r < sweepCap; r++) {
      const ch = bpSweep(grid, W, H, rowClues, colClues, rowMsg, colMsg, belief, damping);
      if (ch < 0.003) break;
      if (budgetLeft() <= 0) return { grid: bestGrid, unknown: bestUnknown, solved: false };
    }
    // Pick the batch: most-biased unknown cells above threshold.
    const cand = [];
    let maxB = 0, sumB = 0, nB = 0;
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const tb = Math.abs(belief[i] - 0.5);
      if (tb > maxB) maxB = tb;
      sumB += tb; nB++;
      // Ranked score: true bias plus seeded jitter (randomized decimation).
      // The stall check below uses the true maxB, not the jittered one.
      cand.push([tb + (rankNoise > 0 ? noiseRng() * rankNoise : 0), i]);
    }
    cand.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    if (maxB < bpThreshold) {
      if (DEBUG) console.error(`  BP stalled at step ${steps}: unknown=${unknown}, maxBias=${maxB.toFixed(3)} below threshold ${bpThreshold}`);
      return { grid: bestGrid, unknown: bestUnknown, solved: false };
    }
    // Only fix cells at or above the confidence threshold (low-bias fixes
    // are the ones that go wrong and poison the partial grid).
    let cut = 0;
    while (cut < cand.length && cand[cut][0] >= bpThreshold) cut++;
    cand.length = Math.min(cut, bpBatch);
    if (DEBUG && steps <= 8) console.error(`  BP step ${steps}: unknown=${unknown} maxBias=${maxB.toFixed(3)} meanBias=${(sumB / Math.max(1, nB)).toFixed(3)} cand=${cand.length}`);
    const batch = cand;
    // Snapshot for backtracking, then apply the batch.
    stack.push({ grid: grid.slice(), unknown, batch: batch.map(([b, i]) => i), tried: new Set() });
    let applied = 0;
    for (const [, i] of batch) {
      if (grid[i] === UNKNOWN) { grid[i] = belief[i] > 0.5 ? FILLED : EMPTY; applied++; unknown--; fixKind[i] = 2; reasonLine[i] = -1; }
    }
    const st = propagate(grid, W, H, rowClues, colClues, sc, null, unknown, null);
    if (st.status === 'solved') return { grid, unknown: 0, solved: true };
    if (st.status === 'stalled') { unknown = st.unknown; note(grid, unknown); continue; }
    // Contradiction (or budget): backtrack — restore snapshot and flip the
    // single most-biased cell of that batch to its other value.
    if (st.status === 'budget') return { grid: bestGrid, unknown: bestUnknown, solved: false };
    let recovered = false;
    if (DEBUG) console.error(`  BP contradiction at step ${steps}: unknown=${unknown}, stack=${stack.length}, flips=${flips}`);
    while (stack.length > 0 && !recovered) {
      const top = stack[stack.length - 1];
      grid = top.grid;
      unknown = top.unknown;
      resetNext = true; // restored grid no longer matches the carried messages
      // Find the first batch cell not yet tried flipped.
      let flipIdx = -1;
      for (const i of top.batch) {
        if (!top.tried.has(i)) { flipIdx = i; top.tried.add(i); break; }
      }
      if (flipIdx < 0) { stack.pop(); continue; }
      flips++;
      if (flips > 200) return { grid: bestGrid, unknown: bestUnknown, solved: false };
      grid[flipIdx] = belief[flipIdx] > 0.5 ? EMPTY : FILLED;
      fixKind[flipIdx] = 2; reasonLine[flipIdx] = -1;
      unknown--;
      const st2 = propagate(grid, W, H, rowClues, colClues, sc, null, unknown, null);
      if (st2.status === 'solved') return { grid, unknown: 0, solved: true };
      if (st2.status === 'stalled') { unknown = st2.unknown; note(grid, unknown); recovered = true; }
      // else contradiction again: loop to try the next flip cell
    }
    if (!recovered) return { grid: bestGrid, unknown: bestUnknown, solved: false };
  }
  return { grid: bestGrid, unknown: bestUnknown, solved: false };
}

// ---------------------------------------------------------------------------
// CDCL search over cell decisions with line-DP propagation and nogood
// learning (lazy-clause-generation style). Fallback when the BP pipeline
// fails: it starts from the best BP partial grid, treats the BP fixes as
// assumptions (one decision level each, replayed in index order), and
// searches the remaining unknowns with VSIDS branching, 1-UIP nogood
// learning, watched-literal nogood enforcement, and Luby restarts.
//
// A "nogood" is a set of literals (cell,value) that cannot all hold at
// once, stored as the clause (not-l1 or not-l2 or ...). Two watched
// literals per nogood (standard 2WL): when a watched literal becomes TRUE
// we look for a replacement that is not TRUE; if none exists the nogood
// is unit (force the other watched literal FALSE) or violated
// (conflict). Reasons: a line-propagated cell's reason is the assigned
// cells on its deciding line with a smaller trail position (a superset of
// the true support, hence a valid reason); a nogood-propagated cell's
// reason is the nogood's other literals; a decision has no reason.
// Conflict analysis is 1-UIP over that implication graph. All budgets
// are counted work (line solves / conflicts), never wall time.
// ---------------------------------------------------------------------------

// fixKind values used by the CDCL phase (the globals reasonLine/fixKind
// are reused): 1 phase-1 entailed, 2 decision (assumption or branch),
// 3 line-propagated, 4 nogood-propagated.
const CDCL_MAX_CONFLICTS = Number(process.env.NG_CDCL_CONFLICTS ?? 400);
const CDCL_ALLOWANCE = Number(process.env.NG_CDCL_ALLOWANCE ?? 120000);

let cdcl = null; // per-puzzle CDCL state, built by cdclSolve

function cdLit(cell, value) { return cell * 2 + (value === FILLED ? 0 : 1); }
function cdLitCell(lit) { return lit >> 1; }
function cdLitValue(lit) { return (lit & 1) === 0 ? FILLED : EMPTY; }
function cdOppValue(v) { return v === FILLED ? EMPTY : FILLED; }

function cdclSolve(phase1Grid, bestGrid, bestUnknown, W, H, rows, cols, sc, used0) {
  const N = W * H;
  // Fund the phase from the global budget headroom, keeping a reserve so
  // later puzzles in the set are not starved.
  const allowance = Math.min(CDCL_ALLOWANCE, Math.max(0, budget.limit - budget.used - 60000));
  if (allowance < 30000) return null;
  budget.puzzleLimit = Math.min(budget.limit, Math.max(budget.puzzleLimit, budget.used + allowance));

  // Marginal preferences for branching values (one sweep on phase-1 grid).
  computeMarginalsOnce(phase1Grid, W, H, rows, cols);
  const margPref0 = margPref ? margPref.slice() : null;
  const margConf0 = margConf ? margConf.slice() : null;

  const st = {
    W, H, N, rows, cols, sc,
    grid: phase1Grid.slice(),
    dl: new Int32Array(N).fill(-1),
    trailPos: new Int32Array(N).fill(-1),
    trail: [],
    levelStart: [0],
    level: 0,
    // reason of a propagated cell: line id (fixKind 3) or nogood id (fixKind 4)
    nogoodReason: new Int32Array(N).fill(-1),
    // assumptions: BP-fixed cells (in bestGrid, not in phase1Grid), index order
    assumps: [],
    assumpIdx: 0,
    // nogood database
    nogoods: [], // { lits: Int32Array, w0, w1, activity }
    watchers: [], // per literal: array of nogood ids
    conflicts: 0,
    decisions: 0,
    activity: new Float64Array(N),
    varInc: 1,
    // restart (Luby)
    lubyIdx: 1,
    lubyLimit: 100,
    conflictsAtRestart: 0,
    // propagation work queues
    nogoodQueue: [], // cells newly assigned, awaiting nogood checks
    pendingLines: new Set(),
    solved: null,
  };
  for (let i = 0; i < 2 * N; i++) st.watchers.push([]);
  // Fresh reason state for this puzzle (the BP phase left stale values).
  reasonLine.fill(-1);
  fixKind.fill(0);
  // Level 0: phase-1 entailed cells. levelStart[0] is the trail length
  // AFTER these cells, so a backtrack to level 0 (restart / size-1
  // nogood) keeps them: they are level-0 assignments, not decisions.
  for (let i = 0; i < N; i++) {
    if (phase1Grid[i] !== UNKNOWN) {
      st.dl[i] = 0;
      st.trailPos[i] = st.trail.length;
      st.trail.push(i);
      fixKind[i] = 1; reasonLine[i] = -2;
    }
  }
  st.levelStart[0] = st.trail.length;
  // NO forced BP assumptions: the BP partial is mostly wrong on the stalled
  // instances, and forcing all its fixes as decisions traps the search
  // (B/i008: 1400+ conflicts, trail stuck ~1590, budget exhausted).
  // Branching is purely marginal/VSIDS (cdPickBranch) with the BP values
  // only as value hints via margPref. B/i008 then solves in 20 conflicts.
  // (assumps kept empty for the code path; cdPickBranch skips it.)
  void bestGrid;
  // VSIDS activity: uniform plus marginal confidence.
  st.margPref = margPref0;
  st.margConf = margConf0;
  for (let i = 0; i < N; i++) {
    st.activity[i] = 1 + (margConf0 ? margConf0[i] * 4 : 0);
  }
  cdcl = st;
  const savedRec = recActive, savedKind = recKind;
  recActive = true; recKind = 3;

  let result = null;
  try {
    result = cdclMain(st, bestGrid, used0);
  } finally {
    recActive = savedRec; recKind = savedKind;
    cdcl = null;
  }
  return result;
}

function cdTrailLen(st) { return st.trail.length; }
function cdUnknown(st) { return st.N - st.trail.length; }

// Assign a cell at the current decision level with a recorded reason.
// kind: 2 decision, 3 line-propagated (reason = line id), 4 nogood-propagated
// (reason = nogood id). Records the trail and enqueues nogood checks.
function cdAssign(st, cell, value, kind, reason) {
  st.grid[cell] = value;
  st.dl[cell] = st.level;
  st.trailPos[cell] = st.trail.length;
  st.trail.push(cell);
  fixKind[cell] = kind;
  if (kind === 3) { reasonLine[cell] = reason; st.nogoodReason[cell] = -1; }
  else if (kind === 4) { reasonLine[cell] = -1; st.nogoodReason[cell] = reason; }
  else { reasonLine[cell] = -1; st.nogoodReason[cell] = -1; }
  st.nogoodQueue.push(cell);
  const y = (cell / st.W) | 0, x = cell % st.W;
  st.pendingLines.add(y);
  st.pendingLines.add(st.H + x);
}

// Make a decision: new level, assign, count it.
function cdDecide(st, cell, value) {
  st.level++;
  st.levelStart.push(st.trail.length);
  st.decisions++;
  cdAssign(st, cell, value, 2, -1);
}

// Backtrack to a decision level: unassign every cell with dl > level.
function cdBacktrack(st, level) {
  while (st.trail.length > st.levelStart[level]) {
    const cell = st.trail.pop();
    st.grid[cell] = UNKNOWN;
    st.dl[cell] = -1;
    st.trailPos[cell] = -1;
    fixKind[cell] = 0; reasonLine[cell] = -1; st.nogoodReason[cell] = -1;
  }
  st.level = level;
  st.levelStart.length = level + 1;
  st.nogoodQueue.length = 0;
  st.pendingLines.clear();
  st.assumpIdx = 0;
}

// Reason literals of a propagated cell (all currently TRUE, causally prior,
// level > 0). For a line reason: assigned cells on that line with a smaller
// trail position. For a nogood reason: the nogood's other literals.
function cdReasonLits(st, cell) {
  const out = [];
  if (fixKind[cell] === 3) {
    const lineId = reasonLine[cell];
    if (lineId < 0) return out;
    const tp = st.trailPos[cell];
    if (lineId < st.H) {
      const y = lineId;
      for (let x = 0; x < st.W; x++) {
        const c = y * st.W + x;
        if (c !== cell && st.grid[c] !== UNKNOWN && st.trailPos[c] >= 0 && st.trailPos[c] < tp && st.dl[c] > 0) {
          out.push(cdLit(c, st.grid[c]));
        }
      }
    } else {
      const x = lineId - st.H;
      for (let y = 0; y < st.H; y++) {
        const c = y * st.W + x;
        if (c !== cell && st.grid[c] !== UNKNOWN && st.trailPos[c] >= 0 && st.trailPos[c] < tp && st.dl[c] > 0) {
          out.push(cdLit(c, st.grid[c]));
        }
      }
    }
  } else if (fixKind[cell] === 4) {
    const ng = st.nogoods[st.nogoodReason[cell]];
    if (ng) {
      for (let k = 0; k < ng.lits.length; k++) {
        const lit = ng.lits[k];
        const c = cdLitCell(lit);
        if (c !== cell && st.dl[c] > 0) out.push(lit);
      }
    }
  }
  return out;
}

// Check the nogoods watching the literal that just became TRUE (cell was
// assigned its value). Returns a conflict { type: 'nogood', id } or null.
// May unit-propagate (assigning cells with reason = the nogood).
function cdCheckNogoods(st, cell) {
  const lit = cdLit(cell, st.grid[cell]);
  const ws = st.watchers[lit];
  let i = 0, j = 0;
  while (i < ws.length) {
    const id = ws[i];
    const ng = st.nogoods[id];
    if (!ng) { i++; continue; } // purged
    // Which watch fired (w0 or w1 holds lit)? If neither, keep watching.
    let w = -1;
    if (ng.lits[ng.w0] === lit) w = 0;
    else if (ng.lits[ng.w1] === lit) w = 1;
    if (w < 0) { ws[j++] = id; i++; continue; }
    const otherW = 1 - w;
    const otherLit = ng.lits[otherW === 0 ? ng.w0 : ng.w1];
    const otherCell = cdLitCell(otherLit);
    // Look for a replacement literal that is not TRUE.
    let repl = -1;
    for (let k = 0; k < ng.lits.length; k++) {
      if (k === ng.w0 || k === ng.w1) continue;
      const l2 = ng.lits[k];
      const c2 = cdLitCell(l2);
      const v2 = st.grid[c2];
      if (v2 === UNKNOWN || v2 !== cdLitValue(l2)) { repl = k; break; }
    }
    if (repl >= 0) {
      // Move the watch to repl.
      if (w === 0) ng.w0 = repl; else ng.w1 = repl;
      st.watchers[ng.lits[repl]].push(id);
      i++;
      continue; // do not keep in ws[lit]
    }
    // No replacement: every other literal is TRUE.
    if (st.grid[otherCell] === UNKNOWN) {
      // Unit: force the other literal FALSE.
      const forced = cdOppValue(cdLitValue(otherLit));
      cdAssign(st, otherCell, forced, 4, id);
      ws[j++] = id; i++;
      continue;
    }
    if (st.grid[otherCell] === cdLitValue(otherLit)) {
      // All literals TRUE: conflict.
      ws[j++] = id; i++;
      return { type: 'nogood', id };
    }
    // Other literal is FALSE: nogood satisfied; keep watching.
    ws[j++] = id; i++;
  }
  ws.length = j;
  return null;
}

// Propagate to a fixpoint: nogood unit propagation + line-DP propagation.
// Returns null (fixpoint), { type: 'solved' }, { type: 'budget' },
// { type: 'line', line } or { type: 'nogood', id }.
function cdPropagate(st) {
  if (cdUnknown(st) === 0) {
    const st0 = propagate(st.grid, st.W, st.H, st.rows, st.cols, st.sc, null, 0, null);
    if (st0.status === 'solved') return { type: 'solved' };
    if (st0.status === 'budget') return { type: 'budget' };
    if (st0.status === 'contradiction') return { type: 'line', line: contraLine };
    return null;
  }
  while (true) {
    // Nogood unit propagation from recently assigned cells.
    while (st.nogoodQueue.length > 0) {
      const cell = st.nogoodQueue.shift();
      if (st.grid[cell] === UNKNOWN) continue; // unassigned by a backtrack meanwhile
      const r = cdCheckNogoods(st, cell);
      if (r) return r;
      if (budgetLeft() <= 0) return { type: 'budget' };
    }
    if (st.pendingLines.size === 0) return null;
    const seed = [...st.pendingLines];
    st.pendingLines.clear();
    const changedOut = [];
    const pst = propagate(st.grid, st.W, st.H, st.rows, st.cols, st.sc, seed, cdUnknown(st), changedOut);
    // Record EVERYTHING propagate() decided BEFORE handling its status:
    // on 'contradiction' the grid already has those cells, and the trail
    // must stay in sync or conflict analysis will treat CDCL-phase cells
    // as level-0 (unquestionable) and learn corrupt nogoods.
    for (let k = 0; k < changedOut.length; k += 2) {
      const cell = changedOut[k], val = changedOut[k + 1];
      // propagate() already recorded reasonLine/fixKind (recKind 3).
      st.dl[cell] = st.level;
      st.trailPos[cell] = st.trail.length;
      st.trail.push(cell);
      st.nogoodQueue.push(cell);
      const y = (cell / st.W) | 0, x = cell % st.W;
      st.pendingLines.add(y);
      st.pendingLines.add(st.H + x);
    }
    if (pst.status === 'contradiction') return { type: 'line', line: contraLine };
    if (pst.status === 'budget') return { type: 'budget' };
    if (pst.status === 'solved') return { type: 'solved' };
    if (budgetLeft() <= 0) return { type: 'budget' };
  }
}

// 1-UIP conflict analysis. conflict: { type: 'line', line } or
// { type: 'nogood', id }. Returns { nogood: [lits], uip, backLevel } or
// null when the conflict does not depend on any decision (UNSAT at level 0).
function cdAnalyze(st, conflict) {
  const set = new Map(); // cell -> value
  const addLit = (lit) => {
    const c = cdLitCell(lit);
    if (st.dl[c] <= 0) return; // level-0 literals are entailed; drop them
    if (!set.has(c)) set.set(c, cdLitValue(lit));
  };
  if (conflict.type === 'line') {
    const lineId = conflict.line;
    if (lineId < st.H) {
      const y = lineId;
      for (let x = 0; x < st.W; x++) {
        const c = y * st.W + x;
        if (st.grid[c] !== UNKNOWN) addLit(cdLit(c, st.grid[c]));
      }
    } else {
      const x = lineId - st.H;
      for (let y = 0; y < st.H; y++) {
        const c = y * st.W + x;
        if (st.grid[c] !== UNKNOWN) addLit(cdLit(c, st.grid[c]));
      }
    }
  } else {
    const ng = st.nogoods[conflict.id];
    for (let k = 0; k < ng.lits.length; k++) addLit(ng.lits[k]);
  }
  if (set.size === 0) return null;
  const levelOf = (c) => st.dl[c];
  const posOf = (c) => st.trailPos[c];
  let curLevel = 0;
  for (const c of set.keys()) if (levelOf(c) > curLevel) curLevel = levelOf(c);
  if (curLevel === 0) return null;
  const countAt = (lvl) => {
    let n = 0;
    for (const c of set.keys()) if (levelOf(c) === lvl) n++;
    return n;
  };
  // Resolve until a single literal remains at the current level (the UIP).
  let guard = 0;
  while (countAt(curLevel) > 1 && guard++ < 100000) {
    // Most recent non-decision literal at curLevel.
    let pick = -1, pickPos = -1;
    for (const c of set.keys()) {
      if (levelOf(c) !== curLevel) continue;
      if (fixKind[c] === 2) continue; // decision: no reason, never resolved
      if (posOf(c) > pickPos) { pickPos = posOf(c); pick = c; }
    }
    if (pick < 0) break; // only the decision literal left at curLevel
    set.delete(pick);
    for (const lit of cdReasonLits(st, pick)) addLit(lit);
  }
  // The UIP is the remaining literal at curLevel.
  let uip = -1;
  for (const c of set.keys()) if (levelOf(c) === curLevel) { uip = c; break; }
  if (uip < 0) return null;
  let backLevel = 0;
  for (const c of set.keys()) {
    if (c !== uip && levelOf(c) > backLevel) backLevel = levelOf(c);
  }
  const nogood = [];
  for (const [c, v] of set) nogood.push(cdLit(c, v));
  return { nogood, uip, backLevel };
}

// Add a learned nogood to the database with two watches.
function cdAddNogood(st, lits) {
  if (lits.length < 2) return -1;
  const id = st.nogoods.length;
  const ng = { lits: Int32Array.from(lits), w0: 0, w1: 1, activity: 0 };
  st.nogoods.push(ng);
  st.watchers[lits[0]].push(id);
  st.watchers[lits[1]].push(id);
  return id;
}

// Bump VSIDS activity of the cells in a conflict; rescale if huge.
function cdBump(st, cells) {
  for (const c of cells) st.activity[c] += st.varInc;
  st.varInc *= 1 / 0.95;
  if (st.varInc > 1e100) {
    for (let i = 0; i < st.N; i++) st.activity[i] *= 1e-100;
    st.varInc *= 1e-100;
  }
}

// Luby sequence (1-indexed).
function luby(i) {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

// Pick the next cell to decide: the next unassumed BP fix (index order),
// else the unassigned cell with the highest VSIDS activity.
function cdPickBranch(st, bestGrid) {
  while (st.assumpIdx < st.assumps.length) {
    const c = st.assumps[st.assumpIdx++];
    if (st.grid[c] === UNKNOWN) return { cell: c, value: bestGrid[c], assump: true };
  }
  let best = -1, bestAct = -Infinity;
  for (let i = 0; i < st.N; i++) {
    if (st.grid[i] !== UNKNOWN) continue;
    const a = st.activity[i];
    if (a > bestAct) { bestAct = a; best = i; }
  }
  if (best < 0) return null;
  const value = st.margPref ? st.margPref[best] : FILLED;
  return { cell: best, value, assump: false };
}

function cdclMain(st, bestGrid, used0) {
  // Seed the propagation queues with every line (the phase-1 grid is
  // already propagated, but nogood checks need a first pass).
  for (let i = 0; i < st.H + st.W; i++) st.pendingLines.add(i);
  while (true) {
    if (st.conflicts >= CDCL_MAX_CONFLICTS) return null;
    if (budgetLeft() <= 0) return null;
    const r = cdPropagate(st);
    if (r && r.type === 'solved') {
      if (DEBUG) console.error(`  CDCL SOLVED conflicts=${st.conflicts} decisions=${st.decisions} budgetUsed=${budget.used - used0}`);
      return st.grid.slice();
    }
    if (r && r.type === 'budget') return null;
    if (r && (r.type === 'line' || r.type === 'nogood')) {
      st.conflicts++;
      const a = cdAnalyze(st, r);
      if (!a) {
        if (DEBUG) console.error(`  CDCL UNSAT at level 0 after ${st.conflicts} conflicts`);
        return null;
      }
      cdBump(st, a.nogood.map((l) => cdLitCell(l)));
      let ngId = -1;
      if (a.nogood.length >= 2) ngId = cdAddNogood(st, a.nogood);
      // Purge the nogood database when it grows too large (sound: dropping
      // learned nogoods only weakens pruning). Keep the newest 2500.
      if (st.nogoods.length > 5000) {
        const cut = st.nogoods.length - 2500;
        const remap = new Map();
        const fresh = [];
        for (let k = cut; k < st.nogoods.length; k++) { remap.set(k, fresh.length); fresh.push(st.nogoods[k]); }
        for (let i = 0; i < st.N; i++) {
          const r = st.nogoodReason[i];
          st.nogoodReason[i] = r >= 0 && remap.has(r) ? remap.get(r) : -1;
        }
        st.nogoods = fresh;
        for (let i = 0; i < st.watchers.length; i++) {
          st.watchers[i] = st.watchers[i].filter((id) => remap.has(id)).map((id) => remap.get(id));
        }
        ngId = remap.has(ngId) ? remap.get(ngId) : -1;
      }
      cdBacktrack(st, a.backLevel);
      // Assert the UIP's negation at the backjump level. The UIP's value
      // in the nogood is its value in the conflict; the assertion is the
      // opposite.
      let uipVal = FILLED;
      for (const l of a.nogood) if (cdLitCell(l) === a.uip) { uipVal = cdLitValue(l); break; }
      cdAssign(st, a.uip, cdOppValue(uipVal), 4, ngId);
      if (DEBUG && st.conflicts % 100 === 0) console.error(`  CDCL conflicts=${st.conflicts} nogoods=${st.nogoods.length} trail=${st.trail.length} budgetUsed=${budget.used - used0}`);
      continue;
    }
    // Fixpoint, no conflict: restart check, then decide.
    if (st.conflicts - st.conflictsAtRestart >= st.lubyLimit) {
      cdBacktrack(st, 0);
      st.conflictsAtRestart = st.conflicts;
      st.lubyLimit = Number(process.env.NG_LUBY_BASE ?? 100) * luby(++st.lubyIdx);
      continue;
    }
    const b = cdPickBranch(st, bestGrid);
    if (!b) {
      // Everything assigned but propagation did not report solved: verify.
      const v = propagate(st.grid, st.W, st.H, st.rows, st.cols, st.sc, null, 0, null);
      if (v.status === 'solved') return st.grid.slice();
      if (v.status === 'contradiction') continue; // loop will analyze it
      return null;
    }
    cdDecide(st, b.cell, b.value);
  }
}

// ---------------------------------------------------------------------------
// Solve one puzzle with deterministic restarts. Always returns a grid (a
// valid-format answer even when the search budget runs out: unknowns are
// written as empty, worth 0 but answered).
// ---------------------------------------------------------------------------
function solvePuzzle(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  const maxM = Math.max(0, ...rows.map((c) => c.length), ...cols.map((c) => c.length));
  const sc = getScratch(Math.max(W, H), maxM);
  let grid = new Int8Array(W * H);
  budget.puzzleLimit = Math.min(budget.limit, budget.used + budget.perPuzzle);
  const t0 = DEBUG ? Date.now() : 0;
  const used0 = budget.used;
  const nodes0 = stats.nodes;
  gridW = W; gridH = H;
  // Reason tracking for this puzzle (reset per puzzle).
  reasonLine = new Int32Array(W * H).fill(-1);
  fixKind = new Int8Array(W * H);

  // Phase 1: propagate + probe once. Probing is deterministic, so repeating it
  // on every restart would only burn budget for the same result.
  let unknown = W * H;
  let solved = null;
  recActive = true; recKind = 1;
  const st = propagate(grid, W, H, rows, cols, sc, null, unknown, null);
  if (st.status === 'solved') solved = grid;
  else if (st.status === 'stalled') {
    unknown = st.unknown;
    for (let round = 0; round < PROBE_ROUNDS; round++) {
      const pr = probeRound(grid, W, H, rows, cols, sc, unknown, PROBE_MAX);
      if (pr.applied === -1 || pr.applied === -2) break;
      unknown = pr.unknown;
      if (pr.applied === 0) break;
      const st2 = propagate(grid, W, H, rows, cols, sc, null, unknown, null);
      if (st2.status === 'solved') { solved = grid; break; }
      if (st2.status !== 'stalled') break;
      unknown = st2.unknown;
    }
  }
  if (solved) {
    if (DEBUG) console.error(`${W}x${H} SOLVED attempts=0 budgetUsed=${budget.used - used0} nodes=0 ms=${Date.now() - t0}`);
    return solved;
  }
  if (DEBUG) console.error(`  phase1 ${W}x${H}: unknown=${unknown} budgetUsed=${budget.used - used0}`);
  if (process.env.NG_COUNT === '1') debugPlacementCounts(grid, W, H, rows, cols, sc);
  // BP + DFS, with diverse retries: if the DFS proves a BP partial grid
  // has no solution (a wrong BP fix poisoned it) OR runs out of nodes on a
  // remainder too big to search, try another BP config. The configs after
  // the first three are diverse restarts (rank/init noise, damping) that
  // steer BP into a different basin — the standard configs differ only in
  // threshold/batch, so they share the same beliefs and the same wrong
  // basin. The line-solve budget caps how many configs a puzzle can try.
  const phase1Grid = grid.slice();
  const phase1Unknown = unknown;
  const stdConfigs = process.env.NG_BP === '0'
    ? []
    : process.env.NG_BP_CFG0
      ? [{ threshold: Number(process.env.NG_BP_CFG0.split(',')[0]), batchSize: Number(process.env.NG_BP_CFG0.split(',')[1]) }, { threshold: 0.25, batchSize: 25 }, { threshold: 0.35, batchSize: 15 }]
      : [{ threshold: 0.1, batchSize: 50 }, { threshold: 0.25, batchSize: 25 }, { threshold: 0.35, batchSize: 15 }];
  const bpConfigs = [...stdConfigs.slice(0, 1),
    // Low thresholds fix deeper into the flat-belief region, where the
    // standard 0.1 stall leaves ~1000 unknowns the DFS cannot search.
    // The conservative configs leave even bigger remainders on large
    // puzzles, so they go last.
    { threshold: 0.03, batchSize: 25 },
    { threshold: 0.05, batchSize: 50 },
    { threshold: 0.1, batchSize: 50, rankNoise: 0.08, noiseSeed: 0x11 },
    { threshold: 0.1, batchSize: 50, rankNoise: 0.08, noiseSeed: 0x22, damping: 0.35 },
    { threshold: 0.15, batchSize: 25, rankNoise: 0.12, noiseSeed: 0x33, initNoise: 0.2 },
    { threshold: 0.1, batchSize: 30, rankNoise: 0.15, noiseSeed: 0x44, damping: 0.65 },
    { threshold: 0.2, batchSize: 20, rankNoise: 0.1, noiseSeed: 0x55 },
    ...stdConfigs.slice(1),
  ];
  let bestGrid = grid;
  let bestUnknown = unknown;
  for (let cfg = 0; cfg < bpConfigs.length; cfg++) {
    const t1 = Date.now();
    const bp = process.env.NG_BP_STATIC === '1' && cfg === 0
      ? bpSolveStatic(phase1Grid.slice(), W, H, rows, cols, sc, phase1Unknown, 200)
      : bpSolve(phase1Grid.slice(), W, H, rows, cols, sc, phase1Unknown, 400, bpConfigs[cfg]);
    if (DEBUG) console.error(`  BP cfg${cfg} ${W}x${H}: ${bp.solved ? 'SOLVED' : 'partial unknown=' + bp.unknown} budgetUsed=${budget.used - used0} ms=${Date.now() - t1}`);
    if (bp.solved) return bp.grid;
    if (process.env.NG_DUMP_BP && cfg === 0) {
      const lines = [];
      for (let y = 0; y < H; y++) {
        let s = '';
        for (let x = 0; x < W; x++) s += bp.grid[y * W + x] === FILLED ? '#' : bp.grid[y * W + x] === EMPTY ? '.' : '?';
        lines.push(s);
      }
      writeFileSync('/tmp/bp-partial.txt', lines.join('\n') + '\n');
    }
    if (process.env.NG_BP_ONLY === '1') return bp.grid;
    if (bp.unknown < bestUnknown) { bestUnknown = bp.unknown; bestGrid = bp.grid; }
    if (budgetLeft() <= 0) break;
    // The DFS can only finish a small remainder (it solved 18–126 unknowns
    // in a few nodes, and aborts on 1000+). Skipping it on big remainders
    // saves ~25k budget per config for more BP restarts.
    if (bp.unknown <= 500) {
      if (BRANCH_MODE === 'marg') computeMarginalsOnce(bp.grid, W, H, rows, cols);
      const fin = dfsFinish(bp.grid, bp.unknown, W, H, rows, cols, sc, used0, t0, Number(process.env.NG_DFS_MAX ?? 3), Number(process.env.NG_DFS_START ?? 200));
      if (fin.solved) { solved = fin.solved; break; }
      if (fin.unsat) {
        if (DEBUG) console.error(`  cfg${cfg} DFS proved partial unsat; attempting repair`);
        const rep = repairPartial(bp.grid.slice(), bp.unknown, W, H, rows, cols, sc, phase1Grid, used0, t0);
        if (rep) { solved = rep; break; }
        if (DEBUG) console.error(`  cfg${cfg} repair failed; trying next BP config`);
      } else if (DEBUG) console.error(`  cfg${cfg} DFS aborted (remainder too big); trying next BP config`);
    } else if (DEBUG) console.error(`  cfg${cfg} remainder ${bp.unknown} too big for DFS; trying next BP config`);
    if (budgetLeft() <= 0) break;
  }
  // CDCL fallback (NG_CDCL=0 disables): when the BP pipeline fails, search
  // from the best BP partial with nogood learning. Only runs when the
  // puzzle is still unsolved; it can only add solves, never remove them
  // (on failure solvePuzzle falls back to bestGrid below).
  if (!solved && process.env.NG_CDCL !== '0') {
    const cd = cdclSolve(phase1Grid, bestGrid, bestUnknown, W, H, rows, cols, sc, used0);
    if (cd) solved = cd;
  }
  // Last resort: DFS from the phase-1 grid, but only when the remainder is
  // small enough for search to have a chance. On large remainders it just
  // burns the whole per-puzzle budget (481k nodes needed on i005) and
  // starves the later puzzles in the set.
  if (!solved && phase1Unknown <= 500 && budgetLeft() > 0) {
    if (BRANCH_MODE === 'marg') computeMarginalsOnce(phase1Grid, W, H, rows, cols);
    const fin = dfsFinish(phase1Grid, phase1Unknown, W, H, rows, cols, sc, used0, t0, 2, 200);
    if (fin.solved) solved = fin.solved;
  }
  if (DEBUG) {
    const st2 = solved ? 'SOLVED' : 'UNSOLVED';
    console.error(`${W}x${H} ${st2} budgetUsed=${budget.used - used0} nodes=${stats.nodes - nodes0} ms=${Date.now() - t0}`);
  }
  return solved ?? bestGrid;
}

// Conflict core (CDCL-lite): starting from the cells on the contradicting
// line, walk back through propagation reasons to the BP batch fixes that
// (transitively) forced them. Returns the BP-fixed cells (kind 2) the
// contradiction depends on, as [cell, level] pairs sorted by BFS level
// (distance from the contradicting line, ascending). Phase-1 entailed
// cells (kind 1) are terminal — they cannot be wrong; propagated cells
// (kind 3) are expanded via their reason line (all currently assigned
// cells on that line, a superset of the true support, so the core can be
// large — the caller unfixes the closest cells first and lets later
// rounds move further out).
function conflictCore(lineId, grid, W, H) {
  const seen = new Set();
  const queue = []; // [cell, level]
  const core = [];
  const addCell = (i, level) => {
    if (grid[i] !== UNKNOWN && !seen.has(i)) { seen.add(i); queue.push([i, level]); }
  };
  const addLine = (id, level) => {
    if (id < H) { for (let x = 0; x < W; x++) addCell(id * W + x, level); }
    else { const c = id - H; for (let y = 0; y < H; y++) addCell(y * W + c, level); }
  };
  addLine(lineId, 0);
  while (queue.length) {
    const [i, level] = queue.shift();
    if (fixKind[i] === 2) { core.push([i, level]); continue; }
    if (fixKind[i] !== 3) continue; // kind 0/1: terminal (entailed or unset)
    const rl = reasonLine[i];
    if (rl < 0) continue;
    addLine(rl, level + 1);
  }
  core.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
  return core;
}

// Repair a BP partial grid that the DFS proved unsatisfiable: use the
// conflict core to unfix exactly the BP fixes the contradiction depends
// on, re-propagate (which re-derives the correct values from the
// remaining fixes), and let the DFS arbitrate again. Each round's core
// moves upstream (unfixed cells re-derived by propagation become kind 3,
// so the next core names the fixes that forced them), so it does not
// loop on the same cells. Returns the solved grid, or null.
function repairPartial(partial, unknown, W, H, rowClues, colClues, sc, phase1Grid, used0, t0) {
  let grid = partial;
  recActive = true; recKind = 3;
  for (let round = 0; round < 8; round++) {
    if (budgetLeft() <= 0) return null;
    const fin = dfsFinish(grid, unknown, W, H, rowClues, colClues, sc, used0, t0, 3, 200);
    if (fin.solved) return fin.solved;
    if (!fin.unsat) return null; // aborted: remainder too big to arbitrate
    const lineId = dfsFirstContra;
    if (lineId < 0) return null;
    const core = conflictCore(lineId, grid, W, H);
    // Unfix the whole core: unfixing only the closest cells (tried) lets
    // propagation re-derive the same wrong values from the remaining core
    // cells, and the repair burns all 8 rounds without fixing the
    // contradiction. The whole-core unfix is what fixed fresh1/i006.
    // When the core is huge (fresh5/i007: 1199) the remainder is too big
    // for the DFS to arbitrate and the repair fails — that case needs a
    // BP restart from the repaired partial, not more unfixing.
    const suspects = core.map(([i]) => i)
      .filter((i) => grid[i] !== UNKNOWN && phase1Grid[i] === UNKNOWN);
    if (suspects.length === 0) return null;
    if (DEBUG) console.error(`  repair round ${round}: line ${lineId} unsat, core=${core.length}, unfixing ${suspects.length} BP cells`);
    for (const i of suspects) { grid[i] = UNKNOWN; fixKind[i] = 0; reasonLine[i] = -1; }
    unknown += suspects.length;
    const st = propagate(grid, W, H, rowClues, colClues, sc, null, unknown, null);
    if (st.status === 'solved') return grid;
    if (st.status === 'budget') return null;
    // Contradiction: still inconsistent; the next round's DFS names the
    // next line (its suspects are still fixed). Stalled: continue.
    unknown = st.unknown;
  }
  return null;
}

// DFS restarts from a base grid, doubling node limits, each restart shuffling
// the block-start order with a fixed-seed PRNG. Returns { solved, unsat }:
// unsat means the search tree was exhausted without a node-limit abort, i.e.
// the base grid has no solution (a BP partial poisoned by a wrong fix).
// maxAttempts caps the doubling ladder so a too-big remainder cannot burn
// the whole per-puzzle budget on one config.
function dfsFinish(baseGrid, baseUnknown, W, H, rows, cols, sc, used0, t0, maxAttempts = 12, startLimit = 200) {
  // The DFS works on copies: never record its propagations' reasons.
  const savedRec = recActive, savedKind = recKind;
  recActive = false;
  let attempt = 0;
  let nodeLimit = startLimit;
  let lastAborted = true;
  dfsFirstContra = -1;
  while (budgetLeft() > 0 && attempt < maxAttempts) {
    stats.attempts++;
    const rng = makeRng(0x9e3779b9 ^ (attempt * 0x85ebca6b));
    const state = { nodes: 0, nodeLimit, aborted: false, rng, shuffle: attempt > 0 };
    const startNodes = stats.nodes;
    const g = baseGrid.slice();
    const r = dfs(g, W, H, rows, cols, sc, baseUnknown, state);
    if (DEBUG) {
      console.error(`  attempt ${attempt}: nodes=${stats.nodes - startNodes} aborted=${state.aborted} budget=${budget.used} solved=${!!r}`);
    }
    if (r) { recActive = savedRec; recKind = savedKind; return { solved: r, unsat: false }; }
    lastAborted = state.aborted;
    if (state.aborted) {
      attempt++;
      nodeLimit *= 2;
      continue;
    }
    break;
  }
  recActive = savedRec; recKind = savedKind;
  return { solved: null, unsat: !lastAborted };
}

// ---------------------------------------------------------------------------
// Puzzle parsing and driver.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function main() {
  const ids = readdirSync(INPUT).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    const grid = solvePuzzle(puzzle);
    const { width: W, height: H } = puzzle;
    const out = [];
    for (let y = 0; y < H; y++) {
      let s = '';
      for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
      out.push(s);
    }
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), out.join('\n') + '\n', 'utf8');
  }
}

main();
