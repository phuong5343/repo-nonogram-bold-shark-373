// Nonogram solver: exact DP line solving + failed-literal probing + DFS.
//
// Design (written fresh for this entry):
//  - A line solver based on forward/backward DP over block placements. For each
//    line it computes, for every cell, whether it can be filled and whether it
//    can be empty in some placement consistent with the known cells; cells
//    forced one way are fixed. Iterated over all rows and columns to a fixpoint
//    (worklist, only changed lines re-solved).
//  - Failed-literal probing: for each unknown cell, try it filled and try it
//    empty, propagating from just that cell's row and column; a contradiction
//    on one side fixes the cell to the other side. This cracks the puzzles
//    that line solving alone cannot finish.
//  - DFS backtracking on the most-constrained line (fewest unknown cells),
//    propagating after every guess, as the last resort.
// Determinism: every budget is a count of work (line solves, probe attempts,
// DFS nodes), never wall-clock; no randomness, no clock reads, no
// environment-dependent branching. Two runs therefore write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR: string = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR: string = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// --- tuning: all work budgets, counted in operations, never in seconds ---
const PROBE_ROUNDS_MAX = 8;
// A single probe propagation is abandoned (inconclusive, never a fix) once it
// has solved this many lines; contradictions are normally found far sooner.
const PROBE_CAP_LINE_SOLVES = 600;
// Probe attempts in total per puzzle, scaled by puzzle area. A puzzle that
// cascades (like the 40-50 tier) needs several full sweeps to finish, so the
// budget allows that; the per-round stall rule below stops hopeless puzzles
// from burning it.
const PROBE_ATTEMPTS_PER_CELL = 8;
// A probe round that fixes fewer than this many cells, and less than 1 in
// PROBE_STALL_FRACTION of what was unknown, means the puzzle is not
// cascading under single-cell probing: stop instead of burning the wall.
const PROBE_STALL_MIN_FIXES = 8;
const PROBE_STALL_FRACTION = 50;
// DFS node budget per puzzle, scaled by puzzle area. DFS only ever has to
// finish puzzles probing nearly solved (a handful of nodes); a puzzle that
// needs thousands of guesses is not going to be solved inside any budget
// that fits the 60 s wall, so cap it low and fail fast instead.
const DFS_NODES_BASE = 400;
const DFS_NODES_PER_CELL_NUM = 1;
const DFS_NODES_PER_CELL_DEN = 8;

// --- scratch buffers for the line solver, grown on demand and reused ---
let scratchA = new Uint8Array(0);
let scratchB = new Uint8Array(0);
let scratchPref = new Int32Array(0);
let scratchDiff = new Int32Array(0);

function ensureScratch(n: number, k: number): void {
  const need = (n + 1) * (k + 1);
  if (scratchA.length < need) {
    scratchA = new Uint8Array(need);
    scratchB = new Uint8Array(need);
  }
  if (scratchPref.length < n + 1) scratchPref = new Int32Array(n + 1);
  if (scratchDiff.length < n + 1) scratchDiff = new Int32Array(n + 1);
}

// Solve one line in place. `line` holds UNKNOWN / FILLED / EMPTY per cell,
// `clue` the block lengths. Returns -1 on contradiction (no placement fits
// the known cells), 0 if nothing changed, 1 if cells were fixed.
function lineSolve(line: Int8Array, n: number, clue: number[]): number {
  const k = clue.length;
  const K = k + 1;
  ensureScratch(n, k);
  const A = scratchA;
  const B = scratchB;
  const pref = scratchPref;
  const diff = scratchDiff;

  // Fast path: a fully known line cannot change.
  let hasUnknown = false;
  for (let i = 0; i < n; i++) {
    if (line[i] === UNKNOWN) {
      hasUnknown = true;
      break;
    }
  }
  if (!hasUnknown) return 0;

  // pref[i] = number of known-empty cells in line[0..i).
  pref[0] = 0;
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (line[i] === EMPTY ? 1 : 0);
  const canPlace = (s: number, len: number): boolean => pref[s + len] - pref[s] === 0;

  // A[i][j]: blocks 0..j-1 fit inside line[0..i).
  A[0] = 1;
  for (let j = 1; j <= k; j++) A[j] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (line[i - 1] !== FILLED && A[(i - 1) * K + j]) {
        v = 1; // cell i-1 empty, blocks 0..j-1 already placed before it
      } else if (j > 0) {
        const len = clue[j - 1]!;
        const s = i - len; // block j-1 ends at i-1, starts at s
        if (s >= 0 && canPlace(s, len)) {
          if (s === 0) {
            if (j === 1) v = 1;
          } else if (line[s - 1] !== FILLED && A[(s - 1) * K + (j - 1)]) {
            v = 1; // separator cell s-1 empty, earlier blocks before it
          }
        }
      }
      A[i * K + j] = v;
    }
  }
  if (!A[n * K + k]) return -1; // no placement fits the known cells at all

  // B[i][j]: blocks j..k-1 fit inside line[i..n).
  for (let j = 0; j <= k; j++) B[n * K + j] = j === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (line[i] !== FILLED && B[(i + 1) * K + j]) {
        v = 1; // cell i empty, blocks j.. placed after it
      } else if (j < k) {
        const len = clue[j]!;
        const t = i + len; // block j starts at i, ends at t-1
        if (t <= n && canPlace(i, len)) {
          if (t === n) {
            if (j + 1 === k) v = 1;
          } else if (line[t] !== FILLED && B[(t + 1) * K + (j + 1)]) {
            v = 1; // separator cell t empty, later blocks after it
          }
        }
      }
      B[i * K + j] = v;
    }
  }

  // Filled-possible per cell: mark every cell covered by some valid placement
  // of some block, via a difference array (O(n*k) total).
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (!canPlace(s, len)) continue;
      const beforeOk =
        s === 0 ? j === 0 : line[s - 1] !== FILLED && A[(s - 1) * K + j] === 1;
      if (!beforeOk) continue;
      const t = s + len;
      const afterOk =
        t === n ? j + 1 === k : line[t] !== FILLED && B[(t + 1) * K + (j + 1)] === 1;
      if (!afterOk) continue;
      diff[s]++;
      diff[t]--;
    }
  }

  let changed = 0;
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    if (line[p] !== UNKNOWN) continue;
    const filledPossible = run > 0;
    let emptyPossible = false;
    for (let j = 0; j <= k; j++) {
      if (A[p * K + j] && B[(p + 1) * K + j]) {
        emptyPossible = true;
        break;
      }
    }
    if (!filledPossible && !emptyPossible) return -1;
    if (filledPossible && !emptyPossible) {
      line[p] = FILLED;
      changed = 1;
    } else if (emptyPossible && !filledPossible) {
      line[p] = EMPTY;
      changed = 1;
    }
  }
  return changed;
}

// Solve one puzzle. Returns the grid (UNKNOWN cells left as EMPTY by the
// caller for output). Never throws for a well-formed puzzle.
function solveOne(W: number, H: number, rows: number[][], cols: number[][]): Int8Array {
  const grid = new Int8Array(W * H); // all UNKNOWN
  const lineBuf = new Int8Array(Math.max(W, H));

  // Propagate line solving to a fixpoint. Returns 1 = fixpoint reached,
  // 0 = contradiction, 2 = line-solve cap hit (inconclusive, grid left
  // partially propagated). When seedRows/seedCols are given, only those
  // lines start dirty: correct whenever every other line was already at a
  // fixpoint for this grid, which holds for probe/DFS copies that differ
  // from a fixpoint grid by one cell.
  function propagate(
    g: Int8Array,
    cap: number,
    seedRows: number[] | null,
    seedCols: number[] | null,
  ): number {
    let lineSolves = 0;
    const dirtyR = new Uint8Array(H);
    const dirtyC = new Uint8Array(W);
    const queue: number[] = [];
    const enqueueR = (r: number): void => {
      if (!dirtyR[r]) {
        dirtyR[r] = 1;
        queue.push(r);
      }
    };
    const enqueueC = (c: number): void => {
      if (!dirtyC[c]) {
        dirtyC[c] = 1;
        queue.push(H + c);
      }
    };
    if (seedRows === null) {
      for (let r = 0; r < H; r++) enqueueR(r);
      for (let c = 0; c < W; c++) enqueueC(c);
    } else {
      for (const r of seedRows) enqueueR(r);
      for (const c of seedCols!) enqueueC(c);
    }
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++]!;
      if (id < H) {
        const r = id;
        dirtyR[r] = 0;
        for (let x = 0; x < W; x++) lineBuf[x] = g[r * W + x];
        if (++lineSolves > cap) return 2;
        const res = lineSolve(lineBuf, W, rows[r]!);
        if (res < 0) return 0;
        if (res > 0) {
          for (let x = 0; x < W; x++) {
            if (g[r * W + x] !== lineBuf[x]) {
              g[r * W + x] = lineBuf[x];
              enqueueC(x);
            }
          }
        }
      } else {
        const c = id - H;
        dirtyC[c] = 0;
        for (let y = 0; y < H; y++) lineBuf[y] = g[y * W + c];
        if (++lineSolves > cap) return 2;
        const res = lineSolve(lineBuf, H, cols[c]!);
        if (res < 0) return 0;
        if (res > 0) {
          for (let y = 0; y < H; y++) {
            if (g[y * W + c] !== lineBuf[y]) {
              g[y * W + c] = lineBuf[y];
              enqueueR(y);
            }
          }
        }
      }
    }
    return 1;
  }

  function unknownCount(g: Int8Array): number {
    let u = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) u++;
    return u;
  }

  // Failed-literal probing. Each unknown cell is tried both ways with a
  // seeded, capped propagation; a contradiction on one side fixes the cell
  // to the other side. Probes run most-constrained cells first (fewest
  // unknown cells in their row + column). Sound: a cell is only ever fixed
  // when a full propagation of the trial grid contradicts.
  function probe(g: Int8Array): void {
    const attemptsMax = PROBE_ATTEMPTS_PER_CELL * W * H;
    let attempts = 0;
    for (let round = 0; round < PROBE_ROUNDS_MAX; round++) {
      if (attempts >= attemptsMax) return;
      const rowU = new Int32Array(H);
      const colU = new Int32Array(W);
      for (let r = 0; r < H; r++) {
        for (let x = 0; x < W; x++) if (g[r * W + x] === UNKNOWN) rowU[r]++;
      }
      for (let c = 0; c < W; c++) {
        for (let y = 0; y < H; y++) if (g[y * W + c] === UNKNOWN) colU[c]++;
      }
      const cells: number[] = [];
      for (let r = 0; r < H; r++) {
        for (let x = 0; x < W; x++) {
          if (g[r * W + x] === UNKNOWN) cells.push(r * W + x);
        }
      }
      // Deterministic most-constrained-first order (stable sort by key).
      cells.sort((a, b) => {
        const ka = rowU[(a / W) | 0]! + colU[a % W]!;
        const kb = rowU[(b / W) | 0]! + colU[b % W]!;
        return ka - kb || a - b;
      });
      let changedAny = false;
      for (const idx of cells) {
        if (g[idx] !== UNKNOWN) continue;
        if (attempts >= attemptsMax) return;
        const r = (idx / W) | 0;
        const c = idx % W;
        attempts++;
        const trial = g.slice();
        trial[idx] = FILLED;
        if (propagate(trial, PROBE_CAP_LINE_SOLVES, [r], [c]) === 0) {
          g[idx] = EMPTY;
          changedAny = true;
          propagate(g, Infinity, [r], [c]);
          continue;
        }
        if (attempts >= attemptsMax) return;
        attempts++;
        const trial2 = g.slice();
        trial2[idx] = EMPTY;
        if (propagate(trial2, PROBE_CAP_LINE_SOLVES, [r], [c]) === 0) {
          g[idx] = FILLED;
          changedAny = true;
          propagate(g, Infinity, [r], [c]);
        }
      }
      if (propagate(g, Infinity, null, null) === 0) return;
      // Stall rule: a round that fixes almost nothing means the puzzle is
      // not cascading under single-cell probing, so further sweeps would
      // only burn the wall budget. Keep going while a round fixes at least
      // 8 cells or 2% of what was unknown when the round started.
      const fixed = cells.length - unknownCount(g);
      if (fixed < PROBE_STALL_MIN_FIXES && fixed * PROBE_STALL_FRACTION < cells.length) return;
      if (!changedAny) return;
    }
  }

  // DFS backtracking: branch on an unknown cell of the line (row or column)
  // with the fewest unknown cells. Node budget is a work count, so the
  // search is identical on every run. On success the solved grid is copied
  // back into `g`; on budget exhaustion `g` keeps its partial (probed) state.
  let dfsNodes = 0;
  const dfsBudget =
    DFS_NODES_BASE + ((DFS_NODES_PER_CELL_NUM * W * H) / DFS_NODES_PER_CELL_DEN) | 0;
  function dfs(g: Int8Array, changedR: number, changedC: number): boolean {
    if (dfsNodes >= dfsBudget) return false;
    dfsNodes++;
    const st =
      changedR < 0
        ? propagate(g, Infinity, null, null)
        : propagate(g, Infinity, [changedR], [changedC]);
    if (st === 0) return false;
    let bestR = -1;
    let bestC = -1;
    let bestU = Infinity;
    for (let r = 0; r < H; r++) {
      let u = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (g[r * W + x] === UNKNOWN) {
          u++;
          if (first < 0) first = x;
        }
      }
      if (u > 0 && u < bestU) {
        bestU = u;
        bestR = r;
        bestC = first;
      }
    }
    for (let c = 0; c < W; c++) {
      let u = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (g[y * W + c] === UNKNOWN) {
          u++;
          if (first < 0) first = y;
        }
      }
      if (u > 0 && u < bestU) {
        bestU = u;
        bestR = first;
        bestC = c;
      }
    }
    if (bestU === Infinity) return true; // every cell known, no contradiction
    const idx = bestR * W + bestC;
    const child = g.slice();
    child[idx] = FILLED;
    if (dfs(child, bestR, bestC)) {
      g.set(child);
      return true;
    }
    const child2 = g.slice();
    child2[idx] = EMPTY;
    if (dfs(child2, bestR, bestC)) {
      g.set(child2);
      return true;
    }
    return false;
  }

  propagate(grid, Infinity, null, null);
  probe(grid);
  propagate(grid, Infinity, null, null);
  dfs(grid, -1, -1);
  return grid;
}

// Parse puzzle.txt: "<width> <height>", then H row-clue lines, then W
// column-clue lines; an empty line's clue is written "0".
function parsePuzzle(text: string): {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
} {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + H!).map(clue);
  const cols = lines.slice(1 + H!, 1 + H! + W!).map(clue);
  return { W: W!, H: H!, rows, cols };
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    try {
      const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
      const { W, H, rows, cols } = parsePuzzle(text);
      let grid: Int8Array;
      try {
        grid = solveOne(W, H, rows, cols);
      } catch {
        // Never leave an instance unanswered because the solver errored:
        // fall back to an all-empty grid of the right size and format.
        grid = new Int8Array(W * H);
      }
      const outLines: string[] = [];
      for (let r = 0; r < H; r++) {
        let s = '';
        for (let x = 0; x < W; x++) s += grid[r * W + x] === FILLED ? '#' : '.';
        outLines.push(s);
      }
      mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
      writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), outLines.join('\n') + '\n');
    } catch {
      // A malformed instance file must not kill the other nine instances.
      continue;
    }
  }
}

main();
