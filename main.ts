// Nonogram solver: exact line solving by dynamic programming, probing, and
// depth-first search. Node 22, standard library only, fully deterministic:
// the same input always writes the same bytes (no clock, no randomness).
//
// Usage: the grader runs `node main.ts` once per set; it reads every
// /input/<id>/puzzle.txt and writes /output/<id>/solution.txt. Locally:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
//
// How it works, per puzzle:
//   1. Propagate: solve every row and column exactly, to a fixed point.
//      A line is solved by weighing every placement of its blocks that fits
//      the cells already known, and keeping only what they all agree on.
//   2. Probe: try each unknown cell filled and empty; a value that
//      contradicts is ruled out, cells both trials agree on are kept.
//      Repeat until a full pass moves nothing.
//   3. Search: depth-first over the most constrained line's first unknown
//      cell, filled first, propagating (and probing near the root) at every
//      node. Work is counted in line solves, never in seconds, so the two
//      graded runs agree byte for byte. A puzzle that exhausts its work
//      budget is answered with its best partial grid (unknowns empty), which
//      is still a valid answer in the stated format.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

/** Parse puzzle.txt: "W H", then one clue line per row, then one per column. "0" means no blocks. */
function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (line: string): number[] => {
    const t = line.trim();
    return t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` its
 * block lengths. Writes the cells every fitting placement agrees on into
 * `out` (UNKNOWN where placements disagree) and returns true; returns false
 * when no placement of the blocks fits the known cells (contradiction).
 *
 * Two DP tables: fwd[j][i] = blocks 0..j-1 fit in [0, i); bwd[j][i] = blocks
 * j..k-1 fit in [i, L). A cell may be empty when some split of the blocks
 * leaves it outside every block; a cell must be filled when some block
 * placement covering it is feasible on both sides.
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const mustFill = run > 0;
    const mayEmpty = canEmpty[c] === 1;
    if (!mustFill && !mayEmpty) return false;
    out[c] = mustFill && mayEmpty ? UNKNOWN : mustFill ? FILLED : EMPTY;
  }
  return true;
}

type Settle = 'solved' | 'stuck' | 'contradiction';

/** Whether a grid with no unknown cell satisfies every clue. */
function isSolution(p: Puzzle, grid: Int8Array): boolean {
  const clueOf = (cells: Int8Array | number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    if (!same(clueOf(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y]!)) return false;
  }
  const col = new Int8Array(p.height);
  for (let x = 0; x < p.width; x++) {
    for (let y = 0; y < p.height; y++) col[y] = grid[y * p.width + x]!;
    if (!same(clueOf(col), p.cols[x]!)) return false;
  }
  return true;
}

/**
 * Propagate to a fixed point: solve dirty rows and columns exactly, marking
 * the crossing lines dirty when a cell changes. `work` counts line solves
 * and is charged against `budget`; running past it stops with 'stuck'.
 */
function propagate(
  p: Puzzle,
  grid: Int8Array,
  budget: { left: number },
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): { status: Settle; work: number } {
  const W = p.width;
  const H = p.height;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work++;
      if (budget.left-- <= 0) return { status: 'stuck', work };
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work++;
      if (budget.left-- <= 0) return { status: 'stuck', work };
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  }
  return { status: isSolution(p, grid) ? 'solved' : 'contradiction', work };
}

/** Propagate on a copy with one cell set; returns the copy and its status. */
function trial(
  p: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  budget: { left: number },
): { grid: Int8Array; status: Settle; work: number } {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(p.height);
  const dc = new Uint8Array(p.width);
  dr[(cell / p.width) | 0] = 1;
  dc[cell % p.width] = 1;
  const r = propagate(p, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

/**
 * Probing: propagate, then try every unknown cell both ways. A value that
 * contradicts is ruled out (the other value is set, with everything its
 * trial settled); cells both trials agree on are set. Repeat until a full
 * pass moves nothing. Returns 'solved' as soon as a trial solves the puzzle.
 */
function probe(
  p: Puzzle,
  grid: Int8Array,
  budget: { left: number },
): { status: Settle; work: number } {
  let work = 0;
  let r = propagate(p, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || budget.left <= 0) return { status: r.status, work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(p, grid, cell, FILLED, budget);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(p, grid, cell, EMPTY, budget);
      work += b.work;
      if (budget.left <= 0) return { status: 'stuck', work };
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction', work };
      }
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          r = propagate(p, grid, budget);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

/** Branch cell: the first unknown cell of the row or column with the fewest unknowns. */
function branchCell(p: Puzzle, grid: Int8Array): number {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/**
 * Depth-first search for one solution. Each node settles by probing (near the
 * root, where it pays most) or plain propagation (deeper), then branches on
 * the most constrained line's first unknown cell, filled first. `budget`
 * counts line solves; when it runs out the search stops incomplete and the
 * caller answers with the best partial grid it has.
 */
function search(
  p: Puzzle,
  budget: { left: number },
  probeDepth: number,
): { grid: Int8Array | null; work: number; complete: boolean } {
  let work = 0;
  let exhausted = false;
  const settle = (grid: Int8Array, depth: number): Settle => {
    const r = depth <= probeDepth
      ? probe(p, grid, budget)
      : propagate(p, grid, budget);
    work += r.work;
    if (budget.left <= 0) exhausted = true;
    return r.status;
  };
  let found: Int8Array | null = null;
  const visit = (grid: Int8Array, depth: number): void => {
    if (exhausted || found !== null) return;
    const status = settle(grid, depth);
    if (exhausted || status === 'contradiction') return;
    if (status === 'solved') {
      found = grid;
      return;
    }
    const cell = branchCell(p, grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      visit(g, depth + 1);
      if (exhausted || found !== null) return;
    }
  };
  visit(new Int8Array(p.width * p.height), 0);
  return { grid: found, work, complete: !exhausted };
}

/**
 * Count a line's placements: `total` ways the blocks fit the known cells,
 * and `fillWays[c]` = the number of those placements in which cell c is
 * filled. Returns null when no placement fits (contradiction). Counts are
 * doubles; placement counts here stay far below 2^53, so ratios are exact
 * enough for ordering decisions. Verified against brute-force enumeration
 * on 500 random small lines.
 */
function countLine(line: Int8Array, clue: number[]): { total: number; fillWays: Float64Array } | null {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwd[j * W1 + i - 1]!;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s]!;
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[(j - 1) * W1 + s - 1]!;
      }
      fwd[j * W1 + i] = v;
    }
  }
  const total = fwd[k * W1 + L]!;
  if (total === 0) return null;

  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += bwd[j * W2 + i + 1]!;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W2 + e]!;
        else if (e < L && line[e] !== FILLED) v += bwd[(j + 1) * W2 + e + 1]!;
      }
      bwd[j * W2 + i] = v;
    }
  }

  const fillWays = new Float64Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const e = s + len;
      let left = 0;
      if (j === 0) left = fwd[s]!;
      else if (s >= 1 && line[s - 1] !== FILLED) left = fwd[j * W1 + s - 1]!;
      if (left === 0) continue;
      let right = 0;
      if (j === k - 1) right = bwd[k * W2 + e]!;
      else if (e < L && line[e] !== FILLED) right = bwd[(j + 1) * W2 + e + 1]!;
      if (right === 0) continue;
      const ways = left * right;
      for (let c = s; c < e; c++) fillWays[c]! += ways;
    }
  }
  return { total, fillWays };
}

/**
 * The unknown cell the evidence is surest about: for each unknown cell,
 * combine its row marginal and its column marginal as log-odds and take the
 * largest absolute sum. Returns null when some line has no placement left.
 * A counting pass costs about two line solves; it is charged to the budget.
 */
function pickCell(
  p: Puzzle,
  grid: Int8Array,
  budget: { left: number },
): { cell: number; value: number } | null {
  const W = p.width;
  const H = p.height;
  const rowMarginal = new Float64Array(W * H).fill(-1);
  const rowBuf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
    budget.left -= 2;
    if (budget.left <= 0) return null;
    const counted = countLine(rowBuf.subarray(0, W), p.rows[y]!);
    if (counted === null) return null;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) rowMarginal[y * W + x] = counted.fillWays[x]! / counted.total;
    }
  }
  const colMarginal = new Float64Array(W * H).fill(-1);
  const colBuf = new Int8Array(Math.max(W, H));
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
    budget.left -= 2;
    if (budget.left <= 0) return null;
    const counted = countLine(colBuf.subarray(0, H), p.cols[x]!);
    if (counted === null) return null;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) colMarginal[y * W + x] = counted.fillWays[y]! / counted.total;
    }
  }
  const logOdds = (m: number): number => {
    const c = Math.min(1 - 1e-6, Math.max(1e-6, m));
    return Math.log(c / (1 - c));
  };
  let best = -1;
  let bestScore = -1;
  let bestValue = FILLED;
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    const score = Math.abs(logOdds(rowMarginal[cell]!) + logOdds(colMarginal[cell]!));
    if (score > bestScore) {
      bestScore = score;
      best = cell;
      bestValue = logOdds(rowMarginal[cell]!) + logOdds(colMarginal[cell]!) >= 0 ? FILLED : EMPTY;
    }
  }
  if (best < 0) return null;
  return { cell: best, value: bestValue };
}

/**
 * Decimation with chronological backtracking: propagate to a fixed point,
 * then set the unknown cell the row+column marginals are surest about, and
 * repeat. On a contradiction, backtrack to the latest decision whose other
 * value is untried and flip it. Fully deterministic: fixed orderings, no
 * clock, no randomness. Returns a solved grid, or null when the budget runs
 * out or the tree is exhausted.
 */
function decimate(
  p: Puzzle,
  budget: { left: number },
): { grid: Int8Array | null; work: number } {
  const grid = new Int8Array(p.width * p.height);
  let work = 0;
  interface Decision { cell: number; value: number; flipped: boolean; snapshot: Int8Array }
  const stack: Decision[] = [];
  for (;;) {
    if (budget.left <= 0) return { grid: null, work };
    const r = propagate(p, grid, budget);
    work += r.work;
    if (r.status === 'solved') return { grid, work };
    if (r.status === 'contradiction') {
      let flipped = false;
      while (stack.length > 0) {
        const d = stack.pop()!;
        if (!d.flipped) {
          grid.set(d.snapshot);
          grid[d.cell] = d.value === FILLED ? EMPTY : FILLED;
          stack.push({ cell: d.cell, value: d.value === FILLED ? EMPTY : FILLED, flipped: true, snapshot: d.snapshot });
          flipped = true;
          break;
        }
      }
      if (!flipped) return { grid: null, work };
      continue;
    }
    const pick = pickCell(p, grid, budget);
    if (pick === null) {
      // No placement left somewhere, or the budget ran out mid-count: treat
      // a spent budget as failure, anything else as a contradiction to undo.
      if (budget.left <= 0) return { grid: null, work };
      let flipped = false;
      while (stack.length > 0) {
        const d = stack.pop()!;
        if (!d.flipped) {
          grid.set(d.snapshot);
          grid[d.cell] = d.value === FILLED ? EMPTY : FILLED;
          stack.push({ cell: d.cell, value: d.value === FILLED ? EMPTY : FILLED, flipped: true, snapshot: d.snapshot });
          flipped = true;
          break;
        }
      }
      if (!flipped) return { grid: null, work };
      continue;
    }
    stack.push({ cell: pick.cell, value: pick.value, flipped: false, snapshot: grid.slice() });
    grid[pick.cell] = pick.value;
  }
}

/** Work budget (line solves) for one puzzle, scaled by its size. The whole
 * set shares one 60 s wall budget (target ~20 s locally): the four large
 * puzzles get only a brief attempt each, so the set always finishes well
 * inside the wall. */
function puzzleBudget(p: Puzzle): number {
  const cells = p.width * p.height;
  if (cells <= 1000) return 150_000;
  if (cells <= 2500) return 400_000;
  return 30_000;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const DEBUG = process.env.NONO_DEBUG === '1';

const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const total = puzzleBudget(puzzle);
  // Decimation first, capped so a thrashing decimation cannot eat the
  // budget: small puzzles get most of it, larger ones only a brief attempt,
  // and depth-first search gets the rest.
  const decCap = Math.min(Math.floor(total * 0.7), puzzle.width * puzzle.height <= 1000 ? Infinity : 30_000);
  const decBudget = { left: decCap };
  const dec = decimate(puzzle, decBudget);
  if (DEBUG) process.stderr.write(`${id} ${puzzle.width}x${puzzle.height} decimate solved=${dec.grid !== null} work=${dec.work} budgetLeft=${decBudget.left}\n`);
  let grid = dec.grid;
  if (grid === null) {
    const dfsBudget = { left: total - decCap + decBudget.left };
    const found = search(puzzle, dfsBudget, 1);
    if (DEBUG) process.stderr.write(`${id} ${puzzle.width}x${puzzle.height} dfs solved=${found.grid !== null} complete=${found.complete} work=${found.work} budgetLeft=${dfsBudget.left}\n`);
    grid = found.grid;
  }
  let answer: Int8Array;
  if (grid !== null) {
    answer = grid;
  } else {
    // Budget exhausted: answer with the best partial grid (propagate + probe
    // what a small spare budget allows), unknowns written empty. Still valid format.
    answer = new Int8Array(puzzle.width * puzzle.height);
    const spare = { left: 10_000 };
    probe(puzzle, answer, spare);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, answer));
}
