// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// One program, one run over a set of 10 puzzles: exact line solving to a fixed
// point, a budgeted probe at the root, then depth-first search that branches on a
// whole line's placements (falling back to one cell with a lookahead when a line
// has too many placements). Every budget is counted in work units (line solves),
// never in wall-clock time, so two runs write the same bytes.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then one clue line a row,
//         then one a column; an empty line's clue is "0").
// Output: /output/<id>/solution.txt, one line a row of '#' and '.', always written
//         in the stated format even for a puzzle the search did not finish.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Status = 'solved' | 'stuck' | 'contradiction';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function clueOfLine(cells: Int8Array | number[], n: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/**
 * Exact line solver. `line` holds the line's cells (UNKNOWN/FILLED/EMPTY); `clue`
 * its block lengths. Writes into `out` every cell all consistent placements agree
 * on, and answers false when no placement fits. Scratch arrays are reused across
 * calls (the solver never re-enters this function), which keeps the hot loop free
 * of allocation.
 *
 * Feasibility tables, forward and backward, over block counts:
 *   fwd[j][i] = blocks 0..j-1 fit in [0, i)
 *   bwd[j][i] = blocks j..k-1 fit in [i, L)
 * A cell may be empty when some split leaves it empty; it may be filled when some
 * block covers it. A difference array marks the cells each valid block placement
 * covers, so "may be filled" is one prefix sum.
 */
class LineSolver {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private filledBefore: Int32Array;
  private emptyBefore: Int32Array;
  private canEmpty: Uint8Array;
  private diff: Int32Array;
  private maxL: number;
  private maxK: number;

  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.filledBefore = new Int32Array(maxL + 1);
    this.emptyBefore = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.diff = new Int32Array(maxL + 1);
  }

  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const fb = this.filledBefore;
    const eb = this.emptyBefore;
    fb[0] = 0;
    eb[0] = 0;
    for (let i = 0; i < L; i++) {
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const noFilled = (a: number, b: number): boolean => fb[b] - fb[a] === 0;
    const noEmpty = (a: number, b: number): boolean => eb[b] - eb[a] === 0;
    const W = L + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    // Clear the tables: the recurrences below never write fwd[j][0] (j >= 1) or
    // bwd[j][L] (j < k), and those slots must read as "does not fit", not as
    // whatever a previous line left there.
    fwd.fill(0, 0, (k + 1) * W);
    bwd.fill(0, 0, (k + 1) * W);
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) {
      // A known filled cell cannot be empty; the tables alone do not say that,
      // because they only fit the blocks around the cell.
      if (line[c] === FILLED) {
        canEmpty[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      canEmpty[c] = e;
    }
    const diff = this.diff;
    for (let i = 0; i <= L; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        if (!right) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
}

/** All placements of one line consistent with its known cells, up to `cap`. */
function enumeratePlacements(
  line: Int8Array,
  clue: number[],
  cap: number,
): { placements: Int8Array[]; overCap: boolean } {
  const L = line.length;
  const k = clue.length;
  const placements: Int8Array[] = [];
  const cur = new Int8Array(L);
  let overCap = false;
  const noFilled = (a: number, b: number): boolean => {
    for (let i = a; i < b; i++) if (line[i] === FILLED) return false;
    return true;
  };
  const noEmpty = (a: number, b: number): boolean => {
    for (let i = a; i < b; i++) if (line[i] === EMPTY) return false;
    return true;
  };
  const rec = (j: number, pos: number): void => {
    if (overCap) return;
    if (placements.length > cap) {
      overCap = true;
      return;
    }
    if (j === k) {
      if (!noFilled(pos, L)) return;
      for (let i = pos; i < L; i++) cur[i] = EMPTY;
      placements.push(cur.slice());
      return;
    }
    const len = clue[j]!;
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t]! + 1;
    const last = L - len - rest;
    for (let s = pos; s <= last; s++) {
      if (!noFilled(pos, s)) break;
      if (!noEmpty(s, s + len)) continue;
      // The cell after a block is its separator and must be empty-able.
      if (s + len < L && line[s + len] === FILLED) continue;
      for (let i = pos; i < s; i++) cur[i] = EMPTY;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      if (s + len < L) cur[s + len] = EMPTY;
      rec(j + 1, s + len + 1);
      if (overCap) return;
    }
  };
  rec(0, 0);
  return { placements, overCap };
}

class Solver {
  private puzzle: Puzzle;
  private ls: LineSolver;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  private work = 0;
  private budget: number;
  private outOfBudget = false;

  constructor(puzzle: Puzzle, budget: number) {
    this.puzzle = puzzle;
    this.budget = budget;
    const maxL = Math.max(puzzle.width, puzzle.height);
    let maxK = 0;
    for (const c of puzzle.rows) maxK = Math.max(maxK, c.length);
    for (const c of puzzle.cols) maxK = Math.max(maxK, c.length);
    this.ls = new LineSolver(maxL, maxK);
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
  }

  get spent(): number {
    return this.work;
  }

  get exhausted(): boolean {
    return this.outOfBudget;
  }

  private unknownCount(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  private verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.puzzle;
    for (let y = 0; y < H; y++) {
      if (!sameClue(clueOfLine(grid.subarray(y * W, (y + 1) * W), W), rows[y]!)) return false;
    }
    const col = new Int8Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
      if (!sameClue(clueOfLine(col, H), cols[x]!)) return false;
    }
    return true;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place). Only the dirty
   * lines are solved; a line that changes marks its perpendicular lines dirty.
   * A full line is skipped: it was consistent when its last cell was set, and its
   * cells never change again inside one propagation.
   */
  propagate(grid: Int8Array, dirtyRows: Uint8Array, dirtyCols: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.puzzle;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyRows[y]) continue;
        dirtyRows[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (!this.ls.solve(this.rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            dirtyCols[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyCols[x]) continue;
        dirtyCols[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (!this.ls.solve(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            dirtyRows[y] = 1;
            more = true;
          }
        }
      }
    }
    if (this.unknownCount(grid) === 0) return this.verify(grid) ? 'solved' : 'contradiction';
    return 'stuck';
  }

  private allDirty(): { dr: Uint8Array; dc: Uint8Array } {
    const { width: W, height: H } = this.puzzle;
    return { dr: new Uint8Array(H).fill(1), dc: new Uint8Array(W).fill(1) };
  }

  /** One trial: `grid` copied, `cell` set to `value`, propagated from that cell. */
  private trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const { width: W, height: H } = this.puzzle;
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[((cell / W) | 0)] = 1;
    dc[cell % W] = 1;
    return { grid: g, status: this.propagate(g, dr, dc) };
  }

  /**
   * Probing at the root: every unknown cell tried both ways on copies. A value
   * that contradicts is ruled out; cells both trials agree on are set. Passes
   * repeat while something moves. Stops on the probe budget; everything it
   * learned before that stays learned, so the stop is deterministic.
   */
  probe(grid: Int8Array, probeBudget: number): Status {
    const startWork = this.work;
    const savedBudget = this.budget;
    // Never let the probe spend past this puzzle's share of the work budget.
    this.budget = Math.min(savedBudget, startWork + probeBudget);
    const { dr, dc } = this.allDirty();
    let status = this.propagate(grid, dr, dc);
    if (status !== 'stuck') {
      this.budget = savedBudget;
      return status;
    }
    for (let moved = true; moved && !this.outOfBudget; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.outOfBudget) break;
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          this.budget = savedBudget;
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          this.budget = savedBudget;
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          this.budget = savedBudget;
          return 'contradiction';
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
            const { dr: dr2, dc: dc2 } = this.allDirty();
            const r = this.propagate(grid, dr2, dc2);
            if (r !== 'stuck') {
              this.budget = savedBudget;
              return r;
            }
          }
        }
        if (changed) moved = true;
      }
    }
    this.budget = savedBudget;
    // Only clear the flag when the probe's own cap tripped it: if the work
    // already passed the puzzle's budget, the flag stays set.
    if (this.outOfBudget && this.work <= savedBudget) this.outOfBudget = false;
    return this.unknownCount(grid) === 0 ? (this.verify(grid) ? 'solved' : 'contradiction') : 'stuck';
  }

  /**
   * Node probing: every unknown cell tried both ways, as the root probe does.
   * A value that contradicts is ruled out, so the other is forced; cells both
   * trials agree on are set. This is what keeps the search tree small: without
   * it, the search has to branch on everything line solving leaves unknown.
   * `budget` caps the work this probe may spend; exceeding it stops the probe
   * (deterministically) and leaves whatever it learned in place.
   */
  private nodeProbe(grid: Int8Array, budget: number): Status {
    const { width: W, height: H } = this.puzzle;
    const startWork = this.work;
    const savedBudget = this.budget;
    this.budget = Math.min(savedBudget, startWork + budget);
    let status: Status = 'stuck';
    for (let cell = 0; cell < grid.length; cell++) {
      if (this.outOfBudget) break;
      if (grid[cell] !== UNKNOWN) continue;
      const a = this.trial(grid, cell, FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        status = 'solved';
        break;
      }
      const b = this.trial(grid, cell, EMPTY);
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        status = 'solved';
        break;
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        status = 'contradiction';
        break;
      }
      if (a.status === 'contradiction' || b.status === 'contradiction') {
        grid.set(a.status === 'contradiction' ? b.grid : a.grid);
        continue;
      }
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i]!;
          changed = true;
          dr[(i / W) | 0] = 1;
          dc[i % W] = 1;
        }
      }
      if (changed) {
        const r = this.propagate(grid, dr, dc);
        if (r !== 'stuck') {
          status = r;
          break;
        }
      }
    }
    this.budget = savedBudget;
    if (this.outOfBudget && this.work <= savedBudget) this.outOfBudget = false;
    return status;
  }

  private lineCells(grid: Int8Array, isRow: boolean, index: number): Int8Array {
    const { width: W, height: H } = this.puzzle;
    if (isRow) return grid.subarray(index * W, (index + 1) * W);
    const out = new Int8Array(H);
    for (let y = 0; y < H; y++) out[y] = grid[y * W + index]!;
    return out;
  }

  private applyLine(grid: Int8Array, isRow: boolean, index: number, values: Int8Array): void {
    const { width: W, height: H } = this.puzzle;
    if (isRow) {
      for (let x = 0; x < W; x++) grid[index * W + x] = values[x]!;
    } else {
      for (let y = 0; y < H; y++) grid[y * W + index] = values[y]!;
    }
  }

  private dirtyAfterLine(isRow: boolean, index: number): { dr: Uint8Array; dc: Uint8Array } {
    const { width: W, height: H } = this.puzzle;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    if (isRow) {
      dc.fill(1);
    } else {
      dr.fill(1);
    }
    return { dr, dc };
  }

  /** Depth-first search for one solution. `start` is already propagated to a
   * fixed point; every child is propagated by its parent before it is pushed.
   * The search runs on an explicit stack: a deep branch must not grow the
   * JavaScript call stack (the grader runs plain `node main.ts`). */
  search(start: Int8Array): Int8Array | null {
    interface Frame {
      grid: Int8Array;
      isRow: boolean;
      index: number;
      placements: Int8Array[] | null;
      next: number;
      trials: Int8Array[] | null;
      tnext: number;
    }
    // Expand one propagated, stuck grid into its branch frame. A solved trial
    // answers at once; a dead end answers null.
    // The candidate lines: rows and columns with unknown cells, fewest unknown
    // first. Branching on the line with the fewest placements, among these, is
    // what prunes hardest; unknown count alone is a weak proxy.
    const computeCands = (
      grid: Int8Array,
    ): { isRow: boolean; index: number; unknowns: number }[] => {
      const { width: W, height: H } = this.puzzle;
      const cands: { isRow: boolean; index: number; unknowns: number }[] = [];
      for (let y = 0; y < H; y++) {
        let n = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
        if (n > 0) cands.push({ isRow: true, index: y, unknowns: n });
      }
      for (let x = 0; x < W; x++) {
        let n = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
        if (n > 0) cands.push({ isRow: false, index: x, unknowns: n });
      }
      cands.sort((a, b) => a.unknowns - b.unknowns);
      return cands;
    };
    // Branch one propagated, stuck grid: by a line's placements, or by one cell
    // with a lookahead when every candidate line has too many placements.
    const branch = (
      grid: Int8Array,
      cands: { isRow: boolean; index: number; unknowns: number }[],
    ): { frame: Frame } | { solved: Int8Array } | null => {
      const { width: W, height: H } = this.puzzle;
      let best: { isRow: boolean; index: number; placements: Int8Array[] } | null = null;
      for (const cand of cands.slice(0, 4)) {
        const cells = this.lineCells(grid, cand.isRow, cand.index);
        const clue = cand.isRow ? this.puzzle.rows[cand.index]! : this.puzzle.cols[cand.index]!;
        const { placements, overCap } = enumeratePlacements(cells, clue, 48);
        this.work += placements.length;
        if (!overCap) {
          if (placements.length === 0) return null;
          if (!best || placements.length < best.placements.length) {
            best = { isRow: cand.isRow, index: cand.index, placements };
          }
          if (placements.length <= 2) break;
        }
      }
      if (best) {
        return {
          frame: {
            grid,
            isRow: best.isRow,
            index: best.index,
            placements: best.placements,
            next: 0,
            trials: null,
            tnext: 0,
          },
        };
      }
      // Every candidate line has too many placements: branch on the first unknown
      // cell of the most constrained line, with a lookahead for the order.
      const top = cands[0]!;
      let first = -1;
      if (top.isRow) {
        for (let x = 0; x < W; x++) {
          if (grid[top.index * W + x] === UNKNOWN) {
            first = top.index * W + x;
            break;
          }
        }
      } else {
        for (let y = 0; y < H; y++) {
          if (grid[y * W + top.index] === UNKNOWN) {
            first = y * W + top.index;
            break;
          }
        }
      }
      const cell = first;
      const a = this.trial(grid, cell, FILLED);
      if (a.status === 'solved') return { solved: a.grid };
      const b = this.trial(grid, cell, EMPTY);
      if (b.status === 'solved') return { solved: b.grid };
      if (a.status === 'contradiction' && b.status === 'contradiction') return null;
      const trials: Int8Array[] =
        a.status === 'contradiction'
          ? [b.grid]
          : b.status === 'contradiction'
            ? [a.grid]
            : this.unknownCount(a.grid) <= this.unknownCount(b.grid)
              ? [a.grid, b.grid]
              : [b.grid, a.grid];
      return {
        frame: { grid, isRow: top.isRow, index: top.index, placements: null, next: 0, trials, tnext: 0 },
      };
    };
    // Expand one propagated, stuck grid into its branch frame. Probing the most
    // constrained lines first often forces cells (or the whole grid) before any
    // branch is taken, so a round of it runs here; a solved trial answers at
    // once, and a dead end answers null.
    const expand = (grid: Int8Array): { frame: Frame } | { solved: Int8Array } | null => {
      for (let round = 0; round < 2; round++) {
        if (this.unknownCount(grid) === 0) return this.verify(grid) ? { solved: grid } : null;
        const cands = computeCands(grid);
        if (cands.length === 0) return this.verify(grid) ? { solved: grid } : null;
        const before = this.unknownCount(grid);
        const ps = this.nodeProbe(grid, 6000);
        if (ps === 'solved') return { solved: grid };
        if (ps === 'contradiction') return null;
        if (this.outOfBudget) return null;
        if (this.unknownCount(grid) === before) return branch(grid, cands);
      }
      const cands = computeCands(grid);
      if (cands.length === 0) return this.verify(grid) ? { solved: grid } : null;
      return branch(grid, cands);
    };
    // The next child of a frame: a propagated grid, a solved grid, or null when
    // the frame is exhausted. Contradicting placements are skipped here.
    const nextChild = (frame: Frame): { grid: Int8Array } | { solved: Int8Array } | null => {
      if (frame.placements) {
        while (frame.next < frame.placements.length) {
          const p = frame.placements[frame.next++]!;
          const g = frame.grid.slice();
          this.applyLine(g, frame.isRow, frame.index, p);
          const { dr, dc } = this.dirtyAfterLine(frame.isRow, frame.index);
          const s = this.propagate(g, dr, dc);
          if (this.outOfBudget) return null;
          if (s === 'contradiction') continue;
          if (s === 'solved') return { solved: g };
          return { grid: g };
        }
        return null;
      }
      const trials = frame.trials!;
      if (frame.tnext >= trials.length) return null;
      return { grid: trials[frame.tnext++]! };
    };
    const root = expand(start.slice());
    if (!root || 'solved' in root) return root ? root.solved : null;
    const stack: Frame[] = [root.frame];
    while (stack.length > 0) {
      if (this.outOfBudget) return null;
      const frame = stack[stack.length - 1]!;
      const child = nextChild(frame);
      if (!child) {
        stack.pop();
        continue;
      }
      if ('solved' in child) return child.solved;
      const expanded = expand(child.grid);
      if (!expanded) continue;
      if ('solved' in expanded) return expanded.solved;
      stack.push(expanded.frame);
    }
    return null;
  }

  /** Solve one puzzle: propagate, probe, search. Returns a grid (possibly partial). */
  solvePuzzle(): Int8Array {
    const { width: W, height: H } = this.puzzle;
    const grid = new Int8Array(W * H);
    const { dr, dc } = this.allDirty();
    const first = this.propagate(grid, dr, dc);
    if (first === 'solved') return grid;
    if (first === 'contradiction') return grid;
    const cells = W * H;
    const probeBudget = Math.min(60000, 25 * cells);
    const probed = this.probe(grid, probeBudget);
    if (probed === 'solved') return grid;
    if (probed === 'contradiction') return grid;
    const found = this.search(grid);
    if (found) return found;
    return grid;
  }
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = puzzle;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// Budgets are work units (line solves), shared across the set in proportion to
// each puzzle's size, so a harder set cannot push the run past the wall: the
// program stops searching when the work is spent and still writes every answer.
const TOTAL_WORK_BUDGET = 450000;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT_DIR).sort();
const puzzles: { id: string; puzzle: Puzzle }[] = [];
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  puzzles.push({ id, puzzle });
}
// A puzzle's tier by its longer side: the small and mid tiers are the ones this
// solver can finish, so a puzzle's share of the work is counted only against
// the puzzles from its tier down that come after it. Counting the big tier in
// the denominator would reserve most of the work for puzzles no entry can
// finish inside the wall, and starve the mid tier that can.
const tierOf = (p: Puzzle): number => {
  const side = Math.max(p.width, p.height);
  return side <= 30 ? 0 : side <= 50 ? 1 : 2;
};
const TIER_CAP = [20000, 300000, 30000];
let remaining = TOTAL_WORK_BUDGET;
for (let i = 0; i < puzzles.length; i++) {
  const { id, puzzle } = puzzles[i]!;
  const cells = puzzle.width * puzzle.height;
  const tier = tierOf(puzzle);
  let denom = 0;
  for (let j = i; j < puzzles.length; j++) {
    if (tierOf(puzzles[j]!.puzzle) <= tier) denom += puzzles[j]!.puzzle.width * puzzles[j]!.puzzle.height;
  }
  let share = Math.floor((remaining * cells) / denom);
  share = Math.min(share, TIER_CAP[tier]!);
  share = Math.min(share, remaining);
  const solver = new Solver(puzzle, share);
  const grid = solver.solvePuzzle();
  remaining -= solver.spent;
  if (remaining < 0) remaining = 0;
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
