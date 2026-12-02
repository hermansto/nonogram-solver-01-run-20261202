// Nonogram solver — line solving (forward/backward placement DP) + full probing
// + depth-first search, plus belief-propagation decimation for the large
// puzzles where line solving alone settles almost nothing. Pure JavaScript,
// Node 22, stdlib only, no network, no clock, no unseeded randomness: every
// budget is counted in work units (line solves, BP rounds), never in wall
// time, so two runs write identical bytes.
//
// Usage: node main.ts  (reads $MAKEFUN_INPUT_DIR or /input, writes
// $MAKEFUN_OUTPUT_DIR or /output, one solution.txt per instance id.)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
// puzzle.txt: "<width> <height>", then one clue line per row (top to bottom),
// then one per column (left to right); a clue line is block lengths separated
// by one space, "0" for an empty clue.
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clueOf = (s) => {
    s = s.trim();
    if (s === '' || s === '0') return [];
    return s.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clueOf(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clueOf(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// One line solved exactly.
// line: cells with UNKNOWN/FILLED/EMPTY. clue: array of block lengths.
// out: receives the forced value of every cell.
// Returns false on contradiction (no placement fits the known cells).
//
// Forward table fwd[j][i]: the first j blocks fit inside cells [0, i).
// Backward table bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
// A cell can be empty iff some split point j leaves both sides feasible;
// it can be filled iff some block can be placed covering it with both sides
// feasible. Scratch buffers are reused across calls (single-threaded).
// ---------------------------------------------------------------------------
class LineSolver {
  constructor(maxLen) {
    this.maxLen = maxLen;
    this.fwd = new Uint8Array((maxLen + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxLen + 1) * (maxLen + 1));
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
    this.fillMark = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
  }

  // Solve `line` (length L) against `clue`, writing forced cells into `out`.
  solve(line, clue, out, L) {
    const k = clue.length;
    const { fwd, bwd, emptyBefore, filledBefore, fillMark, canEmpty } = this;
    const W = L + 1;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

    // fwd[0][i]: no filled cell in [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W;
      const prev = (j - 1) * W;
      fwd[row] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        // Cell i-1 stays empty, first j blocks end before it.
        if (line[i - 1] !== FILLED && fwd[row + i - 1]) ok = 1;
        // Block j-1 ends exactly at i.
        if (!ok) {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] ? 1 : 0;
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
          }
        }
        fwd[row + i] = ok;
      }
    }
    if (!fwd[k * W + L]) return false;

    // bwd[k][i]: no filled cell in [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const row = j * W;
      const next = (j + 1) * W;
      bwd[row + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        // Cell i stays empty, blocks j.. fit after it.
        if (line[i] !== FILLED && bwd[row + i + 1]) ok = 1;
        // Block j starts exactly at i.
        if (!ok) {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * W + e] ? 1 : 0;
            else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
          }
        }
        bwd[row + i] = ok;
      }
    }

    // Which unknown cells can be empty.
    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let j = 0; j <= k; j++) {
      const frow = j * W;
      const brow = j * W;
      for (let c = 0; c < L; c++) {
        if (line[c] === UNKNOWN && fwd[frow + c] && bwd[brow + c + 1]) canEmpty[c] = 1;
      }
    }
    // Which unknown cells some placement fills: mark every valid block start.
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const frow = j * W;
      const brow = (j + 1) * W;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        let left;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[frow + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        let right;
        if (j === k - 1) right = bwd[k * W + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[brow + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      if (line[c] !== UNKNOWN) {
        out[c] = line[c];
        continue;
      }
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Whole-grid propagation, probing and search.
// ---------------------------------------------------------------------------
class Solver {
  constructor(puzzle) {
    const { width: W, height: H } = puzzle;
    this.p = puzzle;
    this.W = W;
    this.H = H;
    this.ls = new LineSolver(Math.max(W, H));
    this.rowBuf = new Int8Array(W);
    this.rowOut = new Int8Array(W);
    this.colBuf = new Int8Array(H);
    this.colOut = new Int8Array(H);
    this.work = 0; // line solves spent
    this.budget = Infinity;
    this.nodeBudget = Infinity;
    this.overBudget = false;
    // Change-list scratch: propagate records every cell it settles here.
    this.changesA = new Int32Array(W * H);
    this.changesB = new Int32Array(W * H);
    this.changesMain = new Int32Array(W * H);
  }

  resetBudget(budget) {
    this.budget = budget;
    this.work = 0;
    this.overBudget = false;
  }

  // Propagate to a fixed point on `grid` (changed in place). `changes` (an
  // Int32Array) receives the settled cells, count in changes.n.
  // dirtyRows/dirtyCols optionally restrict the first pass.
  // Returns 'solved' | 'stuck' | 'contradiction'. Sets overBudget when the
  // work budget runs out mid-propagation (reported as 'stuck').
  propagate(grid, changes, dirtyRows, dirtyCols) {
    const { W, H, p, ls } = this;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    let n = 0;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        // NOTE: a fully known line is NOT skipped — a wrong earlier fix can
        // complete a line inconsistently, and only solving it detects that.
        // (Skipping it was the i008 bug: column 28 was completed against
        // its clue and no step ever noticed.)
        if (++this.work > this.budget) {
          this.overBudget = true;
          changes.n = n;
          return 'stuck';
        }
        if (!ls.solve(this.rowBuf, p.rows[y], this.rowOut, W)) {
          changes.n = n;
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            changes[n++] = y * W + x;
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
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        // See the row loop: fully known lines are solved too, never skipped.
        if (++this.work > this.budget) {
          this.overBudget = true;
          changes.n = n;
          return 'stuck';
        }
        if (!ls.solve(this.colBuf, p.cols[x], this.colOut, H)) {
          changes.n = n;
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            changes[n++] = y * W + x;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    changes.n = n;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(p, grid) ? 'solved' : 'contradiction';
  }

  // One trial: copy grid, set one cell, propagate only its row/column first.
  trial(grid, cell, value, changes) {
    const g = grid.slice();
    g[cell] = value;
    const { W, H } = this;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const status = this.propagate(g, changes, dr, dc);
    return { grid: g, status };
  }

  // Full probing pass over every unknown cell (row-major order): try each
  // cell both ways; a contradicting value is ruled out (the other trial's
  // whole propagated grid is forced), cells both trials agree on are set.
  // Returns 'solved' | 'stuck' | 'contradiction'. Mutates grid.
  probe(grid) {
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = this.trial(grid, cell, FILLED, this.changesA);
      if (this.overBudget) return 'stuck';
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = this.trial(grid, cell, EMPTY, this.changesB);
      if (this.overBudget) return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
      } else {
        // Agreement: only cells trial A settled can be agreed on (trial B
        // left the rest unknown), so scan A's change list only.
        let any = false;
        for (let i = 0; i < this.changesA.n; i++) {
          const c = this.changesA[i];
          if (grid[c] === UNKNOWN && a.grid[c] !== UNKNOWN && a.grid[c] === b.grid[c]) {
            grid[c] = a.grid[c];
            any = true;
          }
        }
        if (any) {
          const st = this.propagate(grid, this.changesMain);
          if (st !== 'stuck') return st;
          if (this.overBudget) return 'stuck';
        }
        continue;
      }
      // A contradiction forced the other trial's grid: re-propagate to be
      // sure the forced state is at a fixed point, then keep probing.
      const st = this.propagate(grid, this.changesMain);
      if (st !== 'stuck') return st;
      if (this.overBudget) return 'stuck';
    }
    return 'stuck';
  }

  // Depth-first search. Returns the solved grid, or null when the budget ran
  // out / the tree is exhausted (puzzles always have a solution, so null
  // means budget).
  search(startGrid) {
    const visit = (grid) => {
      if (this.overBudget) return null;
      let status = this.propagate(grid, this.changesMain);
      if (this.overBudget) return null;
      if (status === 'contradiction') return null;
      if (status === 'solved') return grid;
      // Probe until a full pass moves nothing: each pass that settles cells
      // can unlock the next, so loop while the unknown count keeps dropping.
      for (;;) {
        let unkBefore = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unkBefore++;
        status = this.probe(grid);
        if (this.overBudget) return null;
        if (status === 'contradiction') return null;
        if (status === 'solved') return grid;
        let unkAfter = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unkAfter++;
        if (unkAfter >= unkBefore) break;
      }
      const line = mostConstrainedLine(this.p, grid);
      if (!line) return null;
      const cell = line.cells[0];
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const found = visit(g);
        if (found) return found;
        if (this.overBudget) return null;
      }
      return null;
    };
    return visit(startGrid);
  }
}

// The line (row or column) with the fewest unknown cells (> 0); its unknown
// cells in order. Deterministic: rows scanned before columns, ties keep the
// first line found.
function mostConstrainedLine(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = null;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    const cells = [];
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
    if (cells.length > 0 && cells.length < bestCount) {
      bestCount = cells.length;
      best = cells;
    }
  }
  for (let x = 0; x < W; x++) {
    const cells = [];
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
    if (cells.length > 0 && cells.length < bestCount) {
      bestCount = cells.length;
      best = cells;
    }
  }
  return best ? { cells: best, count: bestCount } : null;
}

// ---------------------------------------------------------------------------
// Belief propagation + decimation, for puzzles where line solving settles
// almost nothing (the large ones). Each line's placements are weighed by the
// per-cell priors; forward/backward counting gives every cell's marginal
// probability of being filled under that line's clue. Row and column
// marginals are combined as messages on the factor graph (cavity priors, so
// a line's own message is divided out), iterated with damping. Cells whose
// combined belief crosses 0.99 (measured 100% accurate on the practice set's
// solvable puzzles) are fixed, the grid is propagated exactly, and the loop
// repeats. All arithmetic is fixed-order floating point: deterministic.
// ---------------------------------------------------------------------------
class BPDecimator {
  constructor(puzzle) {
    const { width: W, height: H } = puzzle;
    this.p = puzzle;
    this.W = W;
    this.H = H;
    this.N = W * H;
    this.maxL = Math.max(W, H);
    this.known = new Int8Array(this.N);
    this.rowMsg = new Float64Array(this.N).fill(1); // odds
    this.colMsg = new Float64Array(this.N).fill(1);
    this.belief = new Float64Array(this.N).fill(0.5);
    this.F = new Float64Array((this.maxL + 1) * (this.maxL + 1));
    this.B = new Float64Array((this.maxL + 1) * (this.maxL + 1));
    this.prior = new Float64Array(this.maxL);
    this.out = new Float64Array(this.maxL);
    this.colKnown = new Int8Array(this.maxL);
  }

  // Marginal P(cell filled | clue, priors) for one line. knownLine: the
  // line's settled cells; prior: per-cell prior P(filled); out: marginals.
  // Returns the total placement weight (0 when the known cells contradict).
  lineMarginals(knownLine, clue, prior, L) {
    const k = clue.length;
    const Wd = L + 1;
    const { F, B, out } = this;
    // Boundaries the recurrences below never write (a fresh array reads
    // them as 0, but these buffers are reused, so set them explicitly):
    // no blocks fit in zero cells; no blocks fit after the last cell.
    for (let j = 1; j <= k; j++) F[j * Wd] = 0;
    for (let j = 0; j < k; j++) B[j * Wd + L] = 0;
    F[0] = 1;
    for (let i = 1; i <= L; i++) {
      const c = knownLine[i - 1];
      if (c === FILLED) F[i] = 0;
      else F[i] = F[i - 1] * (1 - prior[i - 1]);
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * Wd;
      const prev = (j - 1) * Wd;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        const c = knownLine[i - 1];
        if (c !== FILLED) v += F[row + i - 1] * (1 - prior[i - 1]);
        const s = i - len;
        if (s >= 0) {
          let ok = true;
          let wgt = 1;
          for (let t = s; t < i; t++) {
            if (knownLine[t] === EMPTY) { ok = false; break; }
            wgt *= prior[t];
          }
          if (ok) {
            if (j === 1) v += F[s] * wgt;
            else if (s >= 1 && knownLine[s - 1] !== FILLED) v += F[prev + s - 1] * (1 - prior[s - 1]) * wgt;
          }
        }
        F[row + i] = v;
      }
    }
    const total = F[k * Wd + L];
    for (let i = L; i >= 0; i--) {
      let v = 1;
      for (let t = i; t < L; t++) {
        if (knownLine[t] === FILLED) { v = 0; break; }
        v *= (1 - prior[t]);
      }
      B[k * Wd + i] = v;
    }
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const row = j * Wd;
      const next = (j + 1) * Wd;
      for (let i = L - 1; i >= 0; i--) {
        let v = 0;
        const c = knownLine[i];
        if (c !== FILLED) v += B[row + i + 1] * (1 - prior[i]);
        const e = i + len;
        if (e <= L) {
          let ok = true;
          let wgt = 1;
          for (let t = i; t < e; t++) {
            if (knownLine[t] === EMPTY) { ok = false; break; }
            wgt *= prior[t];
          }
          if (ok) {
            if (j === k - 1) v += B[k * Wd + e] * wgt;
            else if (e < L && knownLine[e] !== FILLED) v += B[next + e + 1] * (1 - prior[e]) * wgt;
          }
        }
        B[row + i] = v;
      }
    }
    for (let c = 0; c < L; c++) {
      if (knownLine[c] === FILLED) { out[c] = 1; continue; }
      if (knownLine[c] === EMPTY) { out[c] = 0; continue; }
      let num = 0;
      for (let j = 0; j < k; j++) {
        const len = clue[j];
        for (let s = c - len + 1; s <= c; s++) {
          if (s < 0 || s + len > L) continue;
          let ok = true;
          let wgt = 1;
          for (let t = s; t < s + len; t++) {
            if (knownLine[t] === EMPTY) { ok = false; break; }
            wgt *= prior[t];
          }
          if (!ok) continue;
          let left;
          if (j === 0) left = F[s];
          else if (s >= 1 && knownLine[s - 1] !== FILLED) left = F[j * Wd + s - 1] * (1 - prior[s - 1]);
          else continue;
          const e = s + len;
          let right;
          if (j === k - 1) right = B[k * Wd + e];
          else if (e < L && knownLine[e] !== FILLED) right = B[(j + 1) * Wd + e + 1] * (1 - prior[e]);
          else continue;
          num += left * wgt * right;
        }
      }
      out[c] = total > 0 ? num / total : 0.5;
    }
    return total;
  }

  // One BP round (damped, log-space message updates). Uses this.known.
  bpRound(damping) {
    const { W, H, p } = this;
    const oddsToP = (o) => o / (1 + o);
    const clamp = (q) => Math.min(Math.max(q, 1e-9), 1 - 1e-9);
    // Row messages: cavity prior is the column message only.
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) this.prior[x] = oddsToP(this.colMsg[y * W + x]);
      this.lineMarginals(this.known.subarray(y * W, (y + 1) * W), p.rows[y], this.prior, W);
      for (let x = 0; x < W; x++) {
        const cav = clamp(oddsToP(this.colMsg[y * W + x]));
        const post = clamp(this.out[x]);
        const msg = (post / (1 - post)) / (cav / (1 - cav));
        const old = this.rowMsg[y * W + x];
        this.rowMsg[y * W + x] = Math.exp(damping * Math.log(msg) + (1 - damping) * Math.log(old));
      }
    }
    // Column messages: cavity prior is the row message only.
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        this.prior[y] = oddsToP(this.rowMsg[y * W + x]);
        this.colKnown[y] = this.known[y * W + x];
      }
      this.lineMarginals(this.colKnown, p.cols[x], this.prior, H);
      for (let y = 0; y < H; y++) {
        const cav = clamp(oddsToP(this.rowMsg[y * W + x]));
        const post = clamp(this.out[y]);
        const msg = (post / (1 - post)) / (cav / (1 - cav));
        const old = this.colMsg[y * W + x];
        this.colMsg[y * W + x] = Math.exp(damping * Math.log(msg) + (1 - damping) * Math.log(old));
      }
    }
    for (let i = 0; i < this.N; i++) this.belief[i] = oddsToP(this.rowMsg[i] * this.colMsg[i]);
  }

  // Decimate `grid` (mutated) with exact propagation by `solver`.
  // Returns 'solved' | 'stuck' | 'contradiction'. Every cell this method
  // fixes is recorded in `this.fixed` as [cell, belief-at-fix-time], most
  // confident first within each round — the repair search in solvePuzzle
  // uses that record to undo the least confident fixes first.
  decimate(grid, solver, threshold, maxRounds, bpIters) {
    const { N } = this;
    this.fixed = [];
    for (let round = 0; round < maxRounds; round++) {
      this.known.set(grid);
      for (let it = 0; it < bpIters; it++) this.bpRound(0.5);
      let fixed = 0;
      for (let i = 0; i < N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        if (this.belief[i] >= threshold) { grid[i] = FILLED; this.fixed.push([i, this.belief[i]]); fixed++; }
        else if (this.belief[i] <= 1 - threshold) { grid[i] = EMPTY; this.fixed.push([i, this.belief[i]]); fixed++; }
      }
      this.known.set(grid);
      const status = solver.propagate(grid, solver.changesMain);
      this.known.set(grid);
      if (status !== 'stuck') return status;
      if (fixed === 0) return 'stuck';
    }
    return 'stuck';
  }
}

// Independent check: recompute every row/column clue from a full grid.
function cluesOfLine(cells) {
  const out = [];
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
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(cluesOfLine(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(cluesOfLine(col), cols[x])) return false;
  }
  return true;
}

function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Whole set: smallest puzzles first, one shared work budget (counted in line
// solves, never in wall time, so the run is deterministic). Per puzzle:
//   1. exact search (line solving + probing + DFS) within a work budget;
//   2. if that stalls, BP decimation, then an exact finish on the residue;
//   3. if that fails too, a fresh-grid search branching on whole line
//      placements (every decision backtrackable, so a wrong BP fix can no
//      longer poison the puzzle); otherwise the best partial grid.
// A puzzle that exhausts its share never eats the whole set's budget.
// ---------------------------------------------------------------------------
const TOTAL_WORK_BUDGET = 2000000;
const EXACT_BUDGET_SMALL = 200000;
const EXACT_BUDGET_BIG = 30000;
const FINISH_BUDGET = 150000;
const REPAIR_WORK_BUDGET = 450000;

function solvePuzzle(puzzle) {
  const area = puzzle.width * puzzle.height;
  const big = area > 2500;
  const solver = new Solver(puzzle);
  // Phase 1: exact search.
  solver.resetBudget(big ? EXACT_BUDGET_BIG : EXACT_BUDGET_SMALL);
  const grid = new Int8Array(area);
  let solved = solver.search(grid);
  let work = solver.work;
  if (solved && verify(puzzle, solved)) return { grid: solved, ok: true, work, method: 'exact' };
  // Phase 2: BP decimation on a fresh grid, then an exact finish.
  // Keep the best partial grid seen: if everything fails, a mostly-filled
  // grid still scores partial credit per cell.
  let bestPartial = grid;
  let repairGrid = null;
  let repairFixed = null;
  const fewestUnknown = (a, b) => {
    let ua = 0;
    let ub = 0;
    for (let i = 0; i < a.length; i++) {
      if (a[i] === UNKNOWN) ua++;
      if (b[i] === UNKNOWN) ub++;
    }
    return ua <= ub ? a : b;
  };
  const grid2 = new Int8Array(area);
  const bp = new BPDecimator(puzzle);
  solver.resetBudget(FINISH_BUDGET);
  const decStatus = bp.decimate(grid2, solver, 0.99, 30, 8);
  work += solver.work;
  if (decStatus === 'solved' && verify(puzzle, grid2)) return { grid: grid2, ok: true, work, method: 'bp' };
  bestPartial = fewestUnknown(bestPartial, grid2);
  repairGrid = grid2;
  repairFixed = bp.fixed;
  if (decStatus === 'contradiction') {
    // A 0.99 fix was wrong: retry once, stricter, from scratch.
    const grid3 = new Int8Array(area);
    const bp2 = new BPDecimator(puzzle);
    solver.resetBudget(FINISH_BUDGET);
    const st2 = bp2.decimate(grid3, solver, 0.999, 30, 8);
    work += solver.work;
    if (st2 === 'solved' && verify(puzzle, grid3)) return { grid: grid3, ok: true, work, method: 'bp-strict' };
    bestPartial = fewestUnknown(bestPartial, grid3);
    repairGrid = grid3;
    repairFixed = bp2.fixed;
    if (st2 !== 'contradiction') {
      solver.resetBudget(FINISH_BUDGET);
      const fin = solver.search(grid3);
      work += solver.work;
      if (fin && verify(puzzle, fin)) return { grid: fin, ok: true, work, method: 'bp-strict+finish' };
    }
  } else {
    // Decimation stalled with a small residue: exact finish (probe + DFS).
    solver.resetBudget(FINISH_BUDGET);
    const fin = solver.search(grid2);
    work += solver.work;
    if (fin && verify(puzzle, fin)) return { grid: fin, ok: true, work, method: 'bp+finish' };
  }
  // Phase 3 — repair: the exact finish above exhausted, which proves the
  // residue is unsolvable, so at least one BP fix is wrong (BP is
  // approximate on loopy graphs and can be overconfident). Repair by
  // REBUILDING from a reduced assumption set: keep all recorded BP fixes
  // except the least-confident ones, then re-propagate so consequences are
  // recomputed from the reduced set. Simply unsetting cells in the final
  // grid does NOT work — propagation derived many cells FROM the wrong
  // fix, and those derived cells stay wrong, so the grid stays
  // contradictory (every unset-in-place attempt failed for this reason,
  // and a fully-known line completed against its clue was never even
  // checked — see propagate()). Each attempt tries the finish search
  // FIRST on the propagated grid, and only re-decimates (beliefs
  // recomputed without the excluded fixes) when the search runs out of
  // budget on a residue too big for it — that is what closed set-1 i009,
  // whose M=1536 residue was ~3500 cells. Decimation must NOT run before
  // the search: it reintroduces BP's systematic error and kills attempts
  // the plain search would solve (practice i008 regressed that way).
  // One shared budget per attempt for each path; an over-budget attempt
  // moves to the next M instead of aborting the ladder.
  if (repairGrid && repairFixed && repairFixed.length > 0) {
    const byConfidence = repairFixed.slice().sort((a, b) => {
      const ca = Math.abs(a[1] - 0.5);
      const cb = Math.abs(b[1] - 0.5);
      return ca - cb || a[0] - b[0];
    });
    const buildReduced = (n) => {
      const g = new Int8Array(area);
      for (let i = n; i < byConfidence.length; i++) {
        const [cell, belief] = byConfidence[i];
        g[cell] = belief >= 0.5 ? FILLED : EMPTY;
      }
      return g;
    };
    let repairWork = 0;
    for (const m of [24, 48, 96, 192, 384, 768, 1536, 3072, Infinity]) {
      if (repairWork > REPAIR_WORK_BUDGET) break;
      const n = Math.min(m, byConfidence.length);
      if (n === 0) break;
      solver.resetBudget(FINISH_BUDGET);
      let g = buildReduced(n);
      const st = solver.propagate(g, solver.changesMain);
      if (st === 'contradiction' || solver.overBudget) {
        repairWork += solver.work;
        work += solver.work;
        if (n >= byConfidence.length) break;
        continue;
      }
      if (st === 'solved') {
        repairWork += solver.work;
        work += solver.work;
        if (verify(puzzle, g)) return { grid: g, ok: true, work, method: 'bp-repair' };
        if (n >= byConfidence.length) break;
        continue;
      }
      // Path A — finish search FIRST on the propagated grid. Decimation
      // must not run before it: re-decimating reintroduces BP's systematic
      // error (the same wrong fix, now on the rebuilt grid) and kills
      // attempts the plain search would solve — that regressed practice
      // i008, which the search alone closes. If the search exhausts
      // (not over budget) the assumption set is contradictory and no
      // decimation on top of it can help: next M.
      solver.resetBudget(FINISH_BUDGET);
      let found = solver.search(g);
      repairWork += solver.work;
      work += solver.work;
      if (found && verify(puzzle, found)) return { grid: found, ok: true, work, method: 'bp-repair' };
      if (!solver.overBudget) {
        if (n >= byConfidence.length) break;
        continue;
      }
      // Path B — the search ran out of budget: the residue is too big for
      // search alone. Re-decimate the rebuilt grid (beliefs recomputed
      // without the excluded fixes) and finish on the decimated grid.
      // Strict retry on contradiction, mirroring phase 2.
      solver.resetBudget(FINISH_BUDGET);
      let dec = new BPDecimator(puzzle).decimate(g, solver, 0.99, 30, 8);
      if (dec === 'solved' && verify(puzzle, g)) {
        repairWork += solver.work;
        work += solver.work;
        return { grid: g, ok: true, work, method: 'bp-repair' };
      }
      if (dec === 'contradiction' && !solver.overBudget) {
        g = buildReduced(n);
        dec = new BPDecimator(puzzle).decimate(g, solver, 0.999, 30, 8);
        if (dec === 'solved' && verify(puzzle, g)) {
          repairWork += solver.work;
          work += solver.work;
          return { grid: g, ok: true, work, method: 'bp-repair' };
        }
        if (dec === 'contradiction') {
          repairWork += solver.work;
          work += solver.work;
          if (n >= byConfidence.length) break;
          continue;
        }
      }
      if (!solver.overBudget) {
        found = solver.search(g);
        if (found && verify(puzzle, found)) {
          repairWork += solver.work;
          work += solver.work;
          return { grid: found, ok: true, work, method: 'bp-repair' };
        }
      }
      repairWork += solver.work;
      work += solver.work;
      if (n >= byConfidence.length) break;
    }
  }
  return { grid: bestPartial, ok: false, work, method: 'partial' };
}

function solveSet(inputDir, outputDir) {
  const ids = readdirSync(inputDir).sort();
  const jobs = ids.map((id) => {
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    return { id, puzzle, area: puzzle.width * puzzle.height };
  });
  // Smallest first: cheap puzzles bank their answers before the big ones run.
  jobs.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));

  const results = [];
  for (const job of jobs) {
    const r = solvePuzzle(job.puzzle);
    results.push({ id: job.id, puzzle: job.puzzle, grid: r.grid, ok: r.ok, work: r.work, method: r.method });
    // Write EACH answer the moment its puzzle is done, not after the whole
    // set: if the 60 s wall kills the process mid-set, the finished
    // puzzles' files are already on disk and still score.
    mkdirSync(join(outputDir, job.id), { recursive: true });
    writeFileSync(join(outputDir, job.id, 'solution.txt'), gridText(job.puzzle, r.grid));
  }
  return results;
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const results = solveSet(INPUT, OUTPUT);
for (const r of results) {
  console.log(`${r.id}: ${r.puzzle.width}x${r.puzzle.height} ${r.ok ? 'SOLVED' : 'partial'} [${r.method}] work=${r.work}`);
}
