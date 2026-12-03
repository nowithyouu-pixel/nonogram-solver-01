// Nonogram solver: exact DP line solving to a fixed point, then deterministic
// depth-first search over single-cell guesses. No clock reads, no randomness:
// the search is budgeted by a deterministic node counter, so two runs of the
// same input produce byte-identical output.
//
// Grid cells: 0 = unknown, 1 = filled, 2 = empty.
// Input: /input/<id>/puzzle.txt — "W H", then H row clues, then W column
// clues; a clue of "0" means an empty line. Output: /output/<id>/solution.txt.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets (node = one propagate pass inside the search).
const NODES_PER_PUZZLE = 50000;
const NODES_TOTAL = 200000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

// ---------------------------------------------------------------------------
// Line solver.
//
// For one line of n cells with block lengths b[0..k-1], compute which cells
// are forced filled / forced empty in every placement consistent with the
// known cells, or report the line impossible.
//
// F[j][i]: the first j blocks can be placed inside cells [0..i).
// B[j][i]: blocks j..k-1 can be placed inside cells [i..n).
// A block starting at s needs the cell before it (s-1, if any) empty and the
// cell after it (s+b, if any) empty; those separators are checked explicitly,
// so F/B never have to promise anything about a boundary cell.
// ---------------------------------------------------------------------------

class LineSolver {
  // Scratch buffers, sized for the largest line seen.
  private cells = new Int8Array(0);
  private pref = new Int32Array(0);
  private F = new Uint8Array(0);
  private B = new Uint8Array(0);
  private canFill = new Uint8Array(0);
  private canEmpty = new Uint8Array(0);
  private starts = new Uint8Array(0); // valid start positions for one block
  private diff = new Int32Array(0);

  // Solve `line` (length n, values UNKNOWN/FILLED/EMPTY) against `blocks`.
  // Writes forced values into `out` (same length): FILLED / EMPTY / UNKNOWN
  // for cells that are forced / not forced. Returns false if no placement
  // is consistent with the known cells.
  solve(line: Int8Array, blocks: number[], out: Int8Array): boolean {
    const n = line.length;
    const k = blocks.length;
    const W = n + 1; // stride of F/B tables
    if (this.cells.length < n) {
      this.cells = new Int8Array(n);
      this.pref = new Int32Array(n + 1);
      this.canFill = new Uint8Array(n);
      this.canEmpty = new Uint8Array(n);
      this.starts = new Uint8Array(n + 1);
      this.diff = new Int32Array(n + 1);
    }
    const need = (k + 1) * W;
    if (this.F.length < need) {
      this.F = new Uint8Array(need);
      this.B = new Uint8Array(need);
    }
    const F = this.F;
    const B = this.B;
    // Prefix sums: pref[i] = # of cells in [0..i) that may be filled.
    this.pref[0] = 0;
    for (let i = 0; i < n; i++) this.pref[i + 1] = this.pref[i] + (line[i] !== EMPTY ? 1 : 0);
    const pref = this.pref;
    const rangeOk = (s: number, len: number): boolean => pref[s + len]! - pref[s]! === len;

    // Forward table.
    F.fill(0, 0, need);
    F[0] = 1;
    for (let i = 1; i <= n; i++) F[i] = F[i - 1]! && line[i - 1] !== FILLED ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = blocks[j - 1]!;
      const row = j * W;
      const prev = (j - 1) * W;
      for (let i = 0; i <= n; i++) {
        let v = 0;
        if (i > 0 && line[i - 1] !== FILLED && F[row + i - 1]) v = 1;
        else if (i >= b) {
          const s = i - b;
          const sepOk = s === 0 ? true : line[s - 1] !== FILLED;
          const baseOk = s === 0 ? j - 1 === 0 : F[prev + s - 1] === 1;
          if (sepOk && baseOk && rangeOk(s, b)) v = 1;
        }
        F[row + i] = v;
      }
    }
    if (!F[k * W + n]) return false;

    // Backward table.
    B.fill(0, 0, need);
    B[k * W + n] = 1;
    for (let i = n - 1; i >= 0; i--) B[k * W + i] = B[k * W + i + 1]! && line[i] !== FILLED ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = blocks[j]!;
      const row = j * W;
      const next = (j + 1) * W;
      for (let i = n; i >= 0; i--) {
        let v = 0;
        if (i < n && line[i] !== FILLED && B[row + i + 1]) v = 1;
        else if (i + b <= n && rangeOk(i, b)) {
          const e = i + b;
          const sepOk = e === n ? true : line[e] !== FILLED;
          const restOk = e === n ? j + 1 === k : B[next + e + 1] === 1;
          if (sepOk && restOk) v = 1;
        }
        B[row + i] = v;
      }
    }

    // Which cells can be filled: a block j placed at s covers them.
    this.canFill.fill(0, 0, n);
    this.diff.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const b = blocks[j]!;
      const prev = j * W;
      const next = (j + 1) * W;
      this.starts.fill(0, 0, n + 1);
      for (let s = 0; s + b <= n; s++) {
        if (!rangeOk(s, b)) continue;
        const leftOk = s === 0 ? j === 0 : F[prev + s - 1] === 1 && line[s - 1] !== FILLED;
        if (!leftOk) continue;
        const e = s + b;
        const rightOk = e === n ? j + 1 === k : line[e] !== FILLED && B[next + e + 1] === 1;
        if (rightOk) this.starts[s] = 1;
      }
      // Mark covered ranges with a difference array.
      for (let s = 0; s + b <= n; s++) {
        if (!this.starts[s]) continue;
        this.diff[s]! += 1;
        this.diff[s + b]! -= 1;
      }
    }
    let run = 0;
    for (let i = 0; i < n; i++) {
      run += this.diff[i]!;
      this.canFill[i] = run > 0 ? 1 : 0;
    }

    // Which cells can be empty: j blocks before, the rest after.
    this.canEmpty.fill(0, 0, n);
    for (let p = 0; p < n; p++) {
      if (line[p] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (F[j * W + p] === 1 && B[j * W + p + 1] === 1) {
          this.canEmpty[p] = 1;
          break;
        }
      }
    }

    for (let i = 0; i < n; i++) {
      if (line[i] !== UNKNOWN) out[i] = line[i]!;
      else if (this.canFill[i] && !this.canEmpty[i]) out[i] = FILLED;
      else if (this.canEmpty[i] && !this.canFill[i]) out[i] = EMPTY;
      else out[i] = UNKNOWN;
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Whole-grid propagation + search.
// ---------------------------------------------------------------------------

class Solver {
  private ls = new LineSolver();
  private lineBuf: Int8Array;
  private lineOut: Int8Array;
  private nodes = 0;
  private nodeLimit: number;

  private p: Puzzle;

  constructor(p: Puzzle, nodeLimit: number) {
    this.p = p;
    const m = Math.max(p.width, p.height);
    this.lineBuf = new Int8Array(m);
    this.lineOut = new Int8Array(m);
    this.nodeLimit = nodeLimit;
  }

  // Cells this propagate call set, in order (reused buffer; read it
  // before the next propagate call).
  private changed: number[] = [];
  private changedLen = 0;

  // Propagate to a fixed point in place, starting from the given dirty
  // lines (line ids: rows 0..H-1, columns H..H+W-1). A caller that changed
  // one cell passes just that cell's row and column: the parent call already
  // reached a fixed point, so no other line can deduce anything new.
  // `unknownBefore` is the grid's unknown-cell count on entry; the return
  // carries the count after. Counts one node.
  propagate(
    grid: Int8Array,
    initialDirty: number[],
    unknownBefore: number,
  ): { status: 'solved' | 'stuck' | 'contradiction'; unknown: number } {
    this.nodes++;
    this.changedLen = 0;
    const { width: W, height: H, rows, cols } = this.p;
    const total = W + H;
    const dirty = new Uint8Array(total);
    const queue: number[] = [];
    for (const li of initialDirty) {
      if (!dirty[li]) {
        dirty[li] = 1;
        queue.push(li);
      }
    }
    let qh = 0;
    let unknown = unknownBefore;

    while (qh < queue.length) {
      const li = queue[qh++]!;
      dirty[li] = 0;
      const isRow = li < H;
      const idx = isRow ? li : li - H;
      const n = isRow ? W : H;
      const blocks = isRow ? rows[idx]! : cols[idx]!;
      // Gather the line and count its unknowns.
      let unk = 0;
      if (isRow) {
        const base = idx * W;
        for (let x = 0; x < W; x++) {
          const v = grid[base + x]!;
          this.lineBuf[x] = v;
          if (v === UNKNOWN) unk++;
        }
      } else {
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + idx]!;
          this.lineBuf[y] = v;
          if (v === UNKNOWN) unk++;
        }
      }
      if (unk === 0) {
        // Fully known line: verify its clues directly, no DP needed.
        if (!this.lineMatches(this.lineBuf.subarray(0, n), blocks)) {
          return { status: 'contradiction', unknown };
        }
        continue;
      }
      const ok = this.ls.solve(this.lineBuf.subarray(0, n), blocks, this.lineOut);
      if (!ok) return { status: 'contradiction', unknown };
      if (isRow) {
        const base = idx * W;
        for (let x = 0; x < W; x++) {
          const v = this.lineOut[x]!;
          if (v !== UNKNOWN && grid[base + x] === UNKNOWN) {
            grid[base + x] = v;
            this.changed[this.changedLen++] = base + x;
            unknown--;
            const ci = H + x;
            if (!dirty[ci]) {
              dirty[ci] = 1;
              queue.push(ci);
            }
          }
        }
      } else {
        for (let y = 0; y < H; y++) {
          const v = this.lineOut[y]!;
          if (v !== UNKNOWN && grid[y * W + idx] === UNKNOWN) {
            grid[y * W + idx] = v;
            this.changed[this.changedLen++] = y * W + idx;
            unknown--;
            if (!dirty[y]) {
              dirty[y] = 1;
              queue.push(y);
            }
          }
        }
      }
    }
    return { status: unknown === 0 ? 'solved' : 'stuck', unknown };
  }

  // Direct clue check for a fully known line.
  private lineMatches(line: Int8Array, blocks: number[]): boolean {
    let bi = 0;
    let run = 0;
    for (let i = 0; i < line.length; i++) {
      if (line[i] === FILLED) run++;
      else if (run > 0) {
        if (bi >= blocks.length || blocks[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= blocks.length || blocks[bi] !== run) return false;
      bi++;
    }
    return bi === blocks.length;
  }

  // All dirty lines (for the root call).
  allLines(): number[] {
    const { width: W, height: H } = this.p;
    const out: number[] = [];
    for (let i = 0; i < W + H; i++) out.push(i);
    return out;
  }

  // Probing: line solving, then every unknown cell tried both ways.
  // - one value contradicts: the other value is forced, and the whole
  //   surviving trial grid is adopted (every cell it settled is forced);
  // - neither contradicts: every cell both trials agree on is forced;
  // - both contradict: this node is dead.
  // Repeats passes until a full pass moves nothing. Returns the status,
  // the grid's unknown-cell count after, and the most informative cell
  // seen (the one whose two trials settled the most between them) for
  // branching on when probing gets stuck.
  probe(
    grid: Int8Array,
    dirtyIn: number[],
    unknownIn: number,
  ): { status: 'solved' | 'stuck' | 'contradiction'; unknown: number; branch: number } {
    const { width: W, height: H } = this.p;
    const size = W * H;
    let dirty = dirtyIn;
    let unknown = unknownIn;
    let branch = -1;
    let branchScore = -1;
    for (;;) {
      const r = this.propagate(grid, dirty, unknown);
      unknown = r.unknown;
      if (r.status !== 'stuck') return { status: r.status, unknown, branch };
      if (this.nodes >= this.nodeLimit) return { status: 'stuck', unknown, branch };
      let moved = false;
      for (let cell = 0; cell < size; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.nodes >= this.nodeLimit) return { status: 'stuck', unknown, branch };
        const y = Math.floor(cell / W);
        const x = cell % W;
        const cellDirty = [y, H + x];
        const trialF = grid.slice();
        trialF[cell] = FILLED;
        const pF = this.propagate(trialF, cellDirty, unknown - 1);
        if (pF.status === 'solved') {
          grid.set(trialF);
          return { status: 'solved', unknown: 0, branch };
        }
        const changedF = this.changed.slice(0, this.changedLen);
        const trialE = grid.slice();
        trialE[cell] = EMPTY;
        const pE = this.propagate(trialE, cellDirty, unknown - 1);
        if (pE.status === 'solved') {
          grid.set(trialE);
          return { status: 'solved', unknown: 0, branch };
        }
        if (pF.status === 'contradiction' && pE.status === 'contradiction') {
          return { status: 'contradiction', unknown, branch };
        }
        // How much each trial settled: the more informative the cell,
        // the better a branch it makes if probing gets stuck here.
        const score = (unknown - 1 - pF.unknown) + (unknown - 1 - pE.unknown);
        if (score > branchScore) {
          branchScore = score;
          branch = cell;
        }
        if (pF.status === 'contradiction') {
          grid.set(trialE);
          unknown = pE.unknown;
          moved = true;
          dirty = [];
          continue;
        }
        if (pE.status === 'contradiction') {
          grid.set(trialF);
          unknown = pF.unknown;
          moved = true;
          dirty = [];
          continue;
        }
        // Both trials stuck: adopt the cells both agree on. Only cells
        // the filled trial settled can be agreements.
        let changed = false;
        const agreeDirty = new Set<number>();
        for (const i of changedF) {
          if (grid[i] === UNKNOWN && trialE[i] === trialF[i]) {
            grid[i] = trialF[i];
            changed = true;
            unknown--;
            agreeDirty.add(Math.floor(i / W));
            agreeDirty.add(H + (i % W));
          }
        }
        if (changed) {
          moved = true;
          const s = this.propagate(grid, [...agreeDirty], unknown);
          unknown = s.unknown;
          if (s.status !== 'stuck') return { status: s.status, unknown, branch };
        }
        if (this.nodes >= this.nodeLimit) return { status: 'stuck', unknown, branch };
      }
      if (!moved) return { status: 'stuck', unknown, branch };
      dirty = [];
    }
  }

  // Pick the unknown cell on the line with the fewest unknowns.
  pickCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    let bestLine = -1;
    let bestCount = Infinity;
    let bestIsRow = true;
    for (let y = 0; y < H; y++) {
      let c = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) c++;
      if (c > 0 && c < bestCount) {
        bestCount = c;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < W; x++) {
      let c = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) c++;
      if (c > 0 && c < bestCount) {
        bestCount = c;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestLine < 0) return -1;
    if (bestIsRow) {
      const base = bestLine * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) return base + x;
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + bestLine] === UNKNOWN) return y * W + bestLine;
    }
    return -1;
  }

  // Depth-first search with probing at every node. Returns a solved grid,
  // or null when the budget runs out or no solution exists under the
  // current guesses.
  search(grid: Int8Array, dirty: number[], unknown: number): Int8Array | null {
    if (this.nodes >= this.nodeLimit) return null;
    const g = grid.slice();
    const pr = this.probe(g, dirty, unknown);
    if (pr.status === 'contradiction') return null;
    if (pr.status === 'solved') return g;
    if (this.nodes >= this.nodeLimit) return null;
    // Branch on the most informative cell probing found; fall back to
    // the most constrained line's first unknown cell.
    const cell = pr.branch >= 0 && g[pr.branch] === UNKNOWN ? pr.branch : this.pickCell(g);
    if (cell < 0) return g;
    const { width: W, height: H } = this.p;
    const y = Math.floor(cell / W);
    const x = cell % W;
    // Filled first: planted density is above one half.
    for (const v of [FILLED, EMPTY]) {
      const next = g.slice();
      next[cell] = v;
      const solved = this.search(next, [y, H + x], pr.unknown - 1);
      if (solved) return solved;
      if (this.nodes >= this.nodeLimit) return null;
    }
    return null;
  }

  get nodeCount(): number {
    return this.nodes;
  }
}

function solvePuzzle(p: Puzzle, nodeLimit: number): { grid: Int8Array; nodes: number; solved: boolean } {
  const solver = new Solver(p, nodeLimit);
  const grid = new Int8Array(p.width * p.height);
  const solved = solver.search(grid, solver.allLines(), p.width * p.height);
  if (solved) return { grid: solved, nodes: solver.nodeCount, solved: true };
  // Budget exhausted (or, in principle, unsatisfiable — the generator
  // guarantees a solution exists): fall back to plain propagation so the
  // answer at least holds every cell the line solver settles.
  const fallback = new Solver(p, nodeLimit);
  const g2 = new Int8Array(p.width * p.height);
  fallback.propagate(g2, fallback.allLines(), p.width * p.height);
  return { grid: g2, nodes: solver.nodeCount, solved: false };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    const base = y * p.width;
    for (let x = 0; x < p.width; x++) row += grid[base + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  let remaining = NODES_TOTAL;
  for (const id of readdirSync(INPUT_DIR).sort()) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const limit = Math.max(1000, Math.min(NODES_PER_PUZZLE, remaining));
    const { grid, nodes } = solvePuzzle(puzzle, limit);
    remaining = Math.max(0, remaining - nodes);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();
