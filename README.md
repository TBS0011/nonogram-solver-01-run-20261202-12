# Nonogram solver

A nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026"
bounty. One program, `main.ts`, answers a set of 10 puzzles in a single run.

## How it works

- **Exact line solving.** Each row and column is solved exactly with a
  forward/backward dynamic program over its block placements: every cell all
  consistent placements agree on is fixed, and a line with no consistent
  placement is a contradiction. The tables are reused across calls, so the hot
  loop allocates nothing.
- **Propagation to a fixed point.** Solved lines mark their perpendicular lines
  dirty; only dirty lines are re-solved, until nothing moves.
- **Probing.** At the root, and again at every search node, each unknown cell is
  tried both ways on a copy: a value that contradicts is ruled out, and cells
  both trials agree on are set. Probing is what keeps the search tree small on
  puzzles line solving alone cannot finish.
- **Backtracking search.** The search branches on the line with the fewest
  placements (among the lines with the fewest unknown cells), trying each
  placement in turn; when every candidate line has too many placements it
  branches on one cell, ordered by a two-trial lookahead. The search runs on an
  explicit stack, so a deep branch never grows the JavaScript call stack.

## Budgets and determinism

Every budget is counted in work units (line solves), never in wall-clock time,
so two runs write the same bytes. A puzzle's share of the work is proportional
to its size; when the work is spent the program still writes every answer in
the stated format (an unsolved puzzle's partial grid, unknowns empty), so the
entry always passes the format gate. No clock is read, no randomness is used.

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt`, one line a row of `#` and `.`. Node 22 or later,
no dependencies, no network.
