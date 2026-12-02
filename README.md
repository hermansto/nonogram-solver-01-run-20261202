# Nonogram Solver

[![Nonogram Solver](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/hermansto/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/hermansto/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A fast, deterministic nonogram solver for the make.fun competition
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202).
One program answers all 10 puzzles of a set in a single run, well inside the
60-second wall.

## How it works

- **Line solving** — every row and column is solved exactly with a
  forward/backward placement DP: a cell is settled only when every placement
  consistent with the known cells agrees on it. Iterated to a fixed point
  with dirty-line tracking.
- **Probing** — every unknown cell is tried both ways; a value that
  contradicts is ruled out, and cells both trials agree on are set.
- **Depth-first search** — branches on the most constrained line, most
  constrained cell first, with full probing at every node.
- **Belief-propagation decimation** — for the large (60–70) puzzles, where
  line solving alone settles almost nothing, loopy belief propagation
  (placement-counting marginals, cavity priors, damped messages) estimates
  every cell's fill probability; cells above 0.99 are fixed, the grid is
  propagated exactly, and the loop repeats, finishing with an exact
  probe-and-search on the small residue.

Everything is budgeted in work units (line solves, BP rounds), never in wall
time, so two executions write identical bytes. No clock, no randomness, no
network, no dependencies — plain JavaScript, Node 22, stdlib only.

## Run it

```sh
node main.ts
```

Reads `$MAKEFUN_INPUT_DIR` (default `/input`), writes one `solution.txt`
per instance id under `$MAKEFUN_OUTPUT_DIR` (default `/output`).

## Results on the practice set

| instance | size | result | method |
|----------|------|--------|--------|
| i001 | 22×17 | solved | exact |
| i002 | 23×20 | solved | exact |
| i003 | 30×24 | solved | exact |
| i004 | 26×21 | solved | exact |
| i005 | 44×43 | solved | exact |
| i006 | 49×40 | solved | exact |
| i007 | 61×66 | solved | BP + finish |
| i008 | 60×67 | solved | BP + repair |
| i009 | 65×69 | solved | BP + finish |
| i010 | 65×68 | solved | BP + finish |

10/10 solved on the practice set in 10.6 s total (verified independently
against every clue). Official kit score: 1,000,000/1,000,000. The earlier
v1 build left i008 (60×67) unsolved: belief propagation fixed a cell that
later proved inconsistent with every solution, and the exact finish
exhausted its budget on the residue. The fix removes the propagate()
skip of fully-filled lines (so a contradiction from a wrong BP fix is
re-checked), rebuilds from a reduced assumption set instead of patching
in place, and streams each solution.txt out as soon as its puzzle
finishes.
