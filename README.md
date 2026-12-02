# Nonogram solver

A solver for the make.fun `nonogram-solver-01-run-20261202` competition.
One program answers all 10 instances of a set in a single run.

## Run

```
node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`) for each instance.
Plain JavaScript, Node 22+, no dependencies, no network, no clock reads.

## Method

- **Exact line solving.** Each row/column is solved exactly with a
  prefix/suffix placement DP: a cell is filled iff some block can cover it
  in a placement consistent on both sides, empty iff the blocks can split
  around it. Lines are iterated to a fixpoint.
- **Probing.** Once per puzzle, every unknown cell is tried both ways with
  propagation; a value that contradicts is ruled out, and cells forced by
  both trials are fixed.
- **Search.** Depth-first search with an explicit stack (recursion depth
  would overflow). It branches on whole clue-blocks — placing a block at
  one of its feasible starts — picking the block with the fewest starts on
  the most-constrained line, with fallbacks to a single-start block and to
  a single cell. A seeded propagation follows each placement, and a full
  verification pass runs before any grid is accepted as solved. The DFS
  also arbitrates BP partial grids: it solves a clean small remainder in a
  few nodes and proves a poisoned one unsatisfiable, usually quickly.
- **Belief-propagation decimation.** After line solving, a message-passing
  loopy BP (log-odds, message subtraction so a factor's message excludes
  the cell's own incoming message) estimates per-cell fill probabilities
  via a weighted placement-counting DP (`countMarginals`, forward-backward).
  The most-biased cells are fixed in batches, propagated, and the beliefs
  recomputed; a small backtracking stack flips single cells on
  contradiction. Messages are warm-started across steps (reset after a
  backtrack restore) so small batches stay affordable.
- **Diverse restarts.** If the DFS proves a BP partial grid unsatisfiable
  (a wrong BP fix poisoned it) or runs out of nodes on a remainder too big
  to search, BP is retried with different configurations: thresholds and
  batch sizes, seeded rank/init noise and damping variations that steer BP
  into a different basin. The DFS is skipped on remainders over 500 cells
  (it cannot search those) so the budget goes to more BP restarts instead.
- **Conflict-core repair (CDCL-lite).** When the DFS proves a BP partial
  unsatisfiable, the repair traces the contradiction back through
  propagation reasons (each cell records which line decided it and how:
  phase-1 entailed, fixed directly by a BP batch, or derived by later
  propagation) to the BP batch fixes the contradiction transitively
  depends on, unfixes exactly those, re-propagates, and lets the DFS
  arbitrate again. This fixed a case the old line-based repair could not
  (a 48x45 puzzle whose BP partial had 55 wrong fixes). It fails when the
  core is huge (~1200 cells), because unfixing that much leaves a
  remainder the DFS cannot arbitrate.
- **CDCL/SAT fallback.** On the puzzles where BP stalls or poisons the
  partial, a genuine CDCL SAT search takes over: cell variables with
  exact line-DP propagation, 1-UIP nogood learning, two-watched-literal
  enforcement, VSIDS activity (seeded by BP marginals), and Luby
  restarts, all deterministic (counted-work budgets, no wall-clock
  reads). Crucially, the BP partial is used only as a value hint, never
  as forced assumptions — forcing its (mostly wrong, on stalled
  instances) fixes as decisions traps the search. The CDCL is capped
  at 400 conflicts so thrashing instances cannot burn the 60 s budget.
- **Deterministic restarts.** If an attempt hits its node limit, the search
  restarts with the block-start order shuffled by a fixed-seed PRNG and a
  doubled limit. All work is budgeted by counting line solves and search
  nodes, never by wall time, so two runs write byte-identical outputs.

## Practice results

On the kit practice set: 10 of 10 solved (1,000,000 / 1,000,000), in about
9 seconds locally, deterministic (two runs byte-identical). On fresh sets
drawn from the same generator (80 puzzles over 8 seeds): 75/80 solved
(93.75%), so the expected scored-set score is about 937,500. The remaining
failures are large random puzzles (60–70 a side, ~50% density) where BP
stalls with ~1000 unknowns and flat beliefs, and the CDCL search thrashes
(conflict cap hit, trail stuck shallow) instead of finding the solution.
