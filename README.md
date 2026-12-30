# Beat the Slime Mould — Railway Network Entry

Deterministic single-recipe solver (`entry.py`) for TaskMarket bounty `TSK-SKT97R2S`.

## Method (v4)
1. Builds a 2-edge-connected peak core via multi-start 2-opt + Or-opt TSP (`cut_off_share == 0.0`), adds greedy pure detour-lowering chords with intersection node-splitting (keeping the core straight rather than bending edges so population spurs never trigger extra detour chords), reverse-deletes redundant non-bridge edges via iterative Tarjan while keeping `mean_detour <= 1.345`, and applies Weiszfeld/Fermat relaxation on degree-3+ non-peak hubs.
2. Adds zero-peak tangent-sweep coverage spurs rooted on closest points along existing segments (testing direct pullback, multi-radius angular offsets, and exact midpoints between pairs of dense nearby uncovered cells to cover two rows per segment) until `people_near >= 0.7656` (`R_COV = 0.998`), then runs two passes of continuous capsule-intersection spur-tip shrinkage (radial pullback + ±14° rotation) paired with longest-first redundant leaf-spur pruning.

## Practice Score (unchanged official `score.py`, 5/5 cities beaten)
- Score: **67.3** (down from 69.6 v1 / 69.2 v3; slime mould baseline: **129.5**)
- Berlin: `44.4` (`410 / 922 km`, near `0.766`, detour `1.334`, cutoff `0.000`, `16s`)
- Madrid: `59.0` (`419 / 710 km`, near `0.766`, detour `1.340`, cutoff `0.000`, `11s`)
- Seoul: `53.1` (`584 / 1101 km`, near `0.766`, detour `1.340`, cutoff `0.000`, `26s`)
- Vienna: `67.8` (`413 / 609 km`, near `0.766`, detour `1.333`, cutoff `0.000`, `7s`)
- Warsaw: `112.3` (`473 / 421 km`, near `0.766`, detour `1.323`, cutoff `0.000`, `12s`)

License: MIT
