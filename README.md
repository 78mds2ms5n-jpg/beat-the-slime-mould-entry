# Beat the Slime Mould — Railway Network Entry

Deterministic single-recipe solver (`entry.py`) for TaskMarket bounty `TSK-SKT97R2S`.

## Method
1. Builds a 2-edge-connected peak core via multi-start 2-opt + Or-opt TSP (`cut_off_share == 0.0`), bends long edges slightly toward dense neighborhoods, adds greedy detour-lowering and population-covering chords with free intersection node-splitting, runs iterative-Tarjan reverse-delete pruning while keeping `mean_detour <= 1.36`, and applies Weiszfeld/Fermat relaxation on degree-3+ non-peak hubs.
2. Adds zero-peak coverage spurs rooted on closest points along existing segments (testing direct pullback plus 8 shifted cluster offsets to sweep multiple 1 km grid cells per segment) until `people_near >= 0.765` (`R_COV = 0.98`), then reverse-prunes any redundant leaf spurs.

## Practice Score (unchanged official `score.py`, 5/5 cities beaten)
- Score: **69.6** (slime mould baseline: **129.5**)
- Berlin: `47.3` (`436 / 922 km`, near `0.765`, detour `1.340`, cutoff `0.000`, `8s`)
- Madrid: `60.6` (`431 / 710 km`, near `0.766`, detour `1.348`, cutoff `0.000`, `5s`)
- Seoul: `56.0` (`617 / 1101 km`, near `0.765`, detour `1.349`, cutoff `0.000`, `13s`)
- Vienna: `70.5` (`429 / 609 km`, near `0.767`, detour `1.351`, cutoff `0.000`, `4s`)
- Warsaw: `113.4` (`478 / 421 km`, near `0.766`, detour `1.340`, cutoff `0.000`, `5s`)

License: MIT
