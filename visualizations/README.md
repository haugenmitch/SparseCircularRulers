# Visualizations

Figures of what minimal circular rulers look like and how they relate across lengths, drawn from a results file written by the search.

## Running

```bash
pip install -r visualizations/requirements.txt          # numpy, matplotlib
python visualizations/generate_plots.py results.json --outdir visualizations/plots
python visualizations/compare_timing.py old.json new.json --out visualizations/plots/timing_comparison.png
python visualizations/version_speed.py                  # the README's speed-by-version chart
```

| `generate_plots.py` option | Effect |
| --- | --- |
| `--outdir DIR` | Where figures are written (default `plots`). |
| `--only GROUP …` | Only some groups: `overview adjacency relations involvement boundaries redundancy orbits performance`. |
| `--focus L …` | Lengths that get detailed per-length figures (default `57 100`). |
| `--adjacency-lengths L …` | Lengths in `adjacency_by_length.png` (default: 12 spread out). |
| `--lineage-max L` | Largest length in `lineage_small.png` (default 27). |
| `--min-length`, `--max-length` | Which lengths to include. |
| `--include-incomplete` | Also include lengths whose search has not finished. |
| `--max-rulers N` | Sample at most N rulers per length for the arc-usage figures (default: all). |
| `--jobs N` | Worker processes (default: half the CPUs). |
| `--dpi N` | Resolution (default 150). |
| `--cache-dir DIR` | Where parsed results are cached, so later runs on the same file load quickly (`''` disables it). |

`compare_timing.py` takes any number of results files and writes one figure. `version_speed.py` reads `version_speed.csv`; to add a build, run it from length 1 for 10 minutes (`-a 1 -s run.json`, then Ctrl-C), add its per-length `total_clock_time`s to the CSV, and add the build to `BUILDS`.

The style is `~/repos/StyleGuide/mch.mplstyle` when present (or `$MCH_STYLE`), else the same values built in. Heatmaps, segment counts, and other ordered data use the StyleGuide's `mch` colormap.

## Terms

- **k**: the minimal number of segments at a length.
- **Slack**: k(k-1) − (L-1), arcs beyond the L-1 distances needed. **Spare pairs**: k(k-1)/2 − ⌊L/2⌋, the same in complementary arc pairs, each covering one class {d, L-d}.
- **Edits** from L-1 to L: **extend** grows one segment by 1 (same k); **split** turns a segment s into a, b with a + b = s + 1 (k + 1).
- A segment is **involved** in d ≤ L/2 if some arc measuring d contains it, **essential** if every one does.
- An arc **crosses** a boundary (mark) inside it. A boundary is **forced** for d if every arc measuring d crosses it.
- **Orbit**: the rulers obtained from one ruler by multiplying its marks by a unit u of L (gcd(u, L) = 1), rotating, and reflecting. A full orbit has φ(L)/2 rulers; a ruler with extra symmetry has a smaller one.

## Figures

### Overview (`overview`)

| Figure | Shows |
| --- | --- |
| `segments_vs_length.png` | Minimal k against the lower bound, with the lengths where k drops below the previous length's, and slack. |
| `solutions_vs_length.png` | Solutions per length on a log scale, joined along each run of lengths with the same k. |
| `solution_count_pairs.png` | The ratio of solution counts between neighbouring lengths, by parity. |
| `solutions_vs_slack.png` | Solution counts against spare pairs, per k. |
| `segment_value_range.png` | Range of each solution's largest segment, against L/k and L/2. |
| `segment_frequency_heatmap.png` | How often each segment value appears, per length (log colour). |
| `segment_structure.png` | Unit segments per solution, and solutions per distinct segment multiset. |
| `polar_rulers.png` | The first solution of each length as a ring, coloured by segment value relative to L/k. |

### Adjacency (`adjacency`)

| Figure | Shows |
| --- | --- |
| `adjacency_by_length.png` | How often segment values a and b are neighbours, for several lengths. |
| `adjacency_L{L}.png` | For each focus length: the neighbour matrix and P(neighbour \| segment). |

### Relations across lengths (`relations`)

| Figure | Shows |
| --- | --- |
| `relations_by_length.png` | Share of solutions with a one-edit parent at L-1 or child at L+1. |
| `solution_families.png` | Connected components of the one-edit graph across lengths. |
| `lineage_small.png` | Every solution up to `--lineage-max` and its one-edit links. |

### Arc usage (`involvement`, `boundaries`, `redundancy`)

| Figure | Shows |
| --- | --- |
| `segment_involvement_L{L}.png` | For each focus length: involved and essential distances per segment of one solution, and involvement against segment value for all solutions. |
| `segment_involvement_vs_length.png` | Involvement against segment value relative to L/k, grouped by k. |
| `boundary_crossings_L{L}.png` | For each focus length: the solution whose least-crossed boundary is forced for the fewest distances. |
| `boundary_crossings_vs_length.png` | Forced crossings at each solution's least-crossed boundary, against the bound L − k(k+1)/2. |
| `distance_redundancy.png` | Extra arc pairs measuring each distance. |

### Orbits (`orbits`)

These need a results file that lists orbits; the group is skipped for older files.

| Figure | Shows |
| --- | --- |
| `orbits_vs_length.png` | Rulers and orbits per length on a log scale, and the mean rulers per orbit against the full orbit size φ(L)/2. |
| `orbit_sizes.png` | Share of each length's orbits that have the full size, coloured by k, and the relative sizes of the smaller orbits. |

### Performance (`performance`)

| Figure | Shows |
| --- | --- |
| `search_performance.png` | Time per length, nodes visited against all compositions C(L-1, k-1), throughput, and hit rate. |
| `timing_comparison.png` | Time per length across results files, and the speed-up over the first (`compare_timing.py`). |

## Interactive pages

The pages in `tools/visualizers/` open straight from disk in a browser.

| Page | Shows |
| --- | --- |
| `index.html` | One ruler: dial, arc matrix, distance multiplicities, its multiplier orbit, and complete rulers one edit away. `index.html#1,3,2,7` opens a ruler. |
| `solution_graph.html` | The one-edit graph in 3D, from bundled rulers up to length 79 or a loaded results file, with links between the rulers of each multiplier orbit and, optionally, between rulers one moved mark apart. "collapse orbits" draws each orbit as one node. `#find=1,3,10,2,5` focuses a ruler; `[`/`]` and Shift+`[`/`]` step the length range, `R` spins. |

The bundle holds one ruler per orbit, and the page generates the rest. `tools/bundle_ruler_data.py <results_json> <max_length> tools/visualizers/solution_graph.html` rebuilds it from a results file that records orbits.

Smoke tests for both are in `tools/visualizers/tests/`: `npm install && npx playwright install chromium && npm test` (needs network for three.js).
