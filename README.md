# Sparse Circular Rulers

Finds every minimal complete circular sparse ruler for each length, on CPU threads or the GPU.

## Definitions

- **Circular ruler**: segments $s_1, \dots, s_k$ around a circle of length $L = \sum s_i$.
- **Complete**: every distance $1, \dots, L-1$ is the sum of some run of consecutive segments (wrapping around).
- **Minimal**: no complete ruler of length $L$ has fewer segments.

Rulers are saved in canonical form: the lexicographically smallest of their rotations and reflections.

## Usage

```bash
cargo run --release -- -t 16 -a 1 -z 100 -s results.json   # CPU, 16 threads, lengths 1-100
cargo run --release -- -g -a 1 -z 100 -s results.json       # GPU
cargo run --release -- -g -z 120 -r results.json            # resume and continue to 120
```

| Option | Meaning |
| --- | --- |
| `-a`, `-z` | First and last length (`-a 0`: first unsolved length). |
| `-t N` | CPU threads (default 1; with `-g`, every core, which split the search for the GPU). |
| `-g` | Search on the GPU (wgpu: Vulkan, Metal, or DirectX 12). |
| `-s`, `-l`, `-r` | Save to, load from, or both (resume). |
| `--json`, `-q` | Print the state as JSON at the end; no progress output. |

State is saved every 10 seconds and on Ctrl-C; a resumed run continues where it stopped. Lengths up to 255 and up to 32 segments are supported.

`.cargo/config.toml` builds with `-C target-cpu=native`, so binaries may not run on older CPUs.

## Speed by version

Version 0.12.0 solves lengths 1–100 in 1.5 min on the GPU and 6.7 min on the CPU; version 0.1.0 would take over a month.

![Search time from length 1 against length reached, per build](visualizations/version_speed.png)

Each build that changed the CPU or GPU search ran once from length 1 for 10 minutes, on an AMD Ryzen 7 9800X3D (16 threads) and a Radeon RX 9070 (Vulkan), with nothing else running. Times are the search time each build records per length, summed from length 1, so they leave out startup. From 0.9.0 the CPU runs use `-t 16`; GPU runs use `-g -t 16`. Builds named "+ …" are commits that changed the search without a version bump.

- **Length in 6 s, 1 min, 10 min**: the last length finished within that much search time.
- **1–85, 1–100**: search time to finish every length up to 85 or 100.
- **~ marks an estimate**, for lengths past the end of a 10-minute run. Each estimated length takes the next measured build's time for it times the ratio between the two builds over their last 8 shared lengths. Cutting finished runs short and predicting the cut lengths, this is typically within 10–25%, but off by up to 5× (usually too low) for builds just before multi-threading (0.8.1) and the bitset search (0.9.3), which changed how time grows with length. Read the estimates for builds before 0.10.2 as rough.
- **† marks numbers carried forward** from the last build that changed that search.

Every run's segment counts and canonical ruler counts match the v0.11.0 results, except that 0.8.0 and 0.8.1 save the lower bound as the segment count at lengths where the search had to go higher; their rulers are right. Builds before 0.8.0 crash on length 1, and the "+ iterative" build loops on lengths 2–3, so those runs start at length 2 and 4; these lengths take microseconds.

### CPU

| Build | Commit | Change | Length in 6 s | Length in 1 min | Length in 10 min | 1–85 | 1–100 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.1.0 | `01d5e42` | First full sweep with per-length timing | 51 | 55 | 65 | ~1.5 days | ~39 days |
| 0.1.0 + is_complete | `837cabe` | Faster completeness check | 48 | 54 | 65 | ~1.9 days | ~51 days |
| 0.1.0 + iterative | `04c5f15` | Iterative instead of recursive search | 47 | 54 | 65 | ~2.3 days | ~59 days |
| 0.8.0 | `dc54bc6` | Symmetry breaking | 51 | 56 | 65 | ~1.3 days | ~33 days |
| 0.8.1 | `9037ee8` | Efficiency improvements | 52 | 64 | 70 | ~7.4 h | ~8.1 days |
| 0.9.0 | `9dd198e` | Multi-threading | 52 | 65 | 79 | ~2.1 h | ~2.3 days |
| 0.9.1 | `4f5bcba` | (same as 0.9.0) | 52† | 65† | 79† | ~2.1 h† | ~2.3 days† |
| 0.9.2 | `bf2165e` | (same as 0.9.0) | 52† | 65† | 79† | ~2.1 h† | ~2.3 days† |
| 0.9.3 | `e3b44d0` | Keep only canonical rulers | 52 | 67 | 79 | ~1.6 h | ~1.7 days |
| 0.9.3 + GPU tuning | `b62e327` | (same as 0.9.3) | 52† | 67† | 79† | ~1.6 h† | ~1.7 days† |
| 0.10.2 | `cfa3370` | Bitset search with pruning on CPU and GPU | 68 | 81 | 93 | 2.2 min | ~50 min |
| 0.10.2 + GPU split | `a1c5842` | (same as 0.10.2) | 68† | 81† | 93† | 2.2 min† | ~50 min† |
| 0.11.0 | `03d6030` | Remaining efficiency improvements | 69 | 83 | 95 | 1.3 min | ~31 min |
| 0.11.0 + GPU arrays | `fa351d8` | (same as 0.11.0) | 69† | 83† | 95† | 1.3 min† | ~31 min† |
| 0.11.0 + subgroups | `3abf559` | (same as 0.11.0) | 69† | 83† | 95† | 1.3 min† | ~31 min† |
| 0.11.0 + multipliers | `b879270` | One ruler per multiplier orbit | 69 | 85 | 95 | 56.6 s | ~22 min |
| 0.11.0 + residues | `e8f15fe` | Faster splitting, residue lower bound | 79 | 86 | 95 | 51.5 s | ~22 min |
| 0.12.0 | `e2f55cc` | Look-ahead bound | 80 | 93 | 103 | 18.1 s | 6.7 min |

### GPU

| Build | Commit | Change | Length in 6 s | Length in 1 min | Length in 10 min | 1–85 | 1–100 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.9.1 | `4f5bcba` | GPU search | 65 | 79 | 84 | ~11 min | ~9 h |
| 0.9.2 | `bf2165e` | Larger GPU batches | 60 | 79 | 84 | 10.1 min | ~8.6 h |
| 0.9.3 | `e3b44d0` | Keep only canonical rulers | 59 | 79 | 84 | 10.1 min | ~8.5 h |
| 0.9.3 + GPU tuning | `b62e327` | GPU batch sizes per length | 65 | 80 | 89 | 4.3 min | ~3.6 h |
| 0.10.2 | `cfa3370` | Bitset search with pruning on CPU and GPU | 67 | 91 | 97 | 37.6 s | ~14 min |
| 0.10.2 + GPU split | `a1c5842` | Split the GPU tail into deeper prefixes | 67 | 89 | 99 | 39.6 s | 10.4 min |
| 0.11.0 | `03d6030` | Remaining efficiency improvements | 68 | 93 | 102 | 33.2 s | 7.5 min |
| 0.11.0 + GPU arrays | `fa351d8` | GPU arrays sized by segment count | 68 | 93 | 105 | 30.6 s | 5.9 min |
| 0.11.0 + subgroups | `3abf559` | GPU subgroup operations | 68 | 93 | 110 | 31.0 s | 4.8 min |
| 0.11.0 + multipliers | `b879270` | One ruler per multiplier orbit | 66 | 93 | 113 | 30.0 s | 3.8 min |
| 0.11.0 + residues | `e8f15fe` | Faster splitting, residue lower bound | 79 | 94 | 113 | 18.4 s | 3.6 min |
| 0.12.0 | `e2f55cc` | Look-ahead bound | 80 | 96 | 115 | 12.0 s | 1.5 min |

`python visualizations/version_speed.py` redraws the chart and prints these tables from [`visualizations/version_speed.csv`](visualizations/version_speed.csv), which holds every run's per-length times.

## Layout

| Path | Contents |
| --- | --- |
| `src/main.rs` | Command line and the loop over lengths. |
| `src/length.rs` | One length's search: prefixes, CPU and GPU scheduling, checkpoints. |
| `src/search.rs` | The backtracking search and its pruning rules. |
| `src/gpu.rs`, `src/shader.wgsl` | The GPU search. |
| `src/ruler.rs` | Canonical form, the segment-count lower bound, and generating rulers by multipliers. |
| `src/state.rs` | The save file. |
| `src/progress.rs` | Terminal progress display. |
| `visualizations/` | Figures from results files ([README](visualizations/README.md)). |
| `tools/` | Interactive web visualizers and results extraction scripts. |

[ALGORITHM.md](ALGORITHM.md) explains the search and its optimizations.

## Tests

```bash
cargo test --release
```

The search is checked against brute force for every length up to 30.

The web visualizers have smoke tests in `tools/visualizers/tests/` ([details](visualizations/README.md#files)).
