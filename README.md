# Sparse Circular Rulers

Finds every minimal complete circular sparse ruler for each length, on CPU threads or the GPU.

## Definitions

- **Circular ruler**: segments $s_1, \dots, s_k$ around a circle of length $L = \sum s_i$.
- **Complete**: every distance $1, \dots, L-1$ is the sum of some run of consecutive segments (wrapping around).
- **Minimal**: no complete ruler of length $L$ has fewer segments.

Rulers are saved in canonical form: the lexicographically smallest of their rotations and reflections.

### Example

The segments 1, 2, 6, 4 make a circle of length 13 with marks at 0, 1, 3, and 9. Every distance from 1 to 12 is a run of consecutive segments:

| Distance | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Segments | 1 | 2 | 1+2 | 4 | 4+1 | 6 | 4+1+2 | 2+6 | 1+2+6 | 6+4 | 6+4+1 | 2+6+4 |

So the ruler is complete. Three segments can form at most 6 runs, too few for 12 distances, so it is also minimal. Length 13 has one other minimal ruler, 1, 3, 2, 7.

Multiplying every mark by a number that shares no factor with the length keeps a ruler complete. The rulers related this way form an *orbit*, and the program saves both the rulers and their orbits. At length 13, the marks 0, 1, 3, 9 times 2 are 0, 2, 6, 5 (taking remainders after dividing by 13), which is the ruler 1, 3, 2, 7, so both rulers are one orbit.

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

![Search time from length 1 against length reached, per build](visualizations/version_speed.png)

Each build that changed the CPU or GPU search ran once from length 1 for 10 minutes, on an AMD Ryzen 7 9800X3D (16 threads) and a Radeon RX 9070 (Vulkan), with nothing else running. Times are the search time each build records per length, summed from length 1, so they leave out startup. From 0.9.0 the CPU runs use `-t 16`; GPU runs use `-g -t 16`. Builds named "+ …" are commits that changed the search without a version bump.

Dashed lines are estimates, for lengths past the end of a build's 10-minute run, up to length 100. Each estimated length takes the next build's time for that length (measured or itself estimated) times the ratio between the two builds' times over their last 8 shared lengths. Read the estimates for builds before 0.10.2 as rough guesses.

`python visualizations/version_speed.py` redraws the chart from [`visualizations/version_speed.csv`](visualizations/version_speed.csv), which holds every run's per-length times.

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

The web visualizers have smoke tests in `tools/visualizers/tests/` ([details](visualizations/README.md#interactive-pages)).
