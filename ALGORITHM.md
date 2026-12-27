# Algorithm

How the program finds every minimal complete circular ruler of each length, and what makes it fast. Definitions are in the [README](README.md).

| Section | Code |
| --- | --- |
| 1. Outer loop and lower bound | `main.rs`, `ruler.rs` |
| 2–4. Representation, search, symmetry | `search.rs` (`Search`, `Dfs`), `ruler.rs` (`is_canonical`) |
| 5–6. Splitting and CPU scheduling | `search.rs` (`prefixes`), `length.rs` |
| 7. GPU search | `shader.wgsl`, `gpu.rs`, `length.rs` (`GpuSlots`) |
| 8. Checkpoints | `length.rs`, `state.rs` |
| 10. Multipliers and direct generation | `search.rs` (`forbidden`, `is_representative`), `ruler.rs` (`expand_by_multipliers`) |

## 1. Outer loop

For each length $L$, search with $n$ segments starting at a lower bound. If no ruler exists, try $n + 1$. The first $n$ with any ruler is the minimum; all its canonical rulers are saved.

### Lower bound

$n$ marks form $n(n-1)$ ordered pairs, so they measure at most $n(n-1)$ nonzero distances. All $L - 1$ must be measured:

$$n^2 - n + 1 \ge L \quad\Longrightarrow\quad n \ge \left\lceil \frac{\sqrt{4L - 3} + 1}{2} \right\rceil.$$

### Lengths that cannot meet it

When $L = n^2 - n + 1$, a ruler with $n$ segments measures every distance exactly once: a perfect cyclic difference set of order $q = n - 1$, which gives a projective plane of order $q$. The Bruck–Ryser–Chowla theorem rules out a plane of order $q \equiv 1, 2 \pmod 4$ unless $q$ is a sum of two squares, so for $q$ = 6 and 14 (lengths 43 and 211) the search starts at $n + 1$. Such sets are believed to exist only for prime-power $q$, but beyond Bruck–Ryser–Chowla that rests on computer searches, which the program does not rely on: it searches order 12 (length 157) itself, and the residue rule below rules out order 10 (length 111). For prime-power $q$ the rulers can be written down directly (section 10).

### Residues mod a divisor

Reducing the marks mod a divisor $d$ of $L$ gives a necessary condition that the counting bound misses. Let $c_i$ marks fall in residue $i$. An ordered pair of marks has difference $\equiv r \pmod d$ in $\sum_i c_i c_{i+r}$ ways, and the residue class $r$ holds $L/d$ distances (one fewer for $r = 0$, which holds the distance 0), so

$$\sum_i c_i c_{i+r} \ge \frac{L}{d} \;(r \ne 0), \qquad \sum_i c_i^2 - n \ge \frac{L}{d} - 1,$$

with one more for the class of $L/2$ when $L$ is even, since $L/2$ is its own reverse and takes both $(a, b)$ and $(b, a)$. Summed over $r$ these give back the counting bound, but each class must hold on its own. For example $L = 20$, $n = 5$, $d = 2$: with $a$ marks even and $5 - a$ odd, the odd class needs $2a(5 - a) \ge 10$ and the even class $25 - 2a(5 - a) - 5 \ge 10 + 1 - 1$, so $10 \le 2a(5 - a) \le 11$, and $2a(5 - a)$ is 8 or 12. So length 20 needs 6 segments.

`residues_allow` enumerates count vectors for each divisor (largest count at residue 0, by translation) and pruning on the class-0 sum. Large divisors ($L/d$ = 2 or 3) are close to the original problem, so each divisor gets a budget of $2^{20}$ steps and allows $n$ when it runs out: every length up to 255 takes 3.8 s together. The rule never applies at prime lengths.

### What the bound saves

Every rule here is a proof applied to the length; none uses earlier results or published computations. Up to length 131 the counting bound is too low at 65 lengths; these rules fix 14 of them: 43 by Bruck–Ryser–Chowla, and 20, 30, 38, 42, 52, 56, 68, 72, 88, 90, 108, 111, 130 by residues. They save little time, because a search with one segment too few is cheap: it has $2n$ fewer pairs to spare, and the counting bound prunes nearly all of it.

| Length | Skipped search | Whole length |
| --- | --- | --- |
| 88, 90 | 0.07, 0.09 s | 1.7 s |
| 106, 110 (not caught) | 0.28, 0.07 s | 22, 17 s |
| 84, 94 (not caught) | 0.16, 1.7 s | 2.3, 30 s |
| 120 (not caught) | under 58 s | about an hour |

## 2. Representation

The search works with marks $0 = m_0 < m_1 < \dots < m_{n-1} < L$, where $m_i = s_0 + \dots + s_{i-1}$. Distance $d$ is measured when $m_j - m_i \equiv d \pmod L$.

- **$s_0 = 1$.** Only a segment of 1 measures distance 1, so every complete ruler has one. Rotating it to the front fixes $m_0 = 0, m_1 = 1$, and matches the canonical form (which starts with its smallest segment).
- **Half the distances.** Measuring $d$ also measures $L - d$, so only $1..\lfloor L/2 \rfloor$ are tracked.

## 3. Backtracking search

`Dfs::run` places marks left to right. A partial ruler (`Node`) holds:

- `pos`: the marks placed so far ($k$ of them);
- `marks`: bit $m$ for each mark;
- `rev`: bit $L - 1 - m$ for each mark;
- `cov`: covered distances up to $\lfloor L/2 \rfloor$;
- `tied`: rotations still tied with the start (section 4).

### New distances in two shifts

A new mark $p$, after every placed mark $m$, measures $p - m$ and $L - (p - m)$:

- `rev >> (L - 1 - p)` moves bit $L - 1 - m$ to $p - m$;
- `marks << (L - p)` moves bit $m$ to $L - (p - m)$.

OR-ing both into `cov` updates the covered distances in a few word operations. Moving the candidate from $p$ to $p + 1$ shifts the two halves by one bit each (`up <<= 1`, `down >>= 1`) instead of recomputing them.

### Pruning 1: counting bound

With $k$ marks placed and $r = n - k$ left, at most $rk + r(r-1)/2$ new pairs can be formed, each covering at most one new distance. A child is dropped when

$$\text{missing} > rk + \frac{r(r-1)}{2},$$

with missing distances counted by `popcount` on `half & !cov`.

### Pruning 2: the last mark directly

The last mark must measure the smallest missing distance $c$, so it lies at $m + c$ or $m + L - c$ for some mark $m$:

`(marks << c) | (marks << (L - c))`

Intersecting this with the same set for the second smallest missing distance leaves a few candidates out of up to $L$, which are checked in full. This replaces the innermost loop, where most nodes are.

### Pruning 3: range limits

`Search::limit` bounds each mark from above using $s_1 \le s_{n-1}$ (section 4) and room for later marks:

- mark 2: $m_2 \le \lfloor (L + 4 - n)/2 \rfloor$;
- mark $j > 2$: $m_j \le L - s_1 - (n - 1 - j)$.

`Search::lowest` bounds each mark from below with the rotation rule.

## 4. Symmetry breaking

A circular ruler has up to $2n$ representations. Only the lexicographically smallest is kept. `is_canonical` checks complete rulers, comparing only against rotations and reflections that start at a segment of 1.

To avoid searching up to $2n$ copies, partial rulers that can no longer be canonical are dropped:

- **Reflection about the start:** $s_1 \le s_{n-1}$, through the range limits.
- **Rotations:** when a later segment $s_i = 1$ is placed, its rotation is *tied* with the ruler. While $s_i, s_{i+1}, \dots$ equals $s_0, s_1, \dots$, each new segment must be at least the matching one from the start. Tied rotations are a bitmask (`tied`); one leaves it once its segment is larger.
- **Reflections at new 1s:** when $s_t = 1$ is placed, $s_t, s_{t-1}, \dots, s_0$ is compared with $s_0, \dots, s_t$ at once.

Comparisons that wrap past the last segment need the whole ruler, so `is_canonical` still runs on every complete ruler. On the CPU these rules visit about 20% fewer nodes. Multiplying the marks by a unit is a larger symmetry still; section 10 keeps one ruler per orbit of it.

## 5. Splitting the work

`Search::prefixes` expands the tree breadth first, with all pruning, until a depth has enough partial rulers, called prefixes: 4 per GPU slot ($2^{20}$), or 4,096 per CPU thread and at least $2^{16}$ (so checkpoints stay fine-grained). It stops at depth $n - 2$, and before a level whose estimated size (the last level times its growth) exceeds $2^{24}$. Prefixes are in lexicographic order, which checkpoints rely on.

The targets follow the hardware, not the length: the right number is what keeps every slot or thread busy, and the depth that reaches it already grows with the length. Each level is 8 to 20 times the one before, so the count the target lands on jumps; at length 66 one level has 2.0 million prefixes and the next 16 million. Levels are built on the thread pool, which with `-g` uses every core unless `-t` says otherwise, so a big level costs little (length 94: 11 million prefixes). Stopping a level early to avoid such jumps was tried and cost time: at length 94 it left 825,000 prefixes, 3 per slot, and the GPU's tail took 34 s instead of 30 s.

## 6. CPU search

- **Dynamic scheduling:** each Rayon thread takes the next prefix from an atomic counter as soon as it finishes one. Results go over a channel to the main thread, which checkpoints.
- **Bitsets sized by length:** `Bits<W>` is `[u64; W]` with `W` a const generic, so loops unroll. Positions take `W` words and distances `H`: `<1, 1>` for $L \le 64$, `<2, 1>` for $L \le 127$, `<4, 2>` above.
- **Native instructions:** `-C target-cpu=native` turns `count_ones` and `trailing_zeros` into `popcnt` and `tzcnt` (about 1.45× faster).
- **Cheap counting:** threads add their node counts to the shared counter, and check for Ctrl-C, every 65,536 nodes.

## 7. GPU search

The same search runs in a compute shader (wgpu). Each GPU thread searches one prefix in a *slot* that keeps its state between passes; there are $2^{18}$ slots.

### The shader

- **Explicit stack:** WGSL has no recursion, so the shader keeps the marks `pos` and the covered distances per depth `covs`. Backtracking toggles a mark's bits off.
- **Same pruning:** counting bound, two-shift update, last-mark candidates, and range limits.
- **Only the first step of the symmetry rules:** after a later segment of 1, the next is at least $s_1$; a new 1 must follow a segment of at least $s_1$. These need no per-depth state. The full rules cost more GPU time than they saved, so they prune the prefixes on the CPU instead, and the CPU filters GPU rulers with `is_canonical`.
- **Registers, not memory:** the bitset widths (`WORDS`, `HWORDS`) and the segment count (`MARKS`) are substituted into the source per pipeline. Words are indexed only by constants (a runtime index becomes a chain of `select`s), and per-depth arrays hold only `MARKS` entries, so everything stays in registers.
- **Last mark together:** threads in a subgroup run in lockstep and the last-mark step is costly, so a thread there waits (with subgroup ballots) until 1/8 of its subgroup's searching threads are there too.
- **Driver workarounds:** forms that crash the radv compiler are avoided, such as early returns and trailing-zero builtins inside loops (the lowest set bit is `countOneBits((x & -x) - 1)`).

### Passes

A long dispatch trips the driver's GPU timeout, so each thread searches at most `node_budget` nodes per pass, saves its state (66 words per slot), and stops. The budget doubles when a pass takes under 100 ms and halves over 500 ms, between $2^8$ and $2^{22}$. Between passes the CPU refills finished slots.

### Results

A thread reserves room for all its rulers at a mark with one atomic add, and gives it back if they do not fit; it then redoes that mark next pass. So no ruler is dropped or reported twice. The 64-bit node count is two 32-bit atomics with a carry. Only the rulers and finished slots actually written are copied back.

### Splitting the tail

A few prefixes have far larger subtrees than the rest. Once every prefix has started and at most 1/8 of slots are busy, the CPU reads the busy slots' states and splits each (`Search::remaining`):

- for each depth $i$ from the prefix's depth to the current depth, every allowed position after the current one at depth $i$ becomes a new prefix;
- a slot placing the last mark is searched again whole, since the last mark is placed at once.

These cover exactly the rest of the slot's search. Each original prefix is finished when its last piece is.

## 8. Checkpoints

Every 10 seconds and on Ctrl-C the state is saved:

- **Saved:** the segments of the first unfinished prefix (`checkpoint_ruler`), prefixes finished after it as index ranges (`checkpoint_finished`, since GPU slots finish out of order), the rulers so far, node counts, and times.
- **Resuming:** the search is split the same way, the first unfinished prefix is found by binary search, and finished ranges are skipped. Part of a prefix may repeat, so rulers are deduplicated at the end.
- **Cheap saves:** finished lengths are serialized once and the current length's rulers as they are found. A background thread writes a temporary file and renames it over the save file.

## 9. Tests

- `matches_brute_force`: the search against enumerating every composition with $s_0 = 1$, for $L \le 30$, at the minimal segment count and one more, with 1 and 50 prefixes and both bitset widths.
- `remaining_covers_rest_of_search`: splitting at every depth of the first path finds exactly the whole search's rulers.
- `finds_ruler_of_length_255`: the widest bitsets reach the top bits.
- `nothing_below_lower_bound`: brute force finds no ruler with one segment fewer than the bound, for $L \le 30$ (this checks the residue rule at 20 and 30).
- `ruler.rs`: `is_canonical` and the lower bound, including perfect-difference-set lengths and the residue rule, and that the bound never exceeds the published minima for 1–100; the orbit representative rule and generating an orbit by multipliers.

`matches_brute_force` also covers section 10: the brute force lists every canonical ruler, and the search's representatives must generate exactly those.

## 10. Multipliers and direct generation

Can the rulers of a length be generated without a search? It is proven possible only at the perfect lengths with a known completeness result (below, which covers every perfect length up to 255). For every other length it is an open question: no construction is known, and there is no proof that none exists. What does work at every length is a symmetry that lets the search find a fraction of the rulers and compute the rest.

In the literature a complete circular ruler is a *difference basis* of $\mathbb{Z}_L$ (marks $B$ with $B - B = \mathbb{Z}_L$), and the minimal segment count is the *difference size* $\Delta[C_L]$ ([OEIS A283297](https://oeis.org/A283297); this program's counts agree with it for 1–100).

### Multipliers

Multiplying every mark by a unit $u$ ($\gcd(u, L) = 1$), mod $L$, multiplies every difference by $u$. Since $u$ has an inverse, that only permutes the distances $1, \dots, L - 1$, so a complete ruler stays complete with the same number of marks. The segments are not the old ones scaled: the marks wrap around and are re-sorted.

Example, $L = 13$: the marks $\{0, 1, 3, 9\}$ (segments 1, 2, 6, 4) times 2 are $\{0, 2, 6, 5\}$, sorted $\{0, 2, 5, 6\}$ (segments 2, 3, 1, 7, canonically 1, 3, 2, 7): the other ruler of length 13. Distance 1 is now 6 − 5, which was the difference $9 \to 3$, $3 - 9 \equiv 7$, and $2 \cdot 7 \equiv 1$. A non-unit fails: with $L = 14$, $u = 2$, every difference becomes even.

Rotations are $m \mapsto m + t$ and the reflection is $u = -1$, so the rulers of a length fall into orbits of $m \mapsto um + t$, each of up to $\varphi(L)/2$ canonical rulers. In the saved results for lengths 3–131, every multiple of every ruler is in the results, and the 11,705,676 rulers form 490,390 orbits, about 24 each; almost all orbits have the full size (all 105,119 at length 94 have size 23).

### Searching one ruler per orbit

Multiplying by $u$ maps a progression $a, a + d, a + 2d, \dots$ of marks with a unit step $d$ to one with step $ud$, so the longest such progression in a ruler, $t$ terms, is the same across its orbit. Multiplying by $d^{-1}$ turns it into $t$ consecutive marks, a run of $t - 1$ segments of 1, and the canonical form starts with the longest run of 1s. So every orbit has a canonical ruler whose leading run of 1s has as many marks as its longest unit-step progression. The search keeps only those, its *representatives* (`ruler::is_orbit_representative` for a complete ruler):

- **While every segment is 1**, the run can still grow and anything is allowed.
- **Once a longer segment fixes the run at $r$ segments**, a new mark must not make a unit-step progression of more than $r + 1$ marks. Every progression in a partial ruler is in the finished one, so this prunes whole subtrees. Only progressions through the new mark need checking.
- **Run 1, the common case:** no 3-term progression is allowed. Each node keeps a bitset `forbidden` of the positions that would complete one, $2b - a$, $2a - b$ (for $b - a$ a unit), and the midpoints $x$ with $2x \equiv a + b$ and $x - a$ a unit, so testing a candidate is one bit. It is updated with the pairs through each new mark, with conditional subtractions instead of `%` (with divisions it cost more than it saved). Nodes one mark short of complete skip it: their last mark is checked only if the ruler is complete.
- **Longer runs** are checked directly by walking progressions (`is_representative`).
- **The GPU** does not apply the rule, but its prefixes are pruned by it, and the CPU keeps only representatives from its results.

When a length finishes, `expand_by_multipliers` multiplies each representative by every unit up to $L/2$ ($-u$ gives the reflection), takes canonical forms, and deduplicates. That is the part generated without searching: the search finds typically 7–35% of the rulers (13% at length 94) and the rest are computed.

| Length | Representatives / rulers | Nodes | Time, `main` → this |
| --- | --- | --- | --- |
| 80 (CPU, 16 threads) | 62,176 / 283,128 | −53% | 11.0 s → 8.8 s |
| 84 (CPU, 16 threads) | 19,384 / 48,770 | −41% | 10.5 s → 10.3 s |
| 94 (GPU) | 323,263 / 2,417,737 | −28% | 33.8 s → 30.6 s (1.9 s of it expanding) |
| 1–85 (GPU) | 1,365,346 rulers | −36% | 28.8 s → 26.3 s |

GPU times are the mean of two runs each. The output is identical to `main`'s for lengths 1–85 (GPU) and to the saved results for 1–100 (GPU) and 1–79 (CPU). Time falls less than nodes because the check adds work at every node; the GPU, which does not check, gains from its fewer prefixes and pays only for the expansion.

### Perfect lengths: Singer difference sets

When $L = q^2 + q + 1$ and $n = q + 1$, a complete ruler measures each distance once: a planar cyclic difference set. For $q = p^m$ a prime power Singer (1938) built one, the exponents $i \bmod L$ with $\operatorname{Tr}_{\mathrm{GF}(q^3)/\mathrm{GF}(q)}(\alpha^i) = 0$ for a primitive $\alpha$ (a line of $PG(2, q)$). The multipliers that fix it are the $3m$ powers of $p$, and $-1$ is not one, so its orbit holds $\varphi(L)/6m$ canonical rulers.

Those are all the minimal rulers exactly when every cyclic projective plane of order $q$ is Desarguesian. That is open in general but proven for $q < 41$ and $q \in \{121, 125, 128, 169, 256, 1024\}$ (Hall; Bruck; Huang and Schmidt), so it holds at every perfect length up to 255: 7, 13, 21, 31, 57, 73, 91, 133, 183. A scratch implementation (one $\mathrm{GF}(q^3)$ table, then the orbit) matched the search at all nine, in milliseconds, against 75 s for the search at 183 on 16 threads. It is not in the program: the representative rule already leaves few rulers to find there, and 183 is the only slow one. A 3-term progression would measure its step twice, so at these lengths every ruler is a representative and the orbit is the whole saving.

### Linear sparse rulers

A complete linear ruler of length $\lfloor L/2 \rfloor$ closed by a gap of $\lceil L/2 \rceil$ is a complete circular ruler, and every circular ruler with a segment of at least $L/2$ is one. So Wichmann rulers and the complete lists of minimal linear rulers (Robison, up to 213) give some circular rulers directly when their mark counts are minimal. They rarely are: linear rulers need about $\sqrt{1.5 L}$ marks against about $\sqrt{L}$. They are 119 of the 2,417,737 rulers at length 94, and 116 is the last length with any.

### What is proven, measured, and open

**Proven.**

- Multiplying by a unit keeps a ruler complete, and the orbit representatives above generate every ruler (elementary; checked against brute force for $L \le 30$ by `matches_brute_force`).
- At $L = q^2 + q + 1$ with $q$ a prime power, Singer's construction gives minimal rulers. Its orbit is every minimal ruler for $q < 41$ and $q \in \{121, 125, 128, 169, 256, 1024\}$, by computer-assisted classification (Hall; Bruck; Huang and Schmidt).
- At $L = q^2 + q + 1$ with $q$ not a prime power and $q < 2 \cdot 10^9$, no ruler has $q + 1$ marks (Baumert; Gordon, by computer).
- The counting bound of section 1 is not always met: length 29 needs 7 segments where it allows 6, and 30, 38, and 52 also miss it. These are proven by exhaustive search (Banakh and Gavrylkiv; this program's results agree with OEIS A283297 for 1–100).
- A circular ruler with a segment of at least $L/2$ is exactly a complete linear ruler of length $\lfloor L/2 \rfloor$ plus that gap (elementary).

**Measured in `results/v0.11.0_gpu.json`, lengths 3–131.** These are evidence, not proofs; they show no structure of the kinds checked, not that none exists.

- Every length is closed under multipliers, and almost every orbit has the full size $\varphi(L)/2$, so the rulers have no extra symmetry.
- Orbit counts jump irregularly: 105,119 at length 94, one at 95, 64,293 at 96.
- The single-orbit lengths 39, 50, 79, 95, 112, 113, and 117 are not Singer ($q^2 + q + 1$), Bose–Chowla ($q^2 - 1$), or Ruzsa ($p^2 - p$) lengths, the known constructions that come close to the minimum.
- Linear rulers are 119 of the 2,417,737 rulers at length 94, and none appear after length 116.

**Open.**

- A formula for the minimal segment count $\Delta[C_L]$, or even whether $\Delta[C_L] = (1 + o(1))\sqrt{L}$ (Banakh and Gavrylkiv). A construction giving every minimal ruler would settle it, since it would give their size.
- Whether every cyclic projective plane is Desarguesian, which decides whether the Singer orbit is complete at the other prime-power $q$; and the prime power conjecture beyond $2 \cdot 10^9$.
- The linear analogue: whether the excess of a minimal linear ruler is always 0 or 1 (Pegg). Complete lists of minimal linear rulers, up to length 213, also come only from search (Robison).
- Whether minimal rulers can be listed in time polynomial in $L$ and the size of the list. No such algorithm is known, and no hardness result either.

**Why an impossibility proof is hard to give.** "Generated directly" first needs a precise meaning, such as the polynomial-time listing above. The usual way to show a problem has no efficient algorithm is an NP-completeness reduction. Here the input is one number: written in unary, the yes-instances of "does length $L$ have a complete ruler with $n$ segments" are a sparse set (at most a few strings of each size), and by Mahaney's theorem a sparse set is NP-complete only if P = NP. So that route is closed, and any impossibility proof would need a different, problem-specific argument, which nobody has found.

So direct generation is established exactly where a construction and a completeness proof both exist. Everywhere else it is unknown, and the program searches, using the multiplier orbits to search for a fraction of the rulers.

## Measured gains

On the GPU unless noted.

| Change | Effect |
| --- | --- |
| Splitting the GPU tail | L = 94: 137 s → 70 s |
| Half the distances, symmetry-pruned prefixes | L = 94: 70 s → 55 s; 533 → 491 billion nodes |
| Per-depth arrays sized by segment count | L = 130: 20 → 34 billion nodes/s; L = 1–100: 7:29 → 5:44 |
| First step of the symmetry rules in the shader | L = 132 sample: 1,390 s → 1,246 s; L = 1–100: 5:44 → 5:23 |
| Last mark taken together | L = 132 sample: 1,246 s → 974 s; L = 1–100: 5:23 → 4:39 |
| Symmetry rules (CPU) | about 20% fewer nodes |
| Native `popcnt` (CPU) | about 1.45× faster |
| Progress display woken when a search ends (it slept 50 ms, a floor on every search) | L = 1–85: 20.8 s → 16.8 s; CPU, 16 threads, L = 1–79: 8.9 s → 5.0 s |
| Split target per GPU slot, levels built on every core | L = 94: 31.1 s → 30.0 s; L = 1–85: 27.5 s → 20.8 s, with the lower bound |
| Lower bound from residues (section 1) | at most a few percent of each caught length |
| One ruler per multiplier orbit (section 10) | L = 80 (CPU): 11.0 s → 8.8 s; L = 94: 33.8 s → 30.6 s; L = 1–85: 28.8 s → 26.3 s |

Tried without gain: full symmetry rules in the shader (fewer nodes, but each slower), per-depth arrays in workgroup memory (half speed with covered distances there), building children's shifted bitsets from the parent's, and keeping every GPU slot busy in the tail (about 3% at best).
