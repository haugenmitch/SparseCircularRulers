# Algorithm

How the program finds every minimal complete circular ruler of each length, explained with the mathematics it relies on. Definitions are in the [README](README.md), and sources are listed under [References](#references).

| Section | Code |
| --- | --- |
| 1. Rulers as sets of marks | `search.rs` |
| 2. How few segments a ruler can have | `main.rs`, `ruler.rs` (`num_segments_lower_bound`) |
| 3. Searching mark by mark | `search.rs` (`Search`, `Dfs`) |
| 4. Rotations and reflections | `ruler.rs` (`is_canonical`), `search.rs` (`ties`) |
| 5. Multipliers and orbits | `ruler.rs` (`expand_by_multipliers`), `search.rs` (`is_representative`) |
| 6. Splitting the search across processors | `search.rs` (`prefixes`, `remaining`), `length.rs`, `shader.wgsl` |

## 1. Rulers as sets of marks

Put $n$ marks on a circle of circumference $L$ at whole-number positions $0 = m_0 < m_1 < \dots < m_{n-1} < L$. The segments are the gaps between neighbouring marks, $s_i = m_{i+1} - m_i$, and the last one wraps around: $s_{n-1} = L - m_{n-1}$.

**Example.** At $L = 13$, the marks $\{0, 1, 3, 9\}$ have segments 1, 2, 6, 4.

Going clockwise from mark $a$ to mark $b$ covers the distance $(b - a) \bmod L$, where $x \bmod L$ is the remainder after dividing by $L$, as on a clock face with $L$ hours. From 9 to 1 is $(1 - 9) \bmod 13 = 5$. The ruler is *complete* when every distance $1, 2, \dots, L - 1$ appears this way. The README lists all 12 distances for the example.

Two facts make the problem smaller.

- **Each pair of marks measures a distance both ways.** Clockwise from $a$ to $b$ is $d$, so clockwise from $b$ to $a$ is $L - d$. A ruler therefore measures $d$ exactly when it measures $L - d$, and it is enough to check the *short distances* $1, \dots, \lfloor L/2 \rfloor$, since every longer distance is $L$ minus one of them. At $L = 13$ the short distances are 1 to 6, and 7 to 12 are $13 - 6$ to $13 - 1$: whichever pair of marks measures 6 also measures 7, the other way around. Each pair of marks measures one short distance, the shorter way around: marks 0 and 9 at $L = 13$ measure 4.
- **Every complete ruler has a segment of 1.** Only two neighbouring marks can be 1 apart, so distance 1 needs a segment of 1. Turning the circle so that segment comes first gives $m_0 = 0$ and $m_1 = 1$, which every search starts from.

## 2. How few segments a ruler can have

For each length $L$, the program searches with $n$ segments starting from a lower bound. If no complete ruler exists, it tries $n + 1$. The first $n$ with any ruler is the minimum, and all its rulers are saved. A good lower bound saves searches that are bound to fail.

### Counting pairs

$n$ marks form $n(n-1)$ ordered pairs $(a, b)$ with $a \ne b$, and each measures one nonzero distance $(b - a) \bmod L$. All $L - 1$ distances need a pair, so

$$n^2 - n + 1 \ge L \quad\Longrightarrow\quad n \ge \left\lceil \frac{\sqrt{4L - 3} + 1}{2} \right\rceil$$

At $L = 13$, 3 marks give only 6 ordered pairs for 12 distances, but 4 marks give 12: the bound is 4, and $\{0, 1, 3, 9\}$ meets it.

### Perfect lengths

When $L = n^2 - n + 1$ exactly, a ruler with $n$ marks measures every distance exactly once. Such a set of marks is a *planar cyclic difference set* of order $q = n - 1$, and it gives a finite projective plane of order $q$ ([Singer 1938](#references)). The [Bruck–Ryser–Chowla theorem](https://en.wikipedia.org/wiki/Bruck%E2%80%93Ryser%E2%80%93Chowla_theorem) ([Bruck and Ryser 1949](#references); [Chowla and Ryser 1950](#references)) rules out planes of order $q \equiv 1$ or $2 \pmod 4$ that are not a sum of two squares. So at $q = 6$ and $q = 14$ (lengths 43 and 211), the search starts at $n + 1$.

Other orders that are not prime powers are ruled out only by computer searches, which this program does not rely on. Order 10 (length 111) was ruled out by [Lam, Thiel, and Swiercz (1989)](#references) for every projective plane; here the residue rule below also rules it out. Order 12 (length 157) is searched like any other length.

### Residues

The counting bound looks at all distances at once. Splitting them by remainder gives several smaller counts, each of which must hold on its own.

**Example.** Can 5 marks make a complete ruler of length 20? The counting bound allows it ($25 - 5 + 1 = 21 \ge 20$). Say $a$ of the marks are even and $5 - a$ are odd.

- The difference of two marks is odd exactly when one is even and the other odd. That gives $2a(5 - a)$ ordered pairs, and they must cover the 10 odd distances $1, 3, \dots, 19$. So $2a(5 - a) \ge 10$.
- The remaining $20 - 2a(5 - a)$ ordered pairs have even differences. They must cover the 9 even distances $2, 4, \dots, 18$, and distance 10 needs two pairs: if $(x, y)$ measures 10, so does $(y, x)$, since $L - 10 = 10$. So $20 - 2a(5 - a) \ge 10$.

Together, $2a(5 - a) = 10$, so $a(5 - a) = 5$. But $a(5 - a)$ is 0, 4, 6, 6, 4, or 0 for $a = 0, \dots, 5$. No ruler with 5 marks exists, and length 20 needs 6.

**In general**, pick a divisor $d$ of $L$, and let $c_i$ be the number of marks whose remainder mod $d$ is $i$. A pair from remainders $i$ and $i + r$ has a difference with remainder $r$, so there are $\sum_i c_i \, c_{(i + r) \bmod d}$ ordered pairs in remainder class $r$. That class holds $L/d$ distances (one fewer for $r = 0$, since 0 is not a distance), plus one more pair for the class of $L/2$ when $L$ is even:

$$\sum_i c_i \, c_{(i+r) \bmod d} \ge \frac{L}{d} \;\; (r \ne 0), \qquad \sum_i c_i^2 - n \ge \frac{L}{d} - 1.$$

Adding these over all $r$ gives back the counting bound.

**How the program uses this.** For each divisor $d$ of $L$, it tries every way to share the $n$ marks among the $d$ remainders, that is, every list of counts $c_0, \dots, c_{d-1}$ adding up to $n$. If no list meets every class's demand, no ruler with $n$ marks exists, and it tries $n + 1$. Two shortcuts keep this quick. Turning the circle changes which remainder holds the most marks, so it only tries lists whose largest count is $c_0$. And it gives up after about a million lists per divisor and accepts $n$, which can only make the bound weaker, never wrong. Prime lengths have no divisors to use.

### What the bound saves

Every rule above is a proof, and none uses results from earlier lengths. Up to length 131 the counting bound is too low at 65 lengths, and these rules fix 14 lengths: $L = 43$ by Bruck–Ryser–Chowla, and $L = 20, 30, 38, 42, 52, 56, 68, 72, 88, 90, 108, 111, 130$ by residues. They save little time, because a search with one segment too few is cut short almost at once by the counting rule of section 3.

## 3. Searching mark by mark

The search builds rulers one mark at a time, left to right, starting from $\{0, 1\}$. Each partial ruler branches into one child for each position the next mark could take, which makes a tree. The search walks this tree depth first and drops a partial ruler as soon as it can show that no way of adding the remaining marks makes it complete. Almost all the work is in those tests.

For a partial ruler with $k$ marks, let $C$ be the short distances it measures and $M = \{1, \dots, \lfloor L/2 \rfloor\} \setminus C$ the *missing* ones. A new mark at $p$ measures the short distances

$$D(p) = \{\, \min(p - m,\ L - p + m) : m \text{ already placed} \,\},$$

so the child has missing set $M \setminus D(p)$. The program stores these sets as strings of bits, one per distance, so a union or a count takes a few machine instructions. When the candidate moves from $p$ to $p + 1$, each distance $p - m$ grows by one and each $L - p + m$ shrinks by one, so $D(p + 1)$ comes from $D(p)$ by shifting the bits.

### Rule 1: counting

With $k$ marks placed and $r = n - k$ still to add, at most $rk + r(r - 1)/2$ new pairs can form: each new mark with each old one, and the new marks among themselves. Each pair measures one short distance, so a partial ruler is dropped when

$$|M| > rk + \frac{r(r-1)}{2}.$$

**Example.** At $L = 13$ with $n = 4$, the partial ruler $\{0, 1, 2\}$ measures 1 and 2, so $M = \{3, 4, 5, 6\}$. One mark is left, and it forms only 3 new pairs, so $\{0, 1, 2\}$ is dropped.

### Rule 2: the last mark directly

The last mark must measure the smallest missing distance $c$, so it lies at $m + c$ or $m - c$ (mod $L$) for some placed mark $m$. The same holds for the second smallest missing distance. Only positions in both sets can work, and the program checks each of them in full instead of trying every position. This step handles the last level of the tree, where most partial rulers are.

**Example.** At $L = 13$ with marks $\{0, 1, 3\}$, $M = \{4, 5, 6\}$. Distance 4 allows positions $\{4, 5, 7, 9, 10, 12\}$ and distance 5 allows $\{5, 6, 8, 9, 11\}$, which leaves 5 and 9. Position 5 still misses 6; position 9 completes the ruler $\{0, 1, 3, 9\}$.

### Rule 3: looking ahead

The counting rule assumes that every later mark measures a new distance with every placed mark. Deep in the tree most of those distances are already measured, so the rule is weak there. The look-ahead rule counts what each later position could actually add.

Take a partial ruler with $k$ marks and missing set $M$, and a child that adds a mark at $p$, leaving $r$ marks to place after it. A later mark at $q > p$ can measure at most

$$g(q) = |M \cap D(q)|$$

missing distances with the $k$ placed marks, at most one more with $p$, and the later marks measure at most $r(r-1)/2$ among themselves. So the child is dropped when

$$|M \setminus D(p)| > \big(\text{the sum of the } r \text{ largest } g(q),\ q > p\big) + r + \frac{r(r-1)}{2}.$$

Since $g(q) \le k$, this is never weaker than the counting rule for the child.

**Example.** At $L = 22$ with $n = 6$, take the partial ruler $\{0, 1, 2, 10\}$, which misses $M = \{3, 4, 5, 6, 7, 11\}$, and the child with a mark at 11. The child misses $\{3, 4, 5, 6, 7\}$, five distances with one mark to go. The counting rule allows this: the last mark forms 5 new pairs. But no position after 11 measures more than 3 of the missing distances with $\{0, 1, 2, 10\}$. Position 17, for example, measures 5, 6, 7, and 7 with them, and only 5, 6, and 7 are missing. With 11 it measures at most one more, so at most 4 in all, and the child is dropped.

The program computes every $g(q)$ in one pass from the largest $q$ down, keeping the $r$ largest so far. It applies the rule only near the bottom of the tree, where 1 to 3 marks follow $p$, since higher up it rarely drops anything.

### Rule 4: range limits

Each mark also has a largest allowed position:

- mark 2 at most $\lfloor (L + 4 - n)/2 \rfloor$, because $s_1 \le s_{n-1}$ (section 4) and the marks after it need room;
- mark $j > 2$ at most $L - s_1 - (n - 1 - j)$, because the last segment is at least $s_1$ and every segment between is at least 1.

The rotation rules of section 4 give each mark a smallest position too.

## 4. Rotations and reflections

A circular ruler with $n$ segments can be written starting from any of its $n$ segments, in either direction: up to $2n$ ways. The program keeps only the *canonical* one, the smallest in dictionary (lexicographical) order.

**Example.** The segments 1, 2, 6, 4 can also be written 2, 6, 4, 1 or 6, 4, 1, 2 or 4, 1, 2, 6, and backwards as 4, 6, 2, 1, then 6, 2, 1, 4, then 2, 1, 4, 6, then 1, 4, 6, 2. The smallest is 1, 2, 6, 4, so it is canonical.

The smallest way to write a ruler starts with a segment of 1, so only the ways that start at a 1 need comparing. The search drops a partial ruler as soon as one of them is already smaller:

- **Reflection about the start:** writing the ruler backwards from $s_0$ gives $s_0, s_{n-1}, \dots$, so a canonical ruler has $s_1 \le s_{n-1}$. The range limits of section 3 enforce this.
- **Rotations:** when a later segment $s_i = 1$ is placed, the rotation starting there is compared with the ruler as it grows. While $s_i, s_{i+1}, \dots$ equals $s_0, s_1, \dots$, each new segment must be at least the matching one from the start. Once it is larger, the rotation can never be smaller, and it is no longer tracked.
- **Reflections at new 1s:** when $s_t = 1$ is placed, the backwards reading $s_t, s_{t-1}, \dots, s_0$ is compared with $s_0, \dots, s_t$ at once.

Comparisons that wrap past the last segment need the whole ruler, so each complete ruler is checked once more. Multiplying the marks by a number is a larger symmetry still, covered next.

## 5. Multipliers and orbits

### Multipliers

A whole number $u$ is a *unit* of $L$ when $\gcd(u, L) = 1$, that is, $u$ and $L$ are coprime (they share no factor). Multiplying every mark by a unit $u$ (mod $L$) multiplies every difference by $u$. Multiplying by a unit mod $L$ only reorders the numbers $1, \dots, L - 1$, so a complete ruler stays complete, with the same number of marks. The marks land in a new order around the circle, so the segments change. In difference-set theory these maps are called *multipliers* ([Hall 1947](#references)).

**Example.** At $L = 13$, the marks $\{0, 1, 3, 9\}$ (segments 1, 2, 6, 4) times 2 are $\{0, 2, 6, 18 \bmod 13 = 5\}$, or $\{0, 2, 5, 6\}$, with segments 2, 3, 1, 7. Written canonically that is 1, 3, 2, 7, the only other ruler of length 13. A number that is not a unit fails: at $L = 14$, multiplying by 2 makes every difference even, so no odd distance is measured.

Rotating ($m \mapsto m + t$) and multiplying ($m \mapsto um$, where $u = -1$ is the reflection) combine into the maps $m \mapsto um + t$. The rulers you can reach from one ruler with these maps form its *orbit*. There are $\varphi(L)$ units, where Euler's $\varphi(L)$ counts the numbers from 1 to $L$ that share no factor with $L$, and $u$ and $-u$ give mirror images of each other. So an orbit holds at most $\varphi(L)/2$ canonical rulers. A ruler with extra symmetry, which some multiplier maps to itself, has a smaller orbit.

### Keeping a few rulers per orbit

The search keeps only some rulers from each orbit and computes the rest. To choose them, look at *progressions* of marks: marks $x, x + d, x + 2d, \dots$ (mod $L$) whose step $d$ is a unit.

- Multiplying by a unit $u$ turns a progression with step $d$ into one with step $ud$. So the length of the longest progression, say $t$ marks, is the same for every ruler in an orbit.
- Multiplying by the unit $d^{-1}$ (the number with $d \cdot d^{-1} \equiv 1 \pmod L$) turns a progression with step $d$ into $t$ consecutive marks, which is a run of $t - 1$ segments of 1. The canonical form starts with its longest run of 1s.

So every orbit has a canonical ruler whose leading run of 1s spans as many marks as its longest progression. The search keeps exactly these *representatives*. Every orbit has at least one, and often a few.

**Example.** At $L = 9$, the ruler 1, 2, 2, 4 has marks $\{0, 1, 3, 5\}$, which hold the progression 1, 3, 5 with step 2. That is 3 marks, but its leading run (a single 1) spans only 2, so it is not kept. Since $2 \cdot 5 = 10 \equiv 1 \pmod 9$, multiplying by 5 turns the step into 1: the marks become $\{0, 5, 15, 25\} \bmod 9 = \{0, 5, 6, 7\}$, with segments 5, 1, 1, 2, or canonically 1, 1, 2, 5. Its leading run 1, 1 spans 3 marks, so it is kept. The orbit is $\{1, 1, 2, 5;\ 1, 1, 3, 4;\ 1, 2, 2, 4\}$, and the search keeps the first two.

The search applies this while it builds a ruler. A partial ruler's progressions stay in every completion of it, so it drops a partial ruler as soon as it breaks the rule:

- **While every segment is 1**, the run can still grow, so anything is allowed.
- **Once a longer segment fixes the run at $\ell$ segments**, no new mark may make a progression of more than $\ell + 1$ marks, and only progressions through the new mark need checking.
- **The common case, $\ell = 1$:** no 3-mark progression is allowed. For each pair of marks $a, b$ the positions that would complete one are $2b - a$ and $2a - b$ (when $b - a$ is a unit) and each midpoint $x$ with $2x \equiv a + b$ (when $x - a$ is a unit). The search keeps the set of these positions, so testing a new mark is a single lookup.

When a length finishes, the program multiplies each representative by every unit up to $L/2$, writes each result canonically, and removes duplicates. That gives every ruler of the length. It also records the orbits: their number, and the smallest ruler of each.

### Can rulers be generated without a search?

It is proven possible only at the perfect lengths with a known completeness result (below), which covers every perfect length up to 255. For every other length it is an open question: no construction is known, and there is no proof that none exists. Multipliers are the one structure that works at every length, which is why the search uses them.

In the literature a complete circular ruler is a *difference basis* of the integers mod $L$ (marks $B$ with $B - B$ covering every remainder), and the minimal segment count is the *difference size* $\Delta[C_L]$ ([Banakh and Gavrylkiv 2019](#references); [OEIS A283297](https://oeis.org/A283297), which this program's counts match for lengths 1 to 100).

#### Perfect lengths: Singer difference sets

When $L = q^2 + q + 1$ and $n = q + 1$, a complete ruler measures each distance once. When $q = p^m$ is a prime power, [Singer (1938)](#references) built one: the exponents $i$ (mod $L$) with $\operatorname{Tr}_{\mathrm{GF}(q^3)/\mathrm{GF}(q)}(\alpha^i) = 0$ for a primitive element $\alpha$ of the finite field $\mathrm{GF}(q^3)$. Geometrically, it is a line of the projective plane $PG(2, q)$. The multipliers that map it to itself are the $3m$ powers of $p$, and $-1$ is not one of them, so its orbit holds $\varphi(L)/6m$ canonical rulers.

Those are all the minimal rulers exactly when every cyclic projective plane of order $q$ is Desarguesian (isomorphic to $PG(2, q)$). That is open in general, but proven for $q < 41$ and $q \in \{121, 125, 128, 169, 256, 1024\}$ ([Hall 1947](#references); [Bruck 1960](#references); [Huang and Schmidt 2009](#references)). So it holds at every perfect length up to 255: 7, 13, 21, 31, 57, 73, 91, 133, 183. A 3-mark progression would measure its step twice, so at these lengths every ruler is a representative, and the orbit is the whole saving.

#### Linear sparse rulers

A complete linear ruler of length $\lfloor L/2 \rfloor$, closed by a gap of $\lceil L/2 \rceil$, is a complete circular ruler, and every circular ruler with a segment of at least $L/2$ is one of these. So [Wichmann's](#references) rulers and the complete lists of minimal linear rulers ([Robison 2014](#references), up to length 213) give some circular rulers directly when their mark counts are minimal. They rarely are: linear rulers need about $\sqrt{3L/2}$ marks, against about $\sqrt{L}$ for circular ones. In the program's results up to length 147 they appear only in the first few lengths after the minimal segment count rises, where there is the most slack: 114–116 and 132–137, a dozen or fewer rulers out of hundreds of thousands at each.

#### What is proven, observed, and open

**Proven.**

- Multiplying by a unit keeps a ruler complete, and the representatives above generate every ruler. Both are elementary, and the tests check them against brute force up to length 30.
- At $L = q^2 + q + 1$ with $q$ a prime power, Singer's construction gives minimal rulers. Its orbit is every minimal ruler for $q < 41$ and $q \in \{121, 125, 128, 169, 256, 1024\}$, by computer-assisted classification (Hall; Bruck; Huang and Schmidt).
- At $L = q^2 + q + 1$ with $q$ not a prime power and $q < 2 \cdot 10^9$, no ruler has $q + 1$ marks, by computer ([Gordon 1994](#references); [Baumert and Gordon 2004](#references)).
- The counting bound of section 2 is not always met: length 29 needs 7 segments where it allows 6, and 30, 38, and 52 also miss it. These are proven by exhaustive search (Banakh and Gavrylkiv; this program's results agree for lengths 1 to 100).
- A circular ruler with a segment of at least $L/2$ is exactly a complete linear ruler of length $\lfloor L/2 \rfloor$ plus that gap (elementary).

**Observed in the program's results up to length 147.** These are evidence, not proofs: they show no structure of the kinds checked, not that none exists.

- Every length is closed under multipliers, and beyond the smallest lengths nearly every orbit has the full size $\varphi(L)/2$, so the rulers rarely have extra symmetry.
- Orbit counts jump irregularly from one length to the next; length 95 has a single orbit, while lengths 94 and 96 each have tens of thousands.
- The single-orbit lengths 39, 50, 79, 95, 112, 113, and 117 are not Singer ($q^2 + q + 1$), Bose–Chowla ($q^2 - 1$), or Ruzsa ($p^2 - p$) lengths, the known constructions that come close to the minimum ([Bose 1942](#references); [Ruzsa 1993](#references)).

**Open.**

- A formula for the minimal segment count $\Delta[C_L]$, or even whether $\Delta[C_L] = (1 + o(1))\sqrt{L}$ (Banakh and Gavrylkiv). A construction giving every minimal ruler would settle it, since it would give their size.
- Whether every cyclic projective plane is Desarguesian, which decides whether the Singer orbit is complete at other prime powers $q$; and the prime power conjecture beyond $2 \cdot 10^9$.
- The linear analogue: whether the excess of a minimal linear ruler is always 0 or 1 ([Pegg 2020](#references)). Complete lists of minimal linear rulers, up to length 213, also come only from search (Robison).
- Whether minimal rulers can be listed in time polynomial in $L$ and the size of the list. No such algorithm is known, and no hardness result either. The usual hardness route, an NP-completeness reduction, is closed: the input is a single number, so the yes-instances form a sparse set, which by [Mahaney's theorem (1982)](#references) is NP-complete only if P = NP.

## 6. Splitting the search across processors

The search tree is split into many independent pieces so that all CPU threads, or all GPU threads, work at once.

- **Prefixes.** The program builds the tree level by level, with all the rules above, until one level has enough partial rulers (called *prefixes*) to give every processor several. Each prefix's subtree is then searched on its own. Prefixes are kept in dictionary order, so the program can record which ones are finished and resume an interrupted search there.
- **CPU threads** each take the next unsearched prefix as soon as they finish one.
- **GPU threads** each search one prefix with the same rules, in short bursts so that no single GPU job runs long enough to trip the graphics driver's time limit. Between bursts, finished threads take new prefixes. The GPU applies only the cheapest symmetry checks and leaves the progression rule of section 5 to the CPU, which applies both to the prefixes beforehand and to the rulers the GPU returns.
- **Splitting large subtrees.** A few prefixes have far larger subtrees than the rest, so near the end most GPU threads would sit idle. Then the program splits each unfinished subtree. A depth-first search that has reached marks $m_0, \dots, m_j$ has left exactly the untried positions at each depth: for each $i$, the positions after $m_i$ for mark $i$, with marks $0$ to $i - 1$ as they are. Each of these becomes a new prefix, and together they cover exactly what remained.

## References

- Banakh, T. and Gavrylkiv, V. (2019). Difference bases in cyclic groups. *Journal of Algebra and Its Applications* 18(5). [arXiv:1702.02631](https://arxiv.org/abs/1702.02631)
- Baumert, L. D. and Gordon, D. M. (2004). On the existence of cyclic difference sets with small parameters. *Fields Institute Communications* 41, 61–68. [arXiv:math/0304502](https://arxiv.org/abs/math/0304502)
- Bose, R. C. (1942). An affine analogue of Singer's theorem. *Journal of the Indian Mathematical Society* 6, 1–15.
- Bruck, R. H. (1960). Quadratic extensions of cyclic planes. *Proceedings of Symposia in Applied Mathematics* 10, 15–44. [doi:10.1090/psapm/010/0117652](https://doi.org/10.1090/psapm/010/0117652)
- Bruck, R. H. and Ryser, H. J. (1949). The nonexistence of certain finite projective planes. *Canadian Journal of Mathematics* 1, 88–93. [doi:10.4153/CJM-1949-009-2](https://doi.org/10.4153/CJM-1949-009-2)
- Chowla, S. and Ryser, H. J. (1950). Combinatorial problems. *Canadian Journal of Mathematics* 2, 93–99. [doi:10.4153/CJM-1950-009-8](https://doi.org/10.4153/CJM-1950-009-8)
- Gordon, D. M. (1994). The prime power conjecture is true for n < 2,000,000. *Electronic Journal of Combinatorics* 1, R6. [doi:10.37236/1186](https://doi.org/10.37236/1186)
- Hall, M. (1947). Cyclic projective planes. *Duke Mathematical Journal* 14, 1079–1090. [doi:10.1215/S0012-7094-47-01482-8](https://doi.org/10.1215/S0012-7094-47-01482-8)
- Huang, Y. and Schmidt, B. (2009). Uniqueness of some cyclic projective planes. *Designs, Codes and Cryptography* 50, 253–266. [doi:10.1007/s10623-008-9229-z](https://doi.org/10.1007/s10623-008-9229-z)
- Lam, C. W. H., Thiel, L., and Swiercz, S. (1989). The non-existence of finite projective planes of order 10. *Canadian Journal of Mathematics* 41, 1117–1123. [doi:10.4153/CJM-1989-049-4](https://doi.org/10.4153/CJM-1989-049-4)
- Mahaney, S. R. (1982). Sparse complete sets for NP: Solution of a conjecture of Berman and Hartmanis. *Journal of Computer and System Sciences* 25, 130–143. [doi:10.1016/0022-0000(82)90002-2](https://doi.org/10.1016/0022-0000(82)90002-2)
- OEIS Foundation. [A283297](https://oeis.org/A283297): the difference size of the cyclic group of order n.
- Pegg, E. (2020). [Hitting all the marks: exploring new bounds for sparse rulers](https://blog.wolfram.com/2020/02/12/hitting-all-the-marks-exploring-new-bounds-for-sparse-rulers/). *Wolfram Blog*.
- Robison, A. D. (2014). [Parallel computation of sparse rulers](https://software.intel.com/en-us/articles/parallel-computation-of-sparse-rulers). *Intel Developer Zone*.
- Ruzsa, I. Z. (1993). Solving a linear equation in a set of integers I. *Acta Arithmetica* 65, 259–282. [doi:10.4064/aa-65-3-259-282](https://doi.org/10.4064/aa-65-3-259-282)
- Singer, J. (1938). A theorem in finite projective geometry and some applications to number theory. *Transactions of the American Mathematical Society* 43, 377–385. [doi:10.1090/S0002-9947-1938-1501951-4](https://doi.org/10.1090/S0002-9947-1938-1501951-4)
- Wichmann, B. (1963). A note on restricted difference bases. *Journal of the London Mathematical Society* 38, 465–466. [doi:10.1112/jlms/s1-38.1.465](https://doi.org/10.1112/jlms/s1-38.1.465)
