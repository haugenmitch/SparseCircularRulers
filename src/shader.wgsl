// Backtracking search for complete circular rulers, as in `Dfs::run` (search.rs). Each thread
// searches one prefix for at most node_budget nodes per pass, then saves its state.
// See ALGORITHM.md, section 6, for how it differs from the CPU search.
//
// WORDS, HWORDS, and MARKS are substituted when the pipeline is built, so loops over bitsets
// and per-depth arrays have constant bounds and stay in registers. Words are only indexed by
// constants (`word` picks a runtime index with selects).
//
// Some forms crash the radv (Mesa 26) shader compiler and are avoided: early returns
// inside loops, trailing-zero builtins inside loops, clamped constant indices such as
// a[max(i, 1u) - 1u], and short loops ending in `break` that the compiler unrolls.

const WORDS: u32 = __WORDS__u;
// Words that hold distances up to length / 2, the only ones tracked.
const HWORDS: u32 = __HWORDS__u;
// Marks per ruler (num_segments): the per-depth arrays hold no more.
const MARKS: u32 = __MARKS__u;

// SearchParams in gpu.rs.
struct Params {
    length: u32,
    num_segments: u32,
    num_work: u32,
    _p1: u32,
    words: u32,
    max_results: u32,
    node_budget: u32,
    _p0: u32,
};

const RESUME: u32 = 0xFFFFFFFFu;
// Saved search state per slot: depth k, then pos[32], then the next positions [32], then the
// depth d of the slot's prefix.
const STATE_STRIDE: u32 = 66u;
const STATE_NEXT: u32 = 33u;
const STATE_ROOT: u32 = 65u;

@group(0) @binding(0) var<uniform> params: Params;
// Per thread: the slot it works in, and the offset in `prefixes` of the partial ruler to start
// there (its depth, then its marks) or RESUME to continue the slot's saved search.
@group(0) @binding(1) var<storage, read> work: array<u32>;
@group(0) @binding(2) var<storage, read> prefixes: array<u32>;
// Marks of complete rulers, num_segments per ruler.
@group(0) @binding(3) var<storage, read_write> results: array<u32>;
// [0] rulers found, [1] and [2] low and high words of the node count, [3] slots finished.
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>, 4>;
@group(0) @binding(5) var<storage, read_write> state: array<u32>;
// Slots whose partial ruler was fully searched in this pass.
@group(0) @binding(6) var<storage, read_write> finished: array<u32>;

alias Bits = array<u32, WORDS>;
alias HBits = array<u32, HWORDS>;

// The first HWORDS words of a.
fn narrow(a: Bits) -> HBits {
    var r: HBits;
    for (var i = 0u; i < HWORDS; i++) { r[i] = a[i]; }
    return r;
}

// a, with the upper words zero.
fn widen(a: HBits) -> Bits {
    var r: Bits;
    for (var i = 0u; i < HWORDS; i++) { r[i] = a[i]; }
    return r;
}

// Word j of a, or 0 if j is out of range.
fn word(a: Bits, j: u32) -> u32 {
    var v = 0u;
    for (var t = 0u; t < WORDS; t++) { v = select(v, a[t], t == j); }
    return v;
}

// Union.
fn hbits_or(a: HBits, b: HBits) -> HBits {
    var r: HBits;
    for (var i = 0u; i < HWORDS; i++) { r[i] = a[i] | b[i]; }
    return r;
}

// Bits of `half` not in `c`.
fn hbits_missing(half: HBits, c: HBits) -> u32 {
    var n = 0u;
    for (var i = 0u; i < HWORDS; i++) { n += countOneBits(half[i] & ~c[i]); }
    return n;
}

// Intersection.
fn hbits_and(a: HBits, b: HBits) -> HBits {
    var r: HBits;
    for (var i = 0u; i < HWORDS; i++) { r[i] = a[i] & b[i]; }
    return r;
}

// Bits of a not in b.
fn hbits_and_not(a: HBits, b: HBits) -> HBits {
    var r: HBits;
    for (var i = 0u; i < HWORDS; i++) { r[i] = a[i] & ~b[i]; }
    return r;
}

// Number of set bits.
fn hbits_count(a: HBits) -> u32 {
    var n = 0u;
    for (var i = 0u; i < HWORDS; i++) { n += countOneBits(a[i]); }
    return n;
}

// Union.
fn bits_or(a: Bits, b: Bits) -> Bits {
    var r: Bits;
    for (var i = 0u; i < WORDS; i++) { r[i] = a[i] | b[i]; }
    return r;
}

// Intersection.
fn bits_and(a: Bits, b: Bits) -> Bits {
    var r: Bits;
    for (var i = 0u; i < WORDS; i++) { r[i] = a[i] & b[i]; }
    return r;
}

// Bits of a not in b.
fn bits_and_not(a: Bits, b: Bits) -> Bits {
    var r: Bits;
    for (var i = 0u; i < WORDS; i++) { r[i] = a[i] & ~b[i]; }
    return r;
}

// Number of set bits.
fn bits_count(a: Bits) -> u32 {
    var c = 0u;
    for (var i = 0u; i < WORDS; i++) { c += countOneBits(a[i]); }
    return c;
}

// Whether no bit is set.
fn bits_is_empty(a: Bits) -> bool {
    var any = 0u;
    for (var i = 0u; i < WORDS; i++) { any |= a[i]; }
    return any == 0u;
}

// Lowest set bit, or 0xFFFFFFFF if none.
fn bits_lowest(a: Bits) -> u32 {
    var res = 0xFFFFFFFFu;
    for (var i = WORDS; i > 0u; i--) {
        let x = a[i - 1u];
        res = select(res, (i - 1u) * 32u + countOneBits((x & (0u - x)) - 1u), x != 0u);
    }
    return res;
}

// Shift toward higher bits.
fn bits_shl(a: Bits, s: u32) -> Bits {
    var r: Bits;
    let w = s >> 5u;
    let b = s & 31u;
    for (var i = 0u; i < WORDS; i++) {
        // i - w wraps around to a huge index (so word() gives 0) when i < w.
        let lo = word(a, i - w);
        let hi = word(a, i - w - 1u);
        r[i] = (lo << b) | select(0u, hi >> (32u - b), b > 0u);
    }
    return r;
}

// Shift toward lower bits.
fn bits_shr(a: Bits, s: u32) -> Bits {
    var r: Bits;
    let w = s >> 5u;
    let b = s & 31u;
    for (var i = 0u; i < WORDS; i++) {
        let lo = word(a, i + w);
        let hi = word(a, i + w + 1u);
        r[i] = (lo >> b) | select(0u, hi << (32u - b), b > 0u);
    }
    return r;
}

// Shift toward higher bits by one.
fn bits_shl1(a: Bits) -> Bits {
    var r: Bits;
    for (var i = 0u; i < WORDS; i++) {
        r[i] = (a[i] << 1u) | (word(a, i - 1u) >> 31u);
    }
    return r;
}

// Shift toward lower bits by one.
fn bits_shr1(a: Bits) -> Bits {
    var r: Bits;
    for (var i = 0u; i < WORDS; i++) {
        r[i] = (a[i] >> 1u) | (word(a, i + 1u) << 31u);
    }
    return r;
}

// Bits lo..=hi.
fn bits_range(lo: u32, hi: u32) -> Bits {
    var r: Bits;
    for (var i = 0u; i < WORDS; i++) {
        let base = i * 32u;
        let a = max(lo, base);
        let b = min(hi, base + 31u);
        let width = b - a + 1u;
        let m = select((1u << width) - 1u, 0xFFFFFFFFu, width == 32u);
        r[i] = select(0u, m << (a - base), lo <= hi && a <= b);
    }
    return r;
}

// Flip bit i.
fn bits_toggle(a: Bits, i: u32) -> Bits {
    var r: Bits;
    for (var t = 0u; t < WORDS; t++) {
        r[t] = a[t] ^ select(0u, 1u << (i & 31u), t == (i >> 5u));
    }
    return r;
}

// Distances measured from a new mark at p, which lies after every existing mark.
fn new_distances(marks: Bits, rev: Bits, p: u32) -> Bits {
    let l = params.length;
    return bits_or(bits_shr(rev, l - 1u - p), bits_shl(marks, l - p));
}

// Positions m + c and m + L - c for each mark m: where a new mark measures distance c.
fn measuring(marks: Bits, c: u32) -> Bits {
    return bits_or(bits_shl(marks, c), bits_shl(marks, params.length - c));
}

// Smallest position for mark k (k >= 2): after a later segment of 1, the next segment is at
// least s_1 (the first step of the rotation rule).
fn lowest(pos: ptr<function, array<u32, MARKS>>, k: u32) -> u32 {
    let b = (*pos)[k - 1u];
    let after_one = k >= 3u && b - (*pos)[k - 2u] == 1u;
    return b + select(1u, (*pos)[2] - 1u, after_one);
}

// Largest position allowed for mark j (s_1 <= s_{n-1} and room for later marks).
fn limit(j: u32, pos2: u32) -> u32 {
    let l = params.length;
    let n = params.num_segments;
    if (j == 2u) { return (l + 4u - n) / 2u; }
    let a = l - (pos2 - 1u);
    let b = n - 1u - j;
    return select(0u, a - b, a >= b);
}

// Whether mark k is chosen with the look-ahead bound: when 1 to 3 marks follow it, where
// nearly all of the bound's pruning happens.
fn uses_lookahead(k: u32) -> bool {
    let n = params.num_segments;
    return k >= 3u && k + 4u >= n && k + 2u <= n;
}

// Positions lo..=hi for mark k that pass the look-ahead bound, as `Search::lookahead`
// (search.rs): with r marks after it (1 to 3), the distances still missing after a mark at p
// must be at most the r largest gains of the positions after p plus r + r(r - 1) / 2.
fn lookahead(marks: Bits, rev: Bits, c: HBits, k: u32, lo: u32, hi: u32, pos2: u32) -> Bits {
    let l = params.length;
    let r = params.num_segments - k - 1u;
    let pairs = r + (r * (r - 1u)) / 2u;
    let missing = hbits_and_not(narrow(bits_range(1u, l / 2u)), c);
    let total = hbits_count(missing);
    // No later mark lies after L - s_1.
    let q_max = l - (pos2 - 1u);
    var up = bits_shr(rev, l - 1u - q_max);
    var down = bits_shl(marks, l - q_max);
    // The three largest gains after q.
    var t0 = 0u;
    var t1 = 0u;
    var t2 = 0u;
    var allow = Bits();
    var q = q_max;
    loop {
        if (q < lo) { break; }
        let g = hbits_count(hbits_and(missing, narrow(bits_or(up, down))));
        let best = t0 + select(0u, t1, r >= 2u) + select(0u, t2, r == 3u);
        if (q <= hi && total - g <= best + pairs) { allow = bits_toggle(allow, q); }
        if (g > t0) { t2 = t1; t1 = t0; t0 = g; } else if (g > t1) { t2 = t1; t1 = g; } else if (g > t2) { t2 = g; }
        up = bits_shr1(up);
        down = bits_shl1(down);
        q -= 1u;
    }
    return allow;
}

// Reserves `count` result entries, all or none, and returns the first, or RESUME if they do
// not fit. A failed reservation is taken back; meanwhile every other one fails too, so the
// entries handed out stay contiguous.
fn reserve_results(count: u32) -> u32 {
    let first = atomicAdd(&counters[0], count);
    if (first + count > params.max_results) {
        atomicSub(&counters[0], count);
        return RESUME;
    }
    return first;
}

// Searches the prefix in this thread's slot for up to node_budget nodes, then saves its state.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.num_work) { return; }

    let l = params.length;
    let n = params.num_segments;
    let half = bits_range(1u, l / 2u);
    let slot = work[idx * 2u];
    let prefix = work[idx * 2u + 1u];
    let base = slot * STATE_STRIDE;

    var pos: array<u32, MARKS>;
    // Next position to try for mark k (for marks below k it is one past their position).
    var np: u32;
    // Covered distances at each depth (only those up to l / 2 count).
    var covs: array<HBits, MARKS>;
    var marks: Bits;
    var rev: Bits;
    var k: u32;
    // Depth of the slot's prefix: the search backtracks no further.
    var d: u32;

    if (prefix != RESUME) {
        d = prefixes[prefix];
        for (var i = 0u; i < d; i++) { pos[i] = prefixes[prefix + 1u + i]; }
        k = d;
        np = pos[d - 1u] + 1u;
    } else {
        k = state[base];
        d = state[base + STATE_ROOT];
        for (var i = 0u; i < k; i++) { pos[i] = state[base + 1u + i]; }
        np = state[base + STATE_NEXT + k];
    }

    // Positions allowed by the look-ahead bound for the marks with 3, 2, and 1 marks after them.
    var allow3: Bits;
    var allow2: Bits;
    var allow1: Bits;
    // Rebuild the marks and the covered distances at each depth from the marks.
    var cov: Bits;
    for (var i = 0u; i < k; i++) {
        let p = pos[i];
        if (i > 0u) { cov = bits_or(cov, new_distances(marks, rev, p)); }
        marks = bits_toggle(marks, p);
        rev = bits_toggle(rev, l - 1u - p);
        let j = i + 1u;
        if (j >= d) {
            covs[j] = narrow(cov);
            if (uses_lookahead(j)) {
                let a = lookahead(marks, rev, covs[j], j, lowest(&pos, j), limit(j, pos[2]), pos[2]);
                if (j + 4u == n) { allow3 = a; } else if (j + 3u == n) { allow2 = a; } else { allow1 = a; }
            }
        }
    }

    var nodes = 0u;
    var done = false;
    loop {
        if (nodes >= params.node_budget) { break; }

        // The costly last-mark step stalls the whole subgroup, so a thread waits there until
        // 1/8 of the subgroup's searching threads arrive and they take it together. (Removed
        // without subgroup support.)
        // SUBGROUP_BEGIN
        let at_last = k == n - 1u;
        let last = subgroupBallot(at_last);
        let searching = subgroupBallot(true);
        let waiting = countOneBits(last.x) + countOneBits(last.y);
        if (at_last && waiting * 8u < countOneBits(searching.x) + countOneBits(searching.y)) {
            continue;
        }
        // SUBGROUP_END
        if (k == n - 1u) {
            // Last mark: only positions that measure the two smallest missing distances.
            let lo = lowest(&pos, k);
            let hi = limit(k, pos[2]);
            if (lo <= hi) {
                let missing = bits_and_not(half, widen(covs[k]));
                var cand = bits_range(lo, hi);
                let d0 = bits_lowest(missing);
                if (d0 != 0xFFFFFFFFu) {
                    cand = bits_and(cand, measuring(marks, d0));
                    let zero = Bits();
                    let pair = bits_or(bits_toggle(zero, d0), bits_toggle(zero, l - d0));
                    let d1 = bits_lowest(bits_and_not(missing, pair));
                    if (d1 != 0xFFFFFFFFu) { cand = bits_and(cand, measuring(marks, d1)); }
                }
                // Explicitly zeroed: a `var` declared in a loop without an initializer is not
                // reset on each iteration here.
                var good = Bits();
                for (var w = 0u; w < WORDS; w++) {
                    var bits = cand[w];
                    loop {
                        if (bits == 0u) { break; }
                        let p = w * 32u + countOneBits((bits & (0u - bits)) - 1u);
                        bits &= bits - 1u;
                        nodes += 1u;
                        if (bits_is_empty(bits_and_not(missing, new_distances(marks, rev, p)))) {
                            good = bits_toggle(good, p);
                        }
                    }
                }
                let count = bits_count(good);
                if (count > 0u) {
                    let first = reserve_results(count);
                    // No room left this pass: stop here and redo this mark next pass.
                    if (first == RESUME) { break; }
                    var slot_i = first;
                    for (var w = 0u; w < WORDS; w++) {
                        var bits = good[w];
                        loop {
                            if (bits == 0u) { break; }
                            let p = w * 32u + countOneBits((bits & (0u - bits)) - 1u);
                            bits &= bits - 1u;
                            for (var i = 0u; i < k; i++) { results[slot_i * n + i] = pos[i]; }
                            results[slot_i * n + k] = p;
                            slot_i += 1u;
                        }
                    }
                }
            }
        } else {
            // Try positions p = np..=limit; moving p by one shifts its new distances by one.
            let ck = covs[k];
            let hhalf = narrow(half);
            let lim = limit(k, pos[2]);
            let k1 = k + 1u;
            let r = n - k1;
            let bound = r * k1 + (r * (r - 1u)) / 2u;
            // A new segment of 1 must follow one of at least s_1 (the first step of the
            // reflection rule).
            var p = max(np, lowest(&pos, k));
            let one = pos[k - 1u] + 1u;
            let skip_one = k >= 3u && pos[k - 1u] - pos[k - 2u] < pos[2] - 1u;
            // Where the look-ahead bound applies, jump to the next allowed position (the bound
            // implies the counting bound, so the loop below descends there).
            if (uses_lookahead(k)) {
                var allow = allow1;
                if (k + 4u == n) { allow = allow3; }
                if (k + 3u == n) { allow = allow2; }
                if (skip_one) { allow = bits_and_not(allow, bits_toggle(Bits(), one)); }
                let next = bits_lowest(bits_and(allow, bits_range(p, lim)));
                p = select(lim + 1u, next, next != 0xFFFFFFFFu);
            }
            var up: Bits;
            var down: Bits;
            if (p <= lim) {
                up = bits_shr(rev, l - 1u - p);
                down = bits_shl(marks, l - p);
            }
            var descended = false;
            loop {
                if (p > lim) { break; }
                nodes += 1u;
                // Only distances up to l / 2 count, so only those words are compared.
                let nc = hbits_or(ck, narrow(bits_or(up, down)));
                if (hbits_missing(hhalf, nc) <= bound && !(skip_one && p == one)) {
                    pos[k] = p;
                    marks = bits_toggle(marks, p);
                    rev = bits_toggle(rev, l - 1u - p);
                    covs[k1] = nc;
                    if (uses_lookahead(k1)) {
                        let a = lookahead(marks, rev, nc, k1, lowest(&pos, k1), limit(k1, pos[2]), pos[2]);
                        if (k1 + 4u == n) { allow3 = a; } else if (k1 + 3u == n) { allow2 = a; } else { allow1 = a; }
                    }
                    k = k1;
                    np = p + 1u;
                    descended = true;
                    break;
                }
                up = bits_shl1(up);
                down = bits_shr1(down);
                p += 1u;
            }
            if (descended) { continue; }
        }

        // Backtrack.
        if (k == d) { done = true; break; }
        k -= 1u;
        np = pos[k] + 1u;
        marks = bits_toggle(marks, pos[k]);
        rev = bits_toggle(rev, l - 1u - pos[k]);
    }

    if (done) {
        finished[atomicAdd(&counters[3], 1u)] = slot;
    } else {
        state[base] = k;
        state[base + STATE_ROOT] = d;
        for (var i = 0u; i < k; i++) { state[base + 1u + i] = pos[i]; }
        // The host reads a next position for every mark from d to k.
        for (var i = d; i < k; i++) { state[base + STATE_NEXT + i] = pos[i] + 1u; }
        state[base + STATE_NEXT + k] = np;
    }

    let old = atomicAdd(&counters[1], nodes);
    if (old + nodes < old) { atomicAdd(&counters[2], 1u); }
}
