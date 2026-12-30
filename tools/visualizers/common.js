// Shared by index.html and solution_graph.html: ruler parsing, canonical forms, completeness,
// known minimal segment counts, and the one-edit relations between rulers.
'use strict';

// Minimal number of segments k for each length L, and the number of distinct minimal complete
// rulers (up to rotation and reflection) at L, from results/v0.11.0_gpu.json (L = 1..131).
// k for L = 1..100 matches OEIS A283297. Index is the length; index 0 is unused.
const KNOWN_MIN_SEGMENTS = [
    0,
    1, 2, 2, 3, 3, 3, 3, 4, 4, 4, // L=1..10
    4, 4, 4, 5, 5, 5, 5, 5, 5, 6, // L=11..20
    5, 6, 6, 6, 6, 6, 6, 6, 7, 7, // L=21..30
    6, 7, 7, 7, 7, 7, 7, 8, 7, 8, // L=31..40
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, // L=41..50
    8, 9, 9, 9, 9, 9, 8, 9, 9, 9, // L=51..60
    9, 9, 9, 9, 9, 10, 10, 10, 10, 10, // L=61..70
    10, 10, 9, 10, 10, 10, 10, 10, 10, 11, // L=71..80
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, // L=81..90
    10, 11, 11, 12, 11, 12, 12, 12, 12, 12, // L=91..100
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, // L=101..110
    12, 12, 12, 13, 13, 13, 12, 13, 13, 13, // L=111..120
    13, 13, 13, 13, 13, 13, 13, 13, 13, 13, // L=121..130
    13 // L=131
];
const KNOWN_SOLUTION_COUNTS = [
    0,
    1, 1, 1, 1, 2, 1, 1, 4, 7, 4, // L=1..10
    5, 2, 2, 25, 38, 16, 24, 9, 9, 186, // L=11..20
    1, 150, 187, 74, 90, 36, 27, 1, 2088, 1095, // L=21..30
    5, 552, 591, 240, 235, 65, 42, 11463, 12, 6585, // L=31..40
    7580, 3076, 3552, 961, 1741, 242, 322, 124, 42, 10, // L=41..50
    16, 24278, 30732, 13257, 13471, 3420, 6, 980, 1102, 312, // L=51..60
    300, 30, 72, 16, 8, 83226, 79079, 24272, 33077, 8749, // L=61..70
    9485, 2748, 4, 666, 670, 144, 165, 40, 39, 283128, // L=71..80
    369873, 122560, 130995, 48770, 38128, 12369, 12110, 2850, 3256, 840, // L=81..90
    6, 209, 130, 2417737, 36, 1008296, 1017376, 368109, 362205, 105960, // L=91..100
    120500, 42456, 35071, 10648, 9852, 2418, 2067, 990, 486, 100, // L=101..110
    84, 24, 56, 1874073, 1758174, 596834, 12, 195866, 205152, 71816, // L=111..120
    57915, 16830, 16000, 4065, 4200, 1368, 1113, 352, 175, 16, // L=121..130
    130 // L=131
];
const KNOWN_MAX_LENGTH = KNOWN_MIN_SEGMENTS.length - 1;

// Colors of the relations between rulers, used by both pages (the mch blue, green, yellow,
// purple, teal, and dim gray)
const EDIT_COLORS = {
    add: '#7cb2f0', split: '#7fe97f', permutation: '#f0e68c', orbit: '#c792ea', move: '#80cbc4', same: '#a8a8a8'
};

// Parse text such as "1, 2, 3", "[1 2 3]" or "1,2,3" into positive integer segments
function parseRuler(text) {
    const parts = text.replace(/[\[\]]/g, '').replace(/[,;\t]/g, ' ').trim().split(/\s+/).filter(p => p !== '');
    if (parts.length === 0) {
        throw new Error("Input string is empty. Please enter positive integers.");
    }
    return parts.map(part => {
        const value = Number(part);
        if (isNaN(value)) throw new Error(`"${part}" is not a valid number.`);
        if (!Number.isInteger(value)) throw new Error(`"${part}" is not an integer. Only integers are allowed.`);
        if (value <= 0) throw new Error(`"${part}" is not a positive integer. Segments must be greater than zero.`);
        return value;
    });
}

// Start and direction (1 or -1) of the lexicographically smallest rotation or reflection.
// It starts with the smallest segment, so only rotations starting there are compared.
function canonicalOrder(seg) {
    const n = seg.length;
    let min = Infinity;
    for (let i = 0; i < n; i++) if (seg[i] < min) min = seg[i];
    let bestStart = -1, bestDir = 1;
    for (let s = 0; s < n; s++) {
        if (seg[s] !== min) continue;
        for (let d = 1; d >= -1; d -= 2) {
            if (bestStart < 0) { bestStart = s; bestDir = d; continue; }
            let c = 0;
            for (let i = 1; i < n && c === 0; i++) {
                c = seg[(s + d * i + n) % n] - seg[(bestStart + bestDir * i + n) % n];
            }
            if (c < 0) { bestStart = s; bestDir = d; }
        }
    }
    return [bestStart, bestDir];
}

// Canonical form as an array, such as [1, 2, 3]
function canonicalForm(seg) {
    const n = seg.length;
    const [start, dir] = canonicalOrder(seg);
    const out = [];
    for (let i = 0; i < n; i++) out.push(seg[(start + dir * i + n) % n]);
    return out;
}

// Canonical form as text, such as '1,2,3'
function canonicalKey(seg) {
    const n = seg.length;
    const [start, dir] = canonicalOrder(seg);
    let key = '';
    for (let i = 0; i < n; i++) key += (i ? ',' : '') + seg[(start + dir * i + n) % n];
    return key;
}

// Dictionary order of two segment lists of the same length
function compareSequences(a, b) {
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) return a[i] - b[i];
    }
    return 0;
}

function gcd(a, b) {
    while (b) [a, b] = [b, a % b];
    return a;
}

// The multiplier orbit of a ruler (ALGORITHM.md, section 5): multiplying every mark by a unit u
// of L (gcd(u, L) = 1) keeps a ruler complete, and -u gives the mirror image of u's ruler, so
// the units 1..L/2 reach every canonical ruler of the orbit. Returns the members, each the
// canonical ruler with the units that map `ruler` to it, sorted with the representative (the
// smallest, as the solver records it) first, and the size of an orbit without extra symmetry.
function multiplierOrbit(ruler) {
    const L = ruler.reduce((sum, s) => sum + s, 0);
    const marks = [0];
    for (let i = 0; i + 1 < ruler.length; i++) marks.push(marks[i] + ruler[i]);
    const byKey = new Map();
    let fullSize = 0;
    for (let u = 1; u <= Math.max(1, Math.floor(L / 2)); u++) {
        if (gcd(u, L) !== 1) continue;
        fullSize++;
        const image = marks.map(m => m * u % L).sort((a, b) => a - b);
        const segments = image.map((m, i) => (i + 1 < image.length ? image[i + 1] : L + image[0]) - m);
        const key = canonicalKey(segments);
        if (!byKey.has(key)) byKey.set(key, { ruler: key.split(',').map(Number), key, units: [] });
        byKey.get(key).units.push(u);
    }
    const members = Array.from(byKey.values()).sort((a, b) => compareSequences(a.ruler, b.ruler));
    return { members, fullSize };
}

// Whether every distance 1..L-1 is measured by an arc of consecutive segments. Arcs of c and
// k-c segments measure d and L-d, so only arcs of fewer than k segments and d <= L/2 are checked.
function isComplete(ruler) {
    const k = ruler.length;
    let L = 0;
    for (const segment of ruler) L += segment;
    if (L <= 1) return false;
    const half = Math.floor(L / 2);
    const seen = new Uint8Array(half + 1);
    let missing = half;
    for (let start = 0; start < k; start++) {
        let sum = 0;
        for (let count = 1; count < k; count++) {
            sum += ruler[(start + count - 1) % k];
            const d = Math.min(sum, L - sum);
            if (!seen[d]) {
                seen[d] = 1;
                if (--missing === 0) return true;
            }
        }
    }
    return false;
}

// Counting lower bound: k segments measure at most k(k-1) distances, so k(k-1) + 1 >= L
function lowerBound(L) {
    return Math.ceil((Math.sqrt(4 * L - 3) + 1) / 2);
}

function upperBound(L) {
    return L <= 4 ? lowerBound(L) : Math.floor(Math.sqrt(2 * L));
}

// "Yes", "No" or "Maybe": whether a ruler with k segments and length L is minimal
function minimality(L, k, complete) {
    if (!complete) return "No";
    if (L <= KNOWN_MAX_LENGTH) return k === KNOWN_MIN_SEGMENTS[L] ? "Yes" : "No";
    if (k === lowerBound(L)) return "Yes";
    if (k > upperBound(L)) return "No";
    return "Maybe";
}

// Calls visit(candidate, edit, i, a) for every ruler one edit away from `ruler`, for the edits
// named in `edits` (same names as visualizations/ruler_data.py, which uses add and split):
//   add:       segment i grows by 1                          (L+1, same k)
//   split:     segment i = s becomes a, s+1-a for a = 1..s   (L+1, k+1)
//   subtract:  segment i shrinks by 1 (undoes add)           (L-1, same k)
//   merge:     segments i, i+1 = a, b become a+b-1 (undoes split; a is segment i) (L-1, k-1)
//   samesplit: segment i = s becomes a, s-a for a = 1..s-1   (same L, k+1)
//   samemerge: segments i, i+1 become their sum              (same L, k-1)
// Candidates are not canonical; rotations of the result are the same ruler.
function forEachEdit(ruler, edits, visit) {
    const k = ruler.length;
    const replaced = (i, values) => ruler.slice(0, i).concat(values, ruler.slice(i + 1));
    // The ruler with segments i and i+1 (cyclically) replaced by one segment
    const merged = (i, value) => {
        const out = [value];
        for (let t = 2; t < k; t++) out.push(ruler[(i + t) % k]);
        return out;
    };
    for (let i = 0; i < k; i++) {
        const s = ruler[i], next = ruler[(i + 1) % k];
        if (edits.add) visit(replaced(i, [s + 1]), 'add', i, s + 1);
        if (edits.split) for (let a = 1; a <= s; a++) visit(replaced(i, [a, s + 1 - a]), 'split', i, a);
        if (edits.subtract && s > 1) visit(replaced(i, [s - 1]), 'subtract', i, s - 1);
        if (edits.merge && k > 1) visit(merged(i, s + next - 1), 'merge', i, s);
        if (edits.samesplit) for (let a = 1; a < s; a++) visit(replaced(i, [a, s - a]), 'samesplit', i, a);
        if (edits.samemerge && k > 1) visit(merged(i, s + next), 'samemerge', i, s);
    }
}

// Text for an edit reported by forEachEdit, using segment names s0..s(k-1)
function describeEdit(ruler, edit, i, a) {
    const k = ruler.length, s = ruler[i], j = (i + 1) % k;
    switch (edit) {
        case 'add': return `Add 1 to s${i}`;
        case 'subtract': return `Subtract 1 from s${i}`;
        case 'split': return `Split s${i} (${s}) into ${a} and ${s + 1 - a} (adds 1)`;
        case 'merge': return `Merge s${i} and s${j} into ${s + ruler[j] - 1} (subtracts 1)`;
        case 'samesplit': return `Split s${i} (${s}) into ${a} and ${s - a}`;
        case 'samemerge': return `Merge s${i} and s${j} into ${s + ruler[j]}`;
    }
}

// Color of an edit: an edit and its inverse share the color of the forward edit
function editColor(edit) {
    return { add: EDIT_COLORS.add, subtract: EDIT_COLORS.add, split: EDIT_COLORS.split, merge: EDIT_COLORS.split }[edit]
        || EDIT_COLORS.same;
}

function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, char =>
        ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' })[char]);
}
