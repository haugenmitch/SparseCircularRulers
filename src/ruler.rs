//! Ruler facts used throughout: the canonical form and the segment-count lower bound.

/// Whether `ruler` (segments, starting with a 1) is the lexicographically smallest of its
/// rotations and reflections. Only those that start at a segment of 1 can be smaller.
pub fn is_canonical(ruler: &[u8]) -> bool {
    let n = ruler.len();
    for i in (0..n).filter(|&i| ruler[i] == 1) {
        let rotation_smaller = i > 0 && is_smaller(ruler, |j| ruler[(i + j) % n]);
        let reflection_smaller = is_smaller(ruler, |j| ruler[(i + n - j) % n]);
        if rotation_smaller || reflection_smaller {
            return false;
        }
    }
    true
}

/// Whether the sequence `other(0), other(1), ...` is lexicographically smaller than `ruler`.
fn is_smaller(ruler: &[u8], other: impl Fn(usize) -> u8) -> bool {
    for (j, &a) in ruler.iter().enumerate() {
        let b = other(j);
        if b != a {
            return b < a;
        }
    }
    false
}

/// The lexicographically smallest rotation or reflection of `ruler` (segments, one of them 1).
pub fn canonical(ruler: &[u8]) -> Vec<u8> {
    let n = ruler.len();
    // Every rotation is a window of the sequence doubled, and every reflection a window of
    // its reverse doubled. The smallest starts with 1, the smallest segment.
    let forward = [ruler, ruler].concat();
    let backward: Vec<u8> = forward.iter().rev().copied().collect();
    let mut best = &forward[..n];
    for doubled in [&forward, &backward] {
        for i in (0..n).filter(|&i| doubled[i] == 1) {
            best = best.min(&doubled[i..i + n]);
        }
    }
    best.to_vec()
}

/// Whether `ruler` (canonical segments) is one of the rulers the search keeps from its
/// multiplier orbit (at least one per orbit): no progression of marks with a step that is a
/// unit of `Z_L` has more terms than its leading run of 1s has marks (ALGORITHM.md, section 5).
pub fn is_orbit_representative(ruler: &[u8]) -> bool {
    let l: usize = ruler.iter().map(|&s| s as usize).sum();
    let run = ruler.iter().take_while(|&&s| s == 1).count();
    let mut is_mark = vec![false; l];
    let mut marks = Vec::with_capacity(ruler.len());
    let mut m = 0;
    for &s in ruler {
        is_mark[m] = true;
        marks.push(m);
        m += s as usize;
    }
    // Count each progression from its first term (the term before it is not a mark).
    for &a in &marks {
        for &b in &marks {
            let d = (b + l - a) % l;
            if d == 0 || gcd(d, l) != 1 || is_mark[(a + l - d) % l] {
                continue;
            }
            let (mut terms, mut x) = (1, a);
            while is_mark[(x + d) % l] && terms <= run + 1 {
                x = (x + d) % l;
                terms += 1;
            }
            if terms > run + 1 {
                return false;
            }
        }
    }
    true
}

/// Every canonical ruler of `length` obtained by multiplying the marks of one of `rulers` by
/// a unit `u` of `Z_L` (`gcd(u, L) = 1`), and the smallest ruler of each orbit, both sorted
/// and without duplicates. Multiplying keeps a ruler complete (ALGORITHM.md, section 5), so
/// this turns the few rulers per orbit that the search keeps into all of them.
pub fn expand_by_multipliers(rulers: &[Vec<u8>], length: u8) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let l = length as usize;
    // -u gives the reflection of u's ruler, so units up to L / 2 suffice.
    let units: Vec<usize> = (1..=l / 2).filter(|&u| gcd(u, l) == 1).collect();
    let mut all = std::collections::HashSet::new();
    let mut orbits = Vec::new();
    for ruler in rulers {
        // The images of a ruler are its whole orbit, so one already seen adds nothing.
        if all.contains(ruler) {
            continue;
        }
        let mut marks = vec![0usize];
        for &s in &ruler[..ruler.len() - 1] {
            marks.push(marks.last().unwrap() + s as usize);
        }
        let mut orbit = vec![ruler.clone()];
        for &u in &units {
            let mut image: Vec<usize> = marks.iter().map(|&m| m * u % l).collect();
            image.sort_unstable();
            let segments: Vec<u8> = (0..image.len())
                .map(|i| (image.get(i + 1).map_or(l + image[0], |&next| next) - image[i]) as u8)
                .collect();
            orbit.push(canonical(&segments));
        }
        orbits.push(orbit.iter().min().unwrap().clone());
        all.extend(orbit);
    }
    let mut all: Vec<Vec<u8>> = all.into_iter().collect();
    all.sort();
    orbits.sort();
    (all, orbits)
}

/// Greatest common divisor.
pub fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Fewest segments a complete ruler of `length` can have (see ALGORITHM.md, section 1).
pub fn num_segments_lower_bound(length: u8) -> u8 {
    let l = length as usize;
    let mut n = (((l as f64 * 4.0 - 3.0).sqrt() + 1.0) / 2.0).ceil() as usize;
    // A ruler meeting the bound exactly is a perfect difference set of order n - 1, and so
    // gives a projective plane of that order, which Bruck–Ryser–Chowla rules out for some.
    let order = n.saturating_sub(1);
    if order > 1 && l == order * order + order + 1 && no_plane_by_bruck_ryser_chowla(order) {
        n += 1;
    }
    while !residues_allow(l, n) {
        n += 1;
    }
    n as u8
}

/// Whether `n` marks could measure every distance of a circle of `l` once reduced mod each
/// divisor `d` of `l` (ALGORITHM.md, section 1). With `c_i` marks in residue `i`, the
/// ordered pairs whose difference is `r` mod `d` number `sum_i c_i c_{i+r}`, and they must
/// cover the `l / d` distances in that class.
fn residues_allow(l: usize, n: usize) -> bool {
    (2..=l / 2)
        .filter(|&d| l % d == 0)
        .all(|d| !residue_counts_impossible(l, n, d))
}

/// Steps of the residue enumeration per divisor before giving up (and allowing `n`). With
/// 2^20 all lengths up to 255 take 3.8 s together (at most 0.1 s each); 2^22 takes four
/// times as long and raises only length 154.
const RESIDUE_BUDGET: u64 = 1 << 20;

/// Whether no count vector `c` (`n` marks in the residues mod `d`) meets every class's
/// demand. Returns false if the enumeration runs out of budget.
fn residue_counts_impossible(l: usize, n: usize, d: usize) -> bool {
    let m = l / d;
    // Ordered pairs each class needs: its m distances, minus 0 in class 0. L / 2 is its own
    // reverse, so it takes both pairs (a, b) and (b, a): one more for its class.
    let mut need = vec![m; d];
    need[0] = m - 1;
    if l % 2 == 0 {
        need[l / 2 % d] += 1;
    }
    let mut counts = Residues {
        c: vec![0; d],
        need,
        n,
        budget: RESIDUE_BUDGET,
    };
    // A translation moves a largest class to residue 0, so c_0 is the largest count.
    for top in (n.div_ceil(d)..=n).rev() {
        counts.c[0] = top;
        if counts.fill(1, n - top, top, top * top) != Some(false) {
            return false;
        }
    }
    true
}

/// Enumeration state for `residue_counts_impossible`.
struct Residues {
    c: Vec<usize>,
    need: Vec<usize>,
    n: usize,
    budget: u64,
}

impl Residues {
    /// Tries every way to put `left` more marks in residues `i..` with at most `top` in each,
    /// given that the residues before `i` hold `squares` (the sum of their squared counts).
    /// Returns whether one meets every demand, or `None` when out of budget.
    fn fill(&mut self, i: usize, left: usize, top: usize, squares: usize) -> Option<bool> {
        if self.budget == 0 {
            return None;
        }
        self.budget -= 1;
        let d = self.c.len();
        if i == d {
            return Some(left == 0 && self.meets_demands());
        }
        // Pairs inside the classes cover class 0; even putting every remaining mark in as
        // few classes as possible may leave too few.
        let best = squares + (left / top) * top * top + (left % top).pow(2);
        if best < self.need[0] + self.n || (d - i) * top < left {
            return Some(false);
        }
        for v in (0..=left.min(top)).rev() {
            self.c[i] = v;
            if self.fill(i + 1, left - v, top, squares + v * v)? {
                return Some(true);
            }
        }
        self.c[i] = 0;
        Some(false)
    }

    /// Whether the counts give every class the ordered pairs it needs.
    fn meets_demands(&self) -> bool {
        let d = self.c.len();
        let squares: usize = self.c.iter().map(|&x| x * x).sum();
        if squares - self.n < self.need[0] {
            return false;
        }
        (1..=d / 2).all(|r| {
            let pairs: usize = (0..d).map(|i| self.c[i] * self.c[(i + r) % d]).sum();
            pairs >= self.need[r]
        })
    }
}

/// Whether the Bruck–Ryser–Chowla theorem rules out a projective plane of order `q`: it does
/// when `q` is 1 or 2 mod 4 and not a sum of two squares.
fn no_plane_by_bruck_ryser_chowla(q: usize) -> bool {
    let sum_of_two_squares = (0..=q).take_while(|a| a * a <= q).any(|a| {
        let b = ((q - a * a) as f64).sqrt() as usize;
        (b.saturating_sub(1)..=b + 1).any(|b| a * a + b * b == q)
    });
    matches!(q % 4, 1 | 2) && !sum_of_two_squares
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bound never exceeds the minimal segment counts found by exhaustive search for
    /// lengths 1 to 100 (OEIS A283297, which this program's results match).
    #[test]
    fn lower_bound_at_most_known_minimum() {
        const MINIMUM: [u8; 100] = [
            1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 5, 6, 6, 6, 6, 6, 6, 6, 7,
            7, 6, 7, 7, 7, 7, 7, 7, 8, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 8, 9,
            9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 9, 10, 10, 10, 10, 10, 10, 11, 11, 11,
            11, 11, 11, 11, 11, 11, 11, 11, 10, 11, 11, 12, 11, 12, 12, 12, 12, 12,
        ];
        for (i, &minimum) in MINIMUM.iter().enumerate().skip(2) {
            let length = i as u8 + 1;
            assert!(num_segments_lower_bound(length) <= minimum, "L={length}");
        }
    }

    #[test]
    fn test_is_canonical() {
        assert!(is_canonical(&[1, 1, 3, 6]));
        // A reflection and a rotation of [1, 1, 3, 6].
        assert!(!is_canonical(&[1, 1, 6, 3]));
        assert!(!is_canonical(&[1, 3, 6, 1]));

        // Symmetric rulers.
        assert!(is_canonical(&[1, 1, 2, 2]));
        assert!(!is_canonical(&[1, 2, 2, 1]));
        assert!(is_canonical(&[1, 2, 1, 2]));

        // Several 1s.
        assert!(is_canonical(&[1, 1, 2, 1, 1, 3]));
        assert!(!is_canonical(&[1, 1, 3, 1, 1, 2]));
    }

    /// At length 9, [1, 2, 2, 4] ({0, 1, 3, 5}) has the step-2 progression 1, 3, 5, longer than
    /// its run of one 1. Multiplying by 2⁻¹ = 5 turns it into {0, 5, 6, 7}, or [1, 1, 2, 5],
    /// which is kept and gives it back.
    #[test]
    fn keeps_one_ruler_per_orbit() {
        assert!(!is_orbit_representative(&[1, 2, 2, 4]));
        assert!(is_orbit_representative(&[1, 1, 2, 5]));
        assert!(
            expand_by_multipliers(&[vec![1, 1, 2, 5]], 9)
                .0
                .contains(&vec![1, 2, 2, 4])
        );
    }

    /// Length 13 has two rulers, and multiplying the marks of [1, 2, 6, 4] ({0, 1, 3, 9})
    /// by 2 gives {0, 2, 5, 6}, the other one. They are one orbit, named by its smallest
    /// ruler whichever one it is generated from.
    #[test]
    fn multipliers_give_whole_orbit() {
        assert_eq!(canonical(&[2, 3, 1, 7]), vec![1, 3, 2, 7]);
        assert_eq!(
            expand_by_multipliers(&[vec![1, 3, 2, 7]], 13),
            (
                vec![vec![1, 2, 6, 4], vec![1, 3, 2, 7]],
                vec![vec![1, 2, 6, 4]]
            )
        );
    }

    #[test]
    fn test_num_segments_lower_bound() {
        assert_eq!(num_segments_lower_bound(6), 3);
        assert_eq!(num_segments_lower_bound(13), 4);
        assert_eq!(num_segments_lower_bound(31), 6);
        // Perfect difference sets: Bruck–Ryser–Chowla rules out orders 6 and 14; residues mod 3
        // rule out order 10 (length 111); nothing proven here rules out order 12 (length 157).
        assert_eq!(num_segments_lower_bound(43), 8);
        assert_eq!(num_segments_lower_bound(211), 16);
        assert_eq!(num_segments_lower_bound(111), 12);
        assert_eq!(num_segments_lower_bound(157), 13);
        assert_eq!(num_segments_lower_bound(57), 8);
        assert_eq!(num_segments_lower_bound(73), 9);
        assert_eq!(num_segments_lower_bound(44), 8);
        assert_eq!(num_segments_lower_bound(3), 2);
        assert_eq!(num_segments_lower_bound(21), 5);
        // Residues: mod 2 at length 20, mod 3 at 30, mod 19 at 38.
        assert_eq!(num_segments_lower_bound(20), 6);
        assert_eq!(num_segments_lower_bound(30), 7);
        assert_eq!(num_segments_lower_bound(38), 8);
    }
}
