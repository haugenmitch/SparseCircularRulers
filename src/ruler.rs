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

/// Whether `ruler` (canonical segments) is the one ruler the search keeps from its multiplier
/// orbit: no progression of marks with a step that is a unit of `Z_L` has more terms than
/// its leading run of 1s has marks (ALGORITHM.md, section 10).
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
/// a unit `u` of `Z_L` (`gcd(u, L) = 1`), sorted and without duplicates. Multiplying keeps a
/// ruler complete (ALGORITHM.md, section 10), so this turns the one ruler per orbit that the
/// search keeps into all of them.
pub fn expand_by_multipliers(rulers: &[Vec<u8>], length: u8) -> Vec<Vec<u8>> {
    let l = length as usize;
    // -u gives the reflection of u's ruler, so units up to L / 2 suffice.
    let units: Vec<usize> = (1..=l / 2).filter(|&u| gcd(u, l) == 1).collect();
    let mut out = std::collections::HashSet::new();
    for ruler in rulers {
        let mut marks = vec![0usize];
        for &s in &ruler[..ruler.len() - 1] {
            marks.push(marks.last().unwrap() + s as usize);
        }
        out.insert(ruler.clone());
        for &u in &units {
            let mut image: Vec<usize> = marks.iter().map(|&m| m * u % l).collect();
            image.sort_unstable();
            let segments: Vec<u8> = (0..image.len())
                .map(|i| (image.get(i + 1).map_or(l + image[0], |&next| next) - image[i]) as u8)
                .collect();
            out.insert(canonical(&segments));
        }
    }
    let mut out: Vec<Vec<u8>> = out.into_iter().collect();
    out.sort();
    out
}

/// Greatest common divisor.
pub fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Fewest segments a complete ruler of `length` can have (see ALGORITHM.md, section 1).
pub fn num_segments_lower_bound(length: u8) -> u8 {
    let n = (((length as f64 * 4.0 - 3.0).sqrt() + 1.0) / 2.0).ceil() as u8;
    // A ruler meeting the bound exactly is a perfect difference set of order n - 1, which
    // exists only for prime-power orders.
    let order = (n as u32).saturating_sub(1);
    if order > 1 && length as u32 == order * order + order + 1 && !is_prime_power(order) {
        n + 1
    } else {
        n
    }
}

/// Whether `q` is a power of a prime.
fn is_prime_power(mut q: u32) -> bool {
    if q < 2 {
        return false;
    }
    let p = (2..=q).find(|p| q % p == 0).unwrap();
    while q % p == 0 {
        q /= p;
    }
    q == 1
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(expand_by_multipliers(&[vec![1, 1, 2, 5]], 9).contains(&vec![1, 2, 2, 4]));
    }

    /// Length 13 has two rulers, and multiplying the marks of [1, 2, 6, 4] ({0, 1, 3, 9})
    /// by 2 gives {0, 2, 5, 6}, the other one.
    #[test]
    fn multipliers_give_whole_orbit() {
        assert_eq!(canonical(&[2, 3, 1, 7]), vec![1, 3, 2, 7]);
        assert_eq!(
            expand_by_multipliers(&[vec![1, 2, 6, 4]], 13),
            vec![vec![1, 2, 6, 4], vec![1, 3, 2, 7]]
        );
    }

    #[test]
    fn test_num_segments_lower_bound() {
        assert_eq!(num_segments_lower_bound(6), 3);
        assert_eq!(num_segments_lower_bound(13), 4);
        assert_eq!(num_segments_lower_bound(31), 6);
        // Perfect difference sets: orders 6, 10, and 12 are not prime powers; 7 and 8 are.
        assert_eq!(num_segments_lower_bound(43), 8);
        assert_eq!(num_segments_lower_bound(111), 12);
        assert_eq!(num_segments_lower_bound(157), 14);
        assert_eq!(num_segments_lower_bound(57), 8);
        assert_eq!(num_segments_lower_bound(73), 9);
        assert_eq!(num_segments_lower_bound(44), 8);
        assert_eq!(num_segments_lower_bound(3), 2);
        assert_eq!(num_segments_lower_bound(21), 5);
    }
}
