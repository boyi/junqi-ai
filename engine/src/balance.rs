//! Balanced batches of hidden armies. No game or actual layout is an input.
//! Rows are original identities, columns are ranks. A zero forbids an edge.

use super::COUNTS;
use rand::{rngs::StdRng, Rng, SeedableRng};

type Weights = [[f64; 12]; 25];
const N: usize = 25;
const V: usize = N + 12;

// Iterative proportional fitting. The caller prunes edges which cannot occur
// in a complete assignment. Stop early on ordinary well-conditioned inputs.
fn project(x: &mut Weights) -> Result<(), &'static str> {
    if x.iter().flatten().any(|&w| !(0.0..=1.0).contains(&w)) {
        return Err("invalid rank probability");
    }
    for _ in 0..512 {
        let mut totals = [0.; 12];
        for row in x.iter_mut() {
            let sum = row.iter().sum::<f64>();
            if sum <= 0. {
                return Err("missing token support");
            }
            for (r, w) in row.iter_mut().enumerate() {
                *w /= sum;
                totals[r] += *w;
            }
        }
        let mut error = 0.;
        for (r, sum) in totals.into_iter().enumerate() {
            if sum <= 0. {
                return Err("missing rank support");
            }
            let count = COUNTS[r + 1] as f64;
            error += (count - sum).abs();
            for row in x.iter_mut() {
                row[r] *= count / sum;
            }
        }
        if error < 1e-8 {
            break;
        }
    }
    Ok(())
}

fn cell(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b) - N)
}

fn unlink(adj: &mut [u64; V], a: usize, b: usize) {
    adj[a] &= !(1 << b);
    adj[b] &= !(1 << a);
}

fn neighbor(mut bits: u64, rng: &mut StdRng) -> usize {
    for _ in 0..rng.gen_range(0..bits.count_ones()) {
        bits &= bits - 1;
    }
    bits.trailing_zeros() as usize
}

// Randomized dependent rounding on a bipartite graph. Only fractional
// entries participate. Each cycle changes alternate edges in opposite
// directions, preserving every margin and fixing at least one entry.
fn round(x: &mut Weights, n: usize, rng: &mut StdRng) -> Result<(), &'static str> {
    let mut adj = [0_u64; V];
    for (i, row) in x.iter().enumerate() {
        for (r, w) in row.iter().enumerate() {
            if w.fract() != 0. {
                adj[i] |= 1 << (r + N);
                adj[r + N] |= 1 << i;
            }
        }
    }
    let mut path = [0; V + 1];
    while let Some(start) = adj.iter().position(|&edges| edges != 0) {
        let mut seen = [V; V];
        let mut end = 0;
        path[0] = start;
        let begin = loop {
            let a = path[end];
            if seen[a] != V {
                break seen[a];
            }
            seen[a] = end;
            let mut choices = adj[a];
            if end > 0 {
                choices &= !(1 << path[end - 1]);
            }
            if choices == 0 {
                // Finite precision can leave a forest after the last cycle.
                // Verify *all* margins before releasing any assignment.
                let b = path[end - 1];
                let (i, r) = cell(a, b);
                x[i][r] = x[i][r].round();
                unlink(&mut adj, a, b);
                break end;
            }
            end += 1;
            path[end] = neighbor(choices, rng);
        };
        if begin == end {
            continue;
        }
        let edges = path[begin..=end].windows(2).enumerate();
        let mut steps = [1_f64; 2];
        for (k, pair) in edges.clone() {
            let (i, r) = cell(pair[0], pair[1]);
            let fraction = x[i][r].fract();
            steps[k % 2] = steps[k % 2].min(1. - fraction);
            steps[1 - k % 2] = steps[1 - k % 2].min(fraction);
        }
        let direction = usize::from(rng.gen::<f64>() * (steps[0] + steps[1]) < steps[0]);
        for (k, pair) in edges {
            let (i, r) = cell(pair[0], pair[1]);
            let w = &mut x[i][r];
            let up = k % 2 == direction;
            let gap = if up { 1. - w.fract() } else { w.fract() };
            if gap == steps[direction] {
                *w = if up { w.ceil() } else { w.floor() };
            } else {
                *w += if up {
                    steps[direction]
                } else {
                    -steps[direction]
                };
            }
            if w.fract() == 0. {
                unlink(&mut adj, pair[0], pair[1]);
            }
        }
    }
    let rows = x.iter().all(|row| row.iter().sum::<f64>() == n as f64);
    let columns =
        (0..12).all(|r| x.iter().map(|row| row[r]).sum::<f64>() == (n * COUNTS[r + 1]) as f64);
    if !rows || !columns {
        return Err("unbalanced quotas");
    }
    Ok(())
}

// Bisect integer quotas. Complementary halves have exactly the same
// margins. Each consecutive group of four also works for 020's value head.
fn split(
    mut x: Weights,
    n: usize,
    rng: &mut StdRng,
    out: &mut Vec<[u8; N]>,
) -> Result<(), &'static str> {
    if n == 1 {
        let world = x.map(|row| row.iter().position(|&w| w == 1.).unwrap() as u8 + 1);
        out.push(world);
        return Ok(());
    }
    let mut left = x.map(|row| row.map(|w| w * 0.5));
    round(&mut left, n / 2, rng)?;
    for (a, b) in x.iter_mut().flatten().zip(left.iter().flatten()) {
        *a -= *b;
    }
    split(left, n / 2, rng, out)?;
    split(x, n / 2, rng, out)
}

pub fn batch(mut x: Weights, n: usize, seed: u64) -> Result<Vec<[u8; N]>, &'static str> {
    if !n.is_power_of_two() || n > 128 {
        return Err("use a power of two between 1 and 128");
    }
    project(&mut x)?;
    for w in x.iter_mut().flatten() {
        *w *= n as f64;
    }
    let mut rng = StdRng::seed_from_u64(seed);
    round(&mut x, n, &mut rng)?;
    let mut out = Vec::with_capacity(n);
    split(x, n, &mut rng, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_and_batch_margins() {
        for n in [1, 2, 4, 16, 32, 128] {
            let x = [[1.; 12]; N];
            let worlds = batch(x, n, 38).unwrap();
            assert_eq!(worlds.len(), n);
            assert_eq!(worlds, batch(x, n, 38).unwrap());
            for world in &worlds {
                let mut counts = [0; 13];
                for &rank in world {
                    counts[rank as usize] += 1;
                }
                assert_eq!(counts, COUNTS);
            }
            for i in 0..N {
                for (rank, &slots) in COUNTS.iter().enumerate().skip(1) {
                    let count = worlds.iter().filter(|w| w[i] as usize == rank).count();
                    let expected = (n * slots) as f64 / N as f64;
                    assert!((count as f64 - expected).abs() < 1.);
                }
            }
        }
    }

    #[test]
    fn complementary_ranks_share_slots() {
        let mut x = [[0.; 12]; N];
        let mut token = 0;
        for (rank, &slots) in COUNTS.iter().enumerate().skip(1) {
            for _ in 0..slots {
                x[token][rank - 1] = 1.;
                token += 1;
            }
        }
        let exact = batch(x, 16, 4).unwrap();
        assert!(exact.iter().all(|world| *world == exact[0]));
        x[0][0] = 0.75;
        x[0][11] = 0.25;
        x[24][0] = 0.25;
        x[24][11] = 0.75;
        let worlds = batch(x, 16, 4).unwrap();
        for block in worlds.chunks(4) {
            assert_eq!(block.iter().filter(|w| w[0] == 12).count(), 1);
            for w in block {
                assert_eq!(w[0] + w[24], 13);
                assert_eq!(&w[1..24], &exact[0][1..24]);
            }
        }
    }

    #[test]
    fn invalid_inputs_never_release_partial_armies() {
        let mut x = [[1.; 12]; N];
        for n in [0, 3, 256] {
            assert!(batch(x, n, 1).is_err());
        }
        x[0][0] = f64::NAN;
        assert!(batch(x, 1, 1).is_err());
        x[0] = [0.; 12];
        assert!(batch(x, 1, 1).is_err());
        x[0][11] = 1.;
        x[1] = x[0];
        assert!(batch(x, 16, 1).is_err());
    }
}
