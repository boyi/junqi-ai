//! Bidirectional mobility on a single complete, **sampled** board.
//! Only expected changes over a common set of worlds reach move selection.
#[cfg(feature = "python")]
use super::fight;
use super::{generate, orient, Action, Board, BASES, CAMPS, FLAG};

pub const WIDTH: usize = 12;
pub type Features = [i32; WIDTH];
pub type Coefficients = [f64; WIDTH * 2];

fn side(board: &Board, p: usize, legal: &mut Vec<Action>) -> Features {
    generate(board, p, legal);
    let mut bits = [0u64; WIDTH];
    for &(i, j) in legal.iter() {
        if BASES.contains(&j) {
            continue;
        }
        let origin = 1u64 << i;
        let dest = 1u64 << j;
        let (from, to) = (orient(i, p), orient(j, p));
        let rank = board[i].abs();
        bits[0] |= origin;
        bits[1] |= dest;
        if board[j] != 0 {
            bits[2] |= dest;
        }
        if from < 30 {
            bits[3] |= origin;
            if CAMPS.contains(&i) {
                bits[4] |= origin;
            }
        }
        if to < 30 {
            bits[5] |= dest;
            bits[6] |= origin;
            if to < 10 {
                bits[7] |= dest;
            }
            if from >= 30 && from - to >= 10 {
                bits[8] |= origin;
            }
            if (7..=9).contains(&rank) {
                bits[9] |= dest;
            }
            if rank == 1 {
                bits[10] |= dest;
            }
            if board[j] != 0 {
                bits[11] |= dest;
            }
        }
    }
    bits.map(|set| set.count_ones() as i32)
}

pub fn features(board: &Board) -> Result<[Features; 2], &'static str> {
    if board.iter().any(|r| !(-FLAG..=FLAG).contains(r)) {
        return Err("expected a fully specified sample");
    }
    let mut legal = Vec::with_capacity(64);
    Ok([side(board, 0, &mut legal), side(board, 1, &mut legal)])
}

fn value(board: &Board, weights: &Coefficients, legal: &mut Vec<Action>) -> f64 {
    // After our candidate, black moves next. The first half describes the side
    // to move, the second half the waiting side. Return the score for red.
    let red = side(board, 0, legal);
    let black = side(board, 1, legal);
    (0..WIDTH)
        .map(|i| weights[WIDTH + i] * red[i] as f64 - weights[i] * black[i] as f64)
        .sum()
}

#[cfg(feature = "python")]
pub fn changes(
    view: Board,
    worlds: &[Board],
    actions: &[Action],
    weights: &Coefficients,
) -> Result<Vec<f64>, &'static str> {
    super::counter::validate(view, worlds, actions)?;
    if weights.iter().any(|w| !w.is_finite() || w.abs() > 4.0) {
        return Err("invalid mobility weights");
    }
    let mut delta = vec![0.0; actions.len()];
    let mut legal = Vec::with_capacity(64);
    for &board in worlds {
        // Use the same tempo on both sides of the difference. Stay-put is a
        // reference only, never an available action.
        let before = value(&board, weights, &mut legal);
        for (&(i, j), sum) in actions.iter().zip(delta.iter_mut()) {
            let mut next = board;
            next[i] = 0;
            next[j] = match fight(board[i], -board[j]) {
                0 | 1 => board[i],
                2 => board[j],
                _ => 0,
            };
            *sum += value(&next, weights, &mut legal) - before;
        }
    }
    for v in &mut delta {
        *v /= worlds.len() as f64;
    }
    Ok(delta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout;

    #[test]
    fn changing_seats_exchanges_features() {
        for seed in 0..16 {
            let b = layout([seed, seed + 9]);
            let mirrored: Board = std::array::from_fn(|i| -b[59 - i]);
            let [a, c] = features(&b).unwrap();
            assert_eq!(features(&mirrored).unwrap(), [c, a]);
            let w = std::array::from_fn(|i| (i % WIDTH) as f64);
            let mut scratch = vec![];
            assert_eq!(
                value(&b, &w, &mut scratch),
                -value(&mirrored, &w, &mut scratch)
            );
        }
        assert!(features(&[-13; 60]).is_err());
    }
}
