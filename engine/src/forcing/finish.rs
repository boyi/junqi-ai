//! Prove a common route to a known flag. Only our choices are filtered.
//! Interior ordering is deterministic so that rerunning the reached subtree
//! with the original allowance can always recover a witness.
use super::{Action, Board, Position, FLAG};
use crate::board::{reachable, BASES};
use std::sync::LazyLock;

pub(super) static DISTANCE: LazyLock<[[[u8; 60]; 2]; 2]> = LazyLock::new(|| {
    [1, 3].map(|flag| {
        [2, 1].map(|rank| {
            let mut d = [u8::MAX; 60];
            d[flag] = 0;
            let mut frontier = 1_u64 << flag;
            for k in 1..60 {
                let mut next = 0;
                for (i, x) in d.iter_mut().enumerate() {
                    if *x == u8::MAX
                        && !BASES.contains(&i)
                        && reachable(&[0; 60], i, rank) & frontier != 0
                    {
                        *x = k;
                        next |= 1_u64 << i;
                    }
                }
                if next == 0 {
                    break;
                }
                frontier = next;
            }
            d
        })
    })
});

struct Search {
    flag: usize,
    fuel: usize,
}

impl Search {
    fn choices(&self, p: &Position, depth: usize) -> Vec<Action> {
        let mut options = p.moves(0);
        if options.iter().any(|m| m.1 == self.flag) {
            options.retain(|m| m.1 == self.flag);
            return options;
        }
        let d = &DISTANCE[self.flag / 2];
        // Include a direct approach from any row, even a sideways move
        // from a camp onto the long railway. A missed option is unknown.
        let distance = |(i, j): Action| d[usize::from(p.board[i] == 1)][j];
        options.retain(|&m| usize::from(distance(m)) < depth);
        options.sort_unstable_by_key(|&m| (distance(m), p.board[m.1] != 0, m));
        options
    }

    fn prove(&mut self, p: &Position, a: Action, depth: usize) -> bool {
        if self.fuel == 0 {
            return false;
        }
        self.fuel -= 1;
        if a.1 == self.flag {
            return true;
        }
        p.every_outcome(a, |q| {
            let mut replies = q.moves(1);
            if replies.is_empty() {
                return true;
            }
            if depth == 1 || q.quiet >= 70 || replies.iter().any(|m| q.board[m.1] == FLAG) {
                return false;
            }
            replies.sort_unstable_by_key(|&(i, j)| (j != a.1, q.board[j] == 0, j >= 10, i, j));
            for reply in replies {
                if self.fuel == 0 {
                    return false;
                }
                self.fuel -= 1;
                if !q.every_outcome(reply, |r| {
                    r.quiet < 70
                        && self.fuel > 0
                        && self
                            .choices(r, depth - 1)
                            .into_iter()
                            .any(|m| self.prove(r, m, depth - 1))
                }) {
                    return false;
                }
            }
            true
        })
    }
}

pub fn choose(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    depth: usize,
    order: Vec<Action>,
    budget: usize,
) -> Result<(Option<Action>, usize), &'static str> {
    if !(1..=5).contains(&depth) || budget > 1000000 {
        return Err("invalid depth or budget");
    }
    let p = Position::new(board, ranks, quiet)?;
    let flag = p.flag().ok_or("expected a known flag")?;
    let mut s = Search { fuel: budget, flag };
    let mut candidates = s.choices(&p, depth);
    // No external preferences in a continuation. Root ordering may also
    // limit exploration to a prefix; every proposed action must be legal.
    if !order.is_empty() {
        let legal = p.moves(0);
        if order.iter().any(|m| !legal.contains(m)) {
            return Err("illegal attack");
        }
        candidates = order
            .into_iter()
            .filter(|m| candidates.contains(m))
            .collect();
    }
    let found = candidates.into_iter().find(|&m| s.prove(&p, m, depth));
    Ok((found, budget - s.fuel))
}
