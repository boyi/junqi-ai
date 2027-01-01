//! Two separate certificates. Failure to prove a forced loss never certifies
//! a defence. A missing defence need not mean the position is lost.

use super::{Action, Board, Position, FLAG, FLAG_BIT};
use crate::generate;

pub mod active;
pub mod approach;
pub mod column;
pub mod coverage;
pub mod flank;
pub mod joint;
pub mod rail;
pub mod reserve;

impl Position {
    // A move legal even for the highest possible rank is legal for all
    // remaining identities. This includes uncertain mines and rail turns.
    fn certain_replies(&self) -> Vec<Action> {
        let mut board = self.board;
        for (cell, &mask) in board.iter_mut().zip(&self.ranks) {
            if mask != 0 {
                *cell = -(15 - mask.leading_zeros() as i8);
            }
        }
        let mut actions = Vec::new();
        generate(&board, 1, &mut actions);
        actions
    }

    // Two ordinary one-edge moves with distinct starts and ends cannot both
    // disappear in one opposing turn. A capture can take one source. A quiet
    // move can occupy one destination. Vacating a square cannot close a road.
    fn independent_exits(&self) -> bool {
        let mut first: Option<Action> = None;
        for (i, j) in self.moves(0) {
            if !crate::board::road(i, j) {
                continue;
            }
            if let Some((x, y)) = first {
                if i != x && j != y {
                    return true;
                }
            } else {
                first = Some((i, j));
            }
        }
        false
    }

    // Our proposed move loses to a common opponent line within 'depth'
    // opposing turns. Do not assume the opponent knows an ambiguous outcome.
    fn loses(&self, m: Action, depth: usize, fuel: &mut usize) -> bool {
        if *fuel == 0 || self.ranks[m.1] & FLAG_BIT != 0 {
            return false;
        }
        *fuel -= 1;
        self.every_outcome(m, |away| {
            if away.quiet >= 70 {
                return false;
            }
            let mut attacks = away.certain_replies();
            if attacks.iter().any(|&(_, j)| away.board[j] == FLAG) {
                return true;
            }
            if depth == 1 && away.independent_exits() {
                return false;
            }
            // Limit only their attack. Missing a distant restriction or
            // a blockade weakens detection, never a positive certificate.
            attacks.retain(|&(_, j)| j >= 45 || away.board[j] > 0);
            attacks.sort_unstable_by_key(|&(_, j)| (j < 50, away.board[j] == 0));
            attacks.into_iter().any(|attack| {
                if *fuel == 0 {
                    return false;
                }
                *fuel -= 1;
                away.every_outcome(attack, |home| {
                    let mut replies = home.moves(0);
                    if replies.is_empty() {
                        return true;
                    }
                    if depth == 1 || home.quiet >= 70 {
                        return false;
                    }
                    replies.sort_unstable_by_key(|&(_, j)| (j != attack.1, j >= 5, j < 45));
                    replies
                        .into_iter()
                        .all(|reply| home.loses(reply, depth - 1, fuel))
                })
            })
        })
    }

    // The opponent can try ANY possible move. A defence must work for
    // every outcome, with the same follow-up for indistinguishable states.
    fn holds(&self, m: Action, depth: usize, fuel: &mut usize) -> bool {
        self.cover::<false>(m, depth, fuel)
    }

    // Keep the existing 061 and 094 policies reproducible. The 095 check
    // filters impossible combat outcomes before testing the next reply.
    fn cover<const TRACK: bool>(&self, m: Action, depth: usize, fuel: &mut usize) -> bool {
        if *fuel == 0 {
            return false;
        }
        *fuel -= 1;
        self.every_outcome(m, |away| {
            if away.quiet >= 70 {
                return true;
            }
            let mut attacks = away.moves(1);
            if attacks.iter().any(|&(_, j)| away.board[j] == FLAG) {
                return false;
            }
            if depth == 1 && away.independent_exits() {
                return true;
            }
            attacks.sort_unstable_by_key(|&(_, j)| (j < 50, away.board[j] == 0));
            attacks.into_iter().all(|attack| {
                if *fuel == 0 {
                    return false;
                }
                *fuel -= 1;
                let narrowed;
                let attacker = if TRACK && away.detour(attack) {
                    narrowed = away.engineer_at(attack.0);
                    &narrowed
                } else {
                    away
                };
                attacker.every_outcome(attack, |home| {
                    let mut replies = home.moves(0);
                    if replies.is_empty() {
                        return false;
                    }
                    if depth == 1 || home.quiet >= 70 {
                        return true;
                    }
                    replies.sort_unstable_by_key(|&(_, j)| (j != attack.1, j >= 5, j < 45));
                    replies
                        .into_iter()
                        .any(|reply| home.cover::<TRACK>(reply, depth - 1, fuel))
                })
            })
        })
    }
}

pub fn certify(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    actions: Vec<Action>,
    depth: usize,
    defence: bool,
) -> Result<Vec<bool>, &'static str> {
    if !(1..=3).contains(&depth) {
        return Err("expected one to three enemy turns");
    }
    let root = Position::new(board, ranks, quiet)?;
    let legal = root.moves(0);
    actions
        .into_iter()
        .map(|m| {
            if !legal.contains(&m) {
                return Err("illegal proposed defence");
            }
            let mut fuel = if depth == 3 { 16000 } else { usize::MAX };
            Ok(if defence {
                root.holds(m, depth, &mut fuel)
            } else {
                root.loses(m, depth, &mut fuel)
            })
        })
        .collect()
}

/// Longer checks and their continuations use an explicit budget.
/// A failed or exhausted search proves nothing.
pub fn extended(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    action: Action,
    depth: usize,
    defence: bool,
    budget: usize,
) -> Result<bool, &'static str> {
    if !(1..=5).contains(&depth) || budget > 1_000_000 {
        return Err("expected one to five replies and a bounded search");
    }
    let root = Position::new(board, ranks, quiet)?;
    if !root.moves(0).contains(&action) {
        return Err("illegal proposed defence");
    }
    let mut fuel = budget;
    Ok(if defence {
        root.holds(action, depth, &mut fuel)
    } else {
        root.loses(action, depth, &mut fuel)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_search_does_not_claim_a_result() {
        let mut board = [0; 60];
        let mut ranks = [0; 60];
        board[1] = -13;
        ranks[1] = FLAG_BIT;
        board[58] = FLAG;
        board[35] = 4;
        board[53] = -13;
        ranks[53] = 1 << 6;
        let position = Position::new(board, ranks, 0).unwrap();
        let m = (35, 30);
        assert!(!position.loses(m, 3, &mut 0));
        assert!(!position.holds(m, 3, &mut 0));
        assert_eq!(certify(board, ranks, 0, vec![m], 3, false), Ok(vec![true]));
        assert_eq!(certify(board, ranks, 0, vec![m], 3, true), Ok(vec![false]));
        assert_eq!(certify(board, ranks, 69, vec![m], 3, true), Ok(vec![true]));
    }

    #[test]
    fn railway_detour_is_not_a_direct_exit() {
        // A straight road across the centre is absent in files two and four.
        assert!(!crate::board::road(26, 31));
        assert!(!crate::board::road(28, 33));
        assert!(crate::board::road(27, 32));
        assert!(crate::board::road(42, 48));
    }
}
