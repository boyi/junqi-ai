//! AND/OR search on a moving player's information set. Every enemy cell
//! carries a set of ranks, never a sampled rank. Losing correlations between
//! cells adds possible defences: it can hide a win but cannot prove a false one.

use super::{fight, generate, Action, Board, BASES, BOMB, FLAG};

pub mod defence;
pub mod finish;
pub mod route;

const FLAG_BIT: u16 = 1 << FLAG;
const MOBILE: u16 = (2 << BOMB) - 2;

#[derive(Clone)]
struct Position {
    // For move generation only, represent each enemy by its smallest rank.
    // An engineer reaches a superset of all regular destinations. A piece
    // appears immobile only if every remaining identity is immobile.
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
}

impl Position {
    fn new(mut board: Board, ranks: [u16; 60], quiet: usize) -> Result<Self, &'static str> {
        if quiet >= 70 || ![56, 58].iter().any(|&i| board[i] == FLAG) {
            return Err("expected live position with own flag");
        }
        for (i, x) in board.iter_mut().enumerate() {
            let mask = ranks[i];
            if mask & !(2 * FLAG_BIT - 2) != 0
                || (mask & FLAG_BIT != 0 && ![1, 3].contains(&i))
                || (*x == -FLAG && mask != FLAG_BIT)
                || (*x == -13 && mask == 0)
                || (![-13, -FLAG].contains(x) && (!(0..=FLAG).contains(x) || mask != 0))
            {
                return Err("expected masked enemy ranks");
            }
            if mask != 0 {
                *x = -(mask.trailing_zeros() as i8);
            }
        }
        if (ranks[1] | ranks[3]) & FLAG_BIT == 0 {
            return Err("no possible enemy flag");
        }
        Ok(Self {
            board,
            ranks,
            quiet,
        })
    }

    fn moves(&self, side: usize) -> Vec<Action> {
        let mut actions = Vec::new();
        generate(&self.board, side, &mut actions);
        actions
    }

    fn flag(&self) -> Option<usize> {
        match (self.ranks[1] & FLAG_BIT, self.ranks[3] & FLAG_BIT) {
            (FLAG_BIT, 0) => Some(1),
            (0, FLAG_BIT) => Some(3),
            _ => None,
        }
    }

    fn mobiles(&self) -> usize {
        self.board
            .iter()
            .enumerate()
            .filter(|&(i, &r)| (-BOMB..=-1).contains(&r) && !BASES.contains(&i))
            .count()
    }

    // Outcomes, not individual hidden ranks, partition the next decision.
    // Ignoring newly revealed flags and including non-engineers on a detour
    // are both conservative. The next real turn can use the extra evidence.
    fn every_outcome(&self, (i, j): Action, mut test: impl FnMut(&Self) -> bool) -> bool {
        let mut next = self.clone();
        let away = self.board[i] < 0;
        next.board[i] = 0;
        next.ranks[i] = 0;
        if self.board[j] == 0 {
            next.quiet += 1;
            next.board[j] = self.board[i];
            next.ranks[j] = self.ranks[i] & MOBILE;
            return test(&next);
        }
        next.quiet = 0;
        let mut outcomes = [0_u16; 5];
        let mut mask = if away {
            self.ranks[i] & MOBILE
        } else {
            self.ranks[j]
        };
        while mask != 0 {
            let r = mask.trailing_zeros() as i8;
            mask &= mask - 1;
            let result = if away {
                fight(r, self.board[j])
            } else {
                fight(self.board[i], r)
            };
            outcomes[result as usize] |= 1 << r;
        }
        for (result, ranks) in outcomes.into_iter().enumerate() {
            if ranks == 0 {
                continue;
            }
            if result == 4 {
                if away {
                    return false;
                }
                continue;
            }
            let enemy_survives = (away && result == 1) || (!away && result == 2);
            next.ranks[j] = if enemy_survives { ranks } else { 0 };
            next.board[j] = if enemy_survives {
                -(ranks.trailing_zeros() as i8)
            } else if result == 3 {
                0
            } else if away {
                self.board[j]
            } else {
                self.board[i]
            };
            if !test(&next) {
                return false;
            }
        }
        true
    }

    fn candidates(&self, depth: usize) -> Vec<Action> {
        let mut actions = self.moves(0);
        let flag = self.flag();
        if let Some(f) = flag {
            if actions.iter().any(|&(_, j)| j == f) {
                actions.retain(|&(_, j)| j == f);
                return actions;
            }
        }
        let few = self.mobiles() <= depth;
        // Limit only OUR plans. Last turn: take the deduced flag or remove
        // the last mobile enemy. Earlier turns allow a relay or a sacrifice.
        actions.retain(|&(_, j)| {
            (few && self.board[j] < 0 && !BASES.contains(&j)) || (depth > 1 && j < 5 * depth)
        });
        actions
    }

    fn wins(&self, action: Action, depth: usize, fuel: &mut usize) -> bool {
        if *fuel == 0 {
            return false;
        }
        *fuel -= 1;
        if self.flag() == Some(action.1) {
            return true;
        }
        self.every_outcome(action, |next| {
            let mut replies = next.moves(1);
            // The referee tests blockade before the quiet clock.
            if replies.is_empty() {
                return true;
            }
            if depth == 1 || next.quiet >= 70 {
                return false;
            }
            if replies.iter().any(|&(_, j)| next.board[j] == FLAG) {
                return false;
            }
            // Start with recaptures and threats to our headquarters. Even
            // quiet and remote replies must pass before accepting a plan.
            replies.sort_unstable_by_key(|&(_, j)| (j != action.1, j < 50, next.board[j] == 0));
            replies.into_iter().all(|reply| {
                *fuel > 0
                    && next.every_outcome(reply, |ours| {
                        ours.quiet < 70
                            && ours
                                .candidates(depth - 1)
                                .into_iter()
                                .any(|m| ours.wins(m, depth - 1, fuel))
                    })
            })
        })
    }
}

pub fn forcing(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    limit: usize,
) -> Result<(usize, Vec<Action>), &'static str> {
    if !(1..=4).contains(&limit) {
        return Err("expected one to four turns");
    }
    let root = Position::new(board, ranks, quiet)?;
    for depth in 1..=limit {
        // Only the longest initiation has a work limit. Its continuation
        // is searched without a cutoff when we reach the next real turn.
        let mut fuel = if depth == 4 { 2000 } else { usize::MAX };
        let choices: Vec<_> = root
            .candidates(depth)
            .into_iter()
            .filter(|&m| root.wins(m, depth, &mut fuel))
            .collect();
        if !choices.is_empty() {
            return Ok((depth, choices));
        }
    }
    Ok((0, Vec::new()))
}

/// Test each committed first move in the same sampled worlds. Recheck a
/// single common strategy on the union of all supporting rank domains. If
/// it fails, the separate wins may require incompatible follow-up moves.
pub fn support(
    board: Board,
    quiet: usize,
    worlds: Vec<Board>,
    choices: &[Action],
) -> Result<Vec<(usize, bool)>, &'static str> {
    if worlds.is_empty() {
        return Err("missing hypothetical formations");
    }
    let mut states = Vec::new();
    for sample in worlds {
        let mut ranks = [0; 60];
        for (i, &x) in sample.iter().enumerate() {
            if !(-FLAG..=FLAG).contains(&x) || (x >= 0 && x != board[i]) {
                return Err("wrong hypothetical board");
            }
            if x < 0 {
                ranks[i] = 1 << -x;
            }
        }
        let s = Position::new(board, ranks, quiet)?;
        if s.flag().is_none() {
            return Err("expected one sampled flag");
        }
        states.push(s);
    }
    let legal = states[0].moves(0);
    let mut estimates = Vec::new();
    for &m in choices {
        if legal.binary_search(&m).is_err() {
            return Err("illegal proposal");
        }
        let mut count = 0;
        let mut shared = [0; 60];
        for s in &states {
            let mut fuel = usize::MAX;
            if s.wins(m, 3, &mut fuel) {
                count += 1;
                for (set, ranks) in shared.iter_mut().zip(s.ranks) {
                    *set |= ranks;
                }
            }
        }
        let mut fuel = usize::MAX;
        let common = count > 0 && Position::new(board, shared, quiet)?.wins(m, 3, &mut fuel);
        estimates.push((count, common));
    }
    Ok(estimates)
}
