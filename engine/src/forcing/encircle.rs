//! Consider remote captures and quiet moves when pursuing the last enemy.
//! Only successful universal lines are used. A failed or capped search is unknown.
use super::{Action, Board, Position, FLAG, FLAG_BIT};
use crate::board::{road, CAMPS};

impl Position {
    fn finishes(&self, m: Action) -> bool {
        self.every_outcome(m, |after| after.moves(1).is_empty())
    }

    fn finish_exists(&self) -> bool {
        // A single road exit remains available unless we remove its source
        // or occupy an empty camp at the destination. An ordinary occupied
        // destination can still be attacked. Always allow taking the flag.
        let exit = self.moves(1).into_iter().find(|&(i, j)| road(i, j));
        self.moves(0).into_iter().any(|m| {
            if let Some((i, j)) = exit {
                if self.ranks[m.1] & FLAG_BIT == 0 && m.1 != i && !(m.1 == j && CAMPS.contains(&j))
                {
                    return false;
                }
            }
            self.finishes(m)
        })
    }

    fn closes(&self, m: Action, turns: usize, fuel: &mut usize) -> bool {
        if *fuel == 0 {
            return false;
        }
        *fuel -= 1;
        self.every_outcome(m, |away| {
            let mut replies = away.moves(1);
            if replies.is_empty() {
                return true;
            }
            if away.quiet >= 70 || replies.iter().any(|&(_, j)| away.board[j] == FLAG) {
                return false;
            }
            replies.sort_unstable_by_key(|&(_, j)| (!CAMPS.contains(&j), away.board[j] == 0));
            replies.into_iter().all(|reply| {
                if *fuel == 0 {
                    return false;
                }
                *fuel -= 1;
                away.every_outcome(reply, |next| {
                    if next.quiet >= 70 {
                        return false;
                    }
                    if turns == 2 {
                        return next.finish_exists();
                    }
                    let mut actions = next.moves(0);
                    actions.sort_unstable_by_key(|&(_, j)| next.board[j] == 0);
                    actions.into_iter().any(|a| next.closes(a, turns - 1, fuel))
                })
            })
        })
    }
}

pub fn lines(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    limit: usize,
) -> Result<(usize, Vec<Action>), &'static str> {
    if !(1..=3).contains(&limit) {
        return Err("expected one to three turns");
    }
    let s = Position::new(board, ranks, quiet)?;
    let mut actions = s.moves(0);
    actions.sort_unstable_by_key(|&(_, j)| (s.board[j] == 0, !CAMPS.contains(&j)));
    for turns in 1..=limit {
        let mut fuel = if turns == 3 { 4000 } else { usize::MAX };
        let mut wins = Vec::new();
        for &m in &actions {
            if fuel == 0 {
                break;
            }
            if if turns == 1 {
                s.finishes(m)
            } else {
                s.closes(m, turns, &mut fuel)
            } {
                wins.push(m);
            }
        }
        if !wins.is_empty() {
            return Ok((turns, wins));
        }
    }
    Ok((0, vec![]))
}
