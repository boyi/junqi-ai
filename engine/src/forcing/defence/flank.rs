//! Test one more round against a subset of intruder ranks. Preserve the
//! shorter defence with the SAME reply, unless every other reply loses.
use super::{Action, Board, Position, FLAG};
use crate::BOMB;

pub fn certify(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    first: Action,
    cell: usize,
    protected: u16,
) -> Result<bool, &'static str> {
    let root = Position::new(board, ranks, quiet)?;
    if cell >= 60
        || protected == 0
        || protected & !ranks[cell] != 0
        || ranks[cell] >= 2 << BOMB
        || !root.moves(0).contains(&first)
    {
        return Err("invalid intruder or defence");
    }
    let mut fuel = 1_000_000;
    Ok(root.every_outcome(first, |away| {
        if away.quiet >= 70 {
            return true;
        }
        let live = away.board[cell] < 0;
        away.moves(1).into_iter().all(|attack| {
            if away.board[attack.1] == FLAG {
                return false;
            }
            let at = if attack.0 == cell { attack.1 } else { cell };
            away.every_outcome(attack, |home| {
                let replies = home.moves(0);
                if replies.is_empty() {
                    return false;
                }
                if home.quiet >= 70 {
                    return true;
                }
                // If the token died, protect all surviving possibilities.
                // No other token inherits its rank constraint.
                let mut branch = home.clone();
                if live && home.board[at] < 0 {
                    branch.ranks[at] &= protected;
                    if branch.ranks[at] == 0 {
                        return replies.into_iter().any(|m| home.holds(m, 1, &mut fuel));
                    }
                    branch.board[at] = -(branch.ranks[at].trailing_zeros() as i8);
                }
                if replies
                    .iter()
                    .any(|&m| home.holds(m, 1, &mut fuel) && branch.holds(m, 2, &mut fuel))
                {
                    return true;
                }
                // Only risk an earlier loss when no other move can escape.
                // A timeout on even one of the other moves vetoes the exception.
                let mut possible = replies
                    .into_iter()
                    .filter(|&m| !home.loses(m, 2, &mut fuel));
                let Some(only) = possible.next() else {
                    return false;
                };
                possible.next().is_none() && branch.holds(only, 2, &mut fuel)
            })
        })
    }))
}
