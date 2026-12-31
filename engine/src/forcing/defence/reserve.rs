//! How many replies remain safe after each observable enemy action?
//! Each list contains at most two witnesses. Fewer means we tried them all.

use super::{Action, Board, Position, FLAG};

pub type Branch = (Action, u8, Vec<Action>, Vec<Action>);

fn replies(home: &Position, fuel: &mut usize) -> Option<(Vec<Action>, Vec<Action>)> {
    let mut now = Vec::new();
    let mut later = Vec::new();
    for m in home.moves(0) {
        if now.len() < 2 && home.cover::<true>(m, 1, fuel) {
            now.push(m);
        }
        if home.cover::<true>(m, 2, fuel) {
            later.push(m);
        }
        // Timeouts must never be counted as a narrow exit or a trap.
        if *fuel == 0 {
            return None;
        }
        if now.len() == 2 && later.len() == 2 {
            break;
        }
    }
    (!now.is_empty()).then_some((now, later))
}

fn table(root: &Position, m: Action, mut fuel: usize) -> Option<Vec<Branch>> {
    let mut branches = Vec::new();
    let safe = root.every_outcome(m, |away| {
        for a in away.moves(1) {
            if away.board[a.1] == FLAG {
                return false;
            }
            let restricted;
            let attacker = if away.detour(a) {
                restricted = away.engineer_at(a.0);
                &restricted
            } else {
                away
            };
            if !attacker.every_outcome(a, |home| {
                let Some((short, long)) = replies(home, &mut fuel) else {
                    return false;
                };
                // Use the observable combat result. Unseen ranks that tie
                // on this observation have already been combined.
                let j = a.1;
                let outcome = if away.board[j] == 0 {
                    0
                } else if home.board[j] < 0 {
                    1
                } else if home.board[j] > 0 {
                    2
                } else {
                    3
                };
                branches.push((a, outcome, short, long));
                true
            }) {
                return false;
            }
        }
        true
    });
    (safe && !branches.is_empty()).then_some(branches)
}

pub fn reserve(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    m: Action,
) -> Result<Option<Vec<Branch>>, &'static str> {
    let root = Position::new(board, ranks, quiet)?;
    // The first pair must not end at the quiet deadline. Deeper nodes
    // use cover's normal handling of blockade before a draw.
    if quiet >= 68 || !root.moves(0).contains(&m) || board[m.1] != 0 {
        return Err("expected a legal early quiet move");
    }
    Ok(table(&root, m, 1_000_000))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_replies_are_capped_and_budget_failure_discards_the_table() {
        let mut board = [0; 60];
        let mut ranks = [0; 60];
        board[56] = FLAG;
        board[3] = -FLAG;
        ranks[3] = 1 << FLAG;
        board[16] = 3;
        board[51] = 11;
        board[13] = -13;
        ranks[13] = (1 << 1) | (1 << 5);
        let root = Position::new(board, ranks, 0).unwrap();
        let m = (16, 11);
        assert!(table(&root, m, 1).is_none());
        assert!(reserve(board, ranks, 68, m).is_err());
        assert!(reserve(board, ranks, 0, (16, 19)).is_err());
        let rows = reserve(board, ranks, 0, m).unwrap().unwrap();
        assert!(rows
            .iter()
            .all(|(_, _, a, b)| (1..=2).contains(&a.len()) && b.len() <= 2));
        assert!(rows
            .iter()
            .any(|&(a, result, _, ref long)| a == (13, 19) && result == 0 && long.is_empty()));
    }

    #[test]
    fn detour_battle_cannot_be_won_by_an_officer() {
        let mut board = [0; 60];
        let mut ranks = [0; 60];
        board[56] = FLAG;
        board[3] = -FLAG;
        ranks[3] = 1 << FLAG;
        board[14] = -13;
        ranks[14] = (1 << 1) | (1 << 7);
        board[51] = 4;
        board[37] = 5;
        let rows = reserve(board, ranks, 0, (37, 36)).unwrap().unwrap();
        let outcomes: Vec<_> = rows
            .iter()
            .filter(|b| b.0 == (14, 51))
            .map(|b| b.1)
            .collect();
        assert_eq!(outcomes, [2]);
    }
}
