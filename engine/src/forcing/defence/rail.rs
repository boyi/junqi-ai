//! Conditional risk against a single raider. The attacker always advances
//! to the furthest legal square on the prescribed route. Only the attacker's
//! rank is conditioned on. Our replies include attacks on other unknowns.
use super::{Action, Board, Position, FLAG, FLAG_BIT};

impl Position {
    fn breached(&self, m: Action, path: &[usize], fuel: &mut usize) -> bool {
        if *fuel == 0 || self.ranks[m.1] & FLAG_BIT != 0 {
            return false;
        }
        *fuel -= 1;
        self.every_outcome(m, |away| {
            let x = path[0];
            if away.quiet >= 70 || away.board[x] >= 0 {
                return false;
            }
            let actions = away.moves(1);
            let Some(k) = (1..path.len())
                .rev()
                .find(|&i| actions.contains(&(x, path[i])))
            else {
                return false;
            };
            let y = path[k];
            if away.board[y] == FLAG {
                return true;
            }
            away.every_outcome((x, y), |home| {
                if home.board[y] >= 0 || home.quiet >= 70 {
                    return false;
                }
                let mut replies = home.moves(0);
                replies.sort_unstable_by_key(|&(_, j)| j != y);
                replies
                    .into_iter()
                    .all(|a| home.breached(a, &path[k..], fuel))
            })
        })
    }
}

pub fn breach(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    m: Action,
    path: Vec<usize>,
    rank: i8,
    mut budget: usize,
) -> Result<bool, &'static str> {
    let mut root = Position::new(board, ranks, quiet)?;
    if !(2..=60).contains(&path.len())
        || path.iter().any(|&i| i >= 60)
        || board[path[path.len() - 1]] != FLAG
        || !(2..=9).contains(&rank)
        || ranks[path[0]] & (1 << rank) == 0
        || budget > 1_000_000
        || !root.moves(0).contains(&m)
    {
        return Err("invalid conditional route, rank, budget or move");
    }
    root.ranks[path[0]] = 1 << rank;
    root.board[path[0]] = -rank;
    Ok(root.breached(m, &path, &mut budget))
}

impl Position {
    // Only called on a generated opponent move. Use the current blockers,
    // including on a same-row trip around an occupied station.
    pub(super) fn detour(&self, (i, j): Action) -> bool {
        self.board[i] == -crate::board::ENGINEER
            && crate::board::reachable(&self.board, i, 2) & (1 << j) == 0
    }

    pub(super) fn engineer_at(&self, i: usize) -> Self {
        let mut p = self.clone();
        p.ranks[i] = 1 << crate::board::ENGINEER;
        p
    }
}

pub fn holds(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    m: Action,
) -> Result<bool, &'static str> {
    let root = Position::new(board, ranks, quiet)?;
    if !root.moves(0).contains(&m) {
        return Err("illegal proposed interception");
    }
    let mut fuel = 1_000_000;
    Ok(root.cover::<true>(m, 2, &mut fuel))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_officers_cannot_turn_then_win_combat() {
        let mut board = [0; 60];
        let mut ranks = [0; 60];
        board[56] = FLAG;
        board[3] = -FLAG;
        ranks[3] = FLAG_BIT;
        board[14] = -13;
        ranks[14] = (1 << 1) | (1 << 7);
        board[51] = 4;
        let p = Position::new(board, ranks, 0).unwrap();
        let attack = (14, 51);
        assert!(p.moves(1).contains(&attack));
        assert!(p.detour(attack));
        assert!(!p.detour((14, 29)));
        assert!(!p.every_outcome(attack, |q| q.board[51] == 4));
        assert!(p
            .engineer_at(14)
            .every_outcome(attack, |q| q.board[51] == 4));
    }

    #[test]
    fn blocked_straight_line_can_require_an_engineer() {
        let mut board = [0; 60];
        let mut ranks = [0; 60];
        board[56] = FLAG;
        board[3] = -FLAG;
        ranks[3] = FLAG_BIT;
        board[25] = -13;
        ranks[25] = (1 << 1) | (1 << 7);
        board[27] = 2;
        let p = Position::new(board, ranks, 0).unwrap();
        assert!(p.moves(1).contains(&(25, 29)));
        assert!(p.detour((25, 29)));
        assert!(!p.detour((25, 27)));
        assert!(p
            .engineer_at(25)
            .every_outcome((25, 29), |q| q.ranks[29] == (1 << 1)));
    }
}
