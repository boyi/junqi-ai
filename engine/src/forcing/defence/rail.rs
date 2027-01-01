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

/// A quiet move may give an unobserved engineer a tempo to leave cover,
/// get onto a rail, remove the flag guard and take the flag. Check all our
/// legal counterplays, including interference before the second rail move.
pub fn sorties(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    m: Action,
) -> Result<Vec<Action>, &'static str> {
    use crate::board::{ENGINEER, MINE};
    let root = Position::new(board, ranks, quiet)?;
    if !root.moves(0).contains(&m) || board[m.1] != 0 {
        return Err("expected a legal quiet move");
    }
    let flag = board
        .iter()
        .position(|&x| x == FLAG)
        .ok_or("missing flag")?;
    if ![56, 58].contains(&flag) || board.iter().filter(|&&r| r == FLAG).count() != 1 {
        return Err("invalid flag placement");
    }
    let gate = flag - 5;
    let mut result = Vec::new();
    if quiet >= 66 || !matches!(board[gate], 0 | MINE) {
        return Ok(result);
    }
    root.every_outcome(m, |away| {
        let attacks = away.moves(1);
        for &(x, y) in &attacks {
            if x >= 30
                || y >= 30
                || away.board[y] != 0
                || away.ranks[x] & (1 << ENGINEER) == 0
                || attacks.contains(&(x, gate))
            {
                continue;
            }
            let mut b = away.board;
            b[x] = 0;
            b[y] = -ENGINEER;
            if crate::board::reachable(&b, y, ENGINEER) & (1 << gate) == 0 {
                continue;
            }
            // Position uses the least possible rank per square. Conditioning
            // this one attacker never conditions the defence below.
            let mut fuel = 30_000;
            if root
                .engineer_at(x)
                .breached(m, &[x, y, gate, flag], &mut fuel)
            {
                result.push((x, y));
            }
        }
        true
    });
    Ok(result)
}

/// Regenerate the same kind of certificate at each actual decision.
/// A winding rail movement is evidence even if the moved piece survives.
pub fn interceptions(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    actions: Vec<Action>,
    depth: usize,
) -> Result<Vec<bool>, &'static str> {
    if !(1..=3).contains(&depth) {
        return Err("expected one to three opponent turns");
    }
    let root = Position::new(board, ranks, quiet)?;
    let legal = root.moves(0);
    actions
        .into_iter()
        .map(|m| {
            if !legal.contains(&m) {
                return Err("illegal proposed interception");
            }
            let mut fuel = 1_000_000;
            Ok(root.cover::<true>(m, depth, &mut fuel))
        })
        .collect()
}

/// Whether this move covers every public attack within the horizon.
/// An exhausted search cannot establish that a defence is missing. Even
/// an exact failure on the final node is conservatively reported as unknown.
pub fn coverage_status(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    action: Action,
    depth: usize,
    mut fuel: usize,
) -> Result<Option<bool>, &'static str> {
    if !(1..=3).contains(&depth) || !(1..=1_000_000).contains(&fuel) {
        return Err("invalid coverage horizon or budget");
    }
    let root = Position::new(board, ranks, quiet)?;
    if !root.moves(0).contains(&action) {
        return Err("illegal coverage proposal");
    }
    let held = root.cover::<true>(action, depth, &mut fuel);
    Ok((held || fuel > 0).then_some(held))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_exhaustion_is_not_a_refutation() {
        let mut board = [0; 60];
        let mut ranks = [0; 60];
        board[56] = FLAG;
        board[3] = -FLAG;
        ranks[3] = FLAG_BIT;
        board[6] = 4;
        let m = (6, 5);
        assert_eq!(coverage_status(board, ranks, 0, m, 1, 1), Ok(Some(true)));
        board[51] = -13;
        ranks[51] = 1 << 2;
        assert_eq!(coverage_status(board, ranks, 0, m, 1, 1), Ok(None));
        assert_eq!(coverage_status(board, ranks, 0, m, 1, 2), Ok(Some(false)));
        for bad in [0, 1_000_001] {
            assert!(coverage_status(board, ranks, 0, m, 2, bad).is_err());
        }
        assert!(coverage_status(board, ranks, 0, (5, 6), 2, 10).is_err());
    }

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

    #[test]
    fn staging_needs_an_engineer_and_time_to_get_there() {
        let mut board = [0; 60];
        let mut ranks = [0; 60];
        board[56] = FLAG;
        board[3] = -FLAG;
        ranks[3] = FLAG_BIT;
        board[51] = 11;
        board[16] = 3;
        board[13] = -13;
        ranks[13] = (1 << 1) | (1 << 5);
        let m = (16, 11);
        let raids = sorties(board, ranks, 0, m).unwrap();
        assert!(raids.contains(&(13, 19)));
        assert!(sorties(board, ranks, 0, (16, 15)).unwrap().is_empty());
        assert!(sorties(board, ranks, 66, m).unwrap().is_empty());
        assert!(sorties(board, ranks, 0, (16, 19)).is_err());
        for depth in [0, 4] {
            assert!(interceptions(board, ranks, 0, vec![m], depth).is_err());
        }
        assert!(interceptions(board, ranks, 0, vec![m], 3).unwrap() == [false]);
        assert_eq!(
            interceptions(board, ranks, 0, vec![m], 2).unwrap(),
            [holds(board, ranks, 0, m).unwrap()]
        );
        ranks[13] = 1 << 5;
        assert!(sorties(board, ranks, 0, m).unwrap().is_empty());
        board[13] = -5;
        assert!(sorties(board, ranks, 0, m).is_err());
    }
}
