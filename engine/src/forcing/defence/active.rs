//! Keep two distinct pieces able to move, not just two destinations.
//! Each continuation is chosen after the public result of the enemy move.
use super::{Action, Board, Position, FLAG};

fn two(actions: &[Action]) -> bool {
    actions.iter().any(|a| a.0 != actions[0].0)
}

fn retain(root: &Position, m: Action, depth: usize, extra: bool, fuel: &mut usize) -> bool {
    if *fuel == 0 {
        return false;
    }
    *fuel -= 1;
    if depth == 1 && extra && !root.cover::<true>(m, 2, fuel) {
        return false;
    }
    root.every_outcome(m, |away| {
        if away.quiet >= 70 {
            return true;
        }
        let mut attacks = away.moves(1);
        if attacks.iter().any(|&(_, j)| away.board[j] == FLAG) {
            return false;
        }
        attacks.sort_unstable_by_key(|&(_, j)| (away.board[j] == 0, j < 50));
        attacks.into_iter().all(|a| {
            if *fuel == 0 {
                return false;
            }
            *fuel -= 1;
            let narrowed;
            let attacker = if away.detour(a) {
                narrowed = away.engineer_at(a.0);
                &narrowed
            } else {
                away
            };
            attacker.every_outcome(a, |home| {
                let mut moves = home.moves(0);
                if home.quiet >= 70 {
                    return !moves.is_empty();
                }
                if !two(&moves) {
                    return false;
                }
                if depth == 1 {
                    return true;
                }
                moves.sort_unstable_by_key(|&(_, j)| (j != a.1, home.board[j] != 0));
                moves
                    .into_iter()
                    .any(|b| retain(home, b, depth - 1, extra, fuel))
            })
        })
    })
}

pub fn active(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    actions: Vec<Action>,
    depth: usize,
    extra: bool,
) -> Result<Vec<bool>, &'static str> {
    if !(1..=2).contains(&depth) {
        return Err("expected one or two opposing turns");
    }
    let root = Position::new(board, ranks, quiet)?;
    let legal = root.moves(0);
    actions
        .into_iter()
        .map(|m| {
            if !legal.contains(&m) {
                return Err("illegal mobility candidate");
            }
            let mut fuel = 1_000_000;
            Ok(retain(&root, m, depth, extra, &mut fuel))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destinations_are_not_independent_pieces() {
        assert!(!two(&[]));
        assert!(!two(&[(11, 6), (11, 10)]));
        assert!(two(&[(11, 6), (10, 6)]));
    }

    #[test]
    fn deadline_fuel_and_terminal_priorities() {
        let mut b = [0; 60];
        b[56] = 12;
        b[3] = -12;
        b[11] = 4;
        b[28] = -13;
        let mut r = [0; 60];
        r[3] = 1 << 12;
        r[28] = 1 << 2;
        let m = (11, 10);
        assert_eq!(active(b, r, 0, vec![m], 1, false).unwrap(), vec![false]);
        assert_eq!(active(b, r, 69, vec![m], 2, true).unwrap(), vec![true]);
        assert_eq!(active(b, r, 68, vec![m], 2, false).unwrap(), vec![true]);
        let state = Position::new(b, r, 69).unwrap();
        assert!(!retain(&state, m, 2, true, &mut 0));
        assert!(active(b, r, 0, vec![m], 0, false).is_err());
        assert!(active(b, r, 0, vec![(11, 42)], 1, false).is_err());
        b[28] = 0;
        r[28] = 0;
        b[51] = -13;
        r[51] = 1 << 2;
        b[13] = 5;
        assert_eq!(active(b, r, 68, vec![m], 1, false).unwrap(), vec![false]);
    }
}
