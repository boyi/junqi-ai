//! Short forcing lines on a single hypothetical board, viewed from side 0.
//! Limit only the attacker's moves. A defender can play any legal reply.

use super::{fight, Action, Board, Game, FLAG};

fn after(game: &Game, action: Action) -> Game {
    let mut next = game.clone();
    next.play(action).expect("generated legal move");
    next
}

fn can_stop(attack: &Game, j: usize) -> bool {
    attack.legal.iter().any(|&(a, b)| {
        attack.board[b] == -FLAG
            || (b == j && fight(attack.board[a], -attack.board[j]) != 2)
            || (attack.quiet == 69 && attack.board[b] == 0)
    })
}

fn forced(game: &Game, flag: usize, source: Option<usize>, depth: usize) -> bool {
    if let Some((winner, _)) = game.result {
        return winner == 1;
    }
    debug_assert_eq!(game.turn, 1);
    if let Some(x) = source {
        if game.board[x] >= 0 {
            return false;
        }
    }

    game.legal.iter().any(|&(i, j)| {
        if source.is_some_and(|x| x != i) {
            return false;
        }
        if j == flag {
            return true;
        }
        // First approach in the home three rows, then the flag's three
        // entrances. This deliberately omits longer detours and team attacks.
        if j < 45 || (depth == 2 && ![flag - 5, flag - 1, flag + 1].contains(&j)) {
            return false;
        }
        let attack = after(game, (i, j));
        if let Some((winner, _)) = attack.result {
            return winner == 1;
        }
        if attack.board[j] >= 0 {
            return false;
        }
        // The defender can race to the other flag, remove this attacker
        // or draw at the deadline. Check those replies first.
        if can_stop(&attack, j) {
            return false;
        }
        // No piece can interpose across a single road into headquarters.
        if [flag - 5, flag - 1, flag + 1].contains(&j) {
            return true;
        }
        debug_assert_eq!(depth, 3);
        attack
            .legal
            .iter()
            .all(|&reply| forced(&after(&attack, reply), flag, Some(j), depth - 1))
    })
}

// After the first approach, *any* enemy piece may take over. If the flag
// is not already hanging, there can only be one new immediate attacker.
// No move can interpose on its final road. A defence must remove it, win
// the flag race or run out the quiet clock.
fn finish(game: &Game, flag: usize) -> bool {
    if let Some((winner, _)) = game.result {
        return winner == 1;
    }
    debug_assert_eq!(game.turn, 1);
    if game.legal.iter().any(|&(_, j)| j == flag) {
        return true;
    }
    game.legal.iter().any(|&(i, j)| {
        if ![flag - 5, flag - 1, flag + 1].contains(&j) {
            return false;
        }
        let attack = after(game, (i, j));
        if let Some((winner, _)) = attack.result {
            return winner == 1;
        }
        attack.board[j] < 0 && !can_stop(&attack, j)
    })
}

fn relay(game: &Game, flag: usize) -> bool {
    if let Some((winner, _)) = game.result {
        return winner == 1;
    }
    if game.legal.iter().any(|&(_, j)| j == flag) {
        return true;
    }
    game.legal.iter().any(|&(i, j)| {
        if j < 45 {
            return false;
        }
        let attack = after(game, (i, j));
        if let Some((winner, _)) = attack.result {
            return winner == 1;
        }
        // Even capturing the lead attacker can clear the way for a
        // second piece. Test these replies early, never assume they save.
        for recapture in [true, false] {
            for &reply in &attack.legal {
                if (reply.1 == j) == recapture && !finish(&after(&attack, reply), flag) {
                    return false;
                }
            }
        }
        true
    })
}

fn inspect(
    board: Board,
    quiet: usize,
    actions: &[Action],
    attack: impl Fn(&Game, usize) -> bool,
) -> Result<Vec<bool>, &'static str> {
    if quiet >= 70 {
        return Err("invalid quiet clock");
    }
    let mut game = Game::start(board, 0)?;
    game.quiet = quiet;
    let flag = [56, 58]
        .into_iter()
        .find(|&i| board[i] == FLAG)
        .ok_or("missing own flag")?;
    actions
        .iter()
        .map(|&a| {
            let mut next = game.clone();
            next.play(a)?;
            Ok(attack(&next, flag))
        })
        .collect()
}

pub fn threats(board: Board, quiet: usize, actions: &[Action]) -> Result<Vec<bool>, &'static str> {
    inspect(board, quiet, actions, |g, f| forced(g, f, None, 3))
}

pub fn relays(board: Board, quiet: usize, actions: &[Action]) -> Result<Vec<bool>, &'static str> {
    inspect(board, quiet, actions, relay)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bomb_can_clear_the_mine_for_a_second_attacker() {
        let mut b = [0; 60];
        b[1] = -FLAG;
        b[58] = FLAG;
        b[57] = 11;
        b[59] = 11;
        b[53] = 11;
        b[54] = -10;
        b[48] = -5;
        b[52] = 2;
        b[33] = 2;
        let actions = [(33, 32)];
        assert_eq!(threats(b, 0, &actions), Ok(vec![false]));
        assert_eq!(relays(b, 0, &actions), Ok(vec![true]));
        // Now a legal race to the other flag refutes the combination.
        b[6] = 2;
        assert_eq!(relays(b, 0, &actions), Ok(vec![false]));
    }

    #[test]
    fn third_move_and_all_counterplays() {
        let mut b = [0; 60];
        b[56] = FLAG;
        b[1] = -FLAG;
        b[45] = -8;
        b[33] = 2;
        let moves = [(33, 32)];
        assert_eq!(threats(b, 0, &moves), Ok(vec![true]));
        // Our fifth quiet ply draws before their final flag capture.
        assert_eq!(threats(b, 65, &moves), Ok(vec![false]));
        b[46] = 10;
        assert_eq!(threats(b, 0, &moves), Ok(vec![false]));
        b[46] = 0;
        b[6] = 2;
        assert_eq!(threats(b, 0, &moves), Ok(vec![false]));
        assert!(threats(b, 70, &moves).is_err());
        assert!(threats(b, 0, &[(55, 42)]).is_err());
    }
}
