//! Short forcing lines on a single hypothetical board, viewed from side 0.
//! Limit only the attacker's moves. A defender can play any legal reply.

use super::{fight, Action, Board, Game, FLAG};

fn after(game: &Game, action: Action) -> Game {
    let mut next = game.clone();
    next.play(action).expect("generated legal move");
    next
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
        if attack.legal.iter().any(|&(a, b)| {
            attack.board[b] == -FLAG
                || (b == j && fight(attack.board[a], -attack.board[j]) != 2)
                || (attack.quiet == 69 && attack.board[b] == 0)
        }) {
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

pub fn threats(board: Board, quiet: usize, actions: &[Action]) -> Result<Vec<bool>, &'static str> {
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
            Ok(forced(&next, flag, None, 3))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
