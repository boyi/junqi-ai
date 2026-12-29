//! One common root action and a fixed target headquarters. The reenactment
//! after an enemy reply may choose any legal route to that same visible cell.
use super::{Action, Board, Game, FLAG};

fn outcome(root: &Game, action: Action, flag: usize) -> Result<Option<usize>, &'static str> {
    let mut child = root.clone();
    child.play(action)?;
    if let Some((winner, _)) = child.result {
        return Ok(Some(if winner == 0 { 0 } else { 1 }));
    }
    let mut access = true;
    for &reply in &child.legal {
        let mut next = child.clone();
        next.play(reply)?;
        if next.result.is_some_and(|(p, _)| p == 1) {
            return Ok(Some(2));
        }
        if next.result.is_some() || !next.legal.iter().any(|&(_, j)| j == flag) {
            access = false;
        }
    }
    Ok(access.then_some(if flag == 1 { 3 } else { 4 }))
}

// Counts: won immediately, drew immediately, opponent could finish in
// one, and access after *every* reply to the flag in HQ 1 or HQ 3.
pub fn evaluate(
    worlds: &[Board],
    quiet: usize,
    actions: &[Action],
) -> Result<Vec<[usize; 5]>, &'static str> {
    if worlds.is_empty() || quiet >= 70 || actions.is_empty() {
        return Err("expected live positions and actions");
    }
    let mut stats = vec![[0; 5]; actions.len()];
    for &board in worlds {
        if board
            .iter()
            .zip(worlds[0])
            .any(|(&x, y)| x.max(-1) != y.max(-1))
        {
            return Err("different public occupancy or own ranks");
        }
        let mut root = Game::start(board, 0)?;
        root.quiet = quiet;
        let flag = match (board[1] == -FLAG, board[3] == -FLAG) {
            (true, false) => 1,
            (false, true) => 3,
            _ => return Err("expected one opposing flag"),
        };
        for (&action, row) in actions.iter().zip(&mut stats) {
            if let Some(k) = outcome(&root, action, flag)? {
                row[k] += 1;
            }
        }
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_moving_camp_piece_may_threaten_either_flag_but_only_one_can_be_claimed() {
        let mut a = [0; 60];
        a[56] = FLAG;
        a[11] = 5;
        a[1] = -FLAG;
        a[3] = -2;
        a[25] = -1;
        let mut b = a;
        b.swap(1, 3);
        let m = [(11, 6)];
        assert_eq!(evaluate(&[a, b], 0, &m).unwrap(), vec![[0, 0, 0, 1, 0]]);
        assert_eq!(evaluate(&[a, b], 69, &m).unwrap(), vec![[0, 2, 0, 0, 0]]);
        assert_eq!(evaluate(&[a, b], 68, &m).unwrap(), vec![[0; 5]]);
    }

    #[test]
    fn a_blockade_precedes_the_draw() {
        let mut a = [0; 60];
        a[56] = FLAG;
        a[11] = 5;
        a[1] = -FLAG;
        assert_eq!(
            evaluate(&[a], 69, &[(11, 6)]).unwrap(),
            vec![[1, 0, 0, 0, 0]]
        );
    }
}
