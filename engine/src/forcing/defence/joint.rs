//! A two-turn certificate on a finite collection of complete armies.
//! Our first move is quiet. At the next decision, group enemy responses
//! by the full public event (including combat and newly exposed flags).

use super::{Action, Board, Position};
use crate::{Event, Game};
use std::collections::BTreeMap;

fn holds(game: &Game, m: Action) -> bool {
    let position = Position {
        board: game.board,
        ranks: game.board.map(|r| if r < 0 { 1 << -r } else { 0 }),
        quiet: game.quiet,
    };
    let mut fuel = usize::MAX;
    position.holds(m, 1, &mut fuel)
}

/// Check all public responses and return the common moves for a requested
/// live event. An unseen event yields no advice even if the plan holds.
pub fn certify(
    view: Board,
    rows: Vec<[u16; 60]>,
    quiet: usize,
    proposal: Action,
    observed: Option<Event>,
) -> Result<(bool, Vec<Action>), &'static str> {
    if rows.is_empty() || view.get(proposal.1) != Some(&0) {
        return Err("expected complete samples and a quiet proposal");
    }
    let mut groups = BTreeMap::<Event, Vec<Game>>::new();
    for row in rows {
        if row.iter().any(|r| r.count_ones() > 1) {
            return Err("expected singleton ranks");
        }
        let root = Position::new(view, row, quiet)?;
        let mut away = Game::start(root.board, 0)?;
        away.quiet = quiet;
        away.play(proposal)?;
        if away.result.is_some() {
            continue;
        }
        for &reply in &away.legal {
            let mut home = away.clone();
            let event = home.play(reply)?;
            match home.result {
                Some((1, _)) => return Ok((false, vec![])),
                Some(_) => continue,
                None => groups.entry(event).or_default().push(home),
            }
        }
    }

    let mut safe = vec![];
    for (event, games) in groups {
        // Legal moves depend on own pieces and occupancy. All live states
        // after this event share them. Find a witness lazily unless the
        // caller needs all safe alternatives for the actual observation.
        let mut common = games[0]
            .legal
            .iter()
            .copied()
            .filter(|&m| games.iter().all(|g| holds(g, m)));
        let Some(first) = common.next() else {
            return Ok((false, vec![]));
        };
        if observed == Some(event) {
            safe.push(first);
            safe.extend(common);
        }
    }
    Ok((true, safe))
}

/// A third turn on an individual sampled board, used only to break ties.
/// Unfinished searches cannot decide a comparison in either direction.
pub fn third(
    view: Board,
    ranks: [u16; 60],
    quiet: usize,
    proposals: [Action; 2],
) -> Result<[Option<bool>; 2], &'static str> {
    if ranks.iter().any(|r| r.count_ones() > 1) {
        return Err("expected singleton ranks");
    }
    let root = Position::new(view, ranks, quiet)?;
    let legal = root.moves(0);
    if proposals
        .iter()
        .any(|m| !legal.contains(m) || view[m.1] != 0)
    {
        return Err("expected two legal quiet moves");
    }
    Ok(proposals.map(|m| search(&root, m, 512_000)))
}

fn search(root: &Position, m: Action, mut fuel: usize) -> Option<bool> {
    let safe = root.holds(m, 3, &mut fuel);
    (fuel > 0).then_some(safe)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_incomplete_or_merged_armies() {
        let mut board = [0; 60];
        board[56] = 12;
        board[1] = -13;
        board[20] = 3;
        let mut ranks = [0; 60];
        ranks[1] = (1 << 12) | (1 << 4);
        assert!(certify(board, vec![], 0, (20, 21), None).is_err());
        assert!(certify(board, vec![ranks], 0, (20, 21), None).is_err());
        ranks[1] = 1 << 12;
        assert!(certify(board, vec![ranks], 0, (20, 200), None).is_err());
        assert!(certify(board, vec![ranks], 70, (20, 21), None).is_err());
        assert_eq!(
            certify(board, vec![ranks], 0, (20, 21), None),
            Ok((true, vec![]))
        );
    }

    #[test]
    fn incomplete_third_turn_is_unknown() {
        let mut board = [0; 60];
        board[56] = 12;
        board[1] = -13;
        board[20] = 3;
        board[51] = -13;
        let mut ranks = [0; 60];
        ranks[1] = 1 << 12;
        ranks[51] = 1 << 5;
        let root = Position::new(board, ranks, 0).unwrap();
        assert_eq!(search(&root, (20, 21), 1), None);
        assert_eq!(search(&root, (20, 21), 100), Some(false));
        assert_eq!(
            third(board, ranks, 69, [(20, 21), (20, 25)]),
            Ok([Some(true); 2])
        );
        assert!(third(board, ranks, 69, [(20, 100), (20, 25)]).is_err());
    }

    #[test]
    fn actual_flag_capture_precedes_draw() {
        let mut board = [0; 60];
        board[56] = 12;
        board[1] = -13;
        board[20] = 3;
        board[51] = -13;
        let mut ranks = [0; 60];
        ranks[1] = 1 << 12;
        ranks[51] = 1 << 5;
        for (q, safe) in [(68, false), (69, true)] {
            assert_eq!(
                certify(board, vec![ranks], q, (20, 21), None),
                Ok((safe, vec![]))
            );
        }
    }
}
