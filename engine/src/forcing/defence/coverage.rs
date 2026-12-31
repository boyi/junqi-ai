//! Maximum number of sampled armies covered by ONE contingent two-turn policy.
//! The second decision observes both events, never an army index or opponent rank.

use super::{Action, Board, Position};
use crate::{Event, Game};
use std::collections::BTreeMap;

type Set = u16;
pub type Reply = (Event, Event, Vec<Action>);
// Survives one reply, two with perfect information, two with shared actions,
// and the admissible responses for that last set. Each bit represents one draw.
pub type Plan = (Set, Set, Set, Vec<Reply>);

// A road to an empty non-camp remains a legal exit if the opponent
// occupies it. A surviving mover can at least attack the new occupant.
// If this shortcut doesn't apply, play out the reply with the referee.
fn holds(game: &Game, m: Action) -> bool {
    use crate::board::{road, BASES, BOMB, CAMPS, FLAG};
    let mut away = game.clone();
    away.play(m).expect("generated friendly response");
    if away.result.is_some() {
        return true;
    }
    let j = m.1;
    let exit = (1..=BOMB).contains(&away.board[j])
        && !BASES.contains(&j)
        && (0..60).any(|k| road(j, k) && !CAMPS.contains(&k) && away.board[k] == 0);
    for &attack in &away.legal {
        if away.board[attack.1] == FLAG {
            return false;
        }
        if exit && attack.1 != j {
            continue;
        }
        let mut home = away.clone();
        home.play(attack).expect("generated enemy response");
        if matches!(home.result, Some((1, _))) {
            return false;
        }
    }
    true
}

#[derive(Default)]
struct Branch {
    seen: Set,
    covers: BTreeMap<Action, Set>,
}

impl Branch {
    fn add(&mut self, game: &Game, bit: Set) {
        self.seen |= bit;
        for &m in &game.legal {
            if holds(game, m) {
                *self.covers.entry(m).or_default() |= bit;
            }
        }
    }

    fn compatible(&self, set: Set) -> bool {
        let live = set & self.seen;
        live == 0 || self.covers.values().any(|&mask| mask & live == live)
    }
}

// A perfect-information defence exists if each army has at least one
// answer at every reachable observation. This upper bound is often tight.
fn solve(first: Set, branches: &[&Branch]) -> (Set, Set) {
    let upper = branches.iter().fold(first, |bits, b| {
        bits & (!b.seen | b.covers.values().fold(0, |a, &m| a | m))
    });
    let conflicts: Vec<_> = branches.iter().filter(|b| !b.compatible(upper)).collect();
    if conflicts.is_empty() {
        return (upper, upper);
    }
    // Any valid subset must choose a single response to a conflict. Worlds
    // in which that observation cannot arise need no response at this node.
    let mut best: Set = 0;
    let mut todo = vec![upper];
    let mut visited = vec![false; upper as usize + 1];
    while let Some(s) = todo.pop() {
        if s.count_ones() <= best.count_ones() || visited[s as usize] {
            continue;
        }
        visited[s as usize] = true;
        if let Some(b) = conflicts.iter().find(|b| !b.compatible(s)) {
            let mut children: Vec<_> = b.covers.values().map(|&m| s & (m | !b.seen)).collect();
            children.sort_unstable_by_key(|&m| (m.count_ones(), m));
            children.dedup();
            todo.extend(children);
        } else {
            best = s;
        }
    }
    (upper, best)
}

fn assess(games: &[Game], proposal: Action) -> Result<Plan, &'static str> {
    let mut groups = BTreeMap::<(Event, Event), Branch>::new();
    let mut first: Set = 0;
    'world: for (i, game) in games.iter().enumerate() {
        let bit = 1 << i;
        let mut away = game.clone();
        let before = away.play(proposal)?;
        // An own capture, an immobile opponent and a quiet draw are all safe.
        if away.result.is_none() {
            let mut live = Vec::new();
            for &m in &away.legal {
                let mut home = away.clone();
                let after = home.play(m)?;
                match home.result {
                    Some((1, _)) => continue 'world,
                    None => live.push((after, home)),
                    Some(_) => (),
                }
            }
            for (after, home) in live {
                groups.entry((before, after)).or_default().add(&home, bit);
            }
        }
        first |= bit;
    }
    let (upper, best) = solve(first, &groups.values().collect::<Vec<_>>());
    let mut replies = Vec::new();
    for ((before, after), b) in groups {
        let active = best & b.seen;
        if active == 0 {
            continue;
        }
        let valid: Vec<_> = b
            .covers
            .into_iter()
            .filter_map(|(m, mask)| (mask & active == active).then_some(m))
            .collect();
        if valid.is_empty() {
            return Err("missing common reply");
        }
        replies.push((before, after, valid));
    }
    Ok((first, upper, best, replies))
}

pub fn plans(
    view: Board,
    rows: Vec<[u16; 60]>,
    quiet: usize,
    actions: Vec<Action>,
) -> Result<Vec<Plan>, &'static str> {
    if rows.is_empty() || rows.len() > 16 {
        return Err("expected 1 to 16 complete samples");
    }
    let mut games = Vec::new();
    for row in rows {
        if row.iter().any(|m| m.count_ones() > 1) {
            return Err("expected singleton ranks");
        }
        let root = Position::new(view, row, quiet)?;
        if root.board.iter().filter(|&&p| p == -12).count() != 1 {
            return Err("expected a single enemy flag");
        }
        let mut game = Game::start(root.board, 0)?;
        game.quiet = quiet;
        games.push(game);
    }
    actions.into_iter().map(|m| assess(&games, m)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_shortcut_matches_full_referee() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(13801);
        let mut checked = 0;
        for _ in 0..20 {
            let mut g = Game::start(crate::board::layout(rng.gen()), 0).unwrap();
            while g.result.is_none() {
                let m = g.legal[rng.gen_range(0..g.legal.len())];
                if g.turn == 0 {
                    for quiet in [g.quiet, 68, 69] {
                        let mut home = g.clone();
                        home.quiet = quiet;
                        let mut away = home.clone();
                        away.play(m).unwrap();
                        let safe = away.legal.iter().all(|&a| {
                            let mut end = away.clone();
                            end.play(a).unwrap();
                            !matches!(end.result, Some((1, _)))
                        });
                        assert_eq!(holds(&home, m), safe);
                        checked += 1;
                    }
                }
                g.play(m).unwrap();
            }
        }
        assert!(checked > 1000);
    }

    #[test]
    fn conflicting_witnesses_must_share_actions() {
        let a = Branch {
            seen: 7,
            covers: BTreeMap::from([((1, 2), 3), ((1, 3), 4)]),
        };
        let b = Branch {
            seen: 11,
            covers: BTreeMap::from([((2, 3), 9), ((2, 4), 2)]),
        };
        let (upper, best) = solve(15, &[&a, &b]);
        assert_eq!(upper, 15);
        assert!(matches!(best, 9 | 12));
    }

    #[test]
    fn subsets_agree_with_exhaustive_enumeration() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(138);
        for _ in 0..300 {
            let first: Set = rng.gen_range(1..=255);
            let cases: Vec<_> = (0..6)
                .map(|_| {
                    let seen = rng.gen::<Set>() & first;
                    let covers = (0..rng.gen_range(0..6))
                        .map(|j| ((0, j), rng.gen::<Set>() & seen))
                        .collect();
                    Branch { seen, covers }
                })
                .collect();
            let (upper, got) = solve(first, &cases.iter().collect::<Vec<_>>());
            let valid = |s: Set| s & !first == 0 && cases.iter().all(|b| b.compatible(s));
            assert!(valid(got));
            assert_eq!(
                got.count_ones(),
                (0..=first)
                    .filter(|&s| valid(s))
                    .map(Set::count_ones)
                    .max()
                    .unwrap()
            );
            assert_eq!(upper, (0..8).map(|i| 1 << i).filter(|&b| valid(b)).sum());
        }
    }
}
