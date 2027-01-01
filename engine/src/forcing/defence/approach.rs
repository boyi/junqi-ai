//! Include quiet approaches in the opponent's forcing lines. Distances order
//! attempts only. A search that runs out of fuel never establishes a loss.
use super::{Action, Board, Position, FLAG, FLAG_BIT};
use crate::board::{reachable, BASES};
use std::collections::HashMap;
use std::sync::LazyLock;

// Empty-board distances for non-engineers. Unlike row distance these also
// prioritize moving sideways onto a railway. Here they only order moves.
// The single-officer model in column also requires a timely flag approach.
pub(super) static DISTANCE: LazyLock<[[u8; 60]; 2]> = LazyLock::new(|| {
    [56, 58].map(|goal| {
        let mut dist = [u8::MAX; 60];
        dist[goal] = 0;
        let mut frontier = 1_u64 << goal;
        for step in 1..60 {
            let mut next = 0;
            for (i, value) in dist.iter_mut().enumerate() {
                if *value == u8::MAX
                    && !BASES.contains(&i)
                    && reachable(&[0; 60], i, 2) & frontier != 0
                {
                    *value = step;
                    next |= 1_u64 << i;
                }
            }
            if next == 0 {
                break;
            }
            frontier = next;
        }
        dist
    })
});

type Key = (Board, [u16; 60], usize, usize);

struct Search {
    fuel: usize,
    goal: usize,
    cache: HashMap<Key, bool>,
}

impl Search {
    fn lost(&mut self, home: &Position, action: Action, depth: usize) -> bool {
        if self.fuel == 0 || home.ranks[action.1] & FLAG_BIT != 0 {
            return false;
        }
        self.fuel -= 1;
        home.every_outcome(action, |away| {
            if away.quiet >= 70 {
                return false;
            }
            let key = (away.board, away.ranks, away.quiet, depth);
            if depth > 1 {
                if let Some(&answer) = self.cache.get(&key) {
                    return answer;
                }
            }
            let answer = self.attack(away, depth);
            if depth > 1 && self.fuel > 0 && self.cache.len() < 8192 {
                self.cache.insert(key, answer);
            }
            answer
        })
    }

    fn attack(&mut self, away: &Position, depth: usize) -> bool {
        let mut attacks = away.certain_replies();
        if attacks.iter().any(|&(_, j)| away.board[j] == FLAG) {
            return true;
        }
        if depth == 1 && away.independent_exits() {
            return false;
        }
        let dist = &DISTANCE[self.goal];
        attacks.sort_unstable_by_key(|&(i, j)| (away.board[j] == 0, dist[j], i, j));
        for action in attacks {
            if self.fuel == 0 {
                return false;
            }
            self.fuel -= 1;
            if away.every_outcome(action, |home| {
                let mut replies = home.moves(0);
                if replies.is_empty() {
                    return true;
                }
                if depth == 1 || home.quiet >= 70 {
                    return false;
                }
                replies.sort_unstable_by_key(|&(_, j)| (j != action.1, j >= 5, dist[j]));
                replies.into_iter().all(|m| self.lost(home, m, depth - 1))
            }) {
                return true;
            }
        }
        false
    }
}

pub fn losses(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    actions: Vec<Action>,
    depth: usize,
    budget: usize,
) -> Result<Vec<bool>, &'static str> {
    if !(1..=5).contains(&depth) || budget > 1_000_000 {
        return Err("expected one to five replies and bounded fuel");
    }
    let root = Position::new(board, ranks, quiet)?;
    let legal = root.moves(0);
    let goal = usize::from(board[58] == FLAG);
    actions
        .into_iter()
        .map(|m| {
            if !legal.contains(&m) {
                return Err("illegal proposed move");
            }
            Ok(Search {
                fuel: budget,
                goal,
                cache: HashMap::new(),
            }
            .lost(&root, m, depth))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn case(flip: bool) -> (Board, [u16; 60], Action) {
        let index = |x: usize| if flip { x / 5 * 5 + 4 - (x % 5) } else { x };
        let mut b = [0; 60];
        let mut r = [0; 60];
        b[index(1)] = -FLAG;
        r[index(1)] = FLAG_BIT;
        b[index(56)] = FLAG;
        b[index(36)] = -13;
        r[index(36)] = (1 << 4) | (1 << 7);
        b[index(46)] = 3;
        (b, r, (index(46), index(42)))
    }

    #[test]
    fn the_raider_must_first_leave_camp_without_capturing() {
        for flip in [false, true] {
            let (b, r, m) = case(flip);
            let pos = Position::new(b, r, 0).unwrap();
            assert!(!pos.loses(m, 4, &mut 100000));
            assert_eq!(losses(b, r, 0, vec![m], 3, 100000), Ok(vec![false]));
            assert_eq!(losses(b, r, 0, vec![m], 4, 100000), Ok(vec![true]));
            assert_eq!(losses(b, r, 0, vec![m], 4, 0), Ok(vec![false]));
            assert_eq!(losses(b, r, 69, vec![m], 4, 100000), Ok(vec![false]));
        }
    }

    #[test]
    fn weaker_or_immobile_attackers_cannot_be_assumed_away() {
        let (b, mut r, m) = case(false);
        for rank in [2, 11] {
            r[36] = (1 << 7) | (1 << rank);
            assert_eq!(losses(b, r, 0, vec![m], 4, 100000), Ok(vec![false]));
        }
        assert!(losses(b, r, 0, vec![(46, 1)], 4, 5000).is_err());
        assert!(losses(b, r, 0, vec![m], 0, 5000).is_err());
        assert!(losses(b, r, 0, vec![m], 4, 1000001).is_err());
    }
}
