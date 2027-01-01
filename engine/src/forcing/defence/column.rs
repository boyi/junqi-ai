//! A restricted race. Only the marked ordinary officer can attack and each
//! new square must still be within the remaining empty-board flag distance.
//! Our replies are unrestricted. Combat results split the public history.
//! A failed loss search (including exhaustion) is never a hold certificate.
use super::{approach::DISTANCE, Action, Board, Position, FLAG, FLAG_BIT};
use crate::board::{reachable, BASES, CAMPS};

struct Race {
    left: usize,
    hold: bool,
    flag: usize,
}

impl Race {
    fn distance(&self, j: usize) -> usize {
        DISTANCE[usize::from(self.flag == 58)][j] as usize
    }

    fn defend(&mut self, home: &Position, m: Action, x: usize, depth: usize) -> bool {
        if self.left == 0 || (!self.hold && home.ranks[m.1] & FLAG_BIT != 0) {
            return false;
        }
        self.left -= 1;
        home.every_outcome(m, |away| {
            if away.quiet >= 70 || away.board[x] >= 0 || self.distance(x) > depth {
                return self.hold;
            }
            self.attack(away, x, depth)
        })
    }

    fn attack(&mut self, away: &Position, x: usize, depth: usize) -> bool {
        // The validation at the root excludes engineers, bombs and mines.
        // All surviving ranks therefore have the same set of moves.
        let mut dest = reachable(&away.board, x, 2);
        if dest & (1 << self.flag) != 0 {
            return !self.hold;
        }
        let mut steps = Vec::new();
        while dest != 0 {
            let j = dest.trailing_zeros() as usize;
            dest &= dest - 1;
            if self.distance(j) < depth
                && away.board[j] >= 0
                && (away.board[j] == 0 || !CAMPS.contains(&j))
            {
                steps.push(j);
            }
        }
        steps.sort_unstable_by_key(|&j| (self.distance(j), j));
        for j in steps {
            if self.left == 0 {
                return false;
            }
            self.left -= 1;
            let certified = away.every_outcome((x, j), |home| {
                let mut replies = home.moves(0);
                if replies.is_empty() {
                    return !self.hold;
                }
                if home.quiet >= 70 || home.board[j] >= 0 {
                    return self.hold;
                }
                // At an entrance only a capture, a flag counterattack or
                // running down the clock can prevent the next flag capture.
                if self.distance(j) == 1 && home.quiet < 69 {
                    replies.retain(|&(_, z)| z == j || home.ranks[z] & FLAG_BIT != 0);
                }
                replies.sort_unstable_by_key(|&(a, z)| {
                    (
                        z != j,
                        home.ranks[z] & FLAG_BIT == 0,
                        -home.board[a],
                        self.distance(z),
                        a,
                        z,
                    )
                });
                for m in replies {
                    if self.left == 0 {
                        return false;
                    }
                    let reply = self.defend(home, m, j, depth - 1);
                    if reply == self.hold {
                        return reply;
                    }
                }
                !self.hold
            });
            if certified != self.hold {
                return certified;
            }
        }
        self.hold
    }
}

pub fn race(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    actions: Vec<Action>,
    source: usize,
    depth: usize,
    hold: bool,
    fuel: usize,
) -> Result<Vec<bool>, &'static str> {
    let home = Position::new(board, ranks, quiet)?;
    if source >= 60
        || BASES.contains(&source)
        || board[source] != -13
        || ranks[source] & !0b11_1111_1100 != 0
    {
        return Err("expected a masked ordinary officer");
    }
    if !(1..=6).contains(&depth) || fuel > 1_000_000 {
        return Err("invalid race depth or budget");
    }
    let flag = if board[58] == FLAG { 58 } else { 56 };
    let legal = home.moves(0);
    actions
        .into_iter()
        .map(|m| {
            if !legal.contains(&m) {
                return Err("illegal race action");
            }
            Ok(Race {
                flag,
                hold,
                left: fuel,
            }
            .defend(&home, m, source, depth))
        })
        .collect()
}
