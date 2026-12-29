#[cfg(any(feature = "python", test))]
mod balance;
mod board;
#[cfg(feature = "python")]
mod counter;
#[cfg(any(feature = "python", test))]
mod forcing;
#[cfg(any(feature = "python", test))]
mod mobility;
#[cfg(any(feature = "python", test))]
mod opportunity;
#[cfg(any(feature = "python", test))]
mod raid;
use board::*;
use rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;
#[cfg(feature = "python")]
mod python;

// player, from, to, outcome, newly exposed red flag, newly exposed black flag
type Event = [i16; 6];

fn fight(a: i8, d: i8) -> i16 {
    match (a, d) {
        (_, 0) => 0,
        (_, FLAG) => 4,
        (BOMB, _) | (_, BOMB) => 3,
        (ENGINEER, MINE) => 1,
        _ if a == d => 3,
        _ if a > d => 1,
        _ => 2,
    }
}

#[cfg_attr(feature = "python", pyo3::pyclass(skip_from_py_object))]
#[derive(Clone, Debug, PartialEq)]
pub struct Game {
    board: Board,
    turn: usize,
    quiet: usize,
    moved: [bool; 60],
    revealed: [bool; 2],
    legal: Vec<Action>,
    result: Option<(usize, &'static str)>,
}

impl Game {
    fn start(board: Board, turn: usize) -> Result<Self, &'static str> {
        if turn > 1 {
            return Err("player must be 0 or 1");
        }
        if !board.iter().all(|t| (-12..=12).contains(t)) {
            return Err("invalid piece");
        }
        let mut game = Self {
            board,
            turn,
            quiet: 0,
            moved: [false; 60],
            revealed: [false; 2],
            legal: Vec::with_capacity(64),
            result: None,
        };
        game.refresh();
        Ok(game)
    }

    fn refresh(&mut self) {
        generate(&self.board, self.turn, &mut self.legal);
        if self.legal.is_empty() {
            self.result = Some((1 - self.turn, "blocked"));
        } else if self.quiet >= 70 {
            self.result = Some((2, "quiet"));
            self.legal.clear();
        }
    }

    fn play(&mut self, action: Action) -> Result<Event, &'static str> {
        if self.result.is_some() || self.legal.binary_search(&action).is_err() {
            return Err("illegal move or finished game");
        }
        let (i, j) = action;
        let p = self.turn;
        let (a, d) = (self.board[i], self.board[j]);
        let outcome = fight(a.abs(), d.abs());
        let mut event = [p as i16, i as i16, j as i16, outcome, -1, -1];
        self.board[i] = 0;
        self.moved[i] = false;
        match outcome {
            2 => (),
            3 => {
                self.board[j] = 0;
                self.moved[j] = false;
            }
            _ => {
                self.board[j] = a;
                self.moved[j] = true;
            }
        }
        for (side, dead) in [
            (p, a.abs() == GENERAL && matches!(outcome, 2 | 3)),
            (1 - p, d.abs() == GENERAL && matches!(outcome, 1 | 3)),
        ] {
            if dead && !self.revealed[side] {
                self.revealed[side] = true;
                if let Some(pos) = self.board.iter().position(|&x| x == sign(side) * FLAG) {
                    event[4 + side] = pos as i16;
                }
            }
        }
        self.quiet = if d == 0 { self.quiet + 1 } else { 0 };
        self.turn = 1 - p;
        if outcome == 4 {
            self.result = Some((p, "flag"));
            self.legal.clear();
        } else {
            self.refresh();
        }
        Ok(event)
    }

    #[cfg(feature = "python")]
    fn visible(&self, p: usize) -> Board {
        self.board.map(|piece| {
            let t = piece * sign(p);
            if t < 0 && !(t == -FLAG && self.revealed[1 - p]) {
                -UNKNOWN
            } else {
                t
            }
        })
    }
}

// Independently replay from the recorded formation without consulting the RNG.
pub fn stress(games: usize, seed: u64) -> Result<[usize; 6], &'static str> {
    (0..games)
        .into_par_iter()
        .map(|k| {
            let mut rng = StdRng::seed_from_u64(seed.wrapping_add(k as u64));
            let b = layout(rng.gen());
            validate(&b)?;
            let mut g = Game::start(b, k % 2)?;
            let mut events = Vec::new();
            let mut counts = [0; 6];
            while g.result.is_none() {
                let action = g.legal[rng.gen_range(0..g.legal.len())];
                let old = g.board.iter().filter(|&&t| t != 0).count();
                let event = g.play(action)?;
                let lost = match event[3] {
                    0 => 0,
                    3 => 2,
                    _ => 1,
                };
                if old != lost + g.board.iter().filter(|&&t| t != 0).count()
                    || g.moved.iter().zip(g.board).any(|(&m, t)| m && t == 0)
                    || events.len() >= 3500
                {
                    return Err("state invariant failed");
                }
                events.push(event);
            }
            let mut replay = Game::start(b, k % 2)?;
            for e in &events {
                if replay.play((e[1] as usize, e[2] as usize))? != *e {
                    return Err("replay mismatch");
                }
            }
            if replay != g {
                return Err("final state mismatch");
            }
            let (w, reason) = g.result.unwrap();
            counts[w] += 1;
            counts[3] += events.len();
            counts[4] += usize::from(reason == "flag");
            counts[5] += usize::from(reason == "blocked");
            Ok(counts)
        })
        .try_reduce(|| [0; 6], |a, b| Ok(std::array::from_fn(|i| a[i] + b[i])))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn combat() {
        for a in 1..=10 {
            assert_eq!(fight(a, FLAG), 4);
            assert_eq!(fight(a, BOMB), 3);
            assert_eq!(fight(a, a), 3);
            assert_eq!(
                fight(a, MINE),
                match a {
                    1 => 1,
                    10 => 3,
                    _ => 2,
                }
            );
        }
    }
    #[test]
    fn wins_before_draw() {
        let mut board = [0; 60];
        board[22] = -2;
        board[17] = 1;
        board[23] = 1;
        board[27] = -11;
        // The only black piece can enter an empty camp until red occupies it.
        board[16] = 1;
        let mut g = Game::start(board, 0).unwrap();
        g.quiet = 69;
        g.play((16, 21)).unwrap();
        assert_eq!(g.result, Some((0, "blocked")));
    }
    #[test]
    fn random_replays() {
        assert!(stress(100, 12).is_ok());
    }
}
