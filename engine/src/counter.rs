//! Value one counterattack anywhere on a sampled board. For a surviving
//! attacker we choose one recovery per observable exchange, never per rank.
use super::{fight, generate, Action, Board, BASES, BOMB, FLAG};

type Cost = [f64; 12];

fn trade(rank: i8, target: i8, cost: &Cost) -> f64 {
    match fight(rank, target) {
        0 => 0.0,
        1 => cost[target as usize],
        2 => -cost[rank as usize],
        3 => cost[target as usize] - cost[rank as usize],
        _ => unreachable!("HQ targets excluded"),
    }
}

struct Capture {
    first: i16,
    reply: Action,
    victims_value: f64,
    recoveries: u16,
    samples: Vec<(usize, i8)>,
}

impl Capture {
    // Only occupancy and our ranks are used to find legal recoveries.
    fn new(first: i16, (x, y): Action, mut board: Board, cost: &Cost) -> Self {
        let victims_value = cost[board[y] as usize];
        board[x] = 0;
        board[y] = -1;
        let mut moves = vec![];
        generate(&board, 0, &mut moves);
        let mut recoveries = 0;
        for (i, j) in moves {
            if j == y {
                recoveries |= 1 << board[i];
            }
        }
        Self {
            first,
            reply: (x, y),
            victims_value,
            recoveries,
            samples: vec![],
        }
    }

    fn best(&self, cost: &Cost) -> i8 {
        // 0 declines a second exchange. Break equal gains by lower rank.
        let (mut best, mut gain) = (0, 0.0);
        for rank in 1..=BOMB {
            if self.recoveries & (1 << rank) == 0 {
                continue;
            }
            let sum = self
                .samples
                .iter()
                .map(|&(_, r)| trade(rank, r, cost))
                .sum::<f64>();
            if sum > gain {
                best = rank;
                gain = sum;
            }
        }
        best
    }
}

fn score(worlds: &[Board], (i, j): Action, cost: &Cost) -> (f64, f64, f64) {
    let mut gains = 0.0;
    let mut risk = vec![[0.0_f64; 2]; worlds.len()];
    let mut replies = vec![];
    let mut captures: Vec<Capture> = vec![];
    for (k, &before) in worlds.iter().enumerate() {
        let mut b = before;
        let rank = b[i];
        let outcome = fight(rank, -b[j]);
        gains += trade(rank, -b[j], cost);
        b[i] = 0;
        b[j] = match outcome {
            0 | 1 => rank,
            2 => b[j],
            _ => 0,
        };
        generate(&b, 1, &mut replies);
        for &(x, y) in &replies {
            // HQ, mine and flag threats stay with the tactical search.
            if !(1..=BOMB).contains(&b[y]) || BASES.contains(&y) {
                continue;
            }
            let attacker = -b[x];
            match fight(attacker, b[y]) {
                3 => {
                    let loss = cost[b[y] as usize] - cost[attacker as usize];
                    let slot = usize::from(y != j);
                    risk[k][slot] = risk[k][slot].max(loss);
                }
                1 => {
                    // Coarsening the observation (e.g. ignoring new flag
                    // information) can restrict but never leak a recovery.
                    let group = captures
                        .iter_mut()
                        .find(|c| c.first == outcome && c.reply == (x, y));
                    if let Some(c) = group {
                        c.samples.push((k, attacker));
                    } else {
                        let mut c = Capture::new(outcome, (x, y), b, cost);
                        c.samples.push((k, attacker));
                        captures.push(c);
                    }
                }
                _ => {}
            }
        }
    }
    for c in captures {
        let rank = c.best(cost);
        let slot = usize::from(c.reply.1 != j);
        for (k, attacker) in c.samples {
            let recovery = if rank == 0 {
                0.0
            } else {
                trade(rank, attacker, cost)
            };
            risk[k][slot] = risk[k][slot].max(c.victims_value - recovery);
        }
    }
    let count = worlds.len() as f64;
    let local = risk.iter().map(|r| r[0]).sum::<f64>();
    // The opponent can make only one move. Do not add simultaneous threats.
    let full = risk.iter().map(|r| r[0].max(r[1])).sum::<f64>();
    (gains / count, local / count, full / count)
}

pub fn estimates(
    view: Board,
    worlds: &[Board],
    actions: &[Action],
    cost: &Cost,
) -> Result<Vec<(f64, f64, f64)>, &'static str> {
    if cost[0] != 0.0
        || cost[1..]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0 || *x > 4.0)
    {
        return Err("invalid material or batch");
    }
    validate(view, worlds, actions)?;
    Ok(actions.iter().map(|&m| score(worlds, m, cost)).collect())
}

pub(super) fn validate(
    view: Board,
    worlds: &[Board],
    actions: &[Action],
) -> Result<(), &'static str> {
    if worlds.is_empty() || worlds.len() > 128 {
        return Err("invalid material or batch");
    }
    for b in worlds {
        for (&r, &v) in b.iter().zip(view.iter()) {
            if !(-FLAG..=FLAG).contains(&r)
                || (r < 0 && v != -13 && !(r == -FLAG && v == -FLAG))
                || (r >= 0 && r != v)
            {
                return Err("different public board");
            }
        }
    }
    let mut legal = vec![];
    generate(&view, 0, &mut legal);
    if actions.iter().any(|&m| {
        BASES.contains(&m.1) || !legal.contains(&m) || worlds.iter().any(|b| b[m.1] == -FLAG)
    }) {
        return Err("expected legal move outside HQ");
    }
    Ok(())
}
