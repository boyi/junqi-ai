use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use std::sync::LazyLock;

pub type Board = [i8; 60];
pub type Action = (usize, usize);
pub const CAMPS: [usize; 10] = [11, 13, 17, 21, 23, 36, 38, 42, 46, 48];
pub const BASES: [usize; 4] = [1, 3, 56, 58];
pub const COUNTS: [usize; 13] = [0, 3, 3, 3, 2, 2, 2, 2, 1, 1, 2, 3, 1];
pub const ENGINEER: i8 = 1;
pub const GENERAL: i8 = 9;
pub const BOMB: i8 = 10;
pub const MINE: i8 = 11;
pub const FLAG: i8 = 12;
#[cfg(feature = "python")]
pub const UNKNOWN: i8 = 13;

pub fn sign(p: usize) -> i8 {
    if p == 0 {
        1
    } else {
        -1
    }
}

pub fn orient(i: usize, p: usize) -> usize {
    if p == 0 {
        i
    } else {
        59 - i
    }
}

// Each adjacency mask represents exactly one edge type. A rail is also a road.
struct Graph {
    roads: [u64; 60],
    rails: [u64; 60],
}

static GRAPH: LazyLock<Graph> = LazyLock::new(|| {
    let mut g = Graph {
        roads: [0; 60],
        rails: [0; 60],
    };
    for i in 0usize..60 {
        let (r, c) = (i / 5, i % 5);
        for j in 0usize..60 {
            let (y, x) = (j / 5, j % 5);
            let (dy, dx) = (r.abs_diff(y), c.abs_diff(x));
            let border = r.min(y) == 5 && r.max(y) == 6;
            if border && (c != x || c % 2 != 0) {
                continue;
            }
            if dx + dy == 1 || (dx == 1 && dy == 1 && (CAMPS.contains(&i) || CAMPS.contains(&j))) {
                g.roads[i] |= 1 << j;
                if (dy == 0 && matches!(r, 1 | 5 | 6 | 10))
                    || (dx == 0 && matches!(c, 0 | 4) && r.min(y) >= 1 && r.max(y) <= 10)
                    || border
                {
                    g.rails[i] |= 1 << j;
                }
            }
        }
    }
    g
});

#[cfg(any(feature = "python", test))]
pub(super) fn road(i: usize, j: usize) -> bool {
    GRAPH.roads[i] & (1 << j) != 0
}

fn pop(bits: &mut u64) -> usize {
    let i = bits.trailing_zeros() as usize;
    *bits &= *bits - 1;
    i
}

pub(super) fn reachable(board: &Board, i: usize, rank: i8) -> u64 {
    let g = &*GRAPH;
    let mut dest = g.roads[i];
    let mut todo = g.rails[i];
    if rank == ENGINEER {
        let mut seen = todo | (1 << i);
        while todo != 0 {
            let j = pop(&mut todo);
            if board[j] == 0 {
                let next = g.rails[j] & !seen;
                dest |= next;
                todo |= next;
                seen |= next;
            }
        }
    } else {
        while todo != 0 {
            let mut j = pop(&mut todo);
            let delta = j as isize - i as isize;
            while board[j] == 0 {
                let next = (j as isize + delta) as usize;
                if next >= 60 || g.rails[j] & (1 << next) == 0 {
                    break;
                }
                dest |= 1 << next;
                j = next;
            }
        }
    }
    dest
}

pub fn generate(board: &Board, p: usize, moves: &mut Vec<Action>) {
    moves.clear();
    let s = sign(p);
    for i in 0..60 {
        let rank = board[i] * s;
        if !(ENGINEER..=BOMB).contains(&rank) || BASES.contains(&i) {
            continue;
        }
        let mut bits = reachable(board, i, rank);
        while bits != 0 {
            let j = pop(&mut bits);
            if board[j] == 0 || (board[j] * s < 0 && !CAMPS.contains(&j)) {
                moves.push((i, j));
            }
        }
    }
}

pub fn validate(board: &Board) -> Result<(), &'static str> {
    for p in 0..2 {
        let mut counts = [0; 13];
        for i in 30..60 {
            let piece = board[orient(i, p)];
            if CAMPS.contains(&i) {
                if piece != 0 {
                    return Err("camp occupied");
                }
                continue;
            }
            if !(-12..=12).contains(&piece) {
                return Err("invalid rank");
            }
            let t = piece * sign(p);
            if !(1..=12).contains(&t)
                || (t == FLAG && !BASES.contains(&i))
                || (t == MINE && i < 50)
                || (t == BOMB && i < 35)
            {
                return Err("illegal placement");
            }
            counts[t as usize] += 1;
        }
        if counts != COUNTS {
            return Err("invalid piece counts");
        }
    }
    Ok(())
}

// Separate seeds allow identical formations to be reused across paired games.
pub fn layout(seeds: [u64; 2]) -> Board {
    let mut b = [0; 60];
    for (p, seed) in seeds.into_iter().enumerate() {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut free: Vec<_> = (30..60).filter(|i| !CAMPS.contains(i)).collect();
        free.shuffle(&mut rng);
        for rank in (1..=12).rev() {
            for _ in 0..COUNTS[rank] {
                let index = free
                    .iter()
                    .position(|&i| match rank {
                        12 => BASES.contains(&i),
                        11 => i >= 50,
                        10 => i >= 35,
                        _ => true,
                    })
                    .unwrap();
                b[orient(free.remove(index), p)] = sign(p) * rank as i8;
            }
        }
    }
    b
}
