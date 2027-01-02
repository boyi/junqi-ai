//! A bounded attack proof, including the action after every observable reply.
//! Ignore additional flag disclosures. The strategy works without seeing them.
use super::{finish::DISTANCE, Action, Board, Position, FLAG};
use crate::board::{reachable, ENGINEER};

type Step = (usize, usize, u8);
pub type Plan = Vec<(Vec<Step>, Action)>;

struct Search {
    remaining: usize,
    restrict_turns: bool,
    encircle: bool,
    path: Vec<Step>,
    plan: Plan,
}

fn event(p: &Position, (i, j): Action, q: &Position) -> Step {
    let result = if p.board[j] == 0 {
        0
    } else if q.board[j] == 0 {
        3
    } else if p.board[i].signum() == q.board[j].signum() {
        1
    } else {
        2
    };
    (i, j, result)
}

fn choices(p: &Position, depth: usize, preferred: Option<Action>, encircle: bool) -> Vec<Action> {
    let mut moves = p.moves(0);
    let flag = p.flag();
    if let Some(f) = flag {
        if moves.iter().any(|m| m.1 == f) {
            moves.retain(|m| m.1 == f);
            moves.sort_by_key(|&m| Some(m) != preferred);
            return moves;
        }
    }
    let distance = |(i, j): Action| {
        let k = usize::from(p.board[i] == ENGINEER);
        match flag {
            Some(f) => DISTANCE[f / 2][k][j],
            None => DISTANCE[0][k][j].min(DISTANCE[1][k][j]),
        }
    };
    if encircle {
        // If the last defender traded itself away, it is still our turn.
        // We must actually make a legal move. Losing our last mover on it
        // is fine: blockade of the opponent is adjudicated first.
        if p.mobiles() == 0 {
            moves.truncate(1);
            return moves;
        }
        // Search flag approaches early without excluding distant moves,
        // such as making room on a railway or attacking the last defender.
        moves.sort_unstable_by_key(|&m| {
            (
                Some(m) != preferred,
                usize::from(distance(m)) >= depth,
                p.board[m.1] == 0,
                distance(m),
                m,
            )
        });
        return moves;
    }
    // Prune only our choices. A missed route is unknown, never a loss.
    moves.retain(|&m| usize::from(distance(m)) < depth);
    moves.sort_unstable_by_key(|&m| (Some(m) != preferred, distance(m), p.board[m.1] != 0, m));
    moves
}

impl Search {
    fn spend(&mut self) -> bool {
        if self.remaining == 0 {
            return false;
        }
        self.remaining -= 1;
        true
    }

    fn prove(&mut self, p: &Position, action: Action, depth: usize) -> bool {
        if !self.spend() {
            return false;
        }
        let mark = self.plan.len();
        self.plan.push((self.path.clone(), action));
        if p.flag() == Some(action.1) {
            return true;
        }
        // Attacking an uncertain HQ can win outright. In each non-flag
        // outcome, only the other HQ can still contain the opponent's flag.
        let win = p.every_outcome(action, |q| {
            let mut replies = q.moves(1);
            if replies.is_empty() {
                return true;
            }
            if depth == 1 || q.quiet >= 70 || replies.iter().any(|m| q.board[m.1] == FLAG) {
                return false;
            }
            replies.sort_unstable_by_key(|&(i, j)| (j != action.1, q.board[j] == 0, j >= 10, i, j));
            self.path.push(event(p, action, q));
            let covered = replies
                .into_iter()
                .all(|reply| self.answer(q, reply, depth - 1));
            self.path.pop();
            covered
        });
        if !win {
            // No partial proof may escape a failed branch or a cutoff.
            self.plan.truncate(mark);
        }
        win
    }

    fn answer(&mut self, q: &Position, reply: Action, depth: usize) -> bool {
        if !self.spend() {
            return false;
        }
        let (i, j) = reply;
        let mut step;
        // A legal reply from the most mobile rank still has to use a
        // single identity for its route, combat and any later moves.
        // Test the regular route on the *occupied* board, including camps.
        let p = if self.restrict_turns
            && q.board[i] == -ENGINEER
            && reachable(&q.board, i, 2) & (1 << j) == 0
        {
            step = q.clone();
            step.ranks[i] = 1 << ENGINEER;
            &step
        } else {
            q
        };
        p.every_outcome(reply, |r| {
            if r.quiet >= 70 || self.remaining == 0 {
                return false;
            }
            self.path.push(event(p, reply, r));
            let ok = choices(r, depth, None, self.encircle)
                .into_iter()
                .any(|m| self.prove(r, m, depth));
            self.path.pop();
            ok
        })
    }
}

fn root(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    depth: usize,
    preferred: Action,
    budget: usize,
) -> Result<Position, &'static str> {
    if !(1..=5).contains(&depth) || budget > 100_000 {
        return Err("invalid depth or budget");
    }
    let p = Position::new(board, ranks, quiet)?;
    if !p.moves(0).contains(&preferred) {
        return Err("illegal preferred move");
    }
    Ok(p)
}

pub fn search(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    depth: usize,
    preferred: Action,
    budget: usize,
    restrict_turns: bool,
) -> Result<(Plan, usize), &'static str> {
    let p = root(board, ranks, quiet, depth, preferred, budget)?;
    Ok(find(&p, depth, preferred, budget, restrict_turns, false))
}

pub fn encircle(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    depth: usize,
    preferred: Action,
    budget: usize,
) -> Result<(Plan, usize), &'static str> {
    let p = root(board, ranks, quiet, depth, preferred, budget)?;
    Ok(find(&p, depth, preferred, budget, true, true))
}

fn find(
    p: &Position,
    depth: usize,
    preferred: Action,
    budget: usize,
    restrict_turns: bool,
    encircle: bool,
) -> (Plan, usize) {
    let mut s = Search {
        remaining: budget,
        encircle,
        restrict_turns,
        path: Vec::new(),
        plan: Vec::new(),
    };
    for action in choices(p, depth, Some(preferred), encircle) {
        if s.remaining == 0 || s.prove(p, action, depth) {
            break;
        }
    }
    (s.plan, budget - s.remaining)
}
