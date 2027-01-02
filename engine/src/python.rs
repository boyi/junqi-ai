use super::*;
use pyo3::{exceptions::PyValueError, prelude::*};

fn player(p: usize) -> PyResult<usize> {
    if p > 1 {
        Err(PyValueError::new_err("invalid player"))
    } else {
        Ok(p)
    }
}

#[pyfunction]
fn mobility_features(board: Board) -> PyResult<[mobility::Features; 2]> {
    mobility::features(&board).map_err(PyValueError::new_err)
}

#[pyfunction]
fn mobility_changes(
    view: Board,
    worlds: Vec<Board>,
    actions: Vec<Action>,
    weights: mobility::Coefficients,
) -> PyResult<Vec<f64>> {
    mobility::changes(view, &worlds, &actions, &weights).map_err(PyValueError::new_err)
}

#[pyfunction]
fn counterattacks(
    view: Board,
    worlds: Vec<Board>,
    actions: Vec<Action>,
    cost: [f64; 12],
) -> PyResult<Vec<(f64, f64, f64)>> {
    counter::estimates(view, &worlds, &actions, &cost).map_err(PyValueError::new_err)
}

#[pyfunction]
fn formation(red: u64, black: u64) -> Vec<i8> {
    layout([red, black]).to_vec()
}

#[pyfunction]
fn moves(board: Board, p: usize) -> PyResult<Vec<Action>> {
    if board.iter().any(|t| !(-13..=13).contains(t)) {
        return Err(PyValueError::new_err("invalid rank"));
    }
    let mut legal = Vec::new();
    generate(&board, player(p)?, &mut legal);
    Ok(legal)
}

#[pyfunction]
fn raids(board: Board, quiet: usize, actions: Vec<Action>) -> PyResult<Vec<bool>> {
    raid::threats(board, quiet, &actions).map_err(PyValueError::new_err)
}

#[pyfunction]
fn relays(board: Board, quiet: usize, actions: Vec<Action>) -> PyResult<Vec<bool>> {
    raid::relays(board, quiet, &actions).map_err(PyValueError::new_err)
}

#[pyfunction]
fn finish_line(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    depth: usize,
    order: Vec<Action>,
    budget: usize,
) -> PyResult<(Option<Action>, usize)> {
    forcing::finish::choose(board, ranks, quiet, depth, order, budget)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn route_plan(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    depth: usize,
    preferred: Action,
    budget: usize,
    restrict_turns: bool,
) -> PyResult<(forcing::route::Plan, usize)> {
    forcing::route::search(
        board,
        ranks,
        quiet,
        depth,
        preferred,
        budget,
        restrict_turns,
    )
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn encircle_plan(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    depth: usize,
    preferred: Action,
    budget: usize,
) -> PyResult<(forcing::route::Plan, usize)> {
    forcing::route::encircle(board, ranks, quiet, depth, preferred, budget)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn forced_lines(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    limit: usize,
) -> PyResult<(usize, Vec<Action>)> {
    forcing::forcing(board, ranks, quiet, limit).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (board, ranks, quiet, proposal, observed=None))]
fn joint_defence(
    board: Board,
    ranks: Vec<[u16; 60]>,
    quiet: usize,
    proposal: Action,
    observed: Option<Event>,
) -> PyResult<(bool, Vec<Action>)> {
    forcing::defence::joint::certify(board, ranks, quiet, proposal, observed)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn public_coverage(
    board: Board,
    ranks: Vec<[u16; 60]>,
    quiet: usize,
    actions: Vec<Action>,
) -> PyResult<Vec<forcing::defence::coverage::Plan>> {
    forcing::defence::coverage::plans(board, ranks, quiet, actions).map_err(PyValueError::new_err)
}

#[pyfunction]
fn third_defence(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    proposals: [Action; 2],
) -> PyResult<[Option<bool>; 2]> {
    forcing::defence::joint::third(board, ranks, quiet, proposals).map_err(PyValueError::new_err)
}

#[pyfunction]
fn flank_cover(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    first: Action,
    cell: usize,
    protected: u16,
) -> PyResult<bool> {
    forcing::defence::flank::certify(board, ranks, quiet, first, cell, protected)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn defence_lines(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    actions: Vec<Action>,
    depth: usize,
    defence: bool,
) -> PyResult<Vec<bool>> {
    forcing::defence::certify(board, ranks, quiet, actions, depth, defence)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn rail_sorties(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    action: Action,
) -> PyResult<Vec<Action>> {
    forcing::defence::rail::sorties(board, ranks, quiet, action).map_err(PyValueError::new_err)
}

#[pyfunction]
fn keep_active(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    actions: Vec<Action>,
    depth: usize,
    extra: bool,
) -> PyResult<Vec<bool>> {
    forcing::defence::active::active(board, ranks, quiet, actions, depth, extra)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn coverage_status(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    action: Action,
    depth: usize,
    budget: usize,
) -> PyResult<Option<bool>> {
    forcing::defence::rail::coverage_status(board, ranks, quiet, action, depth, budget)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn interceptions(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    actions: Vec<Action>,
    depth: usize,
) -> PyResult<Vec<bool>> {
    forcing::defence::rail::interceptions(board, ranks, quiet, actions, depth)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn reply_reserve(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    action: Action,
) -> PyResult<Option<Vec<forcing::defence::reserve::Branch>>> {
    forcing::defence::reserve::reserve(board, ranks, quiet, action).map_err(PyValueError::new_err)
}

#[pyfunction]
fn rail_hold(board: Board, ranks: [u16; 60], quiet: usize, action: Action) -> PyResult<bool> {
    forcing::defence::rail::holds(board, ranks, quiet, action).map_err(PyValueError::new_err)
}

#[pyfunction]
fn rail_breach(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    action: Action,
    path: Vec<usize>,
    rank: i8,
    budget: usize,
) -> PyResult<bool> {
    forcing::defence::rail::breach(board, ranks, quiet, action, path, rank, budget)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn column_race(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    actions: Vec<Action>,
    source: usize,
    depth: usize,
    hold: bool,
    fuel: usize,
) -> PyResult<Vec<bool>> {
    forcing::defence::column::race(board, ranks, quiet, actions, source, depth, hold, fuel)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn approach_losses(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    actions: Vec<Action>,
    depth: usize,
    budget: usize,
) -> PyResult<Vec<bool>> {
    forcing::defence::approach::losses(board, ranks, quiet, actions, depth, budget)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn extended_defence(
    board: Board,
    ranks: [u16; 60],
    quiet: usize,
    action: Action,
    depth: usize,
    defence: bool,
    budget: usize,
) -> PyResult<bool> {
    forcing::defence::extended(board, ranks, quiet, action, depth, defence, budget)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn opportunities(
    worlds: Vec<Board>,
    quiet: usize,
    actions: Vec<Action>,
) -> PyResult<Vec<[usize; 5]>> {
    opportunity::evaluate(&worlds, quiet, &actions).map_err(PyValueError::new_err)
}

#[pyfunction]
fn attack_support(
    board: Board,
    quiet: usize,
    worlds: Vec<Board>,
    choices: Vec<Action>,
) -> PyResult<Vec<(usize, bool)>> {
    forcing::support(board, quiet, worlds, &choices).map_err(PyValueError::new_err)
}

#[pyfunction]
fn armies(weights: [[f64; 12]; 25], count: usize, seed: u64) -> PyResult<Vec<[u8; 25]>> {
    balance::batch(weights, count, seed).map_err(|msg| match msg {
        "unbalanced quotas" => pyo3::exceptions::PyArithmeticError::new_err(msg),
        _ => PyValueError::new_err(msg),
    })
}

#[pyfunction]
fn benchmark(py: Python<'_>, games: usize, seed: u64) -> PyResult<[usize; 6]> {
    py.detach(|| stress(games, seed))
        .map_err(PyValueError::new_err)
}

type Observation = (Vec<i8>, Vec<bool>, usize);
type Decision = (usize, Observation, Vec<Action>);
type Transition = (Event, Option<(usize, &'static str)>);

#[pymethods]
impl Game {
    #[new]
    #[pyo3(signature=(board,first=0))]
    fn new(board: Board, first: usize) -> PyResult<Self> {
        validate(&board).map_err(PyValueError::new_err)?;
        Self::position(board, first)
    }

    #[staticmethod]
    fn position(board: Board, first: usize) -> PyResult<Self> {
        Self::start(board, first).map_err(PyValueError::new_err)
    }

    fn reset(&mut self, board: Board, first: usize) -> PyResult<()> {
        *self = Self::new(board, first)?;
        Ok(())
    }

    fn current_player(&self) -> usize {
        self.turn
    }
    fn get_global_state(&self) -> (Vec<i8>, usize, usize) {
        (self.board.to_vec(), self.turn, self.quiet)
    }
    fn get_observation(&self, side: usize) -> PyResult<Observation> {
        Ok((
            self.visible(player(side)?).to_vec(),
            self.moved.to_vec(),
            self.quiet,
        ))
    }
    fn get_legal_actions(&self) -> Vec<Action> {
        self.legal.clone()
    }
    fn step(&mut self, action: Action) -> PyResult<Event> {
        self.play(action).map_err(PyValueError::new_err)
    }
    fn is_terminal(&self) -> bool {
        self.result.is_some()
    }
    fn result(&self) -> Option<(usize, &'static str)> {
        self.result
    }
    fn get_rewards(&self) -> PyResult<[i8; 2]> {
        match self.result {
            Some((0, _)) => Ok([1, -1]),
            Some((1, _)) => Ok([-1, 1]),
            Some(_) => Ok([0, 0]),
            None => Err(PyValueError::new_err("unfinished game")),
        }
    }
}

#[pyclass]
struct Batch {
    games: Vec<Game>,
}

#[pymethods]
impl Batch {
    #[new]
    fn new(boards: Vec<(Board, usize)>) -> PyResult<Self> {
        let games = boards
            .into_iter()
            .map(|(b, p)| Game::new(b, p))
            .collect::<PyResult<_>>()?;
        Ok(Self { games })
    }
    fn decisions(&self, ids: Vec<usize>) -> PyResult<Vec<Decision>> {
        ids.into_iter()
            .map(|i| {
                let g = self
                    .games
                    .get(i)
                    .ok_or_else(|| PyValueError::new_err("table index"))?;
                Ok((g.turn, g.get_observation(g.turn)?, g.get_legal_actions()))
            })
            .collect()
    }
    fn step(&mut self, actions: Vec<(usize, Action)>) -> PyResult<Vec<Transition>> {
        let mut seen = vec![false; self.games.len()];
        for &(i, a) in &actions {
            if i >= seen.len() || seen[i] || self.games[i].legal.binary_search(&a).is_err() {
                return Err(PyValueError::new_err("illegal batch"));
            }
            seen[i] = true;
        }
        actions
            .into_iter()
            .map(|(i, a)| {
                let g = &mut self.games[i];
                Ok((g.step(a)?, g.result))
            })
            .collect()
    }
}

#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Game>()?;
    m.add_class::<Batch>()?;
    m.add_function(wrap_pyfunction!(mobility_features, m)?)?;
    m.add_function(wrap_pyfunction!(mobility_changes, m)?)?;
    m.add_function(wrap_pyfunction!(formation, m)?)?;
    m.add_function(wrap_pyfunction!(moves, m)?)?;
    m.add_function(wrap_pyfunction!(raids, m)?)?;
    m.add_function(wrap_pyfunction!(counterattacks, m)?)?;
    m.add_function(wrap_pyfunction!(relays, m)?)?;
    m.add_function(wrap_pyfunction!(forced_lines, m)?)?;
    m.add_function(wrap_pyfunction!(route_plan, m)?)?;
    m.add_function(wrap_pyfunction!(encircle_plan, m)?)?;
    m.add_function(wrap_pyfunction!(finish_line, m)?)?;
    m.add_function(wrap_pyfunction!(defence_lines, m)?)?;
    m.add_function(wrap_pyfunction!(flank_cover, m)?)?;
    m.add_function(wrap_pyfunction!(rail_sorties, m)?)?;
    m.add_function(wrap_pyfunction!(reply_reserve, m)?)?;
    m.add_function(wrap_pyfunction!(keep_active, m)?)?;
    m.add_function(wrap_pyfunction!(coverage_status, m)?)?;
    m.add_function(wrap_pyfunction!(interceptions, m)?)?;
    m.add_function(wrap_pyfunction!(rail_hold, m)?)?;
    m.add_function(wrap_pyfunction!(rail_breach, m)?)?;
    m.add_function(wrap_pyfunction!(column_race, m)?)?;
    m.add_function(wrap_pyfunction!(approach_losses, m)?)?;
    m.add_function(wrap_pyfunction!(extended_defence, m)?)?;
    m.add_function(wrap_pyfunction!(joint_defence, m)?)?;
    m.add_function(wrap_pyfunction!(public_coverage, m)?)?;
    m.add_function(wrap_pyfunction!(third_defence, m)?)?;
    m.add_function(wrap_pyfunction!(attack_support, m)?)?;
    m.add_function(wrap_pyfunction!(opportunities, m)?)?;
    m.add_function(wrap_pyfunction!(armies, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark, m)?)?;
    Ok(())
}
