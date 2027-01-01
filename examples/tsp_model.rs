use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{self, BufRead},
    num::NonZero,
    path::Path,
    time::Duration,
};

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use localsearch::{
    LocalsearchError, OptCallbackFn, OptModel, OptProgress,
    optim::{
        AdaptiveAnnealingOptimizer, AdaptiveScheduler, EpsilonGreedyOptimizer,
        GenericLocalSearchOptimizer, GreatDelugeOptimizer, HillClimbingOptimizer,
        LocalSearchOptimizer, ParallelTemperingOptimizer, PopulationAnnealingOptimizer,
        RelativeAnnealingOptimizer, SimulatedAnnealingOptimizer, TabuList, TabuSearchOptimizer,
        TargetAccScheduleMode, TsallisAnnealing,
    },
    utils::RingBuffer,
};
use ordered_float::NotNan;
use rand::{RngExt as _, seq::SliceRandom};

fn min_sorted(c1: usize, c2: usize) -> (usize, usize) {
    if c1 < c2 { (c1, c2) } else { (c2, c1) }
}

type Edge = (usize, usize);
type SolutionType = Vec<usize>;
// remvoed edges and inserted edges
type TransitionType = ([Edge; 2], [Edge; 2]);
type ScoreType = NotNan<f64>;

#[derive(Clone, Debug)]
struct TSPModel {
    start: usize,
    distance_matrix: HashMap<Edge, f64>,
}

impl TSPModel {
    fn new(start: usize, distance_matrix: HashMap<Edge, f64>) -> Self {
        Self {
            start,
            distance_matrix,
        }
    }

    fn from_coords(coords: &[(usize, f64, f64)]) -> TSPModel {
        let start = coords.iter().map(|(i, _, _)| *i).min().unwrap();
        let mut mat = HashMap::new();
        for &(c1, x1, y1) in coords {
            for &(c2, x2, y2) in coords {
                if c1 == c2 {
                    continue;
                }

                let key = min_sorted(c1, c2);
                if mat.contains_key(&key) {
                    continue;
                }

                let dist = ((x1 - x2).powf(2.0) + (y1 - y2).powf(2.0)).sqrt();
                mat.insert(key, dist);
            }
        }
        TSPModel::new(start, mat)
    }

    fn get_distance(&self, key: &(usize, usize), sorted: bool) -> f64 {
        if sorted {
            self.distance_matrix[key]
        } else {
            let key = min_sorted(key.0, key.1);
            self.distance_matrix[&key]
        }
    }

    fn evaluate_solution(&self, solution: &SolutionType) -> ScoreType {
        let score = (0..solution.len() - 1)
            .map(|i| {
                let key = min_sorted(solution[i], solution[i + 1]);
                self.get_distance(&key, true)
            })
            .sum();
        NotNan::new(score).unwrap()
    }
}

fn select_two_indices<R: rand::Rng>(lb: usize, ub: usize, rng: &mut R) -> (usize, usize) {
    let n1 = rng.random_range(lb..ub);
    let n2 = loop {
        let n_ = rng.random_range(lb..ub);
        if n_ != n1 {
            break n_;
        }
    };
    min_sorted(n1, n2)
}

impl OptModel for TSPModel {
    type SolutionType = SolutionType;
    type TransitionType = TransitionType;
    type ScoreType = ScoreType;
    fn generate_random_solution<R: rand::Rng>(
        &self,
        rng: &mut R,
    ) -> Result<(Self::SolutionType, Self::ScoreType), LocalsearchError> {
        let mut cities = self
            .distance_matrix
            .keys()
            .copied()
            .flat_map(|(i, j)| [i, j])
            .collect::<HashSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        cities.shuffle(rng);

        // ensure start city is located in the 0th
        let i = cities.iter().position(|&c| c == self.start).unwrap();
        cities.swap(0, i);

        // append start city to the last
        cities.push(self.start);

        let score = self.evaluate_solution(&cities);

        Ok((cities, score))
    }

    fn generate_trial_solution<R: rand::Rng>(
        &self,
        current_solution: Self::SolutionType,
        current_score: Self::ScoreType,
        rng: &mut R,
    ) -> (Self::SolutionType, Self::TransitionType, Self::ScoreType) {
        let (ind1, ind2) = select_two_indices(1, current_solution.len() - 1, rng);

        let mut new_solution = current_solution.clone();
        for (i, ind) in (ind1..=ind2).enumerate() {
            new_solution[ind] = current_solution[ind2 - i];
        }

        let removed_edges = [
            min_sorted(current_solution[ind1 - 1], current_solution[ind1]),
            min_sorted(current_solution[ind2 + 1], current_solution[ind2]),
        ];

        let inserted_edges = [
            min_sorted(new_solution[ind1 - 1], new_solution[ind1]),
            min_sorted(new_solution[ind2 + 1], new_solution[ind2]),
        ];

        // calculate new score
        let new_score = current_score
            - self.get_distance(&removed_edges[0], true)
            - self.get_distance(&removed_edges[1], true)
            + self.get_distance(&inserted_edges[0], true)
            + self.get_distance(&inserted_edges[1], true);

        // create transition
        let trans = (removed_edges, inserted_edges);

        (new_solution, trans, NotNan::new(new_score).unwrap())
    }
}

#[derive(Debug)]
struct DequeTabuList {
    buff: RingBuffer<Edge>,
}

impl DequeTabuList {
    fn new(size: usize) -> Self {
        let buff = RingBuffer::new(size);
        Self { buff }
    }
}

impl Default for DequeTabuList {
    fn default() -> Self {
        Self::new(10)
    }
}

impl TabuList for DequeTabuList {
    type Item = TransitionType;
    fn contains(&self, transition: &TransitionType) -> bool {
        let (_, inserted_edges) = transition;
        inserted_edges
            .iter()
            .any(|edge| self.buff.iter().any(|e| *e == *edge))
    }

    fn append(&mut self, transition: TransitionType) {
        let (removed_edges, _) = transition;
        for edge in removed_edges {
            if self.buff.iter().all(|e| *e != edge) {
                self.buff.append(edge);
            }
        }
    }

    fn set_size(&mut self, n: usize) {
        self.buff = RingBuffer::new(n);
    }
}

// The output is wrapped in a Result to allow matching on errors
// Returns an Iterator to the Reader of the lines of the file.
fn read_lines<P>(filename: P) -> io::Result<io::Lines<io::BufReader<File>>>
where
    P: AsRef<Path>,
{
    let file = File::open(filename)?;
    Ok(io::BufReader::new(file).lines())
}

fn create_pbar(n_iter: u64) -> ProgressBar {
    let pb = ProgressBar::new(n_iter);
    pb.set_style(
        ProgressStyle::default_bar()
            .template(
                "{spinner:.green} [{elapsed_precise}] [{wide_bar:.cyan/blue}] {pos}/{len} (eta={eta}) {msg} ",
            ).unwrap()
            .progress_chars("#>-")
    );
    pb.set_draw_target(ProgressDrawTarget::stderr_with_hz(20));
    pb
}

fn print_usage(program: &str) {
    eprintln!("Usage: {program} <input_file> [opt_route_file] [--optimizer <name> ...] [--all]");
    eprintln!();
    eprintln!("Arguments:");
    eprintln!("  <input_file>            TSP coordinates file (<id> <x> <y> per line)");
    eprintln!("  [opt_route_file]      optional file with optimal route (one city id per line)");
    eprintln!();
    eprintln!("Options:");
    eprintln!(
        "  --optimizer <name>, -o <name>  run only this optimizer (repeatable, comma-separated OK)"
    );
    eprintln!(
        "  --all                           run all optimizers (default when --optimizer is absent)"
    );
    eprintln!("  --help, -h                    show this help");
    eprintln!();
    eprintln!("Available optimizers:");
    for name in ALL_OPTIMIZERS {
        eprintln!("  {name}");
    }
}

const ALL_OPTIMIZERS: &[&str] = &[
    "great-deluge",
    "hill-climbing",
    "simulated-annealing",
    "adaptive-annealing",
    "population-annealing",
    "parallel-tempering",
    "tabu-search",
    "epsilon-greedy",
    "relative-annealing",
    "tsallis-annealing",
];

fn normalize_optimizer_name(name: &str) -> Option<&'static str> {
    let n = name.trim().to_lowercase().replace('_', "-");
    match n.as_str() {
        "great-deluge" | "greatdeluge" | "deluge" => Some("great-deluge"),
        "hill-climbing" | "hillclimbing" | "hill" | "hc" => Some("hill-climbing"),
        "simulated-annealing" | "simulatedannealing" | "sa" => Some("simulated-annealing"),
        "adaptive-annealing" | "adaptiveannealing" | "adaptive" => Some("adaptive-annealing"),
        "population-annealing" | "populationannealing" | "population" | "pa" => {
            Some("population-annealing")
        }
        "parallel-tempering" | "paralleltempering" | "tempering" | "pt" => {
            Some("parallel-tempering")
        }
        "tabu-search" | "tabusearch" | "tabu" => Some("tabu-search"),
        "epsilon-greedy" | "epsilongreedy" | "epsilon" | "egreedy" => Some("epsilon-greedy"),
        "relative-annealing" | "relativeannealing" | "relative" => Some("relative-annealing"),
        "tsallis-annealing" | "tsallisannealing" | "tsallis" => Some("tsallis-annealing"),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_one_optimizer<O>(
    display_name: &str,
    opt: O,
    tsp_model: &TSPModel,
    initial_solution: Option<(SolutionType, ScoreType)>,
    n_iter: usize,
    time_limit: Duration,
    pb: &ProgressBar,
    callback: &mut dyn OptCallbackFn<SolutionType, ScoreType>,
) where
    O: LocalSearchOptimizer<TSPModel>,
{
    println!("run {display_name}");
    pb.reset();
    let (sol, score) = opt
        .run_with_callback(tsp_model, initial_solution, n_iter, time_limit, callback)
        .unwrap();
    pb.finish_and_clear();
    println!(
        "{display_name}: final score = {}, num of cities {}",
        score,
        sol.len()
    );
}

#[allow(clippy::too_many_arguments)]
fn run_optimizer_by_name(
    name: &str,
    tsp_model: &TSPModel,
    initial_solution: &Option<(SolutionType, ScoreType)>,
    n_iter: usize,
    return_iter: usize,
    time_limit: Duration,
    patience: usize,
    pb: &ProgressBar,
    callback: &mut dyn OptCallbackFn<SolutionType, ScoreType>,
) {
    match name {
        "great-deluge" => {
            let opt = GreatDelugeOptimizer::new(patience, 16, return_iter, 1.05);
            run_one_optimizer(
                "GreatDelugeOptimizer",
                opt,
                tsp_model,
                initial_solution.clone(),
                n_iter,
                time_limit,
                pb,
                callback,
            );
        }
        "hill-climbing" => {
            let opt = HillClimbingOptimizer::new(patience, 16);
            run_one_optimizer(
                "HillClimbingOptimizer",
                opt,
                tsp_model,
                initial_solution.clone(),
                n_iter,
                time_limit,
                pb,
                callback,
            );
        }
        "simulated-annealing" => {
            let opt = SimulatedAnnealingOptimizer::new(
                patience,
                16,
                return_iter,
                1.0,
                0.9,
                NonZero::new(100).expect("update_frequency must be >= 1"),
            )
            .tune_initial_temperature(tsp_model, None, 200, 0.5)
            .tune_cooling_rate(n_iter, 1e2);
            run_one_optimizer(
                "SimulatedAnnealingOptimizer",
                opt,
                tsp_model,
                initial_solution.clone(),
                n_iter,
                time_limit,
                pb,
                callback,
            );
        }
        "adaptive-annealing" => {
            let opt = AdaptiveAnnealingOptimizer::new(
                patience,
                16,
                return_iter,
                1.0,
                AdaptiveScheduler::default(),
                NonZero::new(100).expect("update_frequency must be >= 1"),
            )
            .tune_initial_temperature(tsp_model, None, 200);
            run_one_optimizer(
                "AdaptiveAnnealingOptimizer",
                opt,
                tsp_model,
                initial_solution.clone(),
                n_iter,
                time_limit,
                pb,
                callback,
            );
        }
        "population-annealing" => {
            let opt = PopulationAnnealingOptimizer::new(
                patience,
                16,
                return_iter,
                1.0,
                0.9,
                NonZero::new(100).expect("update_frequency must be >= 1"),
                16,
            )
            .tune_initial_temperature(tsp_model, None, 200, 0.5)
            .tune_cooling_rate(n_iter, 1e2);
            run_one_optimizer(
                "PopulationAnnealingOptimizer",
                opt,
                tsp_model,
                initial_solution.clone(),
                n_iter,
                time_limit,
                pb,
                callback,
            );
        }
        "parallel-tempering" => {
            let opt = ParallelTemperingOptimizer::with_geometric_betas(
                patience,
                16,
                return_iter,
                8,
                1e-3,
                1e2,
                NonZero::new(10).expect("update_frequency must be >= 1"),
            );
            run_one_optimizer(
                "ParallelTemperingOptimizer",
                opt,
                tsp_model,
                initial_solution.clone(),
                n_iter,
                time_limit,
                pb,
                callback,
            );
        }
        "tabu-search" => {
            let opt = TabuSearchOptimizer::<DequeTabuList>::new(patience, 128, return_iter, 10);
            run_one_optimizer(
                "TabuSearchOptimizer",
                opt,
                tsp_model,
                initial_solution.clone(),
                n_iter,
                time_limit,
                pb,
                callback,
            );
        }
        "epsilon-greedy" => {
            let opt = EpsilonGreedyOptimizer::new(patience, 16, return_iter, 0.9);
            run_one_optimizer(
                "EpsilonGreedyOptimizer",
                opt,
                tsp_model,
                initial_solution.clone(),
                n_iter,
                time_limit,
                pb,
                callback,
            );
        }
        "relative-annealing" => {
            let opt = RelativeAnnealingOptimizer::new(patience, 16, return_iter, 1.0e2);
            run_one_optimizer(
                "RelativeAnnealingOptimizer",
                opt,
                tsp_model,
                initial_solution.clone(),
                n_iter,
                time_limit,
                pb,
                callback,
            );
        }
        "tsallis-annealing" => {
            let initial_score = initial_solution.as_ref().unwrap().1.into_inner();
            let handler = TsallisAnnealing::new(
                initial_score,
                1.0e2,
                2.5,
                1.0,
                AdaptiveScheduler::new(0.3, 0.3, TargetAccScheduleMode::Constant, 0.05),
                NonZero::new(100).expect("update_frequency must be >= 1"),
            );
            let opt = GenericLocalSearchOptimizer::<ScoreType, TsallisAnnealing>::new(
                patience,
                16,
                return_iter,
                handler,
            );
            run_one_optimizer(
                "TsallisAnnealing",
                opt,
                tsp_model,
                initial_solution.clone(),
                n_iter,
                time_limit,
                pb,
                callback,
            );
        }
        _ => unreachable!("unknown canonical optimizer name: {name}"),
    }
}

fn parse_optimizer_list(value: &str, selected: &mut Vec<&'static str>, program: &str) {
    for part in value.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match normalize_optimizer_name(part) {
            Some(canonical) => {
                if !selected.contains(&canonical) {
                    selected.push(canonical);
                }
            }
            None => {
                eprintln!("error: unknown optimizer '{part}'");
                print_usage(program);
                std::process::exit(2);
            }
        }
    }
}

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let program = args
        .first()
        .cloned()
        .unwrap_or_else(|| "tsp_model".to_string());

    let mut input_file: Option<String> = None;
    let mut opt_route_file: Option<String> = None;
    let mut selected: Vec<&'static str> = Vec::new();
    let mut run_all = false;

    let mut idx = 1;
    while idx < args.len() {
        let arg = args[idx].as_str();
        if arg == "--optimizer" || arg == "-o" {
            idx += 1;
            if idx >= args.len() {
                eprintln!("error: {arg} requires a value");
                print_usage(&program);
                std::process::exit(2);
            }
            parse_optimizer_list(&args[idx], &mut selected, &program);
        } else if let Some(value) = arg.strip_prefix("--optimizer=") {
            parse_optimizer_list(value, &mut selected, &program);
        } else if arg == "--all" {
            run_all = true;
        } else if arg == "--help" || arg == "-h" {
            print_usage(&program);
            return;
        } else if arg.starts_with('-') {
            eprintln!("error: unknown option '{arg}'");
            print_usage(&program);
            std::process::exit(2);
        } else if input_file.is_none() {
            input_file = Some(args[idx].clone());
        } else if opt_route_file.is_none() {
            opt_route_file = Some(args[idx].clone());
        } else {
            eprintln!("error: unexpected positional argument '{}'", args[idx]);
            print_usage(&program);
            std::process::exit(2);
        }
        idx += 1;
    }

    let Some(input_file) = input_file else {
        print_usage(&program);
        std::process::exit(2);
    };

    let to_run: Vec<&'static str> = if run_all || selected.is_empty() {
        ALL_OPTIMIZERS.to_vec()
    } else {
        selected
    };

    let coords = read_lines(&input_file)
        .unwrap()
        .map(|line| {
            let line = line.unwrap();
            let splt = line.split(' ').collect::<Vec<_>>();
            let id: usize = splt[0].parse().unwrap();
            let x: f64 = splt[1].parse().unwrap();
            let y: f64 = splt[2].parse().unwrap();
            (id, x, y)
        })
        .collect::<Vec<_>>();

    let tsp_model = TSPModel::from_coords(&coords);

    let n_iter: usize = 100000;
    let return_iter = n_iter / 50;
    let time_limit = Duration::from_secs(60);
    let patience = n_iter / 2;

    let mut rng = rand::rng();
    let initial_solution = tsp_model.generate_random_solution(&mut rng).ok();

    let pb = create_pbar(n_iter as u64);
    let mut callback = |op: OptProgress<SolutionType, ScoreType>| {
        pb.set_message(format!(
            "best score {:.4e}, acceptance ratio {:.2}",
            op.score.into_inner(),
            op.acceptance_ratio
        ));
        pb.set_position(op.iter as u64);
    };

    for name in &to_run {
        run_optimizer_by_name(
            name,
            &tsp_model,
            &initial_solution,
            n_iter,
            return_iter,
            time_limit,
            patience,
            &pb,
            &mut callback,
        );
    }

    let Some(opt_route_file) = opt_route_file else {
        return;
    };
    let opt_solution = read_lines(opt_route_file)
        .unwrap()
        .map(|line| {
            let i: usize = line.unwrap().parse().unwrap();
            i
        })
        .collect::<Vec<_>>();

    let opt_score = tsp_model.evaluate_solution(&opt_solution);
    println!(
        "optimal score = {}, num of cities {}",
        opt_score,
        opt_solution.len()
    );
}
