use std::{cell::RefCell, num::NonZero, rc::Rc};

use ordered_float::NotNan;
use rand::{RngExt as _, SeedableRng as _, distr::weighted::WeightedIndex, prelude::Distribution};
use rayon::prelude::*;

use super::{
    LocalSearchLoop, LocalSearchOptimizer, Metropolis,
    search_loop::{derive_seed, make_master_rng},
    tune_cooling_rate, tune_temperature,
};
use crate::{
    Duration, Instant, OptModel,
    callback::{OptCallbackFn, OptProgress},
};

/// Optimizer that implements the population annealing algorithm
/// It runs multiple simulated annealing processes and periodically updates the population
/// by discarding bad candidates and copying good ones.
pub struct PopulationAnnealingOptimizer {
    /// The optimizer will give up if there is no improvement of the score after this number of iterations
    patience: usize,
    /// Number of trial solutions to generate and evaluate at each iteration
    n_trials: usize,
    /// Number of iterations without improvement before reverting to the best solution
    return_iter: usize,
    /// Initial inverse temperature
    initial_beta: f64,
    /// Cooling rate
    cooling_rate: f64,
    /// Non-zero number of steps to run each simulated annealing before updating the population
    update_frequency: NonZero<usize>,
    /// Number of simulated annealing processes to run in parallel
    population_size: usize,
    /// RNG seed for bit-reproducible runs. `None` (default) preserves the
    /// entropy-driven behavior; set via [`Self::with_seed`].
    seed: Option<u64>,
}

impl PopulationAnnealingOptimizer {
    /// Constructor of PopulationAnnealingOptimizer
    ///
    /// - `patience` : the optimizer will give up
    ///   if there is no improvement of the score after this number of iterations
    /// - `n_trials` : number of trial solutions to generate and evaluate at each iteration
    /// - `return_iter` : returns to the best solution if there is no improvement after this number of iterations.
    /// - `initial_beta` : initial inverse temperature
    /// - `cooling_rate` : cooling rate
    /// - `update_frequency` : non-zero number of steps to run each simulated annealing before updating the population
    /// - `population_size` : number of simulated annealing processes to run in parallel
    pub const fn new(
        patience: usize,
        n_trials: usize,
        return_iter: usize,
        initial_beta: f64,
        cooling_rate: f64,
        update_frequency: NonZero<usize>,
        population_size: usize,
    ) -> Self {
        Self {
            patience,
            n_trials,
            return_iter,
            initial_beta,
            cooling_rate,
            update_frequency,
            population_size,
            seed: None,
        }
    }

    /// Pin the RNG seed so [`Self::optimize`] (and the seed-aware tune
    /// helpers) yield bit-identical `(solution, score)` across calls with
    /// the same inputs.
    ///
    /// `None` (the default) keeps the historical entropy-driven behavior.
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Tune initial inverse temperature by drawing random trials
    pub fn tune_initial_temperature<M: OptModel<ScoreType = NotNan<f64>>>(
        self,
        model: &M,
        initial_solution: Option<(M::SolutionType, M::ScoreType)>,
        n_warmup: usize,
        target_initial_prob: f64,
    ) -> Self {
        // salt 4: warmup trial stream is decorrelated from any opt-phase
        // stream; flows into `initial_beta` so the LHS remains reproducible
        // when `seed` is set.
        let tuned_beta = tune_temperature(
            model,
            initial_solution,
            n_warmup,
            target_initial_prob,
            self.seed.map(|s| derive_seed(s, 4)),
        );
        Self {
            initial_beta: tuned_beta,
            ..self
        }
    }

    /// Tune the cooling rate to reach the target inverse temperature `final_beta` after `n_iter` iterations.
    pub fn tune_cooling_rate(self, n_iter: usize, final_beta: f64) -> Self {
        let cooling_rate = tune_cooling_rate(
            self.initial_beta,
            final_beta,
            n_iter / self.update_frequency,
        );
        Self {
            cooling_rate,
            ..self
        }
    }
}

impl<M: OptModel<ScoreType = NotNan<f64>>> LocalSearchOptimizer<M>
    for PopulationAnnealingOptimizer
{
    fn rng_seed(&self) -> Option<u64> {
        self.seed
    }

    /// Start optimization
    fn optimize(
        &self,
        model: &M,
        initial_solution: M::SolutionType,
        initial_score: M::ScoreType,
        n_iter: usize,
        time_limit: Duration,
        callback: &mut dyn OptCallbackFn<M::SolutionType, M::ScoreType>,
    ) -> (M::SolutionType, M::ScoreType) {
        let start_time = Instant::now();
        // salt 2: master RNG for initial population + resample + return-to-best idx.
        let mut rng = make_master_rng(self.seed.map(|s| derive_seed(s, 2)));

        // Initialize population with random solutions or copies of the initial solution.
        // Per-member RNGs are forked sequentially, then consumed as one batch.
        let initial_seeds: Vec<u64> = (0..self.population_size).map(|_| rng.random()).collect();
        let mut initial_rngs: Vec<_> = initial_seeds
            .into_iter()
            .map(rand::rngs::StdRng::seed_from_u64)
            .collect();
        let mut population: Vec<(M::SolutionType, M::ScoreType)> = model
            .generate_trial_solutions(initial_solution.clone(), initial_score, &mut initial_rngs)
            .into_iter()
            .map(|(solution, _transition, score)| (solution, score))
            .collect();

        // Track the best solution found
        let best_solution = Rc::new(RefCell::new(initial_solution.clone()));
        let mut best_score = initial_score;

        // Update the best solution if we found a better one in the initial population
        for (solution, score) in &population {
            if *score < best_score {
                best_solution.replace(solution.clone());
                best_score = *score;
            }
        }

        let mut current_beta = self.initial_beta;
        let mut iter = 0;
        // Separate counters for return-to-best and patience
        let mut return_stagnation_counter: usize = 0;
        let mut patience_stagnation_counter: usize = 0;

        // Main optimization loop
        while iter < n_iter {
            let duration = Instant::now().duration_since(start_time);
            if duration > time_limit {
                break;
            }

            // Sample per-member child seeds from the master RNG. Sequential
            // pre-par_iter draws keep the order deterministic; distinct draws
            // give each member its own RNG stream, and each round's fresh
            // batch prevents member walks from replaying across rounds.
            let member_seeds: Option<Vec<u64>> = self.seed.map(|_| {
                (0..self.population_size)
                    .map(|_| rng.random::<u64>())
                    .collect()
            });

            let update_freq = self.update_frequency.get();

            // Process each member of the population

            let step_results = population
                .par_iter()
                .enumerate()
                .map(|(member_idx, (solution, score))| {
                    let opt = match member_seeds.as_ref() {
                        Some(seeds) => {
                            LocalSearchLoop::new(self.patience, self.n_trials, self.return_iter)
                                .with_seed(seeds[member_idx])
                        }
                        None => {
                            LocalSearchLoop::new(self.patience, self.n_trials, self.return_iter)
                        }
                    };
                    let temp_callback =
                        &mut |_progress: OptProgress<M::SolutionType, M::ScoreType>| {};
                    opt.step(
                        model,
                        solution.clone(),
                        *score,
                        update_freq,
                        time_limit.saturating_sub(duration),
                        temp_callback,
                        Metropolis::new(current_beta),
                    )
                })
                .collect::<Vec<_>>();

            // 1. Update time and iteration counters
            iter = iter.saturating_add(update_freq);

            // 2. Update best solution and score
            let best_step_result = step_results.iter().min_by_key(|r| r.0.best_score).unwrap();
            if best_step_result.0.best_score < best_score {
                best_score = best_step_result.0.best_score;
                best_solution.replace(best_step_result.0.best_solution.clone());
                return_stagnation_counter = 0;
                patience_stagnation_counter = 0;
            } else {
                return_stagnation_counter = return_stagnation_counter.saturating_add(update_freq);
                patience_stagnation_counter =
                    patience_stagnation_counter.saturating_add(update_freq);
            }

            // 3. Update accepted counter
            let acceptance_ratio = step_results
                .iter()
                .map(|r| r.0.acceptance_counter.acceptance_ratio())
                .sum::<f64>()
                / self.population_size as f64;

            // 4. Update current solution and score (population updated in algo specific)

            // 5. Check and handle return to best
            if return_stagnation_counter >= self.return_iter {
                // randomly select a member to revert
                let idx = rng.random_range(0..self.population_size);
                population[idx] = ((*best_solution.borrow()).clone(), best_score);
                return_stagnation_counter = 0;
            }

            // 6. Check patience
            if patience_stagnation_counter >= self.patience {
                break;
            }

            // 7. Update algorithm-specific state
            current_beta *= self.cooling_rate;
            let new_population: Vec<(M::SolutionType, M::ScoreType)> = step_results
                .into_iter()
                .map(|r| (r.0.last_solution, r.0.last_score))
                .collect();

            // Population update: resample based on Boltzmann distribution weights
            // Calculate weights for each solution based on the current temperature
            let mut weights = Vec::new();
            for &(_, score) in &new_population {
                // Boltzmann factor: exp(-beta * score)
                let boltzmann_factor = (-current_beta * score.into_inner()).exp().max(1e-8);
                weights.push(boltzmann_factor);
            }

            // normalize weights
            let weight_sum: f64 = weights.iter().sum();
            for w in &mut weights {
                *w /= weight_sum;
            }

            // Use stochastic universal sampling or roulette wheel sampling
            let slice_sampler = WeightedIndex::new(&weights).unwrap();
            (0..self.population_size).for_each(|i| {
                let idx = slice_sampler.sample(&mut rng);
                population[i] = new_population[idx].clone();
            });

            // 8. Invoke callback
            let progress =
                OptProgress::new(iter, acceptance_ratio, best_solution.clone(), best_score);
            callback(progress);
        }

        let final_best_solution = (*best_solution.borrow()).clone();
        (final_best_solution, best_score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tunes_rate_for_four_temperature_updates() {
        let frequency = NonZero::new(3).expect("three is nonzero");
        let tuned = PopulationAnnealingOptimizer::new(100, 1, 100, 2.0, 1.0, frequency, 2)
            .tune_cooling_rate(13, 32.0);
        approx::assert_abs_diff_eq!(tuned.cooling_rate, 2.0, epsilon = 1e-12);
    }
}
