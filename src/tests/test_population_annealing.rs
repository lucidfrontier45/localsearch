use std::{num::NonZero, time::Duration};

use approx::assert_abs_diff_eq;

use super::QuadraticModel;
use crate::optim::{LocalSearchOptimizer, PopulationAnnealingOptimizer};

#[test]
fn test() {
    let model = QuadraticModel::new(3, vec![2.0, 0.0, -3.5], (-10.0, 10.0));
    let opt = PopulationAnnealingOptimizer::new(
        10000,
        10,
        1000,
        1.0,
        0.99,
        NonZero::new(100).expect("update_frequency must be >= 1"),
        32,
    )
    .tune_initial_temperature(&model, None, 1000, 0.8)
    .tune_cooling_rate(5000);
    let (final_solution, final_score) = opt
        .run(&model, None, 5000, Duration::from_secs(10))
        .unwrap();
    assert_abs_diff_eq!(2.0, final_solution[0], epsilon = 0.05);
    assert_abs_diff_eq!(0.0, final_solution[1], epsilon = 0.05);
    assert_abs_diff_eq!(-3.5, final_solution[2], epsilon = 0.05);
    assert_abs_diff_eq!(0.0, final_score.into_inner(), epsilon = 0.05);
}

#[test]
#[should_panic(expected = "population_size must be >= 1")]
fn test_zero_population_size_panics() {
    PopulationAnnealingOptimizer::new(100, 1, 50, 100.0, 1.05, NonZero::<usize>::MIN, 0);
}

#[test]
fn test_large_negative_scores_no_panic() {
    use super::{LocalsearchError, OptModel, ScoreType};
    #[derive(Clone)]
    struct ShiftedQuadratic;

    impl OptModel for ShiftedQuadratic {
        type SolutionType = f64;
        type TransitionType = ();
        type ScoreType = ScoreType;

        fn generate_random_solution<R: rand::Rng>(
            &self,
            rng: &mut R,
        ) -> Result<(f64, ScoreType), LocalsearchError> {
            use rand::RngExt as _;
            let x: f64 = rng.random();
            Ok((x, ScoreType::new(x * x - 1e4).expect("sample is finite")))
        }

        fn generate_trial_solution<R: rand::Rng>(
            &self,
            _: f64,
            _: ScoreType,
            rng: &mut R,
        ) -> (f64, (), ScoreType) {
            let (x, score) = self
                .generate_random_solution(rng)
                .expect("sampling always succeeds");
            (x, (), score)
        }
    }

    let opt = PopulationAnnealingOptimizer::new(
        100,
        1,
        50,
        100.0,
        1.05,
        NonZero::new(5).expect("five is positive"),
        8,
    )
    .with_seed(42);
    let (_, score) = opt
        .run(&ShiftedQuadratic, None, 30, Duration::from_secs(10))
        .expect("optimization succeeds");
    assert!((-1e4..=-9999.0).contains(&score.into_inner()));
}
