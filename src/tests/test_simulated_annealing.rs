use std::{num::NonZero, time::Duration};

use approx::assert_abs_diff_eq;

use super::QuadraticModel;
use crate::optim::{
    GenericLocalSearchOptimizer, LocalSearchOptimizer, SimulatedAnnealing,
    SimulatedAnnealingOptimizer,
};

#[test]
fn test() {
    let model = QuadraticModel::new(3, vec![2.0, 0.0, -3.5], (-10.0, 10.0));
    let opt = SimulatedAnnealingOptimizer::new(
        10000,
        10,
        10,
        1.0,
        0.99,
        NonZero::new(1).expect("update_frequency must be >= 1"),
    );
    let (final_solution, final_score) = opt
        .run(&model, None, 5000, Duration::from_secs(10))
        .unwrap();
    assert_abs_diff_eq!(2.0, final_solution[0], epsilon = 0.05);
    assert_abs_diff_eq!(0.0, final_solution[1], epsilon = 0.05);
    assert_abs_diff_eq!(-3.5, final_solution[2], epsilon = 0.05);
    assert_abs_diff_eq!(0.0, final_score.into_inner(), epsilon = 0.05);
}

#[test]
fn test_handler_tune_initial_temperature() {
    let model = QuadraticModel::new(3, vec![2.0, 0.0, -3.5], (-10.0, 10.0));
    let handler = SimulatedAnnealing::new(
        1.0,
        0.99,
        NonZero::new(1).expect("update_frequency must be >= 1"),
    )
    .tune_initial_temperature(&model, None, 1000, 0.8, None)
    .tune_cooling_rate(5000, 1e2);
    assert!(
        handler.beta > 0.0,
        "tuned beta must be positive, got {}",
        handler.beta
    );
    assert!(
        handler.cooling_rate.is_finite() && handler.cooling_rate > 0.0,
        "tuned cooling rate must be positive and finite, got {}",
        handler.cooling_rate
    );

    let opt = GenericLocalSearchOptimizer::new(10000, 10, 10, handler);
    let (final_solution, final_score) = opt
        .run(&model, None, 5000, Duration::from_secs(10))
        .unwrap();
    assert_abs_diff_eq!(2.0, final_solution[0], epsilon = 0.05);
    assert_abs_diff_eq!(0.0, final_solution[1], epsilon = 0.05);
    assert_abs_diff_eq!(-3.5, final_solution[2], epsilon = 0.05);
    assert_abs_diff_eq!(0.0, final_score.into_inner(), epsilon = 0.05);
}
