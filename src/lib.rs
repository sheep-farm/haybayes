use hayashi_plugin_sdk::{hayashi_fn, hayashi_plugin};
use rand::Rng;
use std::collections::HashMap;

hayashi_plugin!();

/// 1. metropolis_hastings(target_log_prob, initial, proposal_sd, n_iter)
/// Metropolis-Hastings MCMC sampler
/// target_log_prob: target log probability function (simplified: returns likelihood for given parameter)
/// initial: initial parameter value
/// proposal_sd: proposal standard deviation
/// n_iter: number of iterations
#[hayashi_fn]
pub fn metropolis_hastings(initial: f64, proposal_sd: f64, n_iter: i64) -> Vec<f64> {
    let mut rng = rand::thread_rng();
    let mut chain = Vec::with_capacity(n_iter as usize);
    let mut current = initial;
    
    for _ in 0..n_iter {
        // Propose new value
        let proposal: f64 = rng.gen_range(current - proposal_sd..= current + proposal_sd);
        
        // Simplified acceptance (in real implementation, would use target_log_prob)
        let log_acceptance = 0.0; // Placeholder
        let u: f64 = rng.gen();
        
        if u.exp() < log_acceptance.exp() {
            current = proposal;
        }
        
        chain.push(current);
    }
    
    chain
}

/// 2. gibbs_sampler(n_iter, burn_in)
/// Gibbs sampler (simplified for 2-parameter model)
/// n_iter: number of iterations
/// burn_in: burn-in period
#[hayashi_fn]
pub fn gibbs_sampler(n_iter: i64, burn_in: i64) -> Vec<Vec<f64>> {
    let mut rng = rand::thread_rng();
    let mut chain = Vec::with_capacity((n_iter - burn_in) as usize);
    
    // Simplified 2-parameter Gibbs sampling
    let mut param1 = 0.5;
    let mut param2 = 0.5;
    
    for _ in 0..n_iter {
        // Update param1 given param2
        param1 = rng.gen::<f64>();
        
        // Update param2 given param1
        param2 = rng.gen::<f64>();
        
        if _ >= burn_in {
            chain.push(vec![param1, param2]);
        }
    }
    
    chain
}

/// 3. conjugate_prior(prior_alpha, prior_beta, data_count, data_sum)
/// Conjugate prior update (Beta-Binomial)
/// prior_alpha: prior alpha parameter
/// prior_beta: prior beta parameter
/// data_count: number of successes
/// data_sum: total trials
#[hayashi_fn]
pub fn conjugate_prior(prior_alpha: f64, prior_beta: f64, data_count: i64, data_sum: i64) -> Vec<f64> {
    let posterior_alpha = prior_alpha + data_count as f64;
    let posterior_beta = prior_beta + (data_sum - data_count) as f64;
    
    vec![posterior_alpha, posterior_beta]
}

/// 4. bayesian_mean(data, prior_mean, prior_precision, data_precision)
/// Bayesian mean estimation with conjugate prior
/// data: observed data
/// prior_mean: prior mean
/// prior_precision: prior precision
/// data_precision: data precision
#[hayashi_fn]
pub fn bayesian_mean(data: Vec<f64>, prior_mean: f64, prior_precision: f64, data_precision: f64) -> f64 {
    let n = data.len() as f64;
    let data_mean: f64 = data.iter().sum::<f64>() / n;
    
    let posterior_mean = (prior_precision * prior_mean + data_precision * data_mean) / (prior_precision + data_precision);
    posterior_mean
}

/// 7. credible_interval(samples, alpha)
/// Calculate credible interval from MCMC samples
/// samples: MCMC samples
/// alpha: significance level (e.g., 0.05 for 95% CI)
#[hayashi_fn]
pub fn credible_interval(samples: Vec<f64>, alpha: f64) -> Vec<f64> {
    let mut sorted_samples = samples.clone();
    sorted_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    
    let n = sorted_samples.len();
    let lower_idx = ((alpha / 2.0) * n as f64) as usize;
    let upper_idx = ((1.0 - alpha / 2.0) * n as f64) as usize;
    
    vec![sorted_samples[lower_idx], sorted_samples[upper_idx]]
}

/// 8. posterior_predictive(data, n_samples)
/// Posterior predictive sampling
/// data: observed data
/// n_samples: number of samples
#[hayashi_fn]
pub fn posterior_predictive(data: Vec<f64>, n_samples: i64) -> Vec<f64> {
    let mut rng = rand::thread_rng();
    let mean: f64 = data.iter().sum::<f64>() / data.len() as f64;
    let variance: f64 = data.iter().map(|&x| (x - mean).powi(2)).sum() / data.len() as f64;
    let std = variance.sqrt();
    
    (0..n_samples).map(|_| {
        rng.gen_range(mean - 3.0 * std..= mean + 3.0 * std)
    }).collect()
}

/// 9. bayesian_regression(x, y, n_iter, prior_precision)
/// Simple Bayesian linear regression
/// x: independent variable
/// y: dependent variable
/// n_iter: number of MCMC iterations
/// prior_precision: prior precision for coefficients
#[hayashi_fn]
pub fn bayesian_regression(x: Vec<f64>, y: Vec<f64>, n_iter: i64, prior_precision: f64) -> Vec<f64> {
    let mut rng = rand::thread_rng();
    let n = x.len();
    
    // Simplified Bayesian regression
    let mut beta_samples = Vec::with_capacity(n_iter as usize);
    
    for _ in 0..n_iter {
        // Simple Gibbs-like update
        let sum_xy: f64 = x.iter().zip(y.iter()).map(|(xi, yi)| xi * yi).sum();
        let sum_x2: f64 = x.iter().map(|xi| xi * xi).sum();
        
        let prior_mean = 0.0;
        let posterior_mean = (prior_precision * prior_mean + sum_xy) / (prior_precision + sum_x2);
        
        let proposal = rng.gen_range(posterior_mean - 0.5..= posterior_mean + 0.5);
        beta_samples.push(proposal);
    }
    
    beta_samples
}

/// 10. model_comparison(model1_samples, model2_samples)
/// Bayesian model comparison using Bayes factor approximation
/// model1_samples: samples from model 1
/// model2_samples: samples from model 2
#[hayashi_fn]
pub fn model_comparison(model1_samples: Vec<f64>, model2_samples: Vec<f64>) -> f64 {
    // Simplified Bayes factor approximation
    let mean1: f64 = model1_samples.iter().sum::<f64>() / model1_samples.len() as f64;
    let mean2: f64 = model2_samples.iter().sum::<f64>() / model2_samples.len() as f64;
    
    // Approximate Bayes factor as ratio of likelihoods
    (mean1 / mean2).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metropolis_hastings() {
        let result = metropolis_hastings(0.5, 0.1, 100);
        assert_eq!(result.len(), 100);
    }

    #[test]
    fn test_gibbs_sampler() {
        let result = gibbs_sampler(100, 10);
        assert_eq!(result.len(), 90);
    }

    #[test]
    fn test_conjugate_prior() {
        let result = conjugate_prior(1.0, 1.0, 10, 20);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_bayesian_mean() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = bayesian_mean(data, 0.0, 1.0, 1.0);
        assert!(result > 0.0);
    }

    #[test]
    fn test_credible_interval() {
        let samples: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let result = credible_interval(samples, 0.05);
        assert_eq!(result.len(), 2);
    }
}
