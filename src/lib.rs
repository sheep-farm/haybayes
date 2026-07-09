#![allow(clippy::not_unsafe_ptr_arg_deref)]
use hayashi_plugin_sdk::{hayashi_fn, hayashi_plugin};
use rand::SeedableRng;
use rand_distr::{Beta, Distribution, Gamma, Normal, Uniform};

hayashi_plugin!();

// ── helpers ──────────────────────────────────────────────────────────────────

fn make_rng(seed: i64) -> rand::rngs::StdRng {
    rand::rngs::StdRng::seed_from_u64(seed as u64)
}

// ── 1. Metropolis-Hastings ────────────────────────────────────────────────────

/// Metropolis-Hastings MCMC sampler for a Gaussian target.
///
/// Samples from N(target_mean, target_sd) using a symmetric Gaussian proposal
/// with standard deviation `proposal_sd`. Returns `n_iter` samples (including
/// burn-in; caller is responsible for discarding burn-in if desired).
///
/// Parameters:
///   initial    – starting value of the chain
///   target_mean – mean of the target distribution
///   target_sd  – standard deviation of the target distribution (> 0)
///   proposal_sd – proposal standard deviation (> 0)
///   n_iter     – total number of iterations
///   seed       – RNG seed for reproducibility
#[hayashi_fn]
pub fn metropolis_hastings(
    initial: f64,
    target_mean: f64,
    target_sd: f64,
    proposal_sd: f64,
    n_iter: i64,
    seed: i64,
) -> Vec<f64> {
    if target_sd <= 0.0 || proposal_sd <= 0.0 || n_iter <= 0 {
        return vec![];
    }
    let mut rng = make_rng(seed);
    let proposal_dist =
        Normal::new(0.0, proposal_sd).unwrap_or_else(|_| Normal::new(0.0, 1.0).expect("fallback"));
    let uniform = Uniform::new(0.0_f64, 1.0_f64);

    let log_target = |x: f64| -> f64 {
        let z = (x - target_mean) / target_sd;
        -0.5 * z * z - target_sd.ln()
    };

    let mut chain = Vec::with_capacity(n_iter as usize);
    let mut current = initial;
    let mut log_p_current = log_target(current);

    for _ in 0..n_iter {
        let proposal = current + proposal_dist.sample(&mut rng);
        let log_p_proposal = log_target(proposal);
        let log_alpha = (log_p_proposal - log_p_current).min(0.0);
        let u: f64 = uniform.sample(&mut rng);
        if u.ln() < log_alpha {
            current = proposal;
            log_p_current = log_p_proposal;
        }
        chain.push(current);
    }
    chain
}

// ── 2. Gibbs sampler (Normal–Normal conjugate model) ─────────────────────────

/// Gibbs sampler for a bivariate Normal–Normal conjugate model.
///
/// Model: y_i ~ N(mu, sigma²), mu ~ N(mu0, tau²), sigma² fixed.
/// Samples the posterior p(mu | data) via the conjugate update:
///   mu | data ~ N(mu_post, sigma_post²)
/// where
///   sigma_post² = 1 / (n/sigma² + 1/tau²)
///   mu_post     = sigma_post² * (n * y_bar / sigma² + mu0 / tau²)
///
/// Returns a Vec of `n_iter - burn_in` posterior draws of mu.
///
/// Parameters:
///   data       – observed data vector
///   mu0        – prior mean for mu
///   tau        – prior standard deviation for mu (> 0)
///   sigma      – known likelihood standard deviation (> 0)
///   n_iter     – total Gibbs iterations
///   burn_in    – iterations to discard (must be < n_iter)
///   seed       – RNG seed
#[hayashi_fn]
pub fn gibbs_sampler(
    data: Vec<f64>,
    mu0: f64,
    tau: f64,
    sigma: f64,
    n_iter: i64,
    burn_in: i64,
    seed: i64,
) -> Vec<f64> {
    if data.is_empty() || tau <= 0.0 || sigma <= 0.0 || burn_in >= n_iter {
        return vec![];
    }
    let mut rng = make_rng(seed);
    let n = data.len() as f64;
    let y_bar: f64 = data.iter().sum::<f64>() / n;

    let sigma2 = sigma * sigma;
    let tau2 = tau * tau;
    let sigma_post2 = 1.0 / (n / sigma2 + 1.0 / tau2);
    let sigma_post = sigma_post2.sqrt();
    let mu_post = sigma_post2 * (n * y_bar / sigma2 + mu0 / tau2);

    let dist = match Normal::new(mu_post, sigma_post) {
        Ok(d) => d,
        Err(_) => return vec![],
    };
    let keep = (n_iter - burn_in) as usize;
    (0..n_iter)
        .filter_map(|i| {
            let s = dist.sample(&mut rng);
            if i >= burn_in {
                Some(s)
            } else {
                None
            }
        })
        .collect::<Vec<_>>()
        .into_iter()
        .take(keep)
        .collect()
}

// ── 3. Beta-Binomial conjugate update ────────────────────────────────────────

/// Beta-Binomial conjugate prior update.
///
/// Prior: theta ~ Beta(alpha, beta)
/// Likelihood: k successes out of n trials (Binomial)
/// Posterior: theta | k,n ~ Beta(alpha + k, beta + n - k)
///
/// Returns [posterior_alpha, posterior_beta].
#[hayashi_fn]
pub fn conjugate_prior(prior_alpha: f64, prior_beta: f64, successes: i64, trials: i64) -> Vec<f64> {
    let k = successes.max(0) as f64;
    let n = trials.max(0) as f64;
    vec![prior_alpha + k, prior_beta + (n - k).max(0.0)]
}

// ── 4. Bayesian mean (Normal–Normal conjugate) ────────────────────────────────

/// Bayesian mean estimation with Normal–Normal conjugate prior.
///
/// Model: y_i ~ N(mu, 1/data_precision), mu ~ N(prior_mean, 1/prior_precision)
/// Returns the posterior mean E[mu | data].
#[hayashi_fn]
pub fn bayesian_mean(
    data: Vec<f64>,
    prior_mean: f64,
    prior_precision: f64,
    data_precision: f64,
) -> f64 {
    if data.is_empty() || prior_precision <= 0.0 || data_precision <= 0.0 {
        return f64::NAN;
    }
    let n = data.len() as f64;
    let data_mean: f64 = data.iter().sum::<f64>() / n;
    let total_precision = prior_precision + n * data_precision;
    (prior_precision * prior_mean + n * data_precision * data_mean) / total_precision
}

// ── 5. Credible interval ─────────────────────────────────────────────────────

/// Equal-tailed credible interval from MCMC samples.
///
/// Returns [lower, upper] at level (1 - alpha). E.g. alpha=0.05 → 95% CI.
#[hayashi_fn]
pub fn credible_interval(samples: Vec<f64>, alpha: f64) -> Vec<f64> {
    if samples.is_empty() || alpha <= 0.0 || alpha >= 1.0 {
        return vec![f64::NAN, f64::NAN];
    }
    let mut sorted = samples.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let lower_idx = ((alpha / 2.0) * n as f64).floor() as usize;
    let upper_idx = ((1.0 - alpha / 2.0) * n as f64).ceil() as usize;
    let upper_idx = upper_idx.min(n - 1);
    vec![sorted[lower_idx], sorted[upper_idx]]
}

// ── 6. Posterior predictive (Normal–Normal) ───────────────────────────────────

/// Posterior predictive samples from a Normal–Normal model.
///
/// Given data, computes the posterior predictive distribution:
///   y_new | data ~ N(mu_post, sigma_post² + sigma²)
/// using the conjugate Normal–Normal update with diffuse prior (prior_precision → 0).
///
/// Parameters:
///   data       – observed data
///   sigma      – known likelihood standard deviation (> 0)
///   n_samples  – number of predictive samples
///   seed       – RNG seed
#[hayashi_fn]
pub fn posterior_predictive(data: Vec<f64>, sigma: f64, n_samples: i64, seed: i64) -> Vec<f64> {
    if data.is_empty() || sigma <= 0.0 || n_samples <= 0 {
        return vec![];
    }
    let n = data.len() as f64;
    let y_bar: f64 = data.iter().sum::<f64>() / n;
    // Diffuse prior: posterior mean = sample mean, posterior variance = sigma²/n
    let predictive_sd = (sigma * sigma * (1.0 + 1.0 / n)).sqrt();
    let dist = match Normal::new(y_bar, predictive_sd) {
        Ok(d) => d,
        Err(_) => return vec![],
    };
    let mut rng = make_rng(seed);
    (0..n_samples).map(|_| dist.sample(&mut rng)).collect()
}

// ── 7. Bayesian linear regression (Normal–Normal conjugate) ──────────────────

/// Bayesian simple linear regression via Normal conjugate posterior.
///
/// Model: y = beta * x + epsilon, epsilon ~ N(0, sigma²)
/// Prior: beta ~ N(prior_mean, 1/prior_precision)
/// Posterior: beta | data ~ N(mu_post, sigma_post²) where
///   sigma_post² = 1 / (prior_precision + sum(x²)/sigma²)
///   mu_post     = sigma_post² * (prior_precision * prior_mean + sum(x*y)/sigma²)
///
/// Returns `n_iter` posterior draws of beta.
///
/// Parameters:
///   x              – predictor vector
///   y              – outcome vector (same length as x)
///   sigma          – known error standard deviation (> 0)
///   prior_mean     – prior mean for beta
///   prior_precision – prior precision for beta (> 0)
///   n_iter         – number of posterior draws
///   seed           – RNG seed
#[hayashi_fn]
pub fn bayesian_regression(
    x: Vec<f64>,
    y: Vec<f64>,
    sigma: f64,
    prior_mean: f64,
    prior_precision: f64,
    n_iter: i64,
    seed: i64,
) -> Vec<f64> {
    if x.len() != y.len() || x.is_empty() || sigma <= 0.0 || prior_precision <= 0.0 {
        return vec![];
    }
    let sigma2 = sigma * sigma;
    let sum_x2: f64 = x.iter().map(|xi| xi * xi).sum();
    let sum_xy: f64 = x.iter().zip(y.iter()).map(|(xi, yi)| xi * yi).sum();

    let posterior_precision = prior_precision + sum_x2 / sigma2;
    let sigma_post = (1.0 / posterior_precision).sqrt();
    let mu_post = (prior_precision * prior_mean + sum_xy / sigma2) / posterior_precision;

    let dist = match Normal::new(mu_post, sigma_post) {
        Ok(d) => d,
        Err(_) => return vec![],
    };
    let mut rng = make_rng(seed);
    (0..n_iter).map(|_| dist.sample(&mut rng)).collect()
}

// ── 8. Bayes factor (Savage-Dickey density ratio) ────────────────────────────

/// Bayes factor approximation via Savage-Dickey density ratio.
///
/// Estimates BF₁₀ = p(theta=0 | data) / p(theta=0 | prior) using kernel
/// density estimation at theta=0 from the MCMC samples of model 1 vs model 2.
///
/// This is a rough approximation; for proper BF computation use bridge sampling.
/// Returns log(BF) = log(density_model1_at_0) - log(density_model2_at_0).
#[hayashi_fn]
pub fn model_comparison(model1_samples: Vec<f64>, model2_samples: Vec<f64>) -> f64 {
    if model1_samples.is_empty() || model2_samples.is_empty() {
        return f64::NAN;
    }
    // Gaussian KDE at 0 with Silverman bandwidth
    let kde_at_zero = |samples: &[f64]| -> f64 {
        let n = samples.len() as f64;
        let mean: f64 = samples.iter().sum::<f64>() / n;
        let var: f64 = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
        let sd = var.sqrt();
        if sd < 1e-12 {
            return 0.0;
        }
        let bw = 1.06 * sd * n.powf(-0.2); // Silverman's rule
        let inv_bw = 1.0 / bw;
        let norm = 1.0 / ((2.0 * std::f64::consts::PI).sqrt() * bw * n);
        samples
            .iter()
            .map(|&xi| {
                let z = xi * inv_bw;
                norm * (-0.5 * z * z).exp()
            })
            .sum()
    };
    let d1 = kde_at_zero(&model1_samples);
    let d2 = kde_at_zero(&model2_samples);
    if d1 <= 0.0 || d2 <= 0.0 {
        return f64::NAN;
    }
    d1.ln() - d2.ln()
}

// ── 9. Beta posterior samples ─────────────────────────────────────────────────

/// Sample from the Beta posterior Beta(alpha + successes, beta + failures).
///
/// Useful for Bayesian A/B testing. Returns `n_samples` draws.
#[hayashi_fn]
pub fn beta_posterior(
    prior_alpha: f64,
    prior_beta: f64,
    successes: i64,
    trials: i64,
    n_samples: i64,
    seed: i64,
) -> Vec<f64> {
    let post_alpha = prior_alpha + successes.max(0) as f64;
    let post_beta = prior_beta + (trials - successes).max(0) as f64;
    if post_alpha <= 0.0 || post_beta <= 0.0 || n_samples <= 0 {
        return vec![];
    }
    let dist = match Beta::new(post_alpha, post_beta) {
        Ok(d) => d,
        Err(_) => return vec![],
    };
    let mut rng = make_rng(seed);
    (0..n_samples).map(|_| dist.sample(&mut rng)).collect()
}

// ── 10. Normal-Gamma posterior (unknown mean and variance) ────────────────────

/// Sample from the Normal-Gamma posterior for unknown mean and precision.
///
/// Model: y_i ~ N(mu, 1/tau), with Normal-Gamma prior:
///   mu | tau ~ N(mu0, 1/(kappa0 * tau))
///   tau ~ Gamma(alpha0, beta0)
///
/// Posterior parameters (conjugate update):
///   kappa_n = kappa0 + n
///   mu_n    = (kappa0 * mu0 + n * y_bar) / kappa_n
///   alpha_n = alpha0 + n/2
///   beta_n  = beta0 + 0.5*sum((yi - y_bar)²) + kappa0*n*(y_bar-mu0)²/(2*kappa_n)
///
/// Returns n_samples draws as [[mu_1, tau_1], [mu_2, tau_2], ...] flattened.
#[hayashi_fn]
pub fn normal_gamma_posterior(
    data: Vec<f64>,
    mu0: f64,
    kappa0: f64,
    alpha0: f64,
    beta0: f64,
    n_samples: i64,
    seed: i64,
) -> Vec<f64> {
    if data.is_empty() || kappa0 <= 0.0 || alpha0 <= 0.0 || beta0 <= 0.0 || n_samples <= 0 {
        return vec![];
    }
    let n = data.len() as f64;
    let y_bar: f64 = data.iter().sum::<f64>() / n;
    let ss: f64 = data.iter().map(|&y| (y - y_bar).powi(2)).sum();

    let kappa_n = kappa0 + n;
    let mu_n = (kappa0 * mu0 + n * y_bar) / kappa_n;
    let alpha_n = alpha0 + n / 2.0;
    let beta_n = beta0 + 0.5 * ss + kappa0 * n * (y_bar - mu0).powi(2) / (2.0 * kappa_n);

    let mut rng = make_rng(seed);
    let gamma_dist = match Gamma::new(alpha_n, 1.0 / beta_n) {
        Ok(d) => d,
        Err(_) => return vec![],
    };
    let mut out = Vec::with_capacity(n_samples as usize * 2);
    for _ in 0..n_samples {
        let tau: f64 = gamma_dist.sample(&mut rng);
        let mu_sd = (1.0 / (kappa_n * tau)).sqrt();
        let mu_dist = match Normal::new(mu_n, mu_sd) {
            Ok(d) => d,
            Err(_) => continue,
        };
        let mu: f64 = mu_dist.sample(&mut rng);
        out.push(mu);
        out.push(tau);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // #[hayashi_fn] renomeia a fn original para __hayashi_impl_<nome> e gera
    // um wrapper extern "C" com o nome público. Os testes chamam __hayashi_impl_*.

    #[test]
    fn test_metropolis_hastings_length() {
        let chain = __hayashi_impl_metropolis_hastings(0.0, 0.0, 1.0, 0.5, 1000, 42);
        assert_eq!(chain.len(), 1000);
    }

    #[test]
    fn test_metropolis_hastings_mean() {
        // Com amostras suficientes, a média da cadeia deve ser próxima de target_mean=5.0
        let chain = __hayashi_impl_metropolis_hastings(0.0, 5.0, 1.0, 0.5, 50_000, 42);
        let mean: f64 = chain[10_000..].iter().sum::<f64>() / 40_000.0;
        assert!((mean - 5.0).abs() < 0.1, "mean={mean}");
    }

    #[test]
    fn test_gibbs_sampler() {
        let data: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
        let result = __hayashi_impl_gibbs_sampler(data, 0.0, 10.0, 1.0, 500, 50, 42);
        assert_eq!(result.len(), 450);
        // Média posterior deve ser próxima da média dos dados (~2.45)
        let post_mean: f64 = result.iter().sum::<f64>() / result.len() as f64;
        assert!((post_mean - 2.45).abs() < 0.5, "post_mean={post_mean}");
    }

    #[test]
    fn test_conjugate_prior() {
        let result = __hayashi_impl_conjugate_prior(1.0, 1.0, 10, 20);
        assert_eq!(result, vec![11.0, 11.0]);
    }

    #[test]
    fn test_bayesian_mean() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = __hayashi_impl_bayesian_mean(data, 0.0, 1.0, 1.0);
        // posterior mean = (1*0 + 5*1*3) / (1 + 5*1) = 15/6 = 2.5
        assert!((result - 2.5).abs() < 1e-10, "result={result}");
    }

    #[test]
    fn test_credible_interval() {
        let samples: Vec<f64> = (0..1000).map(|i| i as f64 / 10.0).collect();
        let ci = __hayashi_impl_credible_interval(samples, 0.05);
        assert_eq!(ci.len(), 2);
        assert!(ci[0] < ci[1]);
        // percentil 2.5 ≈ 2.5, percentil 97.5 ≈ 97.5
        assert!(ci[0] < 5.0 && ci[1] > 90.0);
    }

    #[test]
    fn test_beta_posterior() {
        let samples = __hayashi_impl_beta_posterior(1.0, 1.0, 7, 10, 1000, 42);
        assert_eq!(samples.len(), 1000);
        // Beta(8, 4) tem média 8/12 ≈ 0.667
        let mean: f64 = samples.iter().sum::<f64>() / 1000.0;
        assert!((mean - 0.667).abs() < 0.05, "mean={mean}");
    }

    #[test]
    fn test_normal_gamma_posterior() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let out = __hayashi_impl_normal_gamma_posterior(data, 0.0, 1.0, 1.0, 1.0, 100, 42);
        assert_eq!(out.len(), 200); // 100 draws × 2 (mu, tau)
    }
}
