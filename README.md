# haybayes

Bayesian econometrics plugin for Hayashi.

## Installation

```bash
hay install sheep-farm/haybayes
```

## Usage

```hayashi
import("sheep-farm/haybayes", as=bayes)

// Metropolis-Hastings MCMC sampling
let chain = bayes::metropolis_hastings(0.5, 0.1, 1000)
print(chain)

// Bayesian mean estimation
let data = [1.0, 2.0, 3.0, 4.0, 5.0]
let posterior_mean = bayes::bayesian_mean(data, 0.0, 1.0, 1.0)
print(posterior_mean)

// Credible interval from MCMC samples
let ci = bayes::credible_interval(chain, 0.05)
print(ci)
```

## Functions

### MCMC Sampling
- `metropolis_hastings(initial, proposal_sd, n_iter)` - Metropolis-Hastings sampler
- `gibbs_sampler(n_iter, burn_in)` - Gibbs sampler for 2-parameter models

### Bayesian Inference
- `conjugate_prior(prior_alpha, prior_beta, data_count, data_sum)` - Conjugate prior update
- `bayesian_mean(data, prior_mean, prior_precision, data_precision)` - Bayesian mean estimation
- `bayesian_regression(x, y, n_iter, prior_precision)` - Bayesian linear regression

### Posterior Analysis
- `credible_interval(samples, alpha)` - Calculate credible interval
- `posterior_predictive(data, n_samples)` - Posterior predictive sampling
- `model_comparison(model1_samples, model2_samples)` - Bayesian model comparison

## Development

```bash
cargo build --release
cp target/release/libhaybayes.so ~/.hay/packages/sheep-farm/haybayes.so
```

## Dependencies

- **rand**: Random number generation for MCMC
