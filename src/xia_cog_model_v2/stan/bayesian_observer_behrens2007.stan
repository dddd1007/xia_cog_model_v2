// Bayesian Observer model from Behrens et al. (2007)
// Implements hazard-rate based change-point detection in Bernoulli reward sequence
// Fixed: new array syntax, added generated quantities with log_lik

data {
  int<lower=1> T;
  array[T] int<lower=0, upper=1> y;
}

parameters {
  real<lower=0, upper=1> h;
}

transformed parameters {
  array[T + 1] real<lower=0> alpha;
  array[T + 1] real<lower=0> beta;
  array[T] real<lower=0, upper=1> p;

  // Initialize with uniform prior Beta(1,1)
  alpha[1] = 1;
  beta[1] = 1;

  for (t in 1:T) {
    // Predictive probability before observing y[t]
    p[t] = alpha[t] / (alpha[t] + beta[t]);

    // Posterior update after observing outcome y[t]
    alpha[t + 1] = (1 - h) * (alpha[t] + y[t]) + h * 1;
    beta[t + 1]  = (1 - h) * (beta[t] + 1 - y[t]) + h * 1;
  }
}

model {
  h ~ beta(1, 1);

  for (t in 1:T) {
    y[t] ~ bernoulli(p[t]);
  }
}

generated quantities {
  array[T] real log_lik;
  array[T] int y_rep;
  array[T] real surprise;

  for (t in 1:T) {
    log_lik[t] = bernoulli_lpmf(y[t] | p[t]);
    y_rep[t] = bernoulli_rng(p[t]);
    // Information-theoretic surprise: -log(p(y_t))
    if (y[t] == 1) {
      surprise[t] = -log(p[t]);
    } else {
      surprise[t] = -log(1 - p[t]);
    }
  }
}
