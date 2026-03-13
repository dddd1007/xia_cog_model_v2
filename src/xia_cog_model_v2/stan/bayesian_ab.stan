// Bayesian Abstract-Bias learner with volatility
// Fixed: new array syntax, informative priors, generated quantities

data {
  int<lower=1> N;
  array[N] int<lower=0, upper=1> y;
}

parameters {
  real k;
  array[N] real<lower=0.01, upper=0.99> r;
  array[N] real v;
}

model {
  // Informative priors (replacing uniform(-10,10) and uniform(0,100))
  k ~ normal(0, 1);

  for (t in 1:N) {
    if (t == 1) {
      v[t] ~ normal(0, 2);
      r[t] ~ normal(0.5, 0.25);
    } else {
      v[t] ~ normal(v[t - 1], exp(k));
      r[t] ~ beta_proportion(r[t - 1], exp(v[t]));
    }
    y[t] ~ bernoulli(r[t]);
  }
}

generated quantities {
  array[N] real log_lik;
  array[N] int y_rep;
  array[N] real prediction_error;

  for (t in 1:N) {
    log_lik[t] = bernoulli_lpmf(y[t] | r[t]);
    y_rep[t] = bernoulli_rng(r[t]);
    prediction_error[t] = y[t] - r[t];
  }
}
