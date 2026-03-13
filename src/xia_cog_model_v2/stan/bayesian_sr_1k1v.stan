// Bayesian S-R learner with 1 k and 1 v
// Core model from Xia, Guo & Wang (2023, NeuroImage)
// Fixed: new array syntax, informative priors, generated quantities

data {
  int<lower=1> N;
  array[N] int<lower=0, upper=1> corr_react;
  array[N] int<lower=0, upper=1> space_loc;
}

parameters {
  real k;
  array[N] real<lower=0.01, upper=0.99> r_l;
  array[N] real<lower=0.01, upper=0.99> r_r;
  array[N] real v;
}

model {
  // Informative priors
  k ~ normal(0, 1);

  for (t in 1:N) {
    if (t == 1) {
      v[t] ~ normal(0, 2);
      r_l[t] ~ normal(0.5, 0.25);
      r_r[t] ~ normal(0.5, 0.25);
    } else {
      v[t] ~ normal(v[t - 1], exp(k));
      if (space_loc[t] == 0) {
        r_l[t] ~ beta_proportion(r_l[t - 1], exp(v[t]));
        r_r[t] ~ beta_proportion(r_r[t - 1], exp(v[t]));
        corr_react[t] ~ bernoulli(r_l[t]);
      } else if (space_loc[t] == 1) {
        r_r[t] ~ beta_proportion(r_r[t - 1], exp(v[t]));
        r_l[t] ~ beta_proportion(r_l[t - 1], exp(v[t]));
        corr_react[t] ~ bernoulli(r_r[t]);
      }
    }
  }
}

generated quantities {
  array[N] real log_lik;
  array[N] int y_rep;
  array[N] real prediction_error;

  for (t in 1:N) {
    if (space_loc[t] == 0) {
      log_lik[t] = bernoulli_lpmf(corr_react[t] | r_l[t]);
      y_rep[t] = bernoulli_rng(r_l[t]);
      prediction_error[t] = corr_react[t] - r_l[t];
    } else {
      log_lik[t] = bernoulli_lpmf(corr_react[t] | r_r[t]);
      y_rep[t] = bernoulli_rng(r_r[t]);
      prediction_error[t] = corr_react[t] - r_r[t];
    }
  }
}
