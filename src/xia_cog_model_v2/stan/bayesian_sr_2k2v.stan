// Bayesian S-R learner with separate k_l/k_r and v_l/v_r
// Fixed: new array syntax, informative priors, generated quantities

data {
  int<lower=1> N;
  array[N] int<lower=0, upper=1> react;
  array[N] int<lower=0, upper=1> space_loc;
}

parameters {
  real k_l;
  real k_r;
  array[N] real<lower=0.01, upper=0.99> r_l;
  array[N] real<lower=0.01, upper=0.99> r_r;
  array[N] real v_l;
  array[N] real v_r;
}

model {
  // Informative priors
  k_l ~ normal(0, 1);
  k_r ~ normal(0, 1);

  for (t in 1:N) {
    if (t == 1) {
      v_l[t] ~ normal(0, 2);
      v_r[t] ~ normal(0, 2);
      r_l[t] ~ normal(0.5, 0.25);
      r_r[t] ~ normal(0.5, 0.25);
    } else {
      if (space_loc[t] == 0) {
        v_l[t] ~ normal(v_l[t - 1], exp(k_l));
        v_r[t] ~ normal(v_r[t - 1], exp(k_r));
        r_l[t] ~ beta_proportion(r_l[t - 1], exp(v_l[t]));
        r_r[t] ~ beta_proportion(r_r[t - 1], exp(v_r[t]));
        react[t] ~ bernoulli(r_l[t]);
      } else if (space_loc[t] == 1) {
        v_l[t] ~ normal(v_l[t - 1], exp(k_l));
        v_r[t] ~ normal(v_r[t - 1], exp(k_r));
        r_r[t] ~ beta_proportion(r_r[t - 1], exp(v_l[t]));
        r_l[t] ~ beta_proportion(r_l[t - 1], exp(v_r[t]));
        react[t] ~ bernoulli(r_r[t]);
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
      log_lik[t] = bernoulli_lpmf(react[t] | r_l[t]);
      y_rep[t] = bernoulli_rng(r_l[t]);
      prediction_error[t] = react[t] - r_l[t];
    } else {
      log_lik[t] = bernoulli_lpmf(react[t] | r_r[t]);
      y_rep[t] = bernoulli_rng(r_r[t]);
      prediction_error[t] = react[t] - r_r[t];
    }
  }
}
