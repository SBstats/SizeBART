# SizeBART 0.0.0

* First release.
* `SizeBART()` fits Bayesian additive regression trees in which the number of trees is learned from the data: each
  of `M.max` candidate trees carries an inclusion indicator, the number of active trees has a Beta-Binomial prior,
  and the leaf variance `sigma_mu2 / M` follows the current number of trees.
* `SizeBART_control(ensemble = "fixed", M.fixed = m)` fits the same model with exactly `m` trees.
* `SizeBART_schedule()` gives the recommended run length, and `SizeBART_meff()` summarizes the posterior of the
  number of trees with Monte Carlo standard errors.
* `predict()` evaluates stored trees at new covariate values (`store.trees = TRUE`).
* `SizeBART_ids()` returns identifiers of the prior settings and of the sampler settings of a fit.
