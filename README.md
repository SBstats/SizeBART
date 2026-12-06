# SizeBART

Bayesian additive regression trees (BART) with an adaptive ensemble size.

BART models a regression function as a sum of a fixed number of trees, usually 200. SizeBART learns the number of
trees from the data instead. Each of `M.max` candidate trees is active with probability `theta`, which has a Beta
prior, and the leaf variance is scaled by the current number of active trees. The fit returns posterior draws of
the regression function, as BART does, together with the posterior distribution of the number of trees.

## Installation

```r
# from CRAN (once released)
install.packages("SizeBART")

# development version from GitHub
# install.packages("remotes")
remotes::install_github("SBstats/SizeBART")
```

The package contains C++ code, so installing from GitHub needs a compiler (Rtools on Windows, the Xcode command
line tools on macOS).

## Example

```r
library(SizeBART)

set.seed(1)
n <- 500; p <- 10
X <- matrix(runif(n * p), n, p)
f0 <- function(X) 10 * sin(pi * X[, 1] * X[, 2]) + 20 * (X[, 3] - 0.5)^2 + 10 * X[, 4] + 5 * X[, 5]
y <- f0(X) + rnorm(n)

fit <- do.call(SizeBART, c(list(x.train = X, y.train = y), SizeBART_schedule()))
summary(fit)                         # number of trees, inclusion probability, sigma
SizeBART_meff(fit, c = 50)           # posterior of the number of trees with Monte Carlo errors
plot(fit)
head(predict(fit)$posterior_mean)    # fitted values
```

See `vignette("SizeBART-introduction")` for more.

## Citation

Bhandari, S., Chiu, B. and Ji, Y. (2026). SizeBART for adaptive ensemble size in Bayesian additive regression
trees. Manuscript.

## License

GPL (>= 3)
