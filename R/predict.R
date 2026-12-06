#' Predict from a SizeBART fit
#'
#' Posterior means and pointwise credible intervals of the regression
#' function. If the fit was made with \code{store.trees = TRUE}, the stored
#' trees are evaluated at \code{newdata}, which may hold any covariate
#' values. Otherwise \code{newdata} must be the \code{x.test} supplied at
#' fit time (or bin identically to it), and an error is raised if it is not.
#' If \code{newdata} is \code{NULL}, the summaries are at the training
#' points.
#'
#' @param object A \code{SizeBART} fit.
#' @param newdata Optional matrix or data frame of covariates with the
#'   training columns.
#' @param level Level of the credible intervals (default 0.95).
#' @param draws Logical. Also return the matrix of draws (draws by rows of
#'   \code{newdata}).
#' @param ... Ignored.
#'
#' @return A list with elements \code{posterior_mean}, \code{lower} and
#'   \code{upper}, and \code{draws} if requested.
#' @examples
#' set.seed(1)
#' X <- matrix(runif(100 * 2), 100, 2)
#' y <- 5 * X[, 1] + rnorm(100)
#' fit <- SizeBART(X, y, M.max = 20, n.burn = 50, n.iter = 50,
#'                 verbose = FALSE, store.trees = TRUE)
#' Xnew <- matrix(runif(10 * 2), 10, 2)
#' pred <- predict(fit, Xnew)
#' cbind(pred$lower, pred$posterior_mean, pred$upper)
#' @export
predict.SizeBART <- function(object, newdata = NULL, level = 0.95, draws = FALSE, ...) {
  if (!is.null(newdata)) {
    if (!is.null(object$trees)) {
      newdata <- as.matrix(newdata)
      if (ncol(newdata) != length(object$cutpoints))
        stop("newdata must have the training columns", call. = FALSE)
      Xb <- ts_bin(newdata, object$cutpoints)
      samples <- ts_native(".ts_predict_trees")(object$trees, Xb) + object$y_bar
      if (!is.null(object$mu0_samples)) samples <- samples + object$mu0_samples   # draw-wise intercept
    } else {
      # Without stored ensembles only the x.test of the fit can be served.  The
      # posterior of f at x depends on x only through its bin vector, so the
      # stored draws are returned exactly when newdata bins identically to
      # x.test; anything else is an error (never a silent fallback).
      newdata <- as.matrix(newdata)
      same <- object$n.test > 0L && !is.null(object$x.test.bins) &&
        ncol(newdata) == length(object$cutpoints) &&
        nrow(newdata) == nrow(object$x.test.bins) &&
        identical(ts_bin(newdata, object$cutpoints), object$x.test.bins)
      if (!same) {
        stop("newdata differs from the x.test supplied at fit time: to predict at new ",
             "covariate values, fit with store.trees = TRUE (or refit with `x.test = newdata`).",
             call. = FALSE)
      }
      samples <- object$f_test_samples
    }
  } else {
    samples <- object$f_train_samples
    if (is.null(samples))
      stop("the fit has no training-point draws (store.train = FALSE): refit with store.train = TRUE, ",
           "or pass newdata", call. = FALSE)
  }

  alpha2 <- (1 - level) / 2
  out <- list(
    posterior_mean = colMeans(samples),
    lower          = apply(samples, 2, stats::quantile, probs = alpha2),
    upper          = apply(samples, 2, stats::quantile, probs = 1 - alpha2)
  )
  if (isTRUE(draws)) out$draws <- samples
  out
}

# small helper for `%||%` (if not already available)
`%||%` <- function(a, b) if (!is.null(a)) a else b
