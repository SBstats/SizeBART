#' Print and summarize a SizeBART fit
#'
#' \code{print} shows the call, the run settings and the posterior mean of
#' the number of active trees. \code{summary} gives the posterior mean,
#' standard deviation, median and an equal-tailed credible interval for the
#' number of active trees \eqn{M_{\mathrm{eff}}}, the inclusion probability
#' \eqn{\theta} and the error standard deviation \eqn{\sigma}.
#'
#' @param x A \code{SizeBART} fit, or for \code{print.summary.SizeBART} the
#'   output of \code{summary}.
#' @param object A \code{SizeBART} fit.
#' @param level Level of the credible intervals (default 0.95).
#' @param ... Ignored.
#' @return \code{print} methods return their argument invisibly.
#'   \code{summary} returns an object of class \code{"summary.SizeBART"}.
#' @examples
#' set.seed(1)
#' X <- matrix(runif(100 * 2), 100, 2)
#' y <- 5 * X[, 1] + rnorm(100)
#' fit <- SizeBART(X, y, M.max = 20, n.burn = 50, n.iter = 50, verbose = FALSE)
#' print(fit)
#' summary(fit, level = 0.9)
#' @name SizeBART-methods
NULL

#' @rdname SizeBART-methods
#' @export
print.SizeBART <- function(x, ...) {
  cat("SizeBART fit\n")
  cat("  Call: ", deparse(x$call, width.cutoff = 60L), "\n", sep = "")
  cat("  M.max =", x$M.max, "  n.train =", x$n.train,
      "  n.iter =", x$n.iter, "  n.burn =", x$n.burn, "\n")
  cat("  Posterior mean of M_eff: ",
      sprintf("%.1f", mean(x$M_eff_samples)), "\n")
  invisible(x)
}

#' @rdname SizeBART-methods
#' @export
summary.SizeBART <- function(object, level = 0.95, ...) {
  alpha2 <- (1 - level) / 2
  qfun <- function(v) stats::quantile(v, c(alpha2, 0.5, 1 - alpha2))
  m_eff <- object$M_eff_samples

  out <- list(
    M_eff_summary = c(mean = mean(m_eff),
                      sd = stats::sd(m_eff),
                      qfun(m_eff)),
    theta_summary = c(mean = mean(object$theta_samples),
                      sd = stats::sd(object$theta_samples),
                      qfun(object$theta_samples)),
    sigma_summary = c(mean = mean(sqrt(object$sigma2_samples)),
                      sd = stats::sd(sqrt(object$sigma2_samples)),
                      qfun(sqrt(object$sigma2_samples))),
    n.iter = object$n.iter,
    M.max = object$M.max
  )
  class(out) <- "summary.SizeBART"
  out
}

#' @rdname SizeBART-methods
#' @export
print.summary.SizeBART <- function(x, ...) {
  cat("SizeBART posterior summary (n.iter =", x$n.iter,
      "saved samples; M.max =", x$M.max, ")\n\n")
  cat("Effective number of trees (M_eff):\n")
  print(round(x$M_eff_summary, 2))
  cat("\nInclusion probability (theta):\n")
  print(round(x$theta_summary, 3))
  cat("\nResidual standard deviation (sigma):\n")
  print(round(x$sigma_summary, 3))
  invisible(x)
}

#' Plot a SizeBART fit
#'
#' Draws three panels: the trace of the number of active trees over the
#' retained draws, its posterior histogram, and the marginal posterior
#' inclusion probability of each candidate tree. The tree labels are
#' exchangeable, so every tree has the same inclusion probability
#' \eqn{E(M_{\mathrm{eff}} \mid Y)/M_{\max}}.
#'
#' @param x A \code{SizeBART} fit.
#' @param ... Ignored.
#' @return \code{x}, invisibly.
#' @examples
#' set.seed(1)
#' X <- matrix(runif(100 * 2), 100, 2)
#' y <- 5 * X[, 1] + rnorm(100)
#' fit <- SizeBART(X, y, M.max = 20, n.burn = 50, n.iter = 50, verbose = FALSE)
#' plot(fit)
#' @export
plot.SizeBART <- function(x, ...) {
  oldpar <- graphics::par(mfrow = c(1, 3), mar = c(4, 4, 2, 1))
  on.exit(graphics::par(oldpar), add = TRUE)

  # 1. Trace
  plot(x$M_eff_samples, type = "l",
       xlab = "Iteration (post-burn-in)", ylab = expression(M[eff]),
       main = "Trace of effective tree count")

  # 2. Posterior histogram
  graphics::hist(x$M_eff_samples, breaks = 30,
                 xlab = expression(M[eff]),
                 main = "Posterior of effective tree count")

  # 3. Marginal inclusion probabilities
  # Labels are exchangeable: Pr(w_m = 1 | Y) = E[M_eff | Y] / M.max
  inc_probs <- rep(mean(x$M_eff_samples) / x$M.max, x$M.max)
  plot(seq_along(inc_probs), inc_probs, type = "h",
       xlab = "Tree index m", ylab = "Pr(w_m = 1 | Y)",
       main = "Marginal inclusion probabilities",
       ylim = c(0, 1))
  graphics::abline(h = 0.5, lty = 2, col = "gray")

  invisible(x)
}
