#' Extract posterior draws from a fit
#'
#' Returns one component of a \code{SizeBART} fit:
#' \describe{
#'   \item{\code{"M_eff"}}{Draws of the number of active trees
#'     \eqn{M_{\mathrm{eff}} = \sum_m w_m}.}
#'   \item{\code{"theta"}}{Draws of the inclusion probability.}
#'   \item{\code{"sigma2"}}{Draws of the error variance.}
#'   \item{\code{"f_train"}}{Draws of the regression function at the
#'     training points.}
#'   \item{\code{"f_test"}}{Draws of the regression function at the test
#'     points (\code{NULL} if \code{x.test} was not supplied).}
#'   \item{\code{"w"}}{Matrix of inclusion indicators (draws by
#'     \code{M.max}).}
#'   \item{\code{"inclusion_prob"}}{Marginal posterior inclusion probability
#'     \eqn{\Pr(w_m = 1 \mid Y)} of each candidate tree.}
#' }
#'
#' @param object A \code{SizeBART} fit.
#' @param type One of the strings above.
#' @param ... Ignored.
#' @return The requested component.
#' @examples
#' set.seed(1)
#' X <- matrix(runif(100 * 2), 100, 2)
#' y <- 5 * X[, 1] + rnorm(100)
#' fit <- SizeBART(X, y, M.max = 20, n.burn = 50, n.iter = 50, verbose = FALSE)
#' table(extract(fit, "M_eff"))
#' @export
extract <- function(object, ...) UseMethod("extract")

#' @rdname extract
#' @export
extract.SizeBART <- function(object, type = c("M_eff", "theta", "sigma2",
                                            "f_train", "f_test",
                                            "w", "inclusion_prob"), ...) {
  type <- match.arg(type)
  switch(type,
    M_eff          = object$M_eff_samples,
    theta          = object$theta_samples,
    sigma2         = object$sigma2_samples,
    f_train        = object$f_train_samples,
    f_test         = object$f_test_samples,
    w              = object$w_samples,
    # Rao-Blackwellised: labels are exchangeable, Pr(w_m = 1 | Y) = E[M_eff | Y] / M.max
    inclusion_prob = rep(mean(object$M_eff_samples) / object$M.max, object$M.max)
  )
}
