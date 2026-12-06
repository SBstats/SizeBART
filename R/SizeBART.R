#' Bayesian additive regression trees with adaptive ensemble size
#'
#' Fits a sum-of-trees regression model in which the number of trees is
#' learned from the data. Each of \code{M.max} candidate trees is active with
#' probability \eqn{\theta}, and \eqn{\theta \sim \mathrm{Beta}(a_\theta,
#' b_\theta)}, so the number of active trees \eqn{M_{\mathrm{eff}}} has a
#' Beta-Binomial prior. Given \eqn{M_{\mathrm{eff}} = M}, the active trees
#' follow the tree prior of Chipman, George and McCulloch (2010), restricted
#' to trees whose leaves hold at least \code{n.min} training observations,
#' the leaf values are independent \eqn{N(0, \sigma_\mu^2/M)}, and the errors
#' are independent \eqn{N(0, \sigma^2)}.
#'
#' The model is \eqn{Y_i = \bar Y + \mu_0 + f(x_i) + \varepsilon_i}, where
#' \eqn{f} is the sum of the active trees and \eqn{\mu_0} is an optional
#' intercept. The inactive trees and \eqn{\theta} are integrated out of the
#' sampler. Each sweep updates every active tree by grow, prune, change and
#' cut-point moves with its leaf values integrated out, then draws its leaf
#' values, and updates \eqn{\sigma^2} and \eqn{\mu_0}. The number of active
#' trees changes through reversible-jump birth and death moves of
#' single-split trees and through moves that pair a single-split tree with an
#' existing tree. During the first part of the burn-in the number of trees is
#' held at its initial value (see \code{warm.frac} in
#' \code{\link{SizeBART_control}}).
#'
#' @param x.train Numeric matrix or data frame of training covariates
#'   (\eqn{n} rows, \eqn{p} columns).
#' @param y.train Numeric response vector of length \eqn{n}.
#' @param x.test Optional matrix or data frame of test covariates with the
#'   same columns as \code{x.train}. Draws of \eqn{f} at these points are
#'   returned in \code{f_test_samples}.
#' @param M.max Maximum number of trees (default 200).
#' @param a.theta,b.theta Parameters of the Beta prior on the inclusion
#'   probability \eqn{\theta} (default 1 and 5, so the prior mean number of
#'   active trees is \code{M.max}/6).
#' @param alpha,beta Parameters of the tree prior: a node at depth \eqn{d}
#'   splits with probability \eqn{\alpha (1 + d)^{-\beta}} (default 0.95
#'   and 2).
#' @param sigma_mu2 Leaf scale \eqn{\sigma_\mu^2}. The default is
#'   \code{leaf.scale} times \eqn{\{(\max Y - \min Y)/4\}^2}.
#' @param leaf.scale Positive multiplier of the default leaf scale
#'   (default 1). Cannot be combined with \code{sigma_mu2}.
#' @param intercept Logical. If \code{TRUE} (default), the model includes the
#'   intercept \eqn{\mu_0 \sim N(0, \sigma_{\mathrm{int}}^2)}, drawn at every
#'   sweep. The draws of \eqn{f} include it.
#' @param sigma_int2 Prior variance \eqn{\sigma_{\mathrm{int}}^2} of the
#'   intercept. The default is \eqn{\{(\max Y - \min Y)/4\}^2}.
#' @param nu,lambda Prior \eqn{\sigma^{-2} \sim \mathrm{Gamma}(\nu/2,
#'   \nu\lambda/2)}. The default \code{lambda} puts the 90\% prior quantile
#'   of \eqn{\sigma} at \eqn{\hat\sigma}, the residual standard deviation of
#'   a least-squares fit (the standard deviation of \code{y.train} when
#'   \eqn{p \ge n - 1}).
#' @param n.iter Number of retained draws.
#' @param n.burn Number of burn-in sweeps.
#' @param thin Thinning interval. The sampler runs
#'   \code{n.burn + n.iter * thin} sweeps.
#' @param verbose Logical. Print progress every 100 sweeps.
#' @param seed Optional integer. If supplied, \code{set.seed(seed)} is called
#'   before sampling. The sampler uses the random number generator of R, so
#'   calling \code{set.seed()} beforehand is equivalent.
#' @param sigma2.fixed Optional positive number. If supplied, \eqn{\sigma^2}
#'   is held at this value instead of being sampled.
#' @param tau2.mode \code{"scaled"} (default): the leaf variance is
#'   \eqn{\sigma_\mu^2/M} and follows the current number of active trees.
#'   \code{"fixed"}: the leaf variance is \eqn{\sigma_\mu^2/\bar M}, where
#'   \eqn{\bar M = M_{\max} a_\theta/(a_\theta + b_\theta)} is the prior mean
#'   number of active trees.
#' @param cutpoints \code{"data"} (default): for each covariate, the
#'   midpoints between its distinct values if there are at most
#'   \code{n.cuts + 1} of them, and otherwise \code{n.cuts} equally spaced
#'   cut-points over its range. \code{"grid"}: the fixed grid
#'   \eqn{l/(C+1)}, \eqn{l = 1, \dots, C}, for covariates on \eqn{[0, 1]}.
#' @param n.cuts Number of cut-points per covariate: at most 100 by default
#'   for \code{"data"}, and \eqn{C = 99} by default for \code{"grid"}.
#' @param n.min Minimum number of training observations in each leaf
#'   (default 5).
#' @param control List of sampler settings from
#'   \code{\link{SizeBART_control}}.
#' @param store.w Logical. Return the matrix \code{w_samples} of inclusion
#'   indicators. The tree labels are exchangeable, so in each draw the active
#'   labels are a uniformly random subset of size \eqn{M_{\mathrm{eff}}}.
#' @param store.train Logical. Return the draws of \eqn{f} at the training
#'   points (\code{f_train_samples}).
#' @param store.trees Logical. Store the trees of every retained draw, so that
#'   \code{\link{predict.SizeBART}} can evaluate the fit at covariate values
#'   that were not supplied at fit time. This increases memory use.
#'
#' @return An object of class \code{"SizeBART"}, a list whose main
#'   components are
#'   \item{f_train_samples}{\code{n.iter} by \eqn{n} matrix of draws of
#'     \eqn{\bar Y + \mu_0 + f} at the training points.}
#'   \item{f_test_samples}{The same at the rows of \code{x.test}.}
#'   \item{M_eff_samples}{Draws of the number of active trees.}
#'   \item{theta_samples}{Draws of the inclusion probability \eqn{\theta}.}
#'   \item{sigma2_samples}{Draws of the error variance \eqn{\sigma^2}.}
#'   \item{mu0_samples}{Draws of the intercept \eqn{\mu_0}.}
#'   \item{w_samples}{\code{n.iter} by \code{M.max} matrix of inclusion
#'     indicators.}
#'   \item{rb_pmf, rb}{Rao-Blackwellized estimate of the posterior
#'     distribution of \eqn{M_{\mathrm{eff}}}, see
#'     \code{\link{SizeBART_meff}}.}
#'   \item{trees}{Stored trees (if \code{store.trees = TRUE}).}
#'   \item{accept, time}{Move counts and run time in seconds.}
#'   \item{ids}{Identifiers of the prior settings and of the sampler
#'     settings, see \code{\link{SizeBART_ids}}.}
#'   The remaining components are used by the methods of the class.
#'
#' @references Chipman, H. A., George, E. I. and McCulloch, R. E. (2010).
#'   BART: Bayesian additive regression trees. \emph{The Annals of Applied
#'   Statistics}, 4(1), 266--298. \doi{10.1214/09-AOAS285}
#'
#' @seealso \code{\link{SizeBART_control}}, \code{\link{SizeBART_schedule}},
#'   \code{\link{predict.SizeBART}}, \code{\link{SizeBART_meff}},
#'   \code{\link{summary.SizeBART}}.
#'
#' @examples
#' set.seed(1)
#' n <- 200; p <- 5
#' X <- matrix(runif(n * p), n, p)
#' y <- 10 * sin(pi * X[, 1] * X[, 2]) + 20 * (X[, 3] - 0.5)^2 +
#'   10 * X[, 4] + 5 * X[, 5] + rnorm(n)
#' fit <- SizeBART(X, y, M.max = 50, n.burn = 200, n.iter = 200,
#'                 verbose = FALSE, seed = 1)
#' fit
#' summary(fit)
#' head(predict(fit)$posterior_mean)
#' @export
SizeBART <- function(x.train,
                   y.train,
                   x.test = NULL,
                   M.max = 200L,
                   a.theta = 1,
                   b.theta = 5,
                   alpha = 0.95,
                   beta = 2,
                   sigma_mu2 = NULL,
                   leaf.scale = 1,
                   intercept = TRUE,
                   sigma_int2 = NULL,
                   nu = 3,
                   lambda = NULL,
                   n.iter = 2000L,
                   n.burn = 1000L,
                   thin = 1L,
                   verbose = TRUE,
                   seed = NULL,
                   sigma2.fixed = NULL,
                   tau2.mode = c("scaled", "fixed"),
                   cutpoints = c("data", "grid"),
                   n.cuts = NULL,
                   n.min = 5L,
                   control = SizeBART_control(),
                   store.w = TRUE,
                   store.train = TRUE,
                   store.trees = FALSE) {
  cl <- match.call()
  validate_inputs(x.train, y.train, M.max, a.theta, b.theta)
  tau2.mode <- match.arg(tau2.mode)
  cutpoints <- match.arg(cutpoints)
  if (is.data.frame(x.train)) x.train <- as.matrix(x.train)
  if (!is.null(x.test) && is.data.frame(x.test)) x.test <- as.matrix(x.test)
  storage.mode(x.train) <- "double"
  if (!is.null(seed)) set.seed(seed)

  n <- nrow(x.train); p <- ncol(x.train)
  # Algorithm 1 centres Y at its mean; "midrange" exists only for the fixed-K
  # prior-difference ablation against dbarts (which centres at the midrange)
  y_bar <- if (identical(control$y.center, "midrange")) mean(range(y.train)) else mean(y.train)
  yc <- y.train - y_bar
  if (!is.numeric(leaf.scale) || length(leaf.scale) != 1L || !(leaf.scale > 0)) stop("leaf.scale must be a positive number", call. = FALSE)
  sigma_mu2_user <- !is.null(sigma_mu2)
  if (sigma_mu2_user && leaf.scale != 1) stop("give either sigma_mu2 or leaf.scale, not both", call. = FALSE)
  # the default calibration needs a nonconstant response (it gives sigma_mu2 = lambda = 0 otherwise)
  if (!(diff(range(y.train)) > 0) && (is.null(sigma_mu2) || is.null(lambda) || (isTRUE(intercept) && is.null(sigma_int2))))
    stop("y.train is constant: the default calibration gives zero prior scales; supply positive sigma_mu2, lambda",
         if (isTRUE(intercept)) " and sigma_int2" else "", call. = FALSE)
  if (is.null(sigma_mu2)) sigma_mu2 <- leaf.scale * (diff(range(y.train)) / 4)^2
  if (!is.logical(intercept) || length(intercept) != 1L || is.na(intercept)) stop("intercept must be TRUE or FALSE", call. = FALSE)
  sigma_int2_user <- !is.null(sigma_int2)
  if (is.null(sigma_int2)) sigma_int2 <- (diff(range(y.train)) / 4)^2
  if (intercept && !(is.numeric(sigma_int2) && length(sigma_int2) == 1L && sigma_int2 > 0)) stop("sigma_int2 must be a positive number", call. = FALSE)
  if (!(sigma_mu2 > 0)) stop("sigma_mu2 must be positive", call. = FALSE)
  sigma_hat <- ts_sigma_hat(x.train, y.train)
  if (is.null(lambda)) lambda <- sigma_hat^2 * stats::qchisq(0.1, df = nu) / nu
  if (!(lambda > 0)) stop("lambda must be positive", call. = FALSE)

  if (is.null(n.cuts)) n.cuts <- if (cutpoints == "grid") 99L else 100L
  cuts <- ts_cutpoints(x.train, rule = cutpoints, C = n.cuts)
  data <- ts_prepare_data(x.train, x.test, cuts, n.min, alpha, beta,
                          table.max = control$table.max, yc = yc,
                          compress = control$compress, grid = identical(cutpoints, "grid"))

  fixed_mode <- identical(control$ensemble, "fixed")
  if (fixed_mode && control$M.fixed > M.max) stop("M.fixed must be <= M.max", call. = FALSE)
  M_prior <- M.max * a.theta / (a.theta + b.theta)
  params <- ts_params(M.max, a.theta, b.theta, alpha, beta, sigma_mu2, nu, lambda,
                      tau2.mode = tau2.mode, M_prior = M_prior,
                      sigma2.fixed = sigma2.fixed, sigma2.init = if (sigma_hat > 0) sigma_hat^2 else lambda,   # positive start (constant y)
                      control = control)
  params$store_trees <- isTRUE(store.trees)
  params$intercept <- isTRUE(intercept); params$sigma_int2 <- as.numeric(sigma_int2)

  # count warm-up: the first floor(warm.frac * n.burn) burn-in sweeps keep the count at its initial value
  params$warm_sweeps <- as.integer(floor(control$warm.frac * n.burn))
  res <- ts_native(".ts_run")(data, params, data$Yc, as.integer(n.burn), as.integer(n.iter),
                 as.integer(thin), isTRUE(store.train), !is.null(x.test),
                 isTRUE(store.w), isTRUE(verbose))
  if (fixed_mode && any(res$M_trace != control$M.fixed))     # the conditional target keeps M fixed
    stop("internal error: the active count changed in the fixed-size mode", call. = FALSE)
  f_train <- if (isTRUE(store.train)) {
    if (is.null(data$w)) res$f_train else res$f_train[, data$labels, drop = FALSE]
  } else NULL

  # Rao--Blackwellised probability function of M_eff, truncated, with
  # batch-jackknife standard errors (App. C); post-processing only
  rbx <- if (isTRUE(control$rb)) {
    ts_rb_estimate(res$rb, M_post = res$M_trace[seq_len(length(res$M_trace) - n.burn) + n.burn], params = params,
                   c.RB = if (is.null(control$rb.c)) 25L else control$rb.c)
  } else NULL

  out <- list(
    f_train_samples = if (isTRUE(store.train)) f_train + y_bar else NULL,
    f_test_samples  = if (!is.null(x.test)) res$f_test + y_bar else NULL,
    M_eff_samples   = res$M,
    sigma2_samples  = res$sigma2,
    mu0_samples     = if (isTRUE(intercept)) res$mu0 else NULL,       # intercept draws (centred scale; f includes them)
    intercept       = isTRUE(intercept),
    sigma_int2      = if (isTRUE(intercept)) sigma_int2 else NA_real_,
    theta_samples   = res$theta,
    w_samples       = if (isTRUE(store.w)) res$w else NULL,
    Nleaf_samples   = res$Nleaf,
    M_trace         = res$M_trace,
    accept          = res$counts,
    time            = res$seconds,
    time_trace      = res$time_trace,    # elapsed seconds after sweeps 1000, 2000, ... (burn-in included)
    loglik_samples  = res$loglik,        # log L(Y | x) of every stored draw (true variance)
    G_mean_samples  = res$G_mean, G_max_samples = res$G_max, depth_max_samples = res$depth_max,
    debug           = res$debug,
    trees           = if (isTRUE(store.trees)) res$trees else NULL,
    y_bar           = y_bar,
    profile         = res$profile,
    rb_pmf          = if (isTRUE(control$rb)) rbx$pmf else NULL,
    rb              = if (isTRUE(control$rb)) rbx else NULL,
    rb_params       = params[c("Mmax", "eps_p", "H_S", "H", "H_p", "H_A")],
    n_stumps_samples = res$n_stumps,
    n_rows          = nrow(data$Xb),
    compressed      = !is.null(data$w),
    Z1              = res$Z1,
    x.test.bins     = if (!is.null(x.test)) data$Xtb else NULL,
    n.min           = n.min,
    control         = control,
    sigma_mu2       = sigma_mu2,
    lambda          = lambda,
    nu              = nu,
    sigma_hat       = sigma_hat,
    tau2            = if (tau2.mode == "fixed") sigma_mu2 / M_prior else NA_real_,
    tau2.mode       = tau2.mode,
    cutpoints       = cuts,
    cut.rule        = cutpoints,
    call = cl, M.max = M.max, a.theta = a.theta, b.theta = b.theta,
    n.train = n, n.test = if (!is.null(x.test)) nrow(x.test) else 0L,
    n.iter = n.iter, n.burn = n.burn, thin = thin,
    pt = res$pt,
    leaf.scale      = leaf.scale,
    ids = ts_make_ids(M.max, a.theta, b.theta, alpha, beta, sigma_mu2, nu, lambda, sigma2.fixed, tau2.mode,
                      cutpoints, n.cuts, n.min, control, leaf.scale = leaf.scale,
                      sigma_mu2_user = if (sigma_mu2_user) sigma_mu2 else NULL,
                      intercept = isTRUE(intercept), sigma_int2_user = if (sigma_int2_user) sigma_int2 else NULL)
  )
  structure(out, class = "SizeBART")
}

#' Sampler settings for SizeBART
#'
#' Settings of the sampler used by \code{\link{SizeBART}}. Except for
#' \code{ensemble}, \code{M.fixed} and \code{y.center}, none of them changes
#' the posterior distribution: they change only how it is explored. The
#' defaults are recommended for data analysis.
#'
#' @param rho Probabilities of the grow, prune, change and cut-point redraw
#'   moves for a tree with at least one split (default
#'   \code{c(0.25, 0.25, 0.1, 0.4)}). A length-3 vector switches the
#'   cut-point redraw off.
#' @param H.T Number of structure moves per tree visit before the leaf values
#'   are drawn (default 1).
#' @param omega Weight of the prior component in the proposal of a new
#'   single-split tree (default 0.5).
#' @param H Number of birth and death proposals per sweep (default 10).
#' @param H.S Number of single-split partner proposals after each tree update
#'   (default 1).
#' @param omega.p Weight of single-split trees in the partner proposal
#'   (default 0.5).
#' @param H.p Number of partner moves per sweep (default 10).
#' @param omega.g Probability that a partner move is a graft move, which
#'   attaches a single-split tree to a leaf of an existing tree or detaches
#'   it (default 0.5).
#' @param H.A Number of absorb and extract proposals per sweep (default 0,
#'   off).
#' @param H.I Expected number of cut-point redraws at internal nodes per sweep
#'   (default 3; 0 switches them off). A redraw picks an internal node of the
#'   visited tree at random, keeps its splitting variable and draws a new
#'   cut-point from its conditional distribution with the leaf values
#'   integrated out.
#' @param warm.frac Fraction of the burn-in during which the number of trees
#'   is held at \code{M.init} (default 0.5; 0 switches it off). The rest of
#'   the burn-in runs the full sampler, so the posterior is unchanged.
#' @param eps.p Probability that a sweep skips the partner, in-scan and
#'   absorb-extract moves (default 0.05). Must be positive for data analysis.
#' @param M.init Initial number of trees. The default is the prior mean,
#'   rounded up.
#' @param lik.off,geweke Testing modes, which change the target (likelihood switched off, and
#'   successive-conditional simulation of the response). Not for data
#'   analysis.
#' @param table.max Maximum size of the internal table of bin counts.
#' @param debug.check Recompute and check all running quantities after every
#'   sweep. Slow; for testing.
#' @param compress Merge observations with identical binned covariates:
#'   \code{"auto"} (default; merge when the number of distinct binned rows is
#'   at most \eqn{n/2}), \code{TRUE} or \code{FALSE}. Does not change the
#'   sampler.
#' @param rb Logical. Compute the Rao-Blackwellized estimate of the posterior
#'   distribution of the number of trees (default \code{TRUE}), see
#'   \code{\link{SizeBART_meff}}.
#' @param rb.groups Move groups used by the Rao-Blackwellized estimate, a
#'   subset of \code{c("scan", "bd", "partner", "ae")}. The default uses
#'   \code{c("scan", "bd", "partner")}, plus \code{"ae"} when \code{H.A > 0}.
#' @param rb.c Minimum number of sweeps at a tree count for it to enter the
#'   Rao-Blackwellized estimate (default 25).
#' @param rb.b Batch length in sweeps for the Monte Carlo standard errors
#'   (default 500).
#' @param profile Logical. Record the time spent in each type of move.
#' @param y.center \code{"mean"} (default) centers the response at its mean.
#'   \code{"midrange"} centers it at the midpoint of its range, a different
#'   model provided only for comparisons with software that does so.
#' @param lazy.death,fused Implementation switches for testing. Both give the
#'   same sampler and should be left at \code{TRUE}.
#' @param ensemble \code{"adaptive"} (default) learns the number of trees.
#'   \code{"fixed"} fits the same model with exactly \code{M.fixed} trees.
#' @param M.fixed Number of trees when \code{ensemble = "fixed"} (at most
#'   \code{M.max}).
#' @param g.refresh Optional move, off by default (0): every
#'   \code{g.refresh} sweeps, redraw the auxiliary variables that the sampler
#'   uses for the normalizing constant of the restricted tree prior.
#' @param g.refresh.k Number of active trees whose auxiliary variables are
#'   redrawn by \code{g.refresh} (0, the default, means all).
#' @param temper Optional parallel tempering, off by default (\code{NULL}).
#'   Otherwise a list with element \code{betas}, a strictly decreasing vector
#'   of likelihood powers that starts at 1 and ends at a value of at least 0.
#'   One chain runs at each power and neighboring chains swap states after
#'   every round of sweeps. Draws come from the chain at power 1.
#' @param init Initial state: \code{"stumps"} (default; \code{M.init} trees
#'   without splits) or \code{"prior"} (\code{M.init} trees drawn from the
#'   prior), for dispersed starting values.
#'
#' @return A list of settings to pass to \code{\link{SizeBART}} as
#'   \code{control}.
#' @examples
#' ctrl <- SizeBART_control(H.p = 25)
#' ctrl$H.p
#' @export
SizeBART_control <- function(rho = c(0.25, 0.25, 0.1, 0.4), H.T = 1L, omega = 0.5, H = 10L, H.S = 1L,
                           omega.p = 0.5, H.p = 10L, omega.g = 0.5, H.A = 0L, H.I = 3, warm.frac = 0.5,
                           eps.p = 0.05, M.init = NULL,
                           lik.off = FALSE, geweke = FALSE, table.max = 2^22,
                           debug.check = FALSE,
                           compress = "auto", rb = TRUE, rb.groups = NULL, rb.c = 25L, rb.b = 500L,
                           profile = FALSE, y.center = c("mean", "midrange"), lazy.death = TRUE,
                           fused = TRUE,
                           ensemble = c("adaptive", "fixed"), M.fixed = NULL,
                           g.refresh = 0L, g.refresh.k = 0L, temper = NULL,
                           init = c("stumps", "prior")) {
  init <- match.arg(init)
  ensemble <- match.arg(ensemble)
  if (length(H.I) != 1L || !is.finite(H.I) || H.I < 0) stop("H.I must be a non-negative number", call. = FALSE)
  if (length(warm.frac) != 1L || !is.finite(warm.frac) || warm.frac < 0 || warm.frac >= 1)
    stop("warm.frac must be in [0, 1)", call. = FALSE)
  for (v in c("g.refresh", "g.refresh.k")) { x <- get(v)
    if (length(x) != 1L || !is.finite(x) || x < 0 || x != round(x)) stop(v, " must be a non-negative integer", call. = FALSE) }
  if (!is.null(temper)) {
    b <- temper$betas
    if (!is.numeric(b) || length(b) < 2L || b[1] != 1 || any(diff(b) >= 0) || any(b < 0))
      stop("temper$betas must be a strictly decreasing ladder starting at 1 and ending at a value >= 0", call. = FALSE)
    if (isTRUE(geweke)) stop("temper is not available in the Geweke test mode", call. = FALSE)
    rb <- FALSE
  }
  if (ensemble == "fixed") {
    if (is.null(M.fixed) || length(M.fixed) != 1L || M.fixed < 1 || M.fixed != round(M.fixed))
      stop("ensemble = \"fixed\" needs a positive integer M.fixed", call. = FALSE)
    if (!is.null(M.init) && M.init != M.fixed) stop("M.init must equal M.fixed (or be NULL) when ensemble = \"fixed\"", call. = FALSE)
    M.init <- as.integer(M.fixed)
    # every count-changing kernel off; tree, leaf and sigma^2 updates unchanged
    H <- 0L; H.S <- 0L; H.p <- 0L; H.A <- 0L
    g.refresh <- 0L                        # no count-changing move: G does not enter any transition
    rb <- FALSE
  } else if (!is.null(M.fixed)) stop("M.fixed is used only with ensemble = \"fixed\"", call. = FALSE)
  if (eps.p == 0) warning("eps.p = 0 is for testing only: data analysis needs eps.p > 0")
  y.center <- match.arg(y.center)
  if (length(rho) == 3L) rho <- c(rho, 0)
  if (length(rho) != 4L || any(rho < 0) || abs(sum(rho) - 1) > 1e-12 || rho[1] <= 0 || rho[2] <= 0)
    stop("rho must be (grow, prune, change, redraw) probabilities summing to 1, with grow, prune > 0", call. = FALSE)
  if (is.null(rb.groups)) rb.groups <- c("scan", "bd", "partner", if (H.A > 0) "ae")
  rb.groups <- match.arg(rb.groups, c("scan", "bd", "partner", "ae"), several.ok = TRUE)
  list(rho = rho, H.T = as.integer(H.T), omega = omega, H = as.integer(H), H.S = as.integer(H.S), omega.p = omega.p,
       H.p = as.integer(H.p), omega.g = omega.g, H.A = as.integer(H.A), H.I = as.numeric(H.I), warm.frac = as.numeric(warm.frac), eps.p = eps.p, M.init = M.init,
       lik.off = lik.off, geweke = geweke, table.max = table.max,
       debug.check = debug.check,
       compress = compress, rb = rb, rb.groups = rb.groups, rb.c = as.integer(rb.c), rb.b = as.integer(rb.b),
       profile = profile, y.center = y.center, lazy.death = lazy.death, fused = fused,
       ensemble = ensemble, M.fixed = if (is.null(M.fixed)) NULL else as.integer(M.fixed),
       g.refresh = as.integer(g.refresh), g.refresh.k = as.integer(g.refresh.k), temper = temper, init = init)
}

#' Identifiers of the prior and sampler settings of a fit
#'
#' Every fit stores two identifiers. The target identifier summarizes the
#' prior and calibration settings, which determine the posterior
#' distribution. The kernel identifier summarizes the sampler settings, which
#' change only how the posterior is explored. Two fits with the same target
#' identifier on the same data estimate the same posterior.
#' @param fit A \code{SizeBART} fit.
#' @return A list with elements \code{target_id}, \code{kernel_id},
#'   \code{target} (the prior settings) and \code{kernel} (the sampler
#'   settings).
#' @examples
#' set.seed(1)
#' X <- matrix(runif(100 * 2), 100, 2)
#' y <- X[, 1] + rnorm(100, sd = 0.1)
#' fit <- SizeBART(X, y, M.max = 20, n.burn = 50, n.iter = 50, verbose = FALSE)
#' SizeBART_ids(fit)[c("target_id", "kernel_id")]
#' @export
SizeBART_ids <- function(fit) fit$ids

#' @keywords internal
#' @noRd
ts_make_ids <- function(M.max, a.theta, b.theta, alpha, beta, sigma_mu2, nu, lambda, sigma2.fixed, tau2.mode,
                        cutpoints, n.cuts, n.min, control, leaf.scale = 1, sigma_mu2_user = NULL,
                        intercept = FALSE, sigma_int2_user = NULL) {
  # the target: sigma_mu2 and lambda enter through their calibration rules; their data values are kept
  # in the component list but not in the identifier, so that one target id covers all data sets
  tgt <- list(model = "SizeBART", M.max = M.max, a.theta = a.theta, b.theta = b.theta, alpha = alpha, beta = beta,
              n.min = n.min, cut.rule = cutpoints, n.cuts = n.cuts, tau2.mode = tau2.mode, nu = nu,
              sigma2.fixed = if (is.null(sigma2.fixed)) NA else sigma2.fixed, y.center = control$y.center,
              ensemble = control$ensemble, M.fixed = if (is.null(control$M.fixed)) NA else control$M.fixed)
  # non-default leaf scales enter the identifier (the default leaves it unchanged)
  if (leaf.scale != 1) tgt$leaf.scale <- leaf.scale
  if (!is.null(sigma_mu2_user)) tgt$sigma_mu2.user <- signif(sigma_mu2_user, 10)
  # the intercept enters the identifier only when it is on
  if (isTRUE(intercept)) tgt$intercept <- if (is.null(sigma_int2_user)) "N(0, range rule)" else signif(sigma_int2_user, 10)
  ker <- list(rho = control$rho, H.T = control$H.T, omega = control$omega, H = control$H, H.S = control$H.S,
              omega.p = control$omega.p, H.p = control$H.p, omega.g = control$omega.g, H.A = control$H.A,
              # H.bs, H.sg, mix, H.gc and gc.every are reserved fields of the identifier, always at their off values
              eps.p = control$eps.p, H.bs = 0L, H.sg = 0L, mix = list(),
              g.refresh = control$g.refresh, g.refresh.k = control$g.refresh.k,
              H.gc = 0L, gc.every = 1L, temper = control$temper$betas)
  # the internal redraw and the count warm-up enter the identifier only when they are on
  if (isTRUE(control$H.I > 0)) ker$H.I <- control$H.I
  if (isTRUE(control$warm.frac > 0)) ker$warm.frac <- control$warm.frac
  short <- function(x) ts_digest(paste(deparse(x), collapse = ""))
  base <- "std"
  extras <- c(if (isTRUE(control$g.refresh > 0)) sprintf("ar%d", control$g.refresh),
              if (!is.null(control$temper)) sprintf("pt%d", length(control$temper$betas)))
  list(target_id = paste0("T-", short(tgt)), kernel_id = paste0("K-", paste(c(base, extras), collapse = "+"), "-", short(ker)),
       target = c(tgt, list(sigma_mu2 = sigma_mu2, lambda = lambda)), kernel = ker)
}

# dependency-free string digest for identifiers only: two polynomial hashes modulo the prime
# 2^31 - 1 (exact in double precision), printed as hexadecimal
ts_digest <- function(x) {
  b <- as.integer(charToRaw(enc2utf8(x))); P <- 2147483647
  h1 <- 0; h2 <- 7
  for (v in b) { h1 <- (h1 * 131 + v) %% P; h2 <- (h2 * 257 + v + 1) %% P }
  sprintf("%08x%08x", as.integer(h1), as.integer(h2))
}

#' Recommended run length
#'
#' The run length recommended for prediction: 1000 burn-in sweeps followed by
#' 1000 retained draws at thinning interval 5, that is 6000 sweeps in total.
#' @return A list with elements \code{n.burn}, \code{n.iter} and
#'   \code{thin}, to pass to \code{\link{SizeBART}}.
#' @examples
#' s <- SizeBART_schedule()
#' s
#' \donttest{
#' set.seed(1)
#' X <- matrix(runif(200 * 5), 200, 5)
#' y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(200)
#' fit <- do.call(SizeBART, c(list(x.train = X, y.train = y, verbose = FALSE), s))
#' fit
#' }
#' @export
SizeBART_schedule <- function() list(n.burn = 1000L, n.iter = 1000L, thin = 5L)

# ---- internal helpers -------------------------------------------------------

ts_sigma_hat <- function(x, y) {
  n <- nrow(x); p <- ncol(x)
  if (p < n - 1) {
    s <- suppressWarnings(summary(stats::lm(y ~ x))$sigma)   # constant y: "essentially perfect fit"
    if (is.finite(s) && s > 0) return(s)
  }
  stats::sd(y)
}

#' Cut-point rules G1 (fixed grid) and G2 (data grid) of App. C
#' @keywords internal
#' @noRd
ts_cutpoints <- function(x, rule = c("data", "grid"), C = 100L) {
  rule <- match.arg(rule)
  lapply(seq_len(ncol(x)), function(j) {
    if (rule == "grid") {
      if (any(x[, j] < 0 | x[, j] > 1))
        warning("fixed grid assumes covariates on [0,1]; column ", j, " is outside")
      return((1:C) / (C + 1))
    }
    u <- sort(unique(x[, j]))
    U <- length(u)
    if (U <= 1) return(numeric(0))
    if (U <= C + 1) return((u[-1] + u[-U]) / 2)
    u[1] + (1:C) * (u[U] - u[1]) / (C + 1)
  })
}

#' Bin indices b_ij = #{l : c_jl <= x_ij} (ties go right)
#' @keywords internal
#' @noRd
ts_bin <- function(x, cuts) {
  b <- vapply(seq_len(ncol(x)), function(j) {
    if (length(cuts[[j]]) == 0) return(integer(nrow(x)))
    findInterval(x[, j], cuts[[j]])
  }, integer(nrow(x)))
  matrix(as.integer(b), nrow(x), ncol(x))
}

#' Binned design on the bin classes of Lemma BinClass (App. C)
#' @keywords internal
#' @noRd
ts_prepare_data <- function(x, x.test, cuts, n.min, alpha, beta, table.max = 2^22,
                            yc = NULL, compress = "auto", grid = FALSE) {
  C <- vapply(cuts, length, integer(1))
  if (any(C > 65535)) stop("at most 65535 cut-points per covariate")
  Xb <- ts_bin(x, cuts)
  n <- nrow(Xb)
  if (is.null(yc)) yc <- numeric(n)
  key <- if (ncol(Xb) == 1L) as.character(Xb[, 1]) else do.call(paste, c(as.data.frame(Xb), sep = "\r"))
  ukey <- unique(key)
  lab <- match(key, ukey)
  nu <- length(ukey)
  wts <- tabulate(lab, nu)
  # Z1 [App. C]: fixed grid and every one of the J = prod(C_j + 1) cells holds >= n_min points
  logJ <- sum(log(C + 1))
  Z1 <- isTRUE(grid) && logJ <= log(n / n.min) + 1e-9 && nu == round(exp(logJ)) && all(wts >= n.min)
  use <- if (identical(compress, "auto")) nu <= n / 2 else isTRUE(compress)
  if (use) {
    first <- match(seq_len(nu), lab)
    ybar <- as.numeric(rowsum(yc, lab, reorder = TRUE)) / wts
    Qw <- sum((yc - ybar[lab])^2)
    list(Xb = Xb[first, , drop = FALSE], C = as.integer(C), nmin = as.integer(n.min),
         alpha = alpha, beta = beta, w = as.numeric(wts), Qw = Qw, Z1 = Z1,
         Xtb = if (!is.null(x.test)) ts_bin(as.matrix(x.test), cuts) else NULL,
         tableMax = as.integer(min(table.max, .Machine$integer.max)),
         Yc = ybar, labels = lab, first = first)
  } else {
    list(Xb = Xb, C = as.integer(C), nmin = as.integer(n.min), alpha = alpha, beta = beta,
         w = NULL, Qw = 0, Z1 = Z1,
         Xtb = if (!is.null(x.test)) ts_bin(as.matrix(x.test), cuts) else NULL,
         tableMax = as.integer(min(table.max, .Machine$integer.max)),
         Yc = yc, labels = seq_len(n), first = seq_len(n))
  }
}

#' @keywords internal
#' @noRd
ts_params <- function(M.max, a.theta, b.theta, alpha, beta, sigma_mu2, nu, lambda,
                      tau2.mode = "scaled", M_prior = NULL, sigma2.fixed = NULL,
                      sigma2.init = 1, control = SizeBART_control()) {
  if (is.null(M_prior)) M_prior <- M.max * a.theta / (a.theta + b.theta)
  list(Mmax = as.integer(M.max), a_theta = a.theta, b_theta = b.theta,
       alpha = alpha, beta = beta, sigma_mu2 = sigma_mu2, nu = nu, lambda = lambda,
       fixed_tau = identical(tau2.mode, "fixed"),
       tau2_fixed = sigma_mu2 / M_prior,
       rho = as.numeric(control$rho), omega = control$omega, H = as.integer(control$H),
       omega_p = control$omega.p, H_p = as.integer(control$H.p), eps_p = control$eps.p,
       H_S = as.integer(if (is.null(control$H.S)) 1L else control$H.S),
       omega_g = if (is.null(control$omega.g)) 0.5 else control$omega.g,
       H_A = as.integer(if (is.null(control$H.A)) 0L else control$H.A),
       H_I_sweep = if (is.null(control$H.I)) 0 else as.numeric(control$H.I),
       warm_sweeps = 0L,                     # set by SizeBART() from warm.frac and n.burn
       H_T = as.integer(if (is.null(control$H.T)) 1L else control$H.T),
       fused = !isFALSE(control$fused),
       rb = isTRUE(control$rb), profile = isTRUE(control$profile),
       rb_mask = ts_rb_mask(if (is.null(control$rb.groups))
                              c("scan", "bd", "partner", if (isTRUE(control$H.A > 0)) "ae")
                            else control$rb.groups),
       rb_b = as.integer(if (is.null(control$rb.b)) 500L else control$rb.b),
       lazy_death = !isFALSE(control$lazy.death),
       lik_off = isTRUE(control$lik.off), geweke = isTRUE(control$geweke),
       sigma_fixed = !is.null(sigma2.fixed),
       sigma2_init = if (!is.null(sigma2.fixed)) sigma2.fixed else sigma2.init,
       M_init = if (is.null(control$M.init)) -1L else as.integer(control$M.init),
       debug_check = isTRUE(control$debug.check),
       g_refresh = as.integer(if (is.null(control$g.refresh)) 0L else control$g.refresh),
       g_refresh_k = as.integer(if (is.null(control$g.refresh.k)) 0L else control$g.refresh.k),
       init_prior = identical(control$init, "prior"),
       pt_betas = if (is.null(control$temper)) NULL else as.numeric(control$temper$betas))
}
