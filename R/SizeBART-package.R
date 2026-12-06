#' SizeBART: Bayesian additive regression trees with adaptive ensemble size
#'
#' Bayesian additive regression trees (BART) in which the number of trees is
#' learned from the data. The main function is \code{\link{SizeBART}}. Its
#' fits have \code{print}, \code{summary}, \code{plot} and \code{predict}
#' methods, \code{\link{extract}} returns posterior draws, and
#' \code{\link{SizeBART_meff}} summarizes the posterior distribution of the
#' number of trees.
#'
#' @keywords internal
"_PACKAGE"

#' @useDynLib SizeBART, .registration = TRUE
#' @importFrom Rcpp sourceCpp
#' @importFrom stats dbeta dnorm lm pnorm qchisq qnorm quantile rbeta rbinom
#'   rgamma rnorm residuals sd var
NULL
