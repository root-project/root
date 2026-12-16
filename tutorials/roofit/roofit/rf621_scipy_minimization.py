## \file
## \ingroup tutorial_roofit_main
## \notebook
## Minimize RooFit likelihoods with SciPy, using gradients and Hessians from
## automatic differentiation.
##
## A likelihood created with RooAbsPdf::createNLL() is a function of its
## parameters, so it can be minimized with other tools than fitTo() and the
## RooMinimizer. This tutorial wraps the likelihood for
## `scipy.optimize.minimize()`.
##
## The likelihood value is computed by the RooFit::Evaluator, which is the
## default CPU backend of RooFit. In addition, RooFit generates C++ code for the
## likelihood and differentiates it with Clad. The exact gradient and Hessian
## are then passed to the SciPy algorithms that can use them.
##
## \macro_image
## \macro_code
## \macro_output
##
## \date December 2026
## \author Jonas Rembser

import time

import numpy as np
import ROOT
from scipy.optimize import Bounds, OptimizeResult, minimize

# Set up the model and generate toy data
# --------------------------------------

# Extended model with a Gaussian signal on top of an exponential background
ws = ROOT.RooWorkspace("ws")
ws.factory("Gaussian::sig(x[0, 10], mean[5, 0, 10], sigma[0.5, 0.1, 2.0])")
ws.factory("Exponential::bkg(x, c[-0.3, -2.0, 0.0])")
ws.factory("SUM::model(nsig[300, 0, 10000] * sig, nbkg[700, 0, 10000] * bkg)")

x = ws["x"]
model = ws["model"]

data = model.generate(x)

# Start the minimization away from the true parameter values
ws["mean"].setVal(4.5)
ws["sigma"].setVal(1.0)
ws["c"].setVal(-0.1)
ws["nsig"].setVal(500)
ws["nbkg"].setVal(500)

# Create the likelihood
# ---------------------

# The "cpu" backend evaluates the likelihood with the RooFit::Evaluator
nll = model.createNLL(data, EvalBackend="cpu")

# Generate the code for the gradient and the Hessian with Clad. This requires
# that all components of the model support code generation. The generated code
# is only used for the derivatives.
ROOT.RooFit.Experimental.generateGradient(nll)
ROOT.RooFit.Experimental.generateHessian(nll)


# Wrap the likelihood for SciPy
# -----------------------------


class RooFitObjective:
    """Makes a RooFit likelihood and its derivatives callable with a NumPy array
    of the floating parameters, as scipy.optimize expects it."""

    def __init__(self, nll: ROOT.RooAbsReal) -> None:
        self._nll = nll

        # The gradient and the Hessian are computed for all parameters in the
        # order of getParameters(), including the constant ones and the ones
        # that the likelihood currently doesn't depend on (hence the "False").
        all_params = ROOT.RooArgSet()
        nll.getParameters(ROOT.nullptr, all_params, False)
        self._floating = [i for i, p in enumerate(all_params) if not p.isConstant()]
        self.params = ROOT.RooArgList([all_params[i] for i in self._floating])

        self._grad_out = np.zeros(len(all_params))
        self._hess_out = np.zeros((len(all_params), len(all_params)))

        self.reset_n_calls()

    def reset_n_calls(self) -> None:
        self.n_calls = {"nll": 0, "gradient": 0, "hessian": 0}

    def __call__(self, x: np.ndarray) -> float:
        self.n_calls["nll"] += 1
        self.params.setRealValues(x)
        return self._nll.getVal()

    def gradient(self, x: np.ndarray) -> np.ndarray:
        self.n_calls["gradient"] += 1
        self.params.setRealValues(x)
        self._nll.gradient(self._grad_out)
        return self._grad_out[self._floating]

    def hessian(self, x: np.ndarray) -> np.ndarray:
        self.n_calls["hessian"] += 1
        self.params.setRealValues(x)
        self._nll.hessian(self._hess_out)
        return self._hess_out[np.ix_(self._floating, self._floating)]

    def edm(self, x: np.ndarray) -> float:
        """Estimated distance to the minimum, like Minuit computes it."""
        gradient = self.gradient(x)
        return 0.5 * gradient @ np.linalg.solve(self.hessian(x), gradient)


objective = RooFitObjective(nll)

# Start values for the minimizations. They are taken only once, because each
# minimization leaves the parameters at its last evaluation point.
x0 = objective.params.getRealValues()

# Setting a RooRealVar outside of its range is an error, so the minimizer must
# not leave the bounds, not even in intermediate steps. The start values have to
# be inside of the bounds: "trust-constr" can get stuck if a parameter starts
# exactly on one of them.
bounds = Bounds(*objective.params.getRanges(), keep_feasible=True)

names = [p.GetName() for p in objective.params]
print("\nFloating parameters:", ", ".join(names))


# Minimize with SciPy
# -------------------

results = {}


def run(label: str, method: str, **kwargs) -> OptimizeResult:
    objective.reset_n_calls()
    start = time.perf_counter()
    res = minimize(objective, x0, method=method, bounds=bounds, **kwargs)
    seconds = time.perf_counter() - start
    results[label] = (res, dict(objective.n_calls), seconds)
    return res


# L-BFGS-B needs a gradient. If none is given, SciPy approximates it with
# finite differences, which costs one likelihood evaluation per parameter.
run("L-BFGS-B, finite differences", "L-BFGS-B")

# The same algorithm with the gradient from automatic differentiation
run("L-BFGS-B, AD gradient", "L-BFGS-B", jac=objective.gradient)

# "trust-constr" is the only SciPy algorithm that uses the Hessian and supports
# bounds. Algorithms like "trust-exact" or "Newton-CG" also use the Hessian, but
# don't know about the parameter ranges: the minimization fails with an
# exception as soon as they step outside.
res = run("trust-constr, AD gradient + Hessian", "trust-constr", jac=objective.gradient, hess=objective.hessian)

# The estimated distance to the minimum (EDM) tells how well a minimization
# converged, independently of the stopping criteria of the algorithm.
print(
    f"\n{'Method':<38} {'min. NLL':>14} {'EDM':>9} {'NLL calls':>10} {'grad. calls':>12} {'Hess. calls':>12}"
    f" {'time [ms]':>10}"
)
for label, (r, n_calls, seconds) in results.items():
    print(
        f"{label:<38} {r.fun:>14.6f} {objective.edm(r.x):>9.1e} {n_calls['nll']:>10} {n_calls['gradient']:>12}"
        f" {n_calls['hessian']:>12} {1e3 * seconds:>10.1f}"
    )

# Fewer calls don't mean less time: one Hessian takes much longer to compute
# than one gradient, so "trust-constr" is the slowest for this small model.

# Parameter uncertainties from the Hessian
# ----------------------------------------

objective.params.setRealValues(res.x)

# The covariance matrix is the inverse Hessian of the negative log-likelihood,
# scaled by twice the error level (0.5 for likelihoods, 1 for chi-square). With
# the Hessian from automatic differentiation, this is exact up to rounding
# errors and requires no further likelihood evaluations.
cov = 2 * nll.defaultErrorLevel() * np.linalg.inv(objective.hessian(res.x))
errors = np.sqrt(np.diag(cov))

print("\nFit result:")
for p, err in zip(objective.params, errors):
    p.setError(err)
    print(f"  {p.GetName():>6} = {p.getVal():10.4f} +/- {err:.4f}")

print("\nCorrelation matrix:")
corr = cov / np.outer(errors, errors)
print("        " + " ".join(f"{name:>7}" for name in names))
for name, row in zip(names, corr):
    print(f"{name:>7} " + " ".join(f"{v:7.3f}" for v in row))

# Plot the data and the fitted model
# ----------------------------------

frame = x.frame(Bins=50, Title="Fit to toy data")
data.plotOn(frame)
model.plotOn(frame)
model.plotOn(frame, Components="bkg", LineStyle="--")

c = ROOT.TCanvas("rf621_scipy_minimization", "rf621_scipy_minimization", 600, 600)
ROOT.gPad.SetLeftMargin(0.15)
frame.GetYaxis().SetTitleOffset(1.4)
frame.Draw()

c.SaveAs("rf621_scipy_minimization.png")
