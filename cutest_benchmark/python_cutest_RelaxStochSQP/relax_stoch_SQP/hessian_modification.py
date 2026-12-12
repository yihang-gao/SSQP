"""Bounded structured Hessian search, with spectral clipping as a fallback."""

import numpy as np


def _clip_hessian(H0, hyper, info):
    eigenvalues, eigenvectors = np.linalg.eigh(H0)
    clipped = np.clip(eigenvalues, hyper.min_eig, hyper.max_eig)
    B = (eigenvectors * clipped) @ eigenvectors.T
    info.update(lambda_min=float(clipped[0]), lambda_max=float(clipped[-1]))
    return (B + B.T) / 2, info


def select_hessian(H0, jacobian, theta, hyper):
    """Return a full-space Hessian and diagnostics without modifying H0.

    jacobian is the full active Jacobian J(epsilon), or None when theta < 1.
    Check its numerical nullspace before searching: the structured
    modification cannot change curvature outside [min_eig, max_eig] on
    this subspace.
    Every call restarts the search at hess_kappa_init. All doubling and
    bisection trials share the hess_max_trials budget.
    """
    H0 = np.asarray(H0, dtype=float)
    H0 = (H0 + H0.T) / 2
    if not np.isfinite(H0).all():
        raise ValueError("The unmodified Hessian must be finite.")

    info = dict(mode="clipped", reason="relaxed_constraints", kappa=None,
                last_trial_kappa=None, trials=0,
                candidate_lambda_min=None, candidate_lambda_max=None,
                tangent_dimension=None, tangent_lambda_min=None, tangent_lambda_max=None)
    if theta == 1.0:
        jacobian = np.asarray(jacobian, dtype=float)
        if (jacobian.ndim != 2 or jacobian.shape[1] != H0.shape[0]
                or not np.isfinite(jacobian).all()):
            raise ValueError("The active Jacobian is invalid.")
        # Work with J itself: forming J.T @ J first squares its condition
        # number and makes numerical rank estimation less reliable.
        _, singular_values, Vt = np.linalg.svd(jacobian, full_matrices=True)
        rank_tol = (max(jacobian.shape) * np.finfo(float).eps * singular_values[0]
                    if singular_values.size else 0.0)
        rank = np.count_nonzero(singular_values > rank_tol)
        Z = Vt[rank:].T
        info["tangent_dimension"] = Z.shape[1]
        if Z.shape[1]:
            tangent = Z.T @ H0 @ Z
            tangent_eigenvalues = np.linalg.eigvalsh((tangent + tangent.T) / 2)
            tangent_min = float(tangent_eigenvalues[0])
            tangent_max = float(tangent_eigenvalues[-1])
            info.update(tangent_lambda_min=tangent_min, tangent_lambda_max=tangent_max)
            # Leave near-equality cases to the full spectral test; do not
            # reject a candidate on the basis of roundoff at either bound.
            roundoff = 64 * np.finfo(float).eps * max(1.0, np.linalg.norm(H0, ord=np.inf))
            if (tangent_min < hyper.min_eig - roundoff
                    or tangent_max > hyper.max_eig + roundoff):
                info["reason"] = "tangent_curvature"
                return _clip_hessian(H0, hyper, info)

        gram = jacobian.T @ jacobian
        gram = (gram + gram.T) / 2
        lower, upper = 0.0, None
        kappa = hyper.hess_kappa_init
        info["reason"] = "search_budget"

        for trial in range(hyper.hess_max_trials):
            candidate = H0 + kappa * gram
            eigenvalues = np.linalg.eigvalsh(candidate)
            eig_min, eig_max = float(eigenvalues[0]), float(eigenvalues[-1])
            info.update(last_trial_kappa=float(kappa), trials=trial + 1,
                        candidate_lambda_min=eig_min, candidate_lambda_max=eig_max)

            if eig_min >= hyper.min_eig and eig_max <= hyper.max_eig:
                info.update(mode="structured", reason="spectral_bounds",
                            kappa=float(kappa), lambda_min=eig_min, lambda_max=eig_max)
                return candidate, info

            if eig_max > hyper.max_eig:
                if eig_min < hyper.min_eig:
                    # Smaller kappa cannot fix the lower bound; larger kappa
                    # cannot fix the upper bound.
                    info["reason"] = "incompatible_spectrum"
                    break
                upper = kappa
            else:
                lower = kappa

            if upper is not None:
                # This also searches below kappa_init if its first trial
                # already exceeds the upper spectral bound.
                next_kappa = lower + (upper - lower) / 2
                if next_kappa == lower or next_kappa == upper:
                    info["reason"] = "search_resolution"
                    break
            elif kappa >= hyper.hess_kappa_max:
                info["reason"] = "kappa_max"
                break
            else:
                next_kappa = min(kappa * hyper.hess_kappa_growth,
                                 hyper.hess_kappa_max)
            kappa = next_kappa

    return _clip_hessian(H0, hyper, info)
