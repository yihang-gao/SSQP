"""Data-generating distributions and the fixed experimental protocol."""
import numpy as np
from scipy.special import expit

DIMENSIONS = (5, 10, 20, 30)
COVARIANCES = (
    ('Identity', .1, 'identity'),
    ('Toeplitz', .4, 't04'), ('Toeplitz', .5, 't05'), ('Toeplitz', .6, 't06'),
    ('EquiCorr', .1, 'e01'), ('EquiCorr', .2, 'e02'), ('EquiCorr', .3, 'e03'),
)
HORIZONS = {'SSQP': 100000, 'PSGD': 1000000}
CHECKPOINTS = {
    'SSQP': tuple(range(55000, 100001, 5000)),
    'PSGD': tuple(range(30000, 100001, 10000)) + tuple(range(150000, 1000001, 50000)),
}
WARMUP = 25000
INFERENCE_START = 50000
HESSIAN_MODIFICATION_STOP = 75000
STEP_EXPONENT = .751
GRADIENT_EXPONENT = .501
BM_EXPONENT = 2 / (1 - STEP_EXPONENT)


def experiment_cases():
    """The same 56 model/covariance/dimension combinations for each method."""
    return [dict(case='%s_%s_d%d' % (model, tag, dim), model=model,
                 covariance=cov, r=r, dim=dim)
            for model in ('linear', 'logistic')
            for cov, r, tag in COVARIANCES for dim in DIMENSIONS]


class RegressionProblem:
    def __init__(self, model, dim, covariance='Identity', r=.1, cached_sampling=False):
        if model not in ('linear', 'logistic') or dim not in DIMENSIONS:
            raise ValueError('Unsupported model or dimension.')
        if (covariance, r) not in [(cov, corr) for cov, corr, _ in COVARIANCES]:
            raise ValueError('Unsupported covariance/correlation combination.')
        self.prob_type, self.dim_n = model, dim
        self.noi_type, self.noi_level = covariance, r
        self.warmup_steps = WARMUP
        self.inference_start = INFERENCE_START
        self.hess_modification_steps = HESSIAN_MODIFICATION_STOP
        self.decay_grad, self.decay_var = GRADIENT_EXPONENT, STEP_EXPONENT
        self.min_eig, self.max_eig = 1e-3, 1e3
        self.tol_relax_param, self.tol_relax_loss, self.decay_relax = 1e-3, 1e-6, .5
        # Construct the covariate covariance and constrained optimum.
        C = np.zeros((dim, dim))
        if covariance == 'Identity':
            C = np.identity(dim)
        else:
            for i in range(dim):
                for j in range(dim):
                    C[i, j] = r**abs(i-j) if covariance == 'Toeplitz' else (1. if i == j else r)
            C = (C + C) / 2
        self.Cov = C
        self.mean = np.ones(dim)
        self.mean[dim//2:] = -1.
        self.x_star = np.zeros(dim)
        first, second = dim//2, dim-dim//2
        self.x_star[:first] = np.ones(first)*3/(4*first)
        self.x_star[first:] = np.ones(second)*1/(4*second)
        self.x_star /= np.sum(self.x_star)
        self.cached_sampling = cached_sampling
        if cached_sampling:
            # NumPy 1.24.4 RandomState.multivariate_normal uses this SVD transform.
            _, singular, right = np.linalg.svd(C.astype(np.double))
            self.cov_factor = np.sqrt(singular)[:, None]*right

    def sample_covariate(self):
        if not self.cached_sampling:
            return np.random.multivariate_normal(mean=self.mean, cov=self.Cov, size=1)[0]
        sample = np.dot(np.random.standard_normal((1, self.dim_n)), self.cov_factor)
        sample += self.mean
        return sample[0]


def step_size(iteration, problem):
    """iteration is zero-based; the first post-warmup decay index is one."""
    if iteration < problem.warmup_steps:
        return .01
    return min(1. / (iteration-problem.warmup_steps+1)**problem.decay_var, .01)


def sample_derivatives(x, problem, with_hessian=False):
    """One observation, shared by its gradient and (SSQP only) Hessian."""
    a = problem.sample_covariate()
    epsilon = np.random.normal()  #  Preserve the random sampling sequence.
    hessian = None
    if problem.prob_type == 'linear':
        gradient = (np.sum(a*(x-problem.x_star))-epsilon)*a
        if with_hessian:
            hessian = np.outer(a, a)
    else:
        true_margin = np.sum(a*problem.x_star)
        if not np.isfinite(a).all() or not np.isfinite(true_margin):
            raise ValueError('Nonfinite logistic sample or true margin.')
        with np.errstate(over='ignore', invalid='ignore'):
            probability = 1. / (1 + np.exp(true_margin))
        if not np.isfinite(probability):
            probability = expit(-true_margin)
        label = -1. if np.random.uniform(0., 1.) <= probability else 1.
        margin = label*np.sum(a*x)
        if not np.isfinite(margin):
            raise ValueError('Nonfinite logistic iterate margin.')
        with np.errstate(over='ignore', invalid='ignore'):
            gradient = -1. / (1 + np.exp(margin))*label*a
            if with_hessian:
                hessian = np.exp(margin) / (1 + np.exp(margin))**2 * np.outer(a, a)
        if not np.isfinite(gradient).all() or (with_hessian and not np.isfinite(hessian).all()):
            gradient = -expit(-margin)*label*a
            if with_hessian:
                hessian = expit(margin)*expit(-margin)*np.outer(a, a)
    if not np.isfinite(gradient).all() or (with_hessian and not np.isfinite(hessian).all()):
        raise ValueError('Nonfinite sample derivatives.')
    return gradient, hessian
