import numpy as np
from optimizers.linear_constraints import constraint_matrices


class HyperParameters:
    def __init__(self, dim, prob_type, data, sample_size=100, c=2.0, decay_grad=0.501, decay_var=0.751, decay_relax=0.5, adaptive=False, max_iter=int(1e5),
                 random=True, repeat=1, hess_kappa_init=1.0, hess_kappa_max=20.0,
                 hess_kappa_growth=2.0, hess_max_trials=40, active_tol=1e-4):
        if not (np.isfinite(hess_kappa_init) and np.isfinite(hess_kappa_max)
                and 0 < hess_kappa_init <= hess_kappa_max):
            raise ValueError("Require finite 0 < hess_kappa_init <= hess_kappa_max.")
        if not np.isfinite(hess_kappa_growth) or hess_kappa_growth <= 1:
            raise ValueError("hess_kappa_growth must exceed 1.")
        if not isinstance(hess_max_trials, (int, np.integer)) or hess_max_trials < 1:
            raise ValueError("hess_max_trials must be a positive integer.")
        if not np.isfinite(active_tol) or active_tol <= 0:
            raise ValueError("active_tol must be finite and positive.")
        self.dim_n = dim
        self.data = data
        self.data_size = np.shape(data)[0]
        self.sample_size = sample_size
        self.c = c
        self.random = random

        self.repeat = repeat
        self.max_iter = max_iter
        self.hess_kappa_init = hess_kappa_init
        self.hess_kappa_max = hess_kappa_max
        self.hess_kappa_growth = hess_kappa_growth
        self.hess_max_trials = hess_max_trials
        self.active_tol = active_tol
        self.buffer_size = max_iter // 8
        self.tol_relax_param = 1e-3
        self.tol_relax_loss = 1e-6

        self.decay_grad = decay_grad
        self.decay_var = decay_var
        self.decay_relax = decay_relax

        self.min_eig = 1e-3
        self.max_eig = 1e3

        self.sig = 0.1
        self.adaptive = adaptive
        self.ratio_pen = 0.1
        self.ratio_xi = 0.1
        self.lip_gradf = 1.0
        self.lip_gradc = 1e-4
        self.varrho = 1.0

        self.prob_type = prob_type
        self.log_shift = 15.0
        self.log_margin = 1e-4
        self.qp_eps_abs = 1e-9
        self.qp_rho = 1e-4  # Internal ProxQP regularization; not an objective penalty.
        self.feasibility_tol = 1e-6
        self.A, self.b, self.G, self.h = constraint_matrices(self)


class Variables:
    def __init__(self, hyper):
        # Initialize equal portfolio weights with y=0. Epigraph t need not equal abs(x): distribute
        # unused exposure capacity across t to satisfy sum(t)+y=c initially.
        if hyper.dim_n < 1 or hyper.c < 1.0:
            raise ValueError("Portfolio initialization requires at least one asset and c >= 1.")
        self.x = np.full(hyper.dim_n, 1.0 / hyper.dim_n)
        self.y = np.zeros(1)
        self.t = np.full(hyper.dim_n, hyper.c / hyper.dim_n)
        self.dual_eq = np.zeros(shape=(2,))
        self.dual_ineq = np.zeros(len(hyper.h))
        self.dual_bound = np.zeros(shape=(1,))
        self.relax = 1.0

        self.avg_grad = np.zeros(shape=(hyper.dim_n,))
        self.avg_hess = np.identity(n=hyper.dim_n)

        self.avg_grad_cov = np.zeros(shape=(hyper.dim_n,))
        self.avg_grad_cov2 = np.identity(n=hyper.dim_n)
        self.avg_hess_cov = np.identity(n=hyper.dim_n)

        # penalty parameters
        self.pen = 0.0
        self.xi = 10.0

        self.iter = 0
        self.hessian_mode_counts = {}
        self.hessian_reason_counts = {}
        self.hessian_lambda_min_seen = float('inf')
        self.hessian_lambda_max_seen = float('-inf')

