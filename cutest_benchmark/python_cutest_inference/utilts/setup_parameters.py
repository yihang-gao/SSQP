import numpy as np


DEFAULT_RANDOM_SEED = 6


class HyperParameters:
    def __init__(self, max_n, max_m, noise_type="gaussian", noi_std_grad_hess=[1e-1, 1e-1], noi_stu_t_freed=[3, 3],
                 decay_grad=0.501,
                 decay_var=0.751,
                 decay_relax=0.5, tol_relax_param=1e-3, min_eig=1e-3, max_eig=1e3, adaptive=False, repeat=200,
                 max_iter=int(1e5), hess_kappa_init=1.0, hess_kappa_max=20.0,
                 hess_kappa_growth=2.0, hess_max_trials=40, active_tol=1e-4,
                 qp_retry_min_eig=0.1, average_from_start=True):
        if not (np.isfinite(min_eig) and np.isfinite(max_eig)
                and 0 < min_eig < max_eig):
            raise ValueError("Require finite 0 < min_eig < max_eig.")
        if not (np.isfinite(hess_kappa_init) and np.isfinite(hess_kappa_max)
                and 0 < hess_kappa_init <= hess_kappa_max):
            raise ValueError("Require finite 0 < hess_kappa_init <= hess_kappa_max.")
        if not np.isfinite(hess_kappa_growth) or hess_kappa_growth <= 1:
            raise ValueError("hess_kappa_growth must be finite and greater than 1.")
        if (isinstance(hess_max_trials, bool)
                or not isinstance(hess_max_trials, (int, np.integer))
                or hess_max_trials < 1):
            raise ValueError("hess_max_trials must be a positive integer.")
        if not np.isfinite(active_tol) or active_tol < 0:
            raise ValueError("active_tol must be finite and nonnegative.")
        if not np.isfinite(qp_retry_min_eig) or not 0 < qp_retry_min_eig <= max_eig:
            raise ValueError("Require finite 0 < qp_retry_min_eig <= max_eig.")
        self.max_n = max_n
        self.max_m = max_m
        self.noise_type = noise_type
        self.noi_std_grad_hess = noi_std_grad_hess
        self.noi_stu_t_freed = noi_stu_t_freed
        self.decay_grad = decay_grad
        self.decay_var = decay_var
        self.decay_relax = decay_relax

        self.repeat = repeat
        self.max_iter = max_iter
        self.buffer_size = max_iter // 10

        self.tol_relax_param = tol_relax_param
        self.tol_relax_loss = 1e-6

        self.min_eig = min_eig
        self.max_eig = max_eig
        self.hess_kappa_init = hess_kappa_init
        self.hess_kappa_max = hess_kappa_max
        self.hess_kappa_growth = hess_kappa_growth
        self.hess_max_trials = hess_max_trials
        self.active_tol = active_tol
        self.qp_retry_min_eig = qp_retry_min_eig
        self.average_from_start = average_from_start

        self.sig = 0.1
        self.adaptive = adaptive
        self.ratio_pen = 0.1
        self.ratio_xi = 0.1
        self.lip_gradf = 10.0
        self.lip_gradc = 10.0
        self.varrho = 1.0


class Variables:
    def __init__(self, prob, prop_prob):
        self.x = prob.x0
        self.y = np.zeros(shape=(prop_prob.mcl,)) - 1.0
        self.z = np.zeros(shape=(prop_prob.mcu,)) + 1.0
        self.xyz = np.append(self.x, np.append(self.y, self.z))
        self.dual_eq = np.zeros(shape=(prop_prob.mc,))
        size_dual_bound = prop_prob.nxl + prop_prob.nxu + prop_prob.mcl + prop_prob.mcu
        self.dual_bound = np.zeros(shape=(size_dual_bound,))
        self.iter = 0
        self.relax = 1.0

        self.avg_grad = np.zeros(shape=(prop_prob.dim_n,))
        self.avg_obj_hess = np.identity(n=prop_prob.dim_n)
        self.avg_hess = self.avg_obj_hess.copy()

        self.cont = np.ones(shape=(prop_prob.mc,))

        self.pen = 0.0
        self.xi = 10.0

        self.store_kkt = []
        self.store_hessian = []
        self.store_qp_failures = []
        self.exact_sol = np.copy(prob.x0)
        self.avg_grad_cov = np.zeros(prop_prob.dim_n)
        self.avg_grad_cov2 = np.zeros((prop_prob.dim_n, prop_prob.dim_n))
        self.avg_hess_cov = np.zeros((prop_prob.dim_n, prop_prob.dim_n))
        self.cov_sample_count = 0
        self.store_sqp_diagnostics = []
        self.hessian_mode_counts = {}

