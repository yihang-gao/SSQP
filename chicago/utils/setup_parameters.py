import numpy as np


class HyperParameters:
    def __init__(self, dim, data, target, sample_size=1, decay_grad=0.501, decay_var=0.751, decay_relax=0.5,
                 adaptive=False, max_iter=int(1e5),
                 random=True, repeat=1):
        if (isinstance(sample_size, (bool, np.bool_))
                or not isinstance(sample_size, (int, np.integer))
                or sample_size < 1):
            raise ValueError("sample_size must be a positive integer.")
        self.dim_n = dim
        self.data = data
        self.target = target
        self.data_size = np.shape(data)[0]
        self.sample_size = int(sample_size)
        self.random = random

        self.repeat = repeat
        self.max_iter = max_iter
        self.buffer_size = max_iter // 4
        self.tol_relax_param = 1e-3
        self.tol_relax_loss = 1e-6

        self.decay_grad = decay_grad
        self.decay_var = decay_var
        self.decay_relax = decay_relax

        self.min_eig = 1e-3
        self.max_eig = 1e3
        self.active_tol = 1e-8

        self.sig = 0.1
        self.adaptive = adaptive
        self.ratio_pen = 0.1
        self.ratio_xi = 0.1
        self.lip_gradf = 1.0
        self.lip_gradc = 1e-4
        self.varrho = 1.0

        self.lb = np.zeros(shape=(dim,))
        self.lb[-2:] = -1e20
        self.ub = np.ones(shape=(dim,)) * 1e20


class Variables:
    def __init__(self, hyper):
        self.x = np.zeros(shape=(hyper.dim_n,))
        self.x[-1] = np.log(np.mean(hyper.target))
        self.dual_bound = np.zeros(shape=(hyper.dim_n,))
        self.relax = 1.0

        self.avg_grad = np.zeros(shape=(hyper.dim_n,))
        self.avg_hess = np.identity(n=hyper.dim_n)

        self.avg_grad_cov = np.zeros(shape=(hyper.dim_n,))
        self.avg_grad_cov2 = np.identity(n=hyper.dim_n)
        self.avg_hess_cov = np.identity(n=hyper.dim_n)
        self.n_cov = 0
        self.active_set_history = []

        self.pen = 0.0
        self.xi = 10.0

        self.iter = 0
