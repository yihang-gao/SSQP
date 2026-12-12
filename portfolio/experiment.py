import numpy as np
from utils.setup_parameters import HyperParameters
C = 3.0
MODELS = ("MV", "GMV", "EXP", "LOG")


def load_market(path="./data/100_Portfolios_10x10_Daily.csv"):
    data_array = np.genfromtxt(path, delimiter=",", skip_header=1)
    data_array = data_array[24000:, 0:31]
    m, n = len(data_array), len(data_array[0]) - 1

    index_set = []
    val = []
    for year in range(2021, 2024):
        for month in range(1, 13):
            if year == 2023 and month > 6:
                continue
            val.append(year * 1e4 + month * 1e2)

    start = 0
    for i in range(len(data_array)):
        if start < len(val) and data_array[i, 0] > val[start]:
            index_set.append(i)
            start += 1

    for i in range(m):
        for j in range(1, n + 1):
            if data_array[i, j] == -99.99 or data_array[i, j] == -999:
                data_array[i, j] = 0.0

    bounds = index_set + [len(data_array)]
    return data_array, bounds, n

def load_rf(path="./data/F-F_Research_Data_5_Factors_2x3.csv"):
    rf_array = np.genfromtxt(path, delimiter=",", skip_header=1)
    rf_array = rf_array[600:, :]
    k = 0
    for i in range(len(rf_array)):
        if rf_array[i, 0] > 2021e2:
            k = i
            break
    return rf_array[k:, 6]

def build_hyper(prob_type, train, data_mean, max_iter):
    hyper = HyperParameters(
        dim=train.shape[1],
        prob_type=prob_type,
        data=train,
        sample_size=1,
        c=C,
        decay_grad=0.501,
        decay_var=0.751,
        decay_relax=0.5,
        adaptive=False,
        max_iter=int(max_iter),
        random=True,
        repeat=1,
    )
    hyper.data_mean = data_mean
    hyper.eta = 1.0
    hyper.adaptive = False
    return hyper


def make_model(model, train):
    """Shared model for all three optimizers; LOG shift 50, investment constraints only."""
    import copy
    from optimizers.linear_constraints import constraint_matrices
    h = build_hyper(model, train, train.mean(0), 10000)
    h.buffer_size = 2000
    if model == 'LOG':
        h.log_shift = 50.0
        h.eta = 50.0
        h.enforce_log_domain = False
        investment = copy.copy(h)
        investment.prob_type = 'GMV'
        h.A, h.b, h.G, h.h = constraint_matrices(investment)
    return h
