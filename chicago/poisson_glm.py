import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
import numpy as np
import statsmodels.api as sm

def run():
    os.chdir(Path(__file__).resolve().parent)
    data_array = np.genfromtxt("./data/chicago.csv", delimiter=",", skip_header=1)
    data_array = data_array[:, 1:]
    data_array = data_array[~np.isnan(data_array).any(axis=1)]
    
    death = data_array[:, 0]
    features = data_array[:, [1, 2, 3, 4, 5]]
    features = (features - np.mean(features, axis=0)) / np.std(features, axis=0)
    features = np.hstack((features, np.ones(shape=(len(data_array), 1))))
    
    model_glm = sm.GLM(death, features, family=sm.families.Poisson())
    results = model_glm.fit()
    print(results.summary())


if __name__ == "__main__":
    run()
