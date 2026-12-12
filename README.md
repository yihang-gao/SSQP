This repository contains the experimental code accompanying the paper
**Online Inference of Constrained Optimization: Primal-Dual Optimality and Sequential Quadratic Programming**
by Yihang Gao, Michael K. Ng, Michael W. Mahoney, and Sen Na.

## Experiments

| Directory | Experiment and instructions |
| --- | --- |
| [constrained_regression](constrained_regression/README.md) | Linear and logistic regression with simplex constraints |
| [chicago](chicago/README.md) | Poisson regression on Chicago air-pollution data |
| [portfolio](portfolio/README.md) | Portfolio allocation using Fama–French data |
| [cutest_benchmark](cutest_benchmark/README.md) | CUTEst optimization benchmarks and inference experiments |

Each experiment directory contains its own README with dependency installation,
run commands, parameter settings, and output descriptions. Follow the instructions
in the relevant directory to run an experiment. CUTEst requires additional setup
as described in its README.
