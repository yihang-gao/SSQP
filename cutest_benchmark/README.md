# CUTEst benchmarks

## Setup

Use Python 3.8 and install the shared dependencies:

```sh
python -m pip install -r requirements.txt
```

CUTEst, SIFDecode, MASTSIF and PyCUTEst must be installed and configured.
Compiled CUTEst problems must match the Python interpreter and CPU architecture.

## Experiments

| Directory | Experiment |
| --- | --- |
| [python_cutest_RelaxStochSQP](python_cutest_RelaxStochSQP/) | SSQP performance and gradient averaging |
| [python_cutest_inference](python_cutest_inference/) | SSQP confidence-interval coverage |
| [python_cutest_StochSQP_Frank](python_cutest_StochSQP_Frank/) | Biased-SSQP comparison |
| [python_cutest_activesetSQP](python_cutest_activesetSQP/) | Active-set SQP comparison |

Run commands from the corresponding method directory. Each directory contains
its own run instructions. Generated results are not included.
