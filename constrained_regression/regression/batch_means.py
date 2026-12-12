"""Scalar online overlapping batch means, Jiang et al. (2025), Eq. (1.4).

For fixed c, this computes c' Sigma_hat c from y_i=c'x_i. Each base interval
starts at a_m=floor(C*m**p), with a_1=1. All its growing prefixes are used.
Weighted Welford updates avoid subtracting large nearly equal raw moments.
"""
import math

NORMAL_975 = 1.959963984540054


class OnlineBatchMeans:
    def __init__(self, exponent, constant=1.):
        if not math.isfinite(exponent) or exponent <= 1:
            raise ValueError('Batch exponent must be finite and greater than 1.')
        if not math.isfinite(constant) or constant < 1:
            raise ValueError('Batch constant must be finite and at least 1.')
        self.exponent, self.constant = float(exponent), float(constant)
        self.n = 0
        self.block = 1
        self.next_start = math.floor(constant*2**exponent)
        self.length = 0
        self.block_sum = 0.
        self.reference = 0.
        self.mean = 0.
        self.weight = 0
        self.weighted_mean = 0.
        self.weighted_m2 = 0.
        self.denominator = 0

    def update(self, value):
        if not math.isfinite(value):
            raise ValueError('Nonfinite contrast in batch means.')
        self.n += 1
        if self.n == 1:
            self.reference = value
        if self.n == self.next_start:
            self.block += 1
            self.next_start = math.floor(self.constant*(self.block+1)**self.exponent)
            self.length = 0
            self.block_sum = 0.
        centered = value-self.reference
        self.mean += (centered-self.mean)/self.n
        self.length += 1
        self.block_sum += centered
        prefix_mean = self.block_sum/self.length
        weight = self.length**2
        new_weight = self.weight+weight
        delta = prefix_mean-self.weighted_mean
        self.weighted_mean += (weight/new_weight)*delta
        self.weighted_m2 += weight*delta*(prefix_mean-self.weighted_mean)
        self.weight = new_weight
        self.denominator += self.length

    def snapshot(self, truth):
        if self.n < 2:
            raise ValueError('At least two post-warmup iterates are required for inference.')
        estimate = self.reference+self.mean
        numerator = self.weighted_m2+self.weight*(self.weighted_mean-self.mean)**2
        variance = numerator/self.denominator  # Variance of sqrt(n)*(mean-truth).
        if not math.isfinite(variance) or variance < 0:
            raise ValueError('Invalid batch-means variance.')
        covered = abs(estimate-truth) <= NORMAL_975*math.sqrt(variance/self.n)
        return dict(estimate=estimate, variance=variance, covered=covered,
                    base_blocks=self.block, last_block_length=self.length,
                    denominator=self.denominator)
