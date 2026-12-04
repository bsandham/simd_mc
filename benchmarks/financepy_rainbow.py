"""FinancePy 1.1.2 rainbow benchmark: python financepy_rainbow.py [paths] [repeats]."""
import math
import statistics
import sys
import time

import numpy as np
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.equity.equity_rainbow_option import (
    EquityRainbowOption, EquityRainbowOptionTypes,
)
from financepy.utils.date import Date
from financepy.utils.frequency import FrequencyTypes

paths = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 30
if paths < 2 or paths % 2 or repeats < 1:
    raise ValueError('paths must be even and >= 2; repeats must be >= 1')
today, expiry = Date(1, 1, 2025), Date(1, 1, 2026)
spots = np.array([100., 100.])
vols = np.array([.2, .2])
corr = np.array([[1., .5], [.5, 1.]])
class ContinuousZeroFlatCurve(FlatDiscountCurve):
    """Adapt value()'s default zero-rate lookup to the continuous convention."""

    def zero_rate(self, maturity_dt, freq_type=FrequencyTypes.CONTINUOUS):
        return super().zero_rate(maturity_dt, freq_type)


rate = FlatDiscountCurve(today, .05)
analytic_rate = ContinuousZeroFlatCurve(today, .05)
dividends = [FlatDiscountCurve(today, 0.), FlatDiscountCurve(today, 0.)]


def run(count, method):
    results = []
    for i in range(count):
        option = EquityRainbowOption(expiry, EquityRainbowOptionTypes.CALL_ON_MAXIMUM,
                                    [100. + i], 2)
        args = (today, spots, analytic_rate if method == "matched_stulz" else rate,
                dividends, vols, corr)
        results.append(option.value(*args) if method != "mc" else
                       option.value_mc(*args, num_paths=paths, seed=42))
    return results


print('product,count,paths,repeats,warmup_ms,p50_ms,p95_ms,then_per_quote_mean')
for method, count in (("mc", 1), ("mc", 8), ("matched_stulz", 1),
                      ("matched_stulz", 8), ("raw_stulz", 1), ("raw_stulz", 8)):
    start = time.perf_counter()
    run(count, method)
    warmup = (time.perf_counter() - start) * 1000
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        results = run(count, method)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    print('%s,%d,%d,%d,%.6f,%.6f,%.6f%s' % (
        'financepy_' + method, count, paths,
        repeats, warmup, statistics.median(times), times[math.ceil(.95 * repeats) - 1],
        ''.join(',%.9f' % value for value in results)))

# Untimed independent quadrature and antithetic-pair standard errors.
# Conditional on the first normal, the second asset is lognormal.
from scipy.integrate import quad
from scipy.special import ndtr
from financepy.models.gbm_process_simulator import get_assets_paths


def quadrature(strike, continuous_rate=.05):
    rho, sigma = .5, .2
    conditional_sigma = sigma * math.sqrt(1 - rho * rho)

    def integrand(z):
        s1 = 100. * math.exp(continuous_rate - .5 * sigma * sigma + sigma * z)
        log_mean = math.log(100.) + continuous_rate - .5 * sigma * sigma + sigma * rho * z
        threshold = max(strike, s1)
        d2 = (log_mean - math.log(threshold)) / conditional_sigma
        call = (math.exp(log_mean + .5 * conditional_sigma**2) *
                ndtr(d2 + conditional_sigma) - threshold * ndtr(d2))
        return (max(s1 - strike, 0.) + call) * math.exp(-.5 * z*z) / math.sqrt(2 * math.pi)

    # Split at the first asset's strike to handle the payoff kink.
    boundary = (math.log(strike / 100.) - continuous_rate + .5 * sigma*sigma) / sigma
    value = quad(integrand, -math.inf, boundary, epsabs=1e-10)[0]
    value += quad(integrand, boundary, math.inf, epsabs=1e-10)[0]
    return math.exp(-continuous_rate) * value


_, terminals = get_assets_paths(2, paths, 1., np.array([.05, .05]), spots, vols, corr, 42)
print('validation,strike,quadrature_5pct,quadrature_raw_rate,mc_mean,mc_pair_standard_error')
for i in range(8):
    strike = 100. + i
    payoffs = np.exp(-.05) * np.maximum(np.max(terminals, axis=0) - strike, 0.)
    pair_means = payoffs.reshape(-1, 2).mean(axis=1)
    se = np.std(pair_means, ddof=1) / math.sqrt(len(pair_means)) if len(pair_means) > 1 else float('nan')
    mc_mean = np.mean(payoffs)
    option = EquityRainbowOption(expiry, EquityRainbowOptionTypes.CALL_ON_MAXIMUM,
                                 [strike], 2)
    mc_value = option.value_mc(today, spots, rate, dividends, vols, corr,
                               num_paths=paths, seed=42)
    assert np.isclose(mc_mean, mc_value, rtol=0., atol=1e-10)
    matched = option.value(today, spots, analytic_rate, dividends, vols, corr)
    raw = option.value(today, spots, rate, dividends, vols, corr)
    raw_rate = rate.zero_rate(expiry)
    assert abs(matched - quadrature(strike)) < 5e-5
    assert abs(raw - quadrature(strike, raw_rate)) < 5e-5
    print('validation,%.0f,%.9f,%.9f,%.9f,%.9f' %
          (strike, quadrature(strike), quadrature(strike, raw_rate), mc_mean, se))
