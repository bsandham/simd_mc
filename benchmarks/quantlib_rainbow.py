"""QuantLib MC comparison: pip install QuantLib==1.44; python benchmarks/quantlib_rainbow.py [paths] [repeats]."""
import math
import statistics
import sys
import time
import QuantLib as ql

paths = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 30
if paths < 2 or repeats < 1:
    raise ValueError('paths must be >= 2 and repeats must be >= 1')
today = ql.Date(1, 1, 2025)
ql.Settings.instance().evaluationDate = today
maturity = ql.Date(1, 1, 2026)
dc = ql.Actual365Fixed()

def run(count, analytic=False):
    rate = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.05, dc))
    dividend = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
    vol = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), 0.2, dc))
    processes = [ql.BlackScholesMertonProcess(ql.QuoteHandle(ql.SimpleQuote(100)), dividend, rate, vol) for _ in range(2)]
    corr = ql.Matrix(2, 2, 0.5)
    corr[0][0] = corr[1][1] = 1.0
    process = ql.StochasticProcessArray(processes, corr)
    result = []
    for i in range(count):
        payoff = ql.MaxBasketPayoff(ql.PlainVanillaPayoff(ql.Option.Call, 100 + i))
        option = ql.BasketOption(payoff, ql.EuropeanExercise(maturity))
        option.setPricingEngine(ql.StulzEngine(processes[0], processes[1], 0.5) if analytic else ql.MCEuropeanBasketEngine(process, 'pseudorandom', timeSteps=1, requiredSamples=paths, seed=42))
        result.append((option.NPV(), 0.0 if analytic else option.errorEstimate()))
    return result

print('product,count,paths,repeats,p50_ms,p95_ms,then_per_quote_mean_se')
for analytic, count in ((False, 1), (False, 8), (True, 1), (True, 8)):
    times=[]
    for i in range(-1, repeats):
        start = time.perf_counter()
        results = run(count, analytic)
        elapsed = (time.perf_counter()-start)*1000
        if i >= 0: times.append(elapsed)
    times.sort()
    print('%s,%d,%d,%d,%.6f,%.6f' % ('quantlib_stulz' if analytic else 'quantlib_rainbow',count,paths,repeats,statistics.median(times),times[math.ceil(.95*repeats)-1]), end='')
    for mean, se in results: print(',%.9f,%.9f' % (mean,se), end='')
    print()
