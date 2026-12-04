"""Independent Phoenix reference: python quantlib_phoenix.py [paths] [seed]."""
import math
import sys
import QuantLib as ql

TIMES = (0.25, 0.5, 0.75, 1.0)
RATE = 0.05


def payoff(worst, call_level):
    """Discounted cashflows given four worst-of performance observations."""
    pv = 0.0
    missed = 0
    for i, (t, w) in enumerate(zip(TIMES, worst)):
        if w >= 0.7:
            pv += 2.0 * (missed + 1) * math.exp(-RATE * t)
            missed = 0
        else:
            missed += 1
        if w >= call_level:
            return pv + 100.0 * math.exp(-RATE * t)
        if i == 3:
            return pv + 100.0 * (1.0 if w >= 0.6 else w) * math.exp(-RATE * t)
    raise ValueError('four observations required')


def check_payoff():
    d = lambda t: math.exp(-RATE * t)
    assert abs(payoff([1, 1, 1, 1], 1) - 102 * d(.25)) < 1e-12
    assert abs(payoff([.69, .7, .69, .7], 1) - (4*d(.5) + 4*d(1) + 100*d(1))) < 1e-12
    assert abs(payoff([.69, .69, .69, .59], 1) - 59*d(1)) < 1e-12
    assert abs(payoff([.69, .69, .69, .6], 1) - 100*d(1)) < 1e-12
    assert abs(payoff([.69, .69, .69, 1], 1) - 108*d(1)) < 1e-12


def main(paths, seed):
    if paths < 2:
        raise ValueError('paths must be >= 2')
    check_payoff()
    today = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    rate = ql.YieldTermStructureHandle(ql.FlatForward(today, RATE, dc))
    dividend = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
    vol = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), 0.2, dc))
    processes = [ql.BlackScholesMertonProcess(ql.QuoteHandle(ql.SimpleQuote(100)), dividend, rate, vol) for _ in range(2)]
    corr = ql.Matrix(2, 2, 0.5)
    corr[0][0] = corr[1][1] = 1.0
    process = ql.StochasticProcessArray(processes, corr)
    rng = ql.GaussianRandomSequenceGenerator(ql.UniformRandomSequenceGenerator(8, ql.UniformRandomGenerator(seed)))
    generator = ql.GaussianMultiPathGenerator(process, ql.TimeGrid(list(TIMES)), rng, False)
    sums = [0.0] * 8
    squares = [0.0] * 8
    for _ in range(paths):
        sample = generator.next().value()
        worst = [min(sample[0][j], sample[1][j]) / 100.0 for j in range(1, 5)]
        for i in range(8):
            x = payoff(worst, 1.0 + 0.01 * i)
            sums[i] += x
            squares[i] += x * x
    print('quote,call_barrier,paths,seed,mean,std_error')
    for i in range(8):
        mean = sums[i] / paths
        se = math.sqrt(max(0.0, (squares[i] - paths * mean * mean) / (paths - 1)) / paths)
        print(f'{i},{1 + .01*i:.2f},{paths},{seed},{mean:.9f},{se:.9f}')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100_000,
         int(sys.argv[2]) if len(sys.argv) > 2 else 42)
