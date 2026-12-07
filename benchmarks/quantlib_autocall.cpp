// Optional standalone benchmark; requires QuantLib headers and library.
#include <ql/math/randomnumbers/rngtraits.hpp>
#include <ql/methods/montecarlo/multipathgenerator.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/stochasticprocessarray.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/timegrid.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace QuantLib;
using Clock = std::chrono::steady_clock;

struct Estimate {
    double mean;
    double standard_error;
};

Estimate price(bool callable, int paths) {
    const Date today(1, January, 2025);
    Settings::instance().evaluationDate() = today;
    const DayCounter day_count = Actual365Fixed();
    const Handle<YieldTermStructure> rate(ext::make_shared<FlatForward>(today, 0.05, day_count));
    const Handle<YieldTermStructure> dividend(ext::make_shared<FlatForward>(today, 0.0, day_count));
    const Handle<BlackVolTermStructure> volatility(
        ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.2, day_count));
    std::vector<ext::shared_ptr<StochasticProcess1D>> assets;
    for (int i = 0; i < 2; ++i) {
        const Handle<Quote> spot(ext::make_shared<SimpleQuote>(100.0));
        assets.push_back(ext::make_shared<BlackScholesMertonProcess>(spot, dividend, rate, volatility));
    }
    Matrix correlation(2, 2, 0.5);
    correlation[0][0] = correlation[1][1] = 1.0;
    const auto process = ext::make_shared<StochasticProcessArray>(assets, correlation);
    const std::vector<Time> observation_times{0.25, 0.5, 0.75, 1.0};
    const TimeGrid grid(observation_times.begin(), observation_times.end());
    const auto random_numbers = PseudoRandom::make_sequence_generator(8, 42);
    MultiPathGenerator<PseudoRandom::rsg_type> generator(process, grid, random_numbers, false);
    const double discounts[]{std::exp(-0.05 * 0.25), std::exp(-0.05 * 0.5),
                             std::exp(-0.05 * 0.75), std::exp(-0.05)};

    // Weighted Welford variance; the pseudo-random generator assigns unit weights.
    double mean = 0.0, squared_deviations = 0.0, weight_sum = 0.0, squared_weights = 0.0;
    for (int path_index = 0; path_index < paths; ++path_index) {
        const auto& sample = generator.next();
        const auto& path = sample.value;
        double value = 0.0, accrued_coupon = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double worst = std::min(path[0][i + 1], path[1][i + 1]) / 100.0;
            accrued_coupon += 0.02;
            if (worst >= 0.7) {
                value += 100.0 * accrued_coupon * discounts[i];
                accrued_coupon = 0.0;
            }
            if (callable && worst >= 0.95) {
                value += 100.0 * (1.0 + 0.01 * (i + 1)) * discounts[i];
                break;
            }
            if (i == 3)
                value += 100.0 * std::max(0.0, 1.0 - 2.0 * std::max(0.9 - worst, 0.0)) * discounts[i];
        }
        const double weight = sample.weight;
        const double delta = value - mean;
        weight_sum += weight;
        squared_weights += weight * weight;
        mean += weight * delta / weight_sum;
        squared_deviations += weight * delta * (value - mean);
    }
    const double variance = squared_deviations / (weight_sum - squared_weights / weight_sum);
    return {mean, std::sqrt(variance * squared_weights / (weight_sum * weight_sum))};
}

int main(int argc, char** argv) {
    const int paths = argc > 1 ? std::atoi(argv[1]) : 100000;
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 15;
    if (paths < 2 || repeats < 1) return 1;
    for (bool callable : {true, false}) {
        Estimate result = price(callable, paths); // warm-up
        std::vector<double> times;
        for (int i = 0; i < repeats; ++i) {
            const auto start = Clock::now();
            result = price(callable, paths);
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        }
        std::sort(times.begin(), times.end());
        std::printf("%s n=%d reps=%d median_ms=%.3f mean=%.8f se=%.8f\n",
                    callable ? "premium_buffer_call" : "premium_buffer_no_call", paths, repeats,
                    times[times.size() / 2], result.mean, result.standard_error);
    }
}
