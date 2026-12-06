// Compare fresh American CRR valuations. Build against an installed QuantLib:
// g++ -O3 -DNDEBUG -march=native -ffast-math -std=c++20 -Isrc benchmarks/american_quantlib.cpp -lQuantLib -o american_quantlib
// taskset -c 2 ./american_quantlib
#include "simd_mc/lattice/american.hpp"
#include <ql/instruments/vanillaoption.hpp>
#include <ql/pricingengines/vanilla/binomialengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/settings.hpp>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;
using namespace QuantLib;
static double percentile(std::vector<double> x, double q) {
    std::sort(x.begin(), x.end());
    return x[static_cast<std::size_t>(q * (x.size() - 1))];
}
int main() {
    const Date today(2, January, 2024), expiry(1, January, 2025);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;
    auto spot = ext::make_shared<SimpleQuote>(100.0);
    Handle<Quote> quote(spot);
    Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.05, dc));
    Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.03, dc));
    Handle<BlackVolTermStructure> v(ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.2, dc));
    auto process = ext::make_shared<BlackScholesMertonProcess>(quote, q, r, v);
    std::cout << "type,strike,steps,reps,simd_price,ql_price,delta,simd_p50_us,simd_p95_us,ql_p50_us,ql_p95_us,speedup_p50\n";
    for (int steps : {100, 1000, 4000}) for (int c = 0; c < 4; ++c) {
        const bool call = c < 2;
        const double strike = c == 1 ? 80 : c == 3 ? 120 : 100;
        simd_mc::lattice::AmericanOption o{call ? simd_mc::payoffs::OptionType::Call : simd_mc::payoffs::OptionType::Put,
                                          100, strike, 0.05, 0.03, 0.2, 1.0, static_cast<std::size_t>(steps)};
        auto payoff = ext::make_shared<PlainVanillaPayoff>(call ? Option::Call : Option::Put, strike);
        auto exercise = ext::make_shared<AmericanExercise>(today, expiry);
        VanillaOption option(payoff, exercise);
        option.setPricingEngine(ext::make_shared<BinomialVanillaEngine<CoxRossRubinstein>>(process, steps));
        auto a = [&] { return simd_mc::lattice::price_american(o); };
        auto b = [&] { option.recalculate(); return option.NPV(); };
        double av = a(), bv = b();
        const int count = steps == 100 ? 101 : steps == 1000 ? 51 : 31;
        std::vector<double> at, bt;
        auto measure = [](auto& f, std::vector<double>& out, double& value) {
            auto start = Clock::now(); value = f(); auto end = Clock::now();
            out.push_back(std::chrono::duration<double, std::micro>(end - start).count());
        };
        for (int i = 0; i < count; ++i) {
            if (i % 2) { measure(b, bt, bv); measure(a, at, av); }
            else { measure(a, at, av); measure(b, bt, bv); }
        }
        auto ap = percentile(at, 0.5), bp = percentile(bt, 0.5);
        std::cout << std::setprecision(10) << (call ? "call" : "put") << ',' << strike << ',' << steps << ',' << count << ','
                  << av << ',' << bv << ',' << (av-bv) << ',' << ap << ',' << percentile(at, .95) << ','
                  << bp << ',' << percentile(bt, .95) << ',' << bp/ap << '\n' << std::flush;
    }
}
