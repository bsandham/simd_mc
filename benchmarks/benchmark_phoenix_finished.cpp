// Compare the same source compiled against two revisions of src/.
// See docs/explanation/structured-benchmarks.md for the paired runner.
#include <simd_mc/simd_mc.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace simd_mc::structured;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    const int paths = argc > 1 ? std::atoi(argv[1]) : 100000;
    if (paths < 2) return 1;
    const Market market{{100,100}, {0.2,0.2}, {0,0}, {{1,0.5},{0.5,1}}, 0.05};
    struct Case {
        const char* name;
        int dates, frequency, quotes;
        double barrier;
        double sheet_first = 0.0, sheet_increment = 0.0;
        bool disable_last = false, enhanced = false;
    };
    const Case cases[] = {
        {"original_four_single", 4, 4, 1, 0.9},
        {"original_four_no_exit", 4, 4, 1, 0.0},
        {"original_four_premium", 4, 4, 1, 0.95, 0, 0, false, true},
        {"original_four_premium_no_exit", 4, 4, 1, 0.0, 0, 0, false, true},
        {"original_four_sheet", 4, 4, 8, 0.0, 1.0, 0.01},
        {"original_compact_sheet", 4, 4, 8, 0.0, 0.95, 0.02, true},
        {"monthly_early", 60, 12, 1, 0.9},
        {"quarterly_early", 20, 4, 1, 0.9},
        {"monthly_no_exit", 60, 12, 1, 0.0},
        {"monthly_rare_exit", 60, 12, 1, 2.5},
        {"quarterly_no_exit", 20, 4, 1, 0.0},
        {"monthly_shared_live", 60, 12, 8, 0.0, 0.9, 0.02, true},
        {"quarterly_shared_live", 20, 4, 8, 0.0, 0.9, 0.02, true},
    };
    for (const auto& c : cases) {
        std::vector<PhoenixTerms> terms;
        for (int q = 0; q < c.quotes; ++q) {
            PhoenixTerms t;
            t.reference_spots = {100, 100};
            t.notional = 100;
            t.downside_barrier = 0.6;
            t.memory = true;
            for (int k = 1; k <= c.dates; ++k) {
                t.observation_times.push_back(double(k) / c.frequency);
                t.payment_times.push_back(double(k) / c.frequency);
                t.coupon_barriers.push_back(0.7); t.coupon_rates.push_back(0.08 / c.frequency);
                double barrier = c.barrier;
                if (c.quotes > 1) {
                    barrier = c.sheet_first + c.sheet_increment * q;
                    if (c.disable_last && q == c.quotes - 1) barrier = 0.0;
                }
                t.autocall_barriers.push_back(barrier);
            }
            if (c.enhanced) {
                t.downside_barrier = 0;
                t.autocall_premium_rates = {0.01, 0.02, 0.03, 0.04};
                t.maturity_buffer = BufferedPrincipal{.buffer = 0.1, .participation = 2};
            }
            terms.push_back(std::move(t));
        }
        (void)simd::price_phoenix(market, terms, paths, 42, 1);
        const auto start = Clock::now();
        const auto result = simd::price_phoenix(market, terms, paths, 42, 1);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        for (std::size_t q = 0; q < result.size(); ++q) {
            const auto& r = result[q];
            std::printf("%s,%zu,%.9f,%.17g,%.17g,%.17g,%.17g\n", c.name,q,ms,r.mean,r.std_error,r.difference,r.difference_std_error);
        }
    }
}
