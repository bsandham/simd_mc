#include <simd_mc/structured/lifecycle.hpp>
#include <cassert>
#include <cmath>
#include <stdexcept>
using namespace simd_mc::structured;
using namespace std::chrono;
int main() {
    auto d = [](int y, unsigned m, unsigned day) { return sys_days{year{y}/month{m}/std::chrono::day{day}}; };
    DatedPhoenixTerms t{.terms = {.reference_spots={100}, .observation_times={}, .payment_times={}, .coupon_barriers={.8,.8,.8}, .coupon_rates={.02,.03,.04}, .autocall_barriers={0,1,0}, .notional=100, .downside_barrier=.6, .memory=true},
        .observation_dates={d(2024,1,1),d(2025,1,1),d(2026,1,1)}, .payment_dates={d(2024,1,5),d(2025,1,5),d(2026,1,5)}};
    Market m{.spots={100},.volatilities={0},.dividend_yields={0},.correlation={{1}},.rate=0};
    auto q = price_phoenix_lifecycle(t,d(2024,6,1),{{d(2024,1,1),{70}}},m,1024,42,1);
    assert(std::abs(q.value-105)<1e-10 && q.known_unpaid_pv==0 && q.std_error==0);
    auto pending = price_phoenix_lifecycle(t,d(2024,1,1),{{d(2024,1,1),{90}}},m,1024);
    assert(!pending.terminated && std::abs(pending.known_unpaid_pv-2)<1e-10 && std::abs(pending.value-105)<1e-10);
    auto called = price_phoenix_lifecycle(t,d(2025,1,1),{{d(2024,1,1),{70}},{d(2025,1,1),{100}}},m,1024);
    assert(called.terminated && std::abs(called.known_unpaid_pv-105)<1e-10 && called.std_error==0);
    auto paid = price_phoenix_lifecycle(t,d(2025,1,5),{{d(2024,1,1),{70}},{d(2025,1,1),{100}},{d(2026,1,1),{}}},m,1024);
    assert(paid.terminated && paid.value==0);
    bool threw=false; try { price_phoenix_lifecycle(t,d(2025,1,1),{{d(2024,1,1),{70}}},m,1024); } catch(const std::invalid_argument&) { threw=true; } assert(threw);
    m.rate=.1;
    auto discounted = price_phoenix_lifecycle(t,d(2025,1,1),{{d(2024,1,1),{70}},{d(2025,1,1),{100}}},m,1024);
    assert(std::abs(discounted.value - 105 * std::exp(-.1 * 4 / 365)) < 1e-10);
    auto mature = price_phoenix_lifecycle(t,d(2026,1,1),{{d(2024,1,1),{70}},{d(2025,1,1),{70}},{d(2026,1,1),{50}}},m,1024);
    assert(mature.terminated && std::abs(mature.value - 50 * std::exp(-.1 * 4 / 365)) < 1e-10);
    m.volatilities={-1}; threw=false;
    try { price_phoenix_lifecycle(t,d(2025,1,5),{{d(2024,1,1),{70}},{d(2025,1,1),{100}}},m,1024); } catch(const std::invalid_argument&) { threw=true; } assert(threw);
    m.volatilities={.3};
    auto uncertain=price_phoenix_lifecycle(t,d(2024,6,1),{{d(2024,1,1),{70}}},m,4096,42,1);
    auto parallel=price_phoenix_lifecycle(t,d(2024,6,1),{{d(2024,1,1),{70}}},m,4096,42,4);
    assert(uncertain.std_error>0 && uncertain.value==parallel.value && uncertain.std_error==parallel.std_error);
}
