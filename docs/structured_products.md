# Structured products

Include `<simd_mc/simd_mc.hpp>` for `simd_mc::structured::Phoenix` and
`Rainbow`. Spot observations are absolute prices; products divide each spot by
its corresponding positive reference spot. Times are year fractions from time
zero. Payment dates may follow observation dates, so discount each returned
cashflow to its own payment time.

For two-asset products sharing a schedule, the default pricing and risk APIs use SIMD where supported:

```cpp
#include <simd_mc/simd_mc.hpp>
#include <vector>

int main() {
    using namespace simd_mc::structured;
    Market market{.spots = {100, 100}, .volatilities = {0.2, 0.25},
        .dividend_yields = {0, 0}, .correlation = {{1, 0.4}, {0.4, 1}},
        .rate = 0.03};
    RainbowTerms terms{.reference_spots = {100, 100}, .maturity = 1,
        .payment_time = 1, .strike = 1, .notional = 100,
        .best_of = true, .is_call = true};
    auto quotes = price(market, std::vector{Rainbow(terms)}, 100000, 42, 4);
    auto risk = spot_delta(market, Rainbow(terms), 0, 0.01, 100000, 42, 4);
    // quotes[0].mean, quotes[0].std_error, risk.delta, risk.std_error
}
```

Use `scalar::price` and `scalar::spot_delta` for the double-precision reference engine, arbitrary asset counts, and custom products. The default also uses that engine for incompatible schedules, asset counts, or values outside the SIMD precision range. Invalid inputs are still rejected. The selected engine may change the result for a given seed.

`simd::price_phoenix` and `simd::price_rainbow` accept vectors of the respective
terms; `simd::spot_delta` accepts either terms type. SIMD uses single-precision
paths and Philox random numbers, while the general scalar API uses double
precision and a different stream. SIMD results are deterministic across worker
counts but need not match scalar results for the same seed. SIMD prices require
two assets and a shared schedule, and reject inputs and results outside their
supported float range.

For eligible two-asset sheets with positive volatilities and a shared schedule,
`simd::price_phoenix_compact(market, terms, paths, seed, workers)` has the same
arguments and paired quote statistics as `simd::price_phoenix`. It densely packs
surviving paths between observations, removing each path once all quotes on
that path have terminated. It is
opt-in and uses a different random stream, so the same seed does not give the
same paths as the standard route. Performance depends on termination rates and
sheet composition; see [the benchmark](explanation/structured-benchmarks.md).

A Phoenix has one coupon barrier, coupon rate, autocall barrier and payment
time per strictly increasing observation time. Rates are fractions of notional,
not annualized. At each observation the worst performance is compared with the
barriers using `>=`. If the coupon barrier is met, the coupon is paid; with
memory it also includes all unpaid past coupon rates. If not, a memory coupon
is carried forward. A zero autocall barrier disables autocall at that date;
otherwise meeting it returns notional and terminates the product. At maturity,
if not called, principal is notional when worst performance is at least the
downside barrier, and notional times worst performance otherwise. Any unpaid
memory coupons expire on termination. Coupon and principal due on the same
observation share that observation's payment date.

A step-down autocall uses a decreasing `autocall_barriers` schedule; set all
`coupon_rates` to zero for a couponless autocall.

Rainbow pays notional times the positive part of best or worst performance
minus strike for a call, or strike minus that performance for a put. It has
one maturity observation and may pay later. It does not return principal.

Products validate their terms on construction and observations at runtime;
invalid data throws `std::invalid_argument`. Call `reset()` for each new path,
then call `observe` in schedule order until its returned `terminated` flag is
true. Zero spot is allowed, and the number of spots must match the references.
The following standalone example illustrates an autocall cashflow:

```cpp
#include <simd_mc/simd_mc.hpp>
#include <array>

int main() {
    using namespace simd_mc::structured;
    Phoenix product({.reference_spots = {100.0, 100.0},
        .observation_times = {1.0, 2.0}, .payment_times = {1.02, 2.02},
        .coupon_barriers = {0.8, 0.8}, .coupon_rates = {0.05, 0.05},
        .autocall_barriers = {1.0, 1.0}, .notional = 100.0,
        .downside_barrier = 0.6, .memory = true});
    product.reset();
    Cashflow cash = product.observe(0, std::array{105.0, 102.0});
    // cash.amount == 105; cash.payment_time == 1.02; cash.terminated == true.
}
```

Price a set of products of the same type on correlated shared paths:

```cpp
#include <simd_mc/simd_mc.hpp>
#include <vector>

int main() {
    using namespace simd_mc::structured;
    Market market{.spots = {100, 100}, .volatilities = {0.2, 0.25},
        .dividend_yields = {0.0, 0.0}, .correlation = {{1, 0.4}, {0.4, 1}},
        .rate = 0.03};
    Rainbow product({.reference_spots = {100, 100}, .maturity = 1,
        .payment_time = 1, .strike = 1, .notional = 100,
        .best_of = true, .is_call = true});
    auto results = price(market, std::vector{product}, 100000, 42, 4);
    // results[0].mean and results[0].std_error
}
```

The engine uses constant rates, dividend yields and volatilities and a constant
correlation matrix under risk-neutral GBM. Products in one call must have the
same C++ type and asset count, but may have different observation schedules.
Quote differences and their standard errors are paired against the first quote.
A fixed seed and path count reproduce results across worker counts on the same
build; cross-platform bitwise reproducibility is not promised.


For a central finite-difference spot delta, call
`simd::spot_delta(market, terms, asset_index, relative_bump, paths, seed, workers)`
or `spot_delta(market, product, asset_index, relative_bump, paths, seed, workers)`. Use `scalar::spot_delta` to select the scalar reference explicitly.
The result contains `delta` and its paired Monte Carlo `std_error`, in price
units per unit of the selected initial spot. The bump must be finite and
strictly between zero and one, and large enough to produce distinct positive
representable bumped spots. SIMD also requires both bumped inverse reference
levels to be distinguishable from the original in float precision. The two valuations share random paths; contractual
reference spots are held fixed. Under this engine's multiplicative GBM, scaling
each observed spot by the initial spot bump is equivalent to evolving the bumped
initial spot. For example:

```cpp
auto risk = spot_delta(market, product, 0, 0.01, 100000, 42, 4);
// risk.delta and risk.std_error
```

This is a finite-bump estimate, not an exact derivative. Its standard error
measures sampling uncertainty of the paired differences, not finite-bump bias.
Discontinuous coupon, autocall, and downside triggers can make estimates
sensitive to the bump size and require more paths; compare several bump sizes.
