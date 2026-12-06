# Phoenix lifecycle valuation

`price_phoenix_lifecycle` values a Phoenix on a calendar date using its original reference spots, observation and payment dates, and historical fixings. Include `<simd_mc/structured/lifecycle.hpp>` (or the umbrella header). `DatedPhoenixTerms` contains the usual `PhoenixTerms` payoff parameters plus `std::chrono::sys_days` observation and payment schedules; its floating-point schedules are replaced by those dates. Dates must already be business-day adjusted. Time to each future event is actual days divided by 365; the market is the valuation-date market used by the structured GBM engine.

```cpp
using namespace simd_mc::structured;
using namespace std::chrono;
auto date = [](int y, unsigned m, unsigned d) { return sys_days{year{y}/month{m}/day{d}}; };
DatedPhoenixTerms terms{
    .terms = {.reference_spots = {100}, .observation_times = {}, .payment_times = {},
              .coupon_barriers = {.8, .8},
              .coupon_rates = {.03, .03}, .autocall_barriers = {0, 1},
              .notional = 100, .downside_barrier = .6, .memory = true},
    .observation_dates = {date(2025, 1, 2), date(2026, 1, 2)},
    .payment_dates = {date(2025, 1, 6), date(2026, 1, 6)}};
PhoenixFixings fixings{{date(2025, 1, 2), {75}}};
Market market{.spots = {90}, .volatilities = {.2}, .dividend_yields = {0},
              .correlation = {{1}}, .rate = .04};
auto quote = price_phoenix_lifecycle(terms, date(2025, 6, 2), fixings, market, 100000);
```

The valuation is end of day: observations on or before the valuation date require a fixing, while payments on or before that date are settled and excluded. Observed cashflows with later payment dates are known unpaid amounts, discounted at the market's constant rate and included in both `known_unpaid_pv` and `value`. Unobserved cashflows are simulated and included in `value`; `std_error` covers this stochastic leg only. Historical observations use the same Phoenix payoff rules as future observations, including memory coupons. After a historical autocall or maturity, later fixings are ignored and the stochastic leg is zero. Fixings are keyed by observation date and contain one spot per reference asset; missing or invalid required fixings are rejected.

This interface does not build schedules, adjust holidays, infer fixings, model credit or funding, or account for intraday settlement. It retains the limitations of the structured GBM engine described in [structured product pricing](structured_products.md).

For a two-asset contract, `price_phoenix_lifecycle` automatically uses the SIMD engine when supported. Use `scalar::price_phoenix_lifecycle` for the double-precision reference path, or `simd::price_phoenix_lifecycle` to request SIMD explicitly. The default falls back to scalar for unsupported SIMD precision or range; invalid inputs remain errors. Historical fixings and known unpaid cashflows are replayed and valued in double precision using the same end-of-day rules as the scalar interface. For the future leg, the SIMD engine uses single-precision paths and a different random stream, so compare stochastic results statistically rather than expecting identical prices for a shared seed. Results are deterministic across worker counts. The SIMD engine falls back to scalar simulation if both assets have zero volatility; otherwise its float-range restrictions apply to the future leg. Known-only valuations remain deterministic.
