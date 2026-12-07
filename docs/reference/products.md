# Supported products

Include `<simd_mc/simd_mc.hpp>` for the pricing APIs below.

| Contract | Built-in route | Scope |
|:--|:--|:--|
| European vanilla call or put | `price(models::GBM, barriers::None, payoffs::Call/Put, config)` | Single asset, terminal payoff. |
| American vanilla call or put | `lattice::price_american` | Single asset, exercise at each lattice time node. Deterministic approximation subject to lattice discretization and convergence. |
| Single-barrier knock-out call or put | `price` with `barriers::DownAndOut` or `UpAndOut` | Discrete observations on an evenly spaced simulation grid, including initial spot; touching the barrier knocks out. No rebate. |
| Double-barrier knock-out call or put | `price` with `barriers::DoubleKnockOut` | Discrete grid including initial spot and maturity; touching either barrier knocks out. No rebate. |
| Continuously monitored single-barrier knock-out | `price` with `DownAndOutBridge` or `UpAndOutBridge` | GBM Brownian-bridge crossing correction between grid points; set the barrier's `vol` consistently with the model. No rebate. |
| Down-and-out call, closed form | `analytic::down_and_out_call` | Continuous monitoring, no rebate; `down_and_out_call_bgk` approximates discrete monitoring with the BGK shift. |
| Knock-in call or put | `price_knock_in` with the matching knock-out barrier | Single up/down (discrete or bridge), or double discrete; exact analytic GBM vanilla less simulated zero-rebate knock-out. |
| Worst-of Phoenix | `structured::Phoenix` and `structured::price`; two-asset `structured::simd::price_phoenix` | Scheduled coupon, autocall and maturity principal rules described below. |
| Rainbow option | `structured::Rainbow` and `structured::price`; two-asset `structured::simd::price_rainbow` | Best-of or worst-of performance, call or put, one maturity observation and optional deferred payment. No principal repayment. |

For knock-in parity, an analytical vanilla value minus a simulated knock-out retains the latter's sampling uncertainty and numerical error. Rare knock-ins can have substantial relative sampling noise and cancellation error. BGK approximation error can grow near the barrier or with sparse monitoring. See the [API overview](api.md) for the formulas and configuration.

`price_conditional_last_step` integrates the final GBM transition for discrete single-barrier European calls and puts. `price_batch` shares GBM paths across discrete up/down knock-out call/put quotes with the same initial spot, maturity and grid. `price_batch_compact` offers the same contracts with lane reuse after all quotes on a path have knocked out. Optional weights produce a portfolio estimate that accounts for covariance between quotes.

## Phoenix and rainbow details

Phoenix compares the worst spot/reference-spot ratio with each scheduled
coupon and autocall barrier using `>=`. Rates are fractions of notional and
payment dates may follow observations. A qualifying coupon is paid independently
of principal. Unpaid memory expires on termination.

| Variant | Terms and payoff |
|:--|:--|
| Periodic coupons | Set `memory` for missed coupon accrual. Zero rates give no coupons and zero coupon barriers give unconditional coupons. |
| Autocall schedule | Increasing or decreasing barriers express step-up or step-down schedules. Zero disables call on that date. |
| Call premium | `autocall_premium_rates` is empty or has one finite nonnegative rate per observation. A call pays notional times one plus the rate. Disabled calls ignore their rates. |
| Maturity cliff | With no buffer, principal is notional at or above `downside_barrier` and notional times worst performance below it. Zero gives capital protection. |
| Maturity buffer | With `downside_barrier` zero, set `maturity_buffer` to `BufferedPrincipal{buffer, participation}`. Principal is `notional * max(0, 1 - participation * max((1 - buffer) - worst, 0))`. Buffer is in `[0, 1]` and participation is finite and positive. |

Call principal overrides maturity principal at a final-observation call. The
premium schedule can express Athena-style or elapsed-time snowball premiums,
subject to the actual issuer terms. Periodic memory coupons have separate rules.
Call `reset()` before each new path, then observe the product in schedule order
until termination. See [structured product pricing](../structured_products.md)
for a compact pricing example and validation details.

Rainbow pays notional times the positive part of best or worst performance minus strike for a call, or strike minus that performance for a put. Performance is spot divided by reference spot. See [structured product pricing](../structured_products.md) for terms, examples, validation and shared-path results.

For seasoned Phoenix notes, `structured::price_phoenix_lifecycle` and its `structured::simd` counterpart replay historical fixings and include discounted known unpaid cashflows alongside simulated future cashflows. Observations on the valuation date are historical and payments on that date are settled. Supply business-day-adjusted dates. See [Phoenix lifecycle valuation](../phoenix-lifecycle.md).

`structured::spot_delta` calculates central finite-bump spot delta using paired paths with fixed contractual reference spots. It uses SIMD for eligible built-in terms. Explicit variants live in `structured::simd` and `structured::scalar`. The reported standard error measures sampling uncertainty. Estimates for discontinuous triggers can also be sensitive to the bump size.

## Model and extension boundaries

The supplied single-asset model is GBM. The structured engine uses correlated risk-neutral GBM with constant rates, dividends, volatilities and correlation. It discounts cashflows at the constant rate. `structured::price` selects SIMD for eligible two-asset sheets with shared observation and payment schedules. The explicit SIMD APIs use single-precision paths and enforce float-range restrictions. `structured::scalar::price` uses double precision and supports one or more assets and products of one C++ type per call, including different observation schedules. It preserves the reference random stream for callers that compare seeded results across versions.

The general single-asset engine accepts custom model, barrier and terminal-payoff policies, subject to its concepts and path-state interface. See [Add a model, barrier or payoff](../how-to/add-a-model-or-payoff.md). Scalar Phoenix pricing supports worst-of baskets with one or more assets. The scalar structured engine can price a custom product type implementing its observation/reset interface on the supplied GBM paths. Weighted baskets, Asian options, lookbacks and discretionary exercise beyond the American vanilla lattice require custom payoff state or additional engine work. Stochastic volatility requires model work. Compact Phoenix pricing requires two positive-volatility assets and shared observation and payment grids. Single-asset, wider, weighted and best-of compact baskets, daily or continuous protection monitoring, distinct coupon and call fixings or settlement dates, terminal averaging or upside participation, and credit or discretionary issuer features require additional work. Paired delta and lifecycle valuation use fixed paths. Calendar generation, holiday adjustment, credit and funding remain integration work.
