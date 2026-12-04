#pragma once
/// simd_mc/structured/engine_simd.hpp
///
/// Vectorised pricing for the structured products of engine.hpp. Whereas the
/// scalar engine evolves one path at a time with double precision, this
/// prototype evolves FloatV = std::experimental::native_simd<float> lanes at
/// once — one SIMD lane per path — using the same hand-rolled kernels the
/// barrier engine uses (simd_exp / simd_log / simd_sincos in core/simd_compat.hpp
/// and the vectorised Philox in rng/philox.hpp).
///
/// Nesting: SIMD across paths within a worker, OpenMP across groups of paths.
/// A group accumulates its blocks sequentially, so the reduction tree is
/// determined by the path index alone and a fixed seed and path count give
/// bit-identical results for any worker count — the same guarantee the scalar
/// engine makes.
///
/// Scope and differences from engine.hpp:
///   * two assets only (the benchmark and documentation case);
///   * all products in one call must share one observation/payment schedule
///     (the scalar engine permits heterogeneous schedules via a union grid);
///   * single-precision path evolution, long-double Welford accumulation;
///   * Philox-2x32-10 RNG, so equal seeds do NOT reproduce the scalar engine's
///     splitmix64 stream. Results are seed-deterministic but numerically differ
///     from engine.hpp and must be compared statistically, not bitwise.

#include "products.hpp"
#include "engine.hpp"
#include "../core/simd_compat.hpp"
#include "../rng/philox.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace simd_mc::structured::simd {

using FloatV = simd_mc::FloatV;
using MaskV  = simd_mc::MaskV;
static constexpr std::size_t W = FloatV::size();

namespace detail_simd {

inline float f(double x) {
    // Require normal float values: fast-math builds may flush subnormals to zero.
    constexpr double lo = std::numeric_limits<float>::min();
    constexpr double hi = std::numeric_limits<float>::max();
    if (!detail::engine_finite(x) || x > hi || x < -hi ||
        (x != 0.0 && x < lo && x > -lo))
        throw std::invalid_argument("value outside SIMD float range");
    return static_cast<float>(x);
}
inline bool finite_float(float x) {
    return (std::bit_cast<std::uint32_t>(x) & 0x7f800000U) != 0x7f800000U;
}
inline bool float_range(double x) {
    return detail::engine_finite(x) && x <= std::numeric_limits<float>::max() &&
           x >= -std::numeric_limits<float>::max() &&
           (x == 0 || x >= std::numeric_limits<float>::min() || x <= -std::numeric_limits<float>::min());
}
inline float discount(double exponent) {
    if (!detail::engine_finite(exponent) || exponent < -86.0 || exponent > 88.0)
        throw std::invalid_argument("discount outside SIMD float range");
    return f(std::exp(exponent));
}

// Welford/Chan moments, long double, matching engine.hpp.
using Moments = simd_mc::structured::detail::Moments;

// The OpenMP parallel unit is a group of paths, not a single register's worth.
// Within a group the blocks are accumulated in index order, so the reduction
// tree depends only on the path index — never on how many workers ran. That is
// what keeps results bit-identical across worker counts, and it bounds the
// accumulator memory the same way the scalar engine's 256-path blocks do.
inline constexpr std::size_t group_paths = 256;

inline std::size_t group_count(std::size_t paths) {
    return paths / group_paths + (paths % group_paths != 0);
}

inline int worker_count(int workers) {
#ifdef _OPENMP
    if (workers > 0) return workers;
    return omp_get_max_threads();
#else
    (void)workers;
    return 1;
#endif
}

inline int thread_count(int workers, std::size_t groups) {
    const std::size_t wanted = static_cast<std::size_t>(worker_count(workers));
    return static_cast<int>(std::min(wanted, groups));
}

// One correlated-GBM step for two assets across W paths. Every operation here
// is a single SIMD instruction: mul, fma and the polynomial exp in simd_exp.
inline bool evolve(FloatV& s0, FloatV& s1, FloatV n0, FloatV n1,
                   float l00, float l10, float l11,
                   float drift0, float drift1, float diff0, float diff1) {
    FloatV z0 = FloatV(l00) * n0;                         // vmulps
    FloatV z1 = FloatV(l10) * n0 + FloatV(l11) * n1;      // vfmadd
    FloatV e0 = FloatV(drift0) + FloatV(diff0) * z0;
    FloatV e1 = FloatV(drift1) + FloatV(diff1) * z1;
    for (std::size_t i = 0; i < W; ++i)
        if (!finite_float(e0[i]) || !finite_float(e1[i]) || e0[i] < -86 || e0[i] > 88 || e1[i] < -86 || e1[i] > 88)
            return false;
    s0 = s0 * simd_exp(e0);
    s1 = s1 * simd_exp(e1);
    for (std::size_t i = 0; i < W; ++i)
        if (!finite_float(s0[i]) || !finite_float(s1[i]) || s0[i] < std::numeric_limits<float>::min() || s1[i] < std::numeric_limits<float>::min()) return false;
    return true;
}

// A block draws from its own stream so that results do not depend on how blocks
// are distributed across workers.
inline rng::Philox<FloatV> block_rng(std::uint64_t seed, std::size_t block) {
    const std::uint64_t h = simd_mc::structured::detail::mix(
        seed ^ (static_cast<std::uint64_t>(block) * 0x9E3779B97F4A7C15ULL));
    rng::Philox<FloatV> engine(static_cast<std::uint32_t>(h));
    engine.counter_ = h >> 32;
    return engine;
}

// Merge per-group accumulators in group order. Deterministic by construction.
inline std::vector<QuoteResult> reduce_groups(
        const std::vector<std::vector<Moments>>& values,
        const std::vector<std::vector<Moments>>& diffs, std::size_t Q) {
    std::vector<QuoteResult> quotes(Q);
    for (std::size_t q = 0; q < Q; ++q) {
        Moments vm, dm;
        for (const auto& group : values) vm.merge(group[q]);
        for (const auto& group : diffs) dm.merge(group[q]);
        quotes[q] = {static_cast<double>(vm.mean), vm.standard_error(),
                     static_cast<double>(dm.mean), dm.standard_error()};
    }
    return quotes;
}

// Accumulate the W per-lane payoffs of one block into a group's moments.
inline void accumulate(const std::vector<FloatV>& pv, std::size_t lanes,
                       std::vector<Moments>& values, std::vector<Moments>& diffs,
                       std::size_t Q) {
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        const long double v0 = static_cast<long double>(pv[0][lane]);
        for (std::size_t q = 0; q < Q; ++q) {
            const long double vq = static_cast<long double>(pv[q][lane]);
            values[q].add(vq);
            diffs[q].add(vq - v0);
        }
    }
}

} // namespace detail_simd

// ---------------------------------------------------------------------------
// Phoenix: same schedule across all products. Memory coupons, autocall and the
// final downside barrier are all expressed as masked selects — no per-lane
// branch survives in the generated code.
// ---------------------------------------------------------------------------
inline std::vector<QuoteResult> price_phoenix(const Market& market,
                                              std::vector<PhoenixTerms> terms,
                                              std::size_t paths,
                                              std::uint64_t seed = 42,
                                              int workers = 0) {
    if (terms.empty()) throw std::invalid_argument("no products");
    if (paths < 2) throw std::invalid_argument("at least two paths required");
    if (workers < 0) throw std::invalid_argument("workers must be nonnegative");
    if (market.spots.size() != 2) throw std::invalid_argument("simd prototype requires two assets");
    for (const auto& t : terms) { (void)Phoenix(t); if (t.reference_spots.size() != 2) throw std::invalid_argument("simd prototype requires two references"); }

    const auto& obs = terms[0].observation_times;
    const auto& pay = terms[0].payment_times;
    for (std::size_t q = 1; q < terms.size(); ++q)
        if (terms[q].observation_times != obs || terms[q].payment_times != pay)
            throw std::invalid_argument("simd prototype requires a shared schedule");

    const auto L = detail::factor(market);         // validated double Cholesky
    if (market.volatilities[0] == 0 || market.volatilities[1] == 0) {
        std::vector<Phoenix> products;
        for (const auto& t : terms) products.emplace_back(t);
        return structured::price(market, std::move(products), paths, seed, workers);
    }
    const float l00 = detail_simd::f(L[0][0]);
    const float l10 = detail_simd::f(L[1][0]);
    const float l11 = detail_simd::f(L[1][1]);

    const std::size_t S = obs.size();
    const double v0 = market.volatilities[0], v1 = market.volatilities[1];
    std::vector<float> drift0(S), drift1(S), diff0(S), diff1(S), df_obs(S);
    double prev = 0.0;
    for (std::size_t k = 0; k < S; ++k) {
        const double dt = obs[k] - prev;
        drift0[k] = detail_simd::f((market.rate - market.dividend_yields[0] - 0.5 * v0 * v0) * dt);
        drift1[k] = detail_simd::f((market.rate - market.dividend_yields[1] - 0.5 * v1 * v1) * dt);
        diff0[k]  = detail_simd::f(v0 * std::sqrt(dt));
        diff1[k]  = detail_simd::f(v1 * std::sqrt(dt));
        df_obs[k] = detail_simd::discount(-market.rate * pay[k]);
        prev = obs[k];
    }

    const std::size_t Q = terms.size();
    std::vector<float> inv_ref0(Q), inv_ref1(Q), notional(Q), downside(Q);
    std::vector<bool> memory(Q);
    std::vector<std::vector<float>> coupon_barrier(Q, std::vector<float>(S));
    std::vector<std::vector<float>> coupon_rate(Q, std::vector<float>(S));
    std::vector<std::vector<float>> autocall(Q, std::vector<float>(S));
    std::vector<std::vector<bool>> has_autocall(Q, std::vector<bool>(S));
    for (std::size_t q = 0; q < Q; ++q) {
        inv_ref0[q] = detail_simd::f(1.0 / terms[q].reference_spots[0]);
        inv_ref1[q] = detail_simd::f(1.0 / terms[q].reference_spots[1]);
        notional[q] = detail_simd::f(terms[q].notional);
        downside[q] = detail_simd::f(terms[q].downside_barrier);
        memory[q]   = terms[q].memory;
        for (std::size_t k = 0; k < S; ++k) {
            coupon_barrier[q][k] = detail_simd::f(terms[q].coupon_barriers[k]);
            coupon_rate[q][k]    = detail_simd::f(terms[q].coupon_rates[k]);
            autocall[q][k]       = detail_simd::f(terms[q].autocall_barriers[k]);
            has_autocall[q][k]   = terms[q].autocall_barriers[k] > 0.0;
        }
    }

    const float spot0 = detail_simd::f(market.spots[0]), spot1 = detail_simd::f(market.spots[1]);
    const std::size_t groups = detail_simd::group_count(paths);
    const int threads = detail_simd::thread_count(workers, groups);
    std::vector<std::vector<detail_simd::Moments>> gv(groups), gd(groups);
    std::vector<std::exception_ptr> errors(groups);
    std::vector<unsigned char> invalid(groups, 0);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (std::size_t g = 0; g < groups; ++g) {
        try {
        gv[g].assign(Q, {});
        gd[g].assign(Q, {});
        const std::size_t first = g * detail_simd::group_paths;
        const std::size_t last = first + std::min(paths - first, detail_simd::group_paths);

        for (std::size_t base = first; base < last; ) {
            const std::size_t lanes = std::min(W, last - base);

            auto rng = detail_simd::block_rng(seed, base / W);
            FloatV s0 = FloatV(spot0);
            FloatV s1 = FloatV(spot1);
            std::vector<FloatV> pv(Q, FloatV(0.0f));
            std::vector<FloatV> accrued(Q, FloatV(0.0f));
            std::vector<MaskV> done(Q, MaskV(false));

            for (std::size_t k = 0; k < S; ++k) {
                FloatV n0 = rng.next_normal();   // cos component (cached sin is next)
                FloatV n1 = rng.next_normal();   // sin component of the same pair
                if (!detail_simd::evolve(s0, s1, n0, n1, l00, l10, l11,
                                    drift0[k], drift1[k], diff0[k], diff1[k])) { invalid[g] = 1; break; }

                for (std::size_t q = 0; q < Q; ++q) {
                    FloatV ratio0 = s0 * FloatV(inv_ref0[q]);
                    FloatV ratio1 = s1 * FloatV(inv_ref1[q]);
                    for (std::size_t lane = 0; lane < lanes; ++lane)
                        if (!detail_simd::finite_float(ratio0[lane]) || !detail_simd::finite_float(ratio1[lane]) ||
                            ratio0[lane] < std::numeric_limits<float>::min() || ratio1[lane] < std::numeric_limits<float>::min()) invalid[g] = 1;
                    FloatV worst = stdx::min(ratio0, ratio1);

                    // A terminated lane must never observe again: gate coupon,
                    // autocall and the maturity principal on !done, exactly as
                    // the scalar engine stops calling observe() on termination.
                    MaskV active = !done[q];
                    MaskV pay_mask = active && (worst >= FloatV(coupon_barrier[q][k]));

                    if (memory[q])
                        accrued[q] = accrued[q] + select(active, FloatV(coupon_rate[q][k]), FloatV(0.0f));
                    for (std::size_t lane = 0; lane < lanes; ++lane)
                        if (!detail_simd::finite_float(accrued[q][lane])) invalid[g] = 1;
                    FloatV paid_rate = memory[q] ? accrued[q] : FloatV(coupon_rate[q][k]);
                    for (std::size_t lane = 0; lane < lanes; ++lane)
                        if (pay_mask[lane] && !detail_simd::float_range(double(notional[q]) * double(paid_rate[lane]))) invalid[g] = 1;
                    FloatV coupon = select(pay_mask, FloatV(notional[q]) * paid_rate, FloatV(0.0f));
                    if (memory[q]) accrued[q] = select(pay_mask, FloatV(0.0f), accrued[q]);

                    MaskV call(false);
                    if (has_autocall[q][k])
                        call = active && (worst >= FloatV(autocall[q][k]));
                    const bool maturity = (k + 1 == S);

                    FloatV principal = select(
                        call, FloatV(notional[q]),
                        select(active && MaskV(maturity),
                               FloatV(notional[q]) *
                                   select(worst < FloatV(downside[q]), worst, FloatV(1.0f)),
                               FloatV(0.0f)));

                    for (std::size_t lane = 0; lane < lanes; ++lane) {
                        const double flow = double(coupon[lane]) + double(principal[lane]);
                        if (!detail_simd::float_range(flow) || !detail_simd::float_range(flow * double(df_obs[k]))) invalid[g] = 1;
                    }
                    pv[q] = pv[q] + (coupon + principal) * FloatV(df_obs[k]);
                    done[q] = done[q] || call || MaskV(maturity);
                }
            }

            for (const auto& value : pv)
                for (std::size_t lane = 0; lane < lanes; ++lane)
                    if (!detail_simd::finite_float(value[lane])) invalid[g] = 1;
            if (invalid[g]) break;
            detail_simd::accumulate(pv, lanes, gv[g], gd[g], Q);
            base += lanes;
        }
        } catch (...) { errors[g] = std::current_exception(); }
    }
    for (std::size_t g = 0; g < groups; ++g) {
        if (errors[g]) std::rethrow_exception(errors[g]);
        if (invalid[g]) throw std::overflow_error("SIMD evolution or payoff outside float range");
    }
    auto result = detail_simd::reduce_groups(gv, gd, Q);
    for (const auto& q : result)
        if (!detail::engine_finite(q.mean) || !detail::engine_finite(q.std_error) ||
            !detail::engine_finite(q.difference) || !detail::engine_finite(q.difference_std_error))
            throw std::overflow_error("quote statistics overflow");
    return result;
}

// ---------------------------------------------------------------------------
// Rainbow: a single maturity observation, no path state beyond the payoff.
// ---------------------------------------------------------------------------
inline std::vector<QuoteResult> price_rainbow(const Market& market,
                                              std::vector<RainbowTerms> terms,
                                              std::size_t paths,
                                              std::uint64_t seed = 42,
                                              int workers = 0) {
    if (terms.empty()) throw std::invalid_argument("no products");
    if (paths < 2) throw std::invalid_argument("at least two paths required");
    if (workers < 0) throw std::invalid_argument("workers must be nonnegative");
    if (market.spots.size() != 2) throw std::invalid_argument("simd prototype requires two assets");
    for (const auto& t : terms) { (void)Rainbow(t); if (t.reference_spots.size() != 2) throw std::invalid_argument("simd prototype requires two references"); }

    const double maturity = terms[0].maturity;
    const double payment  = terms[0].payment_time;
    for (std::size_t q = 1; q < terms.size(); ++q)
        if (terms[q].maturity != maturity || terms[q].payment_time != payment)
            throw std::invalid_argument("simd prototype requires a shared maturity and payment time");

    const auto L = detail::factor(market);
    const float l00 = detail_simd::f(L[0][0]);
    const float l10 = detail_simd::f(L[1][0]);
    const float l11 = detail_simd::f(L[1][1]);

    const double v0 = market.volatilities[0], v1 = market.volatilities[1];
    const float drift0 = detail_simd::f((market.rate - market.dividend_yields[0] - 0.5 * v0 * v0) * maturity);
    const float drift1 = detail_simd::f((market.rate - market.dividend_yields[1] - 0.5 * v1 * v1) * maturity);
    const float diff0  = detail_simd::f(v0 * std::sqrt(maturity));
    const float diff1  = detail_simd::f(v1 * std::sqrt(maturity));
    const float df_pay = detail_simd::discount(-market.rate * payment);

    const std::size_t Q = terms.size();
    std::vector<float> inv_ref0(Q), inv_ref1(Q), strike(Q), notional(Q);
    std::vector<bool> best_of(Q), is_call(Q);
    for (std::size_t q = 0; q < Q; ++q) {
        inv_ref0[q] = detail_simd::f(1.0 / terms[q].reference_spots[0]);
        inv_ref1[q] = detail_simd::f(1.0 / terms[q].reference_spots[1]);
        strike[q]   = detail_simd::f(terms[q].strike);
        notional[q] = detail_simd::f(terms[q].notional);
        best_of[q]  = terms[q].best_of;
        is_call[q]  = terms[q].is_call;
    }

    const float spot0 = detail_simd::f(market.spots[0]), spot1 = detail_simd::f(market.spots[1]);
    const std::size_t groups = detail_simd::group_count(paths);
    const int threads = detail_simd::thread_count(workers, groups);
    std::vector<std::vector<detail_simd::Moments>> gv(groups), gd(groups);
    std::vector<std::exception_ptr> errors(groups);
    std::vector<unsigned char> invalid(groups, 0);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (std::size_t g = 0; g < groups; ++g) {
        try {
        gv[g].assign(Q, {});
        gd[g].assign(Q, {});
        const std::size_t first = g * detail_simd::group_paths;
        const std::size_t last = first + std::min(paths - first, detail_simd::group_paths);

        for (std::size_t base = first; base < last; ) {
            const std::size_t lanes = std::min(W, last - base);

            auto rng = detail_simd::block_rng(seed, base / W);
            FloatV s0 = FloatV(spot0);
            FloatV s1 = FloatV(spot1);

            FloatV n0 = rng.next_normal();
            FloatV n1 = rng.next_normal();
            if (!detail_simd::evolve(s0, s1, n0, n1, l00, l10, l11, drift0, drift1, diff0, diff1)) { invalid[g] = 1; break; }

            std::vector<FloatV> pv(Q, FloatV(0.0f));
            for (std::size_t q = 0; q < Q; ++q) {
                FloatV ratio0 = s0 * FloatV(inv_ref0[q]);
                FloatV ratio1 = s1 * FloatV(inv_ref1[q]);
                for (std::size_t lane = 0; lane < lanes; ++lane)
                    if (!detail_simd::finite_float(ratio0[lane]) || !detail_simd::finite_float(ratio1[lane]) ||
                        ratio0[lane] < std::numeric_limits<float>::min() || ratio1[lane] < std::numeric_limits<float>::min()) invalid[g] = 1;
                FloatV perf = best_of[q] ? stdx::max(ratio0, ratio1) : stdx::min(ratio0, ratio1);
                FloatV payoff = is_call[q]
                    ? stdx::max(perf - FloatV(strike[q]), FloatV(0.0f))               // vmaxps
                    : stdx::max(FloatV(strike[q]) - perf, FloatV(0.0f));
                for (std::size_t lane = 0; lane < lanes; ++lane) {
                    const double flow = double(notional[q]) * double(payoff[lane]);
                    if (!detail_simd::float_range(flow) || !detail_simd::float_range(flow * double(df_pay))) invalid[g] = 1;
                }
                pv[q] = FloatV(notional[q]) * payoff * FloatV(df_pay);
            }

            for (const auto& value : pv)
                for (std::size_t lane = 0; lane < lanes; ++lane)
                    if (!detail_simd::finite_float(value[lane])) invalid[g] = 1;
            if (invalid[g]) break;
            detail_simd::accumulate(pv, lanes, gv[g], gd[g], Q);
            base += lanes;
        }
        } catch (...) { errors[g] = std::current_exception(); }
    }
    for (std::size_t g = 0; g < groups; ++g) {
        if (errors[g]) std::rethrow_exception(errors[g]);
        if (invalid[g]) throw std::overflow_error("SIMD evolution or payoff outside float range");
    }
    auto result = detail_simd::reduce_groups(gv, gd, Q);
    for (const auto& q : result)
        if (!detail::engine_finite(q.mean) || !detail::engine_finite(q.std_error) ||
            !detail::engine_finite(q.difference) || !detail::engine_finite(q.difference_std_error))
            throw std::overflow_error("quote statistics overflow");
    return result;
}

} // namespace simd_mc::structured::simd
