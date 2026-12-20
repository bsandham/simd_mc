#pragma once
/// simd_mc/structured/engine_simd.hpp
///
/// Vectorised pricing for the structured products of engine.hpp. Whereas the
/// scalar engine evolves one path at a time with double precision, this
/// prototype evolves FloatV = std::experimental::native_simd<float> lanes at
/// once — one SIMD lane per path — using the same hand-rolled kernels the
/// barrier engine uses (simd_exp in core/simd_compat.hpp and the shifted Sobol
/// draws in rng/sobol.hpp).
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
///   * single-precision path evolution, double SIMD moments, long-double group merge;
///   * seeded, digitally shifted Sobol draws. Compare results with the scalar
///     engine statistically.

#include "products.hpp"
#include "path_construction.hpp"
#include "engine_scalar.hpp"
#include "../core/simd_compat.hpp"
#include "../core/block_termination.hpp"
#include "../core/vector_moments.hpp"
#include "../rng/sobol.hpp"
#include <sobol/path_batch.hpp>
#include <array>
#include <span>
#include <optional>
#include "../compaction/strategies.hpp"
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

struct RangeError : std::invalid_argument { using std::invalid_argument::invalid_argument; };
struct EvolutionRangeError : std::overflow_error { using std::overflow_error::overflow_error; };

inline float f(double x) {
    // Require normal float values: fast-math builds may flush subnormals to zero.
    constexpr double lo = std::numeric_limits<float>::min();
    constexpr double hi = std::numeric_limits<float>::max();
    if (!detail::engine_finite(x) || x > hi || x < -hi ||
        (x != 0.0 && x < lo && x > -lo))
        throw RangeError("value outside SIMD float range");
    return static_cast<float>(x);
}
// Bit tests remain reliable when compiled with -ffast-math.
using DoubleV = stdx::fixed_size_simd<double, W>;
using BitsV = stdx::rebind_simd_t<std::uint32_t, FloatV>;
inline MaskV finite_mask(FloatV x) {
    const BitsV bits = __builtin_bit_cast(BitsV, x);
    BitsV ok(0);
    stdx::where((bits & BitsV(0x7f800000U)) != BitsV(0x7f800000U), ok) = BitsV(0x3f800000U);
    return __builtin_bit_cast(FloatV, ok) != FloatV(0.0f);
}
inline MaskV live_lanes(std::size_t lanes) {
    return FloatV([](auto i) { return static_cast<float>(i); }) < FloatV(static_cast<float>(lanes));
}
inline bool invalid_positive(FloatV x, MaskV active) {
    return stdx::any_of(active && (!finite_mask(x) || x < FloatV(std::numeric_limits<float>::min())));
}
inline bool invalid_finite(FloatV x, MaskV active) {
    return stdx::any_of(active && !finite_mask(x));
}
// Inputs are finite floats. The operation is performed in double, preserving
// the original overflow and underflow decisions before the float operation.
inline bool invalid_range(DoubleV x, typename DoubleV::mask_type active) {
    const DoubleV hi(std::numeric_limits<float>::max());
    const DoubleV lo(std::numeric_limits<float>::min());
    const DoubleV magnitude = stdx::abs(x);
    return stdx::any_of(active && ((magnitude > hi) ||
                         ((magnitude != DoubleV(0.0)) && (magnitude < lo))));
}
inline bool invalid_flow(DoubleV flow, float discount_factor, typename DoubleV::mask_type active) {
    // Phoenix and Rainbow cashflows are nonnegative. The positive float discount
    // preserves zero in double, so both amounts can share one zero test and mask.
    const DoubleV discounted = flow * DoubleV(discount_factor);
    const DoubleV hi(std::numeric_limits<float>::max());
    const DoubleV lo(std::numeric_limits<float>::min());
    return stdx::any_of(active && ((stdx::max(flow, discounted) > hi) ||
        ((flow != DoubleV(0.0)) && (stdx::min(flow, discounted) < lo))));
}
inline DoubleV widen(FloatV x) { return stdx::static_simd_cast<DoubleV>(x); }
inline typename DoubleV::mask_type widen_mask(MaskV x) {
#ifdef __GLIBCXX__
    // libstdc++ can extract the lane bits directly instead of visiting each lane.
    return stdx::__proposed::static_simd_cast<DoubleV>(x);
#else
    return stdx::to_fixed_size(x);
#endif
}
inline float discount(double exponent) {
    if (!detail::engine_finite(exponent) || exponent < -86.0 || exponent > 88.0)
        throw RangeError("discount outside SIMD float range");
    return f(std::exp(exponent));
}

// Long-double Chan merge, matching engine.hpp.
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
inline bool evolve(FloatV& s0, FloatV& s1, FloatV n0, FloatV n1, MaskV valid,
                   float l00, float l10, float l11,
                   float drift0, float drift1, float diff0, float diff1) {
    FloatV z0 = FloatV(l00) * n0;                         // vmulps
    FloatV z1 = FloatV(l10) * n0 + FloatV(l11) * n1;      // vfmadd
    FloatV e0 = FloatV(drift0) + FloatV(diff0) * z0;
    FloatV e1 = FloatV(drift1) + FloatV(diff1) * z1;
    if (stdx::any_of(valid && (!finite_mask(e0) || !finite_mask(e1) ||
                              e0 < FloatV(-86) || e0 > FloatV(88) ||
                              e1 < FloatV(-86) || e1 > FloatV(88)))) return false;
    stdx::where(!valid, e0) = FloatV(0.0f);
    stdx::where(!valid, e1) = FloatV(0.0f);
    s0 = s0 * simd_exp(e0);
    s1 = s1 * simd_exp(e1);
    if (invalid_positive(s0, valid) || invalid_positive(s1, valid)) return false;
    return true;
}

// A block draws from its own stream so that results do not depend on how blocks
// are distributed across workers.
inline rng::Sobol<FloatV> block_rng(std::uint64_t seed, std::size_t block) {
    const std::uint64_t h = simd_mc::structured::detail::mix(
        seed ^ (static_cast<std::uint64_t>(block) * 0x9E3779B97F4A7C15ULL));
    return rng::Sobol<FloatV>(h);
}

// A group starts at its global point index, regardless of worker assignment.
// The empty option keeps the existing per-vector stream in legacy calls.
template<bool Indexed>
struct FixedDraws {
    std::optional<::sobol::PathNet::Cursor> cursor;
    rng::Sobol<FloatV> local;
    std::uint64_t seed;

    FixedDraws(const std::optional<::sobol::PathNet>& net, std::uint64_t key, std::size_t first)
        : seed(key) {
        if constexpr (Indexed) cursor.emplace(*net, std::uint32_t(first));
    }

    void begin(std::size_t base) {
        if constexpr (Indexed) {
            if (base != cursor->index()) cursor->advance_block();
        } else {
            local = block_rng(seed, base / W);
        }
    }

    auto pair(std::size_t k) {
        if constexpr (Indexed)
            return rng::Sobol<FloatV>::transform(cursor->words(2*k), cursor->words(2*k+1));
        else
            return local.next_normal_pair();
    }
};

// replicate() accepts arbitrary stateful callbacks. Only prepare their nets
// concurrently. Keep callbacks on the calling thread and restore an enclosing
// batch on return or exception, including when a callback nests replicate().
struct ReplicateNets {
    static constexpr std::size_t width = 8;
    static inline thread_local ReplicateNets* active = nullptr;
    ReplicateNets* previous = active;
    std::uint64_t key;
    std::size_t count, index = 0, first;
    std::array<std::optional<::sobol::PathNet>, width> nets;

    ReplicateNets(std::uint64_t k, std::size_t n) : key(k), count(n), first(n) { active = this; }
    ReplicateNets(const ReplicateNets&) = delete;
    ~ReplicateNets() { active = previous; }

    ::sobol::PathNet take(std::uint32_t dims, std::uint64_t seed, int workers) {
        const auto slot = index % width;
        if (slot == 0 && first != index && count - index >= 4) {
            std::array<std::uint64_t, width> keys;
            const auto n = std::min(width, count - index);
            for (std::size_t i = 0; i < n; ++i) keys[i] = detail::mix(key + index + i);
            ::sobol::detail::prepare_nets(dims, std::span(keys).first(n), workers,
                [&](std::size_t i, ::sobol::PathNet net) { nets[i].emplace(std::move(net)); });
            first = index;
        }
        auto& ready = nets[slot];
        if (first == index - slot && ready && ready->num_dims() == dims) {
            auto net = std::move(*ready);
            ready.reset();
            return net;
        }
        return ::sobol::PathNet(dims, seed, ::sobol::Scramble::LinearMatrixShift);
    }
};

inline ::sobol::PathNet make_net(std::size_t paths, std::size_t dates,
                                  std::uint64_t seed, ::sobol::Scramble mode, int workers) {
    if (paths < 2 || !std::has_single_bit(paths) || paths > (1ULL << 32))
        throw std::invalid_argument("RQMC requires 2^m paths, 1 <= m <= 32");
    if (dates > ::sobol::sobol_data::NUM_DIMS / 2)
        throw std::invalid_argument("too many observation dates for Sobol");
    if (mode != ::sobol::Scramble::DigitalShift && mode != ::sobol::Scramble::LinearMatrixShift)
        throw std::invalid_argument("RQMC requires a randomised path net");
    const auto dims = std::uint32_t(2 * dates);
    if (mode == ::sobol::Scramble::LinearMatrixShift && dims >= 64 && worker_count(workers) > 1) {
        auto* batch = ReplicateNets::active;
        if (batch && seed == detail::mix(batch->key + batch->index))
            return batch->take(dims, seed, worker_count(workers));
    }
    return ::sobol::PathNet(dims, seed, mode);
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
                     static_cast<double>(dm.mean), dm.standard_error(), EngineUsed::Simd};
    }
    return quotes;
}

// Each lane accumulates its own subsequence in double. Reduce the lanes into
// one centered group moment before the long-double cross-group merge.
struct VectorMoments {
    DoubleV mean{0.0}, m2{0.0};
    void add(DoubleV x, double count, typename DoubleV::mask_type valid) {
        simd_mc::detail::update_vector_moments(x, count, valid, mean, m2);
    }
    void merge_into(Moments& result, std::size_t blocks, std::size_t tail) const {
        if (blocks == 0) return;
        const std::size_t count = blocks * W - (tail ? W - tail : 0);
        const DoubleV counts([&](auto lane) {
            return double(blocks - (tail != 0 && std::size_t(lane) >= tail ? 1 : 0));
        });
        const double anchor = mean[0];
        const DoubleV offsets = mean - DoubleV(anchor);
        const double center = stdx::reduce(counts * offsets) / double(count);
        const DoubleV delta = offsets - DoubleV(center);
        const double group_m2 = stdx::reduce(m2 + counts * delta * delta);
        result.merge(Moments{count, static_cast<long double>(anchor) + center,
                             static_cast<long double>(group_m2)});
    }
};
inline void accumulate(const std::vector<FloatV>& pv, std::size_t lanes,
                       std::vector<VectorMoments>& values, std::vector<VectorMoments>& diffs,
                       std::size_t blocks) {
    const DoubleV v0 = widen(pv[0]);
    const auto valid = widen_mask(live_lanes(lanes));
    for (std::size_t q = 0; q < pv.size(); ++q) {
        const DoubleV vq = widen(pv[q]);
        values[q].add(vq, static_cast<double>(blocks), valid);
        diffs[q].add(vq - v0, static_cast<double>(blocks), valid);
    }
}

// Optional terms are prepared once per quote, never per path.
struct PhoenixExtensions {
    std::vector<float> call_principal;
    bool buffered = false;
    float buffer_strike = 0, participation = 0;
};
inline PhoenixExtensions phoenix_extensions(const PhoenixTerms& t) {
    PhoenixExtensions result;
    if (!t.autocall_premium_rates.empty()) {
        result.call_principal.reserve(t.autocall_barriers.size());
        for (std::size_t k = 0; k < t.autocall_barriers.size(); ++k)
            result.call_principal.push_back(t.autocall_barriers[k] > 0
                ? f(t.notional * (1.0 + t.autocall_premium_rates[k])) : 0.0f);
    }
    if (t.maturity_buffer) {
        result.buffered = true;
        result.buffer_strike = f(1.0 - t.maturity_buffer->buffer);
        result.participation = f(t.maturity_buffer->participation);
    }
    return result;
}

inline bool has_phoenix_extensions(const std::vector<PhoenixTerms>& terms) {
    return std::any_of(terms.begin(), terms.end(), [](const auto& t) {
        return !t.autocall_premium_rates.empty() || t.maturity_buffer.has_value();
    });
}

// Shared Phoenix cashflow rules, used by fixed blocks and compacted paths.
template<bool Extended>
inline bool phoenix_cashflow(FloatV worst, MaskV coupon_met, MaskV call_met,
        MaskV downside_met, bool memory, bool has_call, bool maturity,
        float notional, float rate, float discount_factor, MaskV valid,
        const PhoenixExtensions* ext, std::size_t observation,
        FloatV& pv, FloatV& accrued, MaskV& done) {
    bool invalid = false;
    const MaskV active = !done;
    const MaskV pay_mask = active && coupon_met;
    if (memory) accrued += select(active, FloatV(rate), FloatV(0));
    if (invalid_finite(accrued, valid)) invalid = true;
    const FloatV paid = memory ? accrued : FloatV(rate);
    if (invalid_range(DoubleV(notional) * widen(paid), widen_mask(valid && pay_mask))) invalid = true;
    const FloatV coupon = select(pay_mask, FloatV(notional) * paid, FloatV(0));
    if (memory) accrued = select(pay_mask, FloatV(0), accrued);
    const MaskV call = active && MaskV(has_call) && call_met;
    FloatV maturity_fraction = select(!downside_met, worst, FloatV(1));
    float call_amount = notional;
    if constexpr (Extended) {
        if (ext->buffered && maturity) {
            const FloatV loss = stdx::max(FloatV(ext->buffer_strike) - worst, FloatV(0));
            maturity_fraction = stdx::max(FloatV(1) - FloatV(ext->participation) * loss, FloatV(0));
        }
        if (!ext->call_principal.empty()) call_amount = ext->call_principal[observation];
    }
    // Check before multiplying in float, which can flush a small principal to zero.
    if (maturity && invalid_range(DoubleV(notional) * widen(maturity_fraction),
                                  widen_mask(valid && active && !call))) invalid = true;
    const FloatV principal = select(call, FloatV(call_amount),
        select(active && MaskV(maturity), FloatV(notional) * maturity_fraction, FloatV(0)));
    const DoubleV flow = widen(coupon) + widen(principal);
    if (invalid_flow(flow, discount_factor, widen_mask(valid))) invalid = true;
    pv += (coupon + principal) * FloatV(discount_factor);
    done = done || call || MaskV(maturity);
    return !invalid;
}

// Stable lane permutation, shared by every numeric sidecar of a path.
struct SurvivorPack {
    unsigned bits = 0;
    std::size_t count = 0;
#if defined(__AVX2__)
    __m256i indexes{};
#endif
    template<class V>
    static unsigned mask_bits(V value) {
#if defined(__AVX512F__)
        if constexpr (V::size() == 16)
            return static_cast<unsigned>(_mm512_cmp_ps_mask(__builtin_bit_cast(__m512, value), _mm512_setzero_ps(), _CMP_LT_OQ));
        else
#endif
#if defined(__AVX2__)
        if constexpr (V::size() == 8)
            return static_cast<unsigned>(_mm256_movemask_ps(__builtin_bit_cast(__m256, value)));
        else
#endif
#if defined(__SSE2__)
        if constexpr (V::size() == 4)
            return static_cast<unsigned>(_mm_movemask_ps(__builtin_bit_cast(__m128, value)));
        else
#endif
        { static_assert(V::size() == 0, "unsupported SIMD width or ISA"); }
    }
    explicit SurvivorPack(MaskV live) {
        bits = mask_bits(select(live, FloatV(-1), FloatV(0)));
        count = std::popcount(bits);
#if defined(__AVX2__)
        if constexpr (W == 8)
            indexes = _mm256_load_si256(reinterpret_cast<const __m256i*>(compaction::detail::permutation(bits).lane.data()));
#endif
    }
    template<class V>
    void store(V value, float* destination) const {
        if (!count) return;
        if (count == W) { value.copy_to(destination, stdx::element_aligned); return; }
#if defined(__AVX512F__)
        if constexpr (V::size() == 16) {
            _mm512_mask_compressstoreu_ps(destination, static_cast<__mmask16>(bits), __builtin_bit_cast(__m512, value));
        } else
#endif
#if defined(__AVX2__)
        if constexpr (V::size() == 8) {
            _mm256_storeu_ps(destination, _mm256_permutevar8x32_ps(__builtin_bit_cast(__m256, value), indexes));
        } else
#endif
#if defined(__SSE2__)
        if constexpr (V::size() == 4) {
            _mm_storeu_ps(destination, compaction::detail::compact_shuffle_sse2(__builtin_bit_cast(__m128, value), bits));
        } else
#endif
        { static_assert(V::size() == 0, "unsupported SIMD width or ISA"); }
    }
};

struct CompletedMoments {
    DoubleV mean{0.0}, m2{0.0};
    void add(DoubleV x, typename DoubleV::mask_type valid, DoubleV reciprocal) {
        const DoubleV delta = x - mean;
        stdx::where(valid, mean) += delta * reciprocal;
        stdx::where(valid, m2) += delta * (x - mean);
    }
    void merge_into(Moments& target, DoubleV count) const {
        const double total = stdx::reduce(count);
        if (total == 0) return;
        const double anchor = mean[0];
        const double offset = stdx::reduce(count * (mean - DoubleV(anchor))) / total;
        const DoubleV delta = (mean - DoubleV(anchor)) - DoubleV(offset);
        const double sum_m2 = stdx::reduce(m2 + count * delta * delta);
        target.merge(Moments{static_cast<std::size_t>(total), static_cast<long double>(anchor) + offset, static_cast<long double>(sum_m2)});
    }
};

} // namespace detail_simd

// ---------------------------------------------------------------------------
// Phoenix: same schedule across all products. Memory coupons, autocall and the
// final downside barrier are all expressed as masked selects — no per-lane
// branch survives in the generated code.
// ---------------------------------------------------------------------------
namespace detail_simd {
template<bool Extended, bool Indexed = false>
inline std::vector<QuoteResult> price_phoenix_impl(const Market& market,
                                              std::vector<PhoenixTerms> terms,
                                              std::size_t paths,
                                              std::uint64_t seed,
                                              int workers, ::sobol::Scramble mode = ::sobol::Scramble::DigitalShift,
                                              PathConstruction method = PathConstruction::Chronological) {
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

    std::optional<::sobol::PathNet> net;
    if constexpr (Indexed) net.emplace(make_net(paths, obs.size(), seed, mode, workers));
    const PathPlan plan(obs, method);
    const auto L = detail::factor(market);         // validated double Cholesky
    if (market.volatilities[0] == 0 && market.volatilities[1] == 0) {
        std::vector<Phoenix> products;
        for (const auto& t : terms) products.emplace_back(t);
        return structured::scalar::price(market, std::move(products), 2, seed, 1);
    }
    const float l00 = detail_simd::f(L[0][0]);
    const float l10 = detail_simd::f(L[1][0]);
    const float l11 = detail_simd::f(L[1][1]);

    const std::size_t S = obs.size();
    const double v0 = market.volatilities[0], v1 = market.volatilities[1];
    std::vector<float> drift0(S), drift1(S), diff0(S), diff1(S), df_obs(S);
    const int deterministic = v0 == 0 ? 0 : (v1 == 0 ? 1 : -1);
    std::vector<double> fixed_spots(deterministic >= 0 ? S : 0);
    double fixed_spot = deterministic >= 0 ? market.spots[deterministic] : 0.0;
    double prev = 0.0;
    for (std::size_t k = 0; k < S; ++k) {
        const double dt = obs[k] - prev;
        drift0[k] = deterministic == 0 ? 0.0f :
            detail_simd::f((market.rate - market.dividend_yields[0] - 0.5 * v0 * v0) * dt);
        drift1[k] = deterministic == 1 ? 0.0f :
            detail_simd::f((market.rate - market.dividend_yields[1] - 0.5 * v1 * v1) * dt);
        diff0[k]  = detail_simd::f(v0 * std::sqrt(dt));
        diff1[k]  = detail_simd::f(v1 * std::sqrt(dt));
        df_obs[k] = detail_simd::discount(-market.rate * pay[k]);
        if (deterministic >= 0) {
            fixed_spot *= std::exp((market.rate - market.dividend_yields[deterministic]) * dt);
            fixed_spots[k] = fixed_spot;
        }
        prev = obs[k];
    }

    const std::size_t Q = terms.size();
    std::vector<float> inv_ref0(Q), inv_ref1(Q), notional(Q), downside(Q);
    std::vector<bool> memory(Q);
    std::vector<detail_simd::PhoenixExtensions> extensions;
    if constexpr (Extended) extensions.reserve(Q);
    struct FixedObservation { float ratio; bool coupon, call, downside; };
    std::vector<std::vector<FixedObservation>> fixed;
    if (deterministic >= 0) fixed.resize(Q, std::vector<FixedObservation>(S));
    std::vector<std::vector<float>> coupon_barrier(Q, std::vector<float>(S));
    std::vector<std::vector<float>> coupon_rate(Q, std::vector<float>(S));
    std::vector<std::vector<float>> autocall(Q, std::vector<float>(S));
    std::vector<std::vector<bool>> has_autocall(Q, std::vector<bool>(S));
    bool has_early_call = false;
    for (std::size_t q = 0; q < Q; ++q) {
        if constexpr (Extended) extensions.push_back(detail_simd::phoenix_extensions(terms[q]));
        inv_ref0[q] = deterministic == 0 ? 1.0f : detail_simd::f(1.0 / terms[q].reference_spots[0]);
        inv_ref1[q] = deterministic == 1 ? 1.0f : detail_simd::f(1.0 / terms[q].reference_spots[1]);
        notional[q] = detail_simd::f(terms[q].notional);
        downside[q] = detail_simd::f(terms[q].downside_barrier);
        memory[q]   = terms[q].memory;
        for (std::size_t k = 0; k < S; ++k) {
            coupon_barrier[q][k] = detail_simd::f(terms[q].coupon_barriers[k]);
            coupon_rate[q][k]    = detail_simd::f(terms[q].coupon_rates[k]);
            autocall[q][k]       = detail_simd::f(terms[q].autocall_barriers[k]);
            has_autocall[q][k]   = terms[q].autocall_barriers[k] > 0.0;
            has_early_call |= k + 1 < S && has_autocall[q][k];
            if (deterministic >= 0) {
                const double ratio = fixed_spots[k] / terms[q].reference_spots[deterministic];
                fixed[q][k] = {detail_simd::f(ratio), ratio >= terms[q].coupon_barriers[k],
                               ratio >= terms[q].autocall_barriers[k], ratio >= terms[q].downside_barrier};
            }
        }
    }

    const float spot0 = deterministic == 0 ? 1.0f : detail_simd::f(market.spots[0]);
    const float spot1 = deterministic == 1 ? 1.0f : detail_simd::f(market.spots[1]);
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
        std::vector<detail_simd::VectorMoments> vm(Q), dm(Q);
        std::vector<FloatV> pv(Q, FloatV(0.0f));
        std::vector<FloatV> accrued(Q, FloatV(0.0f));
        std::vector<MaskV> done(Q, MaskV(false));
        // Tracks quotes that have completed in every valid lane of a block.
        BlockQuoteTermination<MaskV> quote_termination(has_early_call ? Q : 0);
        std::size_t blocks = 0, tail = 0;

        FixedDraws<Indexed> draws(net, seed, first);
        std::vector<Shocks> increments(plan.size());
        for (std::size_t base = first; base < last; ) {
            const std::size_t lanes = std::min(W, last - base);
            const MaskV valid = detail_simd::live_lanes(lanes);

            draws.begin(base);
            if constexpr (Indexed)
                if (plan.size()) plan.generate(increments, [&](auto k) { return draws.pair(k); });
            FloatV s0 = FloatV(spot0);
            FloatV s1 = FloatV(spot1);
            std::fill(pv.begin(), pv.end(), FloatV(0.0f));
            std::fill(accrued.begin(), accrued.end(), FloatV(0.0f));
            std::fill(done.begin(), done.end(), MaskV(false));

            // Only a product with an observation before maturity can exit early.
            const bool track = has_early_call;
            if (track) quote_termination.reset(valid);

            for (std::size_t k = 0; k < S; ++k) {
                const auto [n0, n1] = [&] {
                    if constexpr (Indexed)
                        if (plan.size()) return std::pair{increments[k][0], increments[k][1]};
                    return draws.pair(k);
                }();
                if (!detail_simd::evolve(s0, s1, n0, n1, valid, l00, l10, l11,
                                    drift0[k], drift1[k], diff0[k], diff1[k])) { invalid[g] = 1; break; }

                for (std::size_t q = 0; q < Q; ++q) {
                    if (track && quote_termination.finished(q)) continue;
                    FloatV ratio0 = deterministic == 0 ? FloatV(1.0f) : s0 * FloatV(inv_ref0[q]);
                    FloatV ratio1 = deterministic == 1 ? FloatV(1.0f) : s1 * FloatV(inv_ref1[q]);
                    if (detail_simd::invalid_positive(ratio0, valid) || detail_simd::invalid_positive(ratio1, valid)) invalid[g] = 1;
                    FloatV worst = stdx::min(ratio0, ratio1);
                    const FloatV stochastic_ratio = deterministic == 0 ? ratio1 : ratio0;
                    const auto* fixed_observation = deterministic >= 0 ? &fixed[q][k] : nullptr;
                    if (fixed_observation)
                        worst = stdx::min(stochastic_ratio, FloatV(fixed_observation->ratio));
                    const auto meets = [&](bool FixedObservation::*decision, float rounded) {
                        return fixed_observation
                            ? MaskV(fixed_observation->*decision) && (stochastic_ratio >= FloatV(rounded))
                            : worst >= FloatV(rounded);
                    };

                    if (!detail_simd::phoenix_cashflow<Extended>(worst,
                            meets(&FixedObservation::coupon, coupon_barrier[q][k]),
                            meets(&FixedObservation::call, autocall[q][k]),
                            meets(&FixedObservation::downside, downside[q]), memory[q],
                            has_autocall[q][k], k + 1 == S, notional[q], coupon_rate[q][k],
                            df_obs[k], valid, Extended ? &extensions[q] : nullptr, k, pv[q], accrued[q], done[q])) invalid[g] = 1;
                    if (track && k + 1 < S && has_autocall[q][k]) quote_termination.retire(q, done[q]);
                }
                if (track && quote_termination.all_finished()) break;
            }

            for (const auto& value : pv)
                if (detail_simd::invalid_finite(value, valid)) invalid[g] = 1;
            if (invalid[g]) break;
            ++blocks;
            tail = lanes == W ? 0 : lanes;
            detail_simd::accumulate(pv, lanes, vm, dm, blocks);
            base += lanes;
        }
        if (!invalid[g]) {
            for (std::size_t q = 0; q < Q; ++q) {
                vm[q].merge_into(gv[g][q], blocks, tail);
                dm[q].merge_into(gd[g][q], blocks, tail);
            }
        }
        } catch (...) { errors[g] = std::current_exception(); }
    }
    for (std::size_t g = 0; g < groups; ++g) {
        if (errors[g]) std::rethrow_exception(errors[g]);
        if (invalid[g]) throw detail_simd::EvolutionRangeError("SIMD evolution or payoff outside float range");
    }
    auto result = detail_simd::reduce_groups(gv, gd, Q);
    for (const auto& q : result)
        if (!detail::engine_finite(q.mean) || !detail::engine_finite(q.std_error) ||
            !detail::engine_finite(q.difference) || !detail::engine_finite(q.difference_std_error))
            throw std::overflow_error("quote statistics overflow");
    return result;
}

} // namespace detail_simd

inline std::vector<QuoteResult> price_phoenix(const Market& market,
        std::vector<PhoenixTerms> terms, std::size_t paths, std::uint64_t seed = 42, int workers = 0) {
    const bool extended = detail_simd::has_phoenix_extensions(terms);
    return extended ? detail_simd::price_phoenix_impl<true>(market, std::move(terms), paths, seed, workers)
                    : detail_simd::price_phoenix_impl<false>(market, std::move(terms), paths, seed, workers);
}

// Opt-in observation-by-observation compaction. All surviving paths in a
// block share an observation date and the same random path across quotes.
namespace detail_simd {
template<bool Extended>
inline std::vector<QuoteResult> price_phoenix_compact_impl(const Market& market,
        std::vector<PhoenixTerms> terms, std::size_t paths,
        std::uint64_t seed, int workers) {
    if (terms.empty()) throw std::invalid_argument("no products");
    if (paths < 2) throw std::invalid_argument("at least two paths required");
    if (workers < 0) throw std::invalid_argument("workers must be nonnegative");
    if (market.spots.size() != 2) throw std::invalid_argument("simd prototype requires two assets");
    for (const auto& t : terms) {
        (void)Phoenix(t);
        if (t.reference_spots.size() != 2) throw std::invalid_argument("simd prototype requires two references");
        if (t.observation_times != terms[0].observation_times || t.payment_times != terms[0].payment_times)
            throw std::invalid_argument("simd prototype requires a shared schedule");
    }
    const auto L = detail::factor(market);
    if (market.volatilities[0] == 0 || market.volatilities[1] == 0)
        throw std::invalid_argument("compact Phoenix requires two positive volatilities");
    const float l00 = detail_simd::f(L[0][0]), l10 = detail_simd::f(L[1][0]), l11 = detail_simd::f(L[1][1]);
    const float spot0 = detail_simd::f(market.spots[0]), spot1 = detail_simd::f(market.spots[1]);
    const std::size_t S = terms[0].observation_times.size(), Q = terms.size();
    std::vector<float> drift0(S), drift1(S), diff0(S), diff1(S), df(S);
    double prev = 0;
    for (std::size_t k = 0; k < S; ++k) {
        const double dt = terms[0].observation_times[k] - prev;
        const double v0 = market.volatilities[0], v1 = market.volatilities[1];
        drift0[k] = detail_simd::f((market.rate - market.dividend_yields[0] - .5*v0*v0)*dt);
        drift1[k] = detail_simd::f((market.rate - market.dividend_yields[1] - .5*v1*v1)*dt);
        diff0[k] = detail_simd::f(v0*std::sqrt(dt));
        diff1[k] = detail_simd::f(v1*std::sqrt(dt));
        df[k] = detail_simd::discount(-market.rate * terms[0].payment_times[k]);
        prev = terms[0].observation_times[k];
    }
    struct QuoteData { float ref0, ref1, notional, downside; std::vector<float> cb, cr, ac; };
    std::vector<QuoteData> data(Q);
    std::vector<detail_simd::PhoenixExtensions> extensions;
    if constexpr (Extended) extensions.reserve(Q);
    for (std::size_t q = 0; q < Q; ++q) {
        auto& d = data[q]; const auto& t = terms[q];
        if constexpr (Extended) extensions.push_back(detail_simd::phoenix_extensions(t));
        d.ref0 = detail_simd::f(1/t.reference_spots[0]); d.ref1 = detail_simd::f(1/t.reference_spots[1]);
        d.notional = detail_simd::f(t.notional); d.downside = detail_simd::f(t.downside_barrier);
        for (std::size_t k = 0; k < S; ++k) {
            d.cb.push_back(detail_simd::f(t.coupon_barriers[k]));
            d.cr.push_back(detail_simd::f(t.coupon_rates[k]));
            d.ac.push_back(detail_simd::f(t.autocall_barriers[k]));
        }
    }
    const std::size_t groups = detail_simd::group_count(paths);
    const int threads = detail_simd::thread_count(workers, groups);
    std::vector<std::vector<detail_simd::Moments>> gv(groups), gd(groups);
    std::vector<std::exception_ptr> errors(groups);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (std::size_t g = 0; g < groups; ++g) try {
        gv[g].resize(Q); gd[g].resize(Q);
        const std::size_t first = g * detail_simd::group_paths;
        std::size_t n = std::min(paths - first, detail_simd::group_paths);
        // Rows are spot0, spot1, and pv/accrual/done for each quote. Two
        // buffers allow the exact same survivor permutation for every row.
        const std::size_t rows = 2 + 3*Q, capacity = detail_simd::group_paths + W;
        std::vector<std::vector<float>> a(rows, std::vector<float>(capacity)), b = a;
        std::fill_n(a[0].begin(), n, spot0); std::fill_n(a[1].begin(), n, spot1);
        auto rng = detail_simd::block_rng(seed, g);
        std::vector<FloatV> state(rows);
        std::vector<detail_simd::CompletedMoments> vm(Q), dm(Q);
        detail_simd::DoubleV completed_counts(0.0);
        for (std::size_t k = 0; k < S && n; ++k) {
            std::size_t out = 0;
            for (std::size_t base = 0; base < n; base += W) {
                const std::size_t lanes = std::min(W, n-base);
                const MaskV valid = detail_simd::live_lanes(lanes);
                FloatV s0(&a[0][base], stdx::element_aligned), s1(&a[1][base], stdx::element_aligned);
                const auto [n0, n1] = rng.next_normal_pair();
                if (!detail_simd::evolve(s0, s1, n0, n1, valid,
                        l00, l10, l11, drift0[k], drift1[k], diff0[k], diff1[k]))
                    throw detail_simd::EvolutionRangeError("SIMD evolution or payoff outside float range");
                state[0] = s0; state[1] = s1;
                MaskV all_done(true);
                for (std::size_t q = 0; q < Q; ++q) {
                    const auto& d = data[q];
                    FloatV pv(&a[2+3*q][base], stdx::element_aligned);
                    FloatV accrued(&a[3+3*q][base], stdx::element_aligned);
                    FloatV done_value(&a[4+3*q][base], stdx::element_aligned);
                    const MaskV active = done_value == FloatV(0);
                    FloatV ratio0 = s0 * FloatV(d.ref0), ratio1 = s1 * FloatV(d.ref1);
                    if (detail_simd::invalid_positive(ratio0, valid) || detail_simd::invalid_positive(ratio1, valid))
                        throw detail_simd::EvolutionRangeError("SIMD evolution or payoff outside float range");
                    FloatV worst = stdx::min(ratio0, ratio1);
                    MaskV done = !active;
                    if (!detail_simd::phoenix_cashflow<Extended>(worst, worst >= FloatV(d.cb[k]),
                            worst >= FloatV(d.ac[k]), worst >= FloatV(d.downside),
                            terms[q].memory, terms[q].autocall_barriers[k] > 0, k+1 == S,
                            d.notional, d.cr[k], df[k], valid, Extended ? &extensions[q] : nullptr, k, pv, accrued, done) ||
                        detail_simd::invalid_finite(pv, valid))
                        throw detail_simd::EvolutionRangeError("SIMD evolution or payoff outside float range");
                    all_done = all_done && done;
                    state[2+3*q] = pv; state[3+3*q] = accrued;
                    state[4+3*q] = select(done, FloatV(1), FloatV(0));
                }
                const MaskV survivors = valid && !all_done;
                const MaskV completed = valid && all_done;
                if (stdx::any_of(completed)) {
                    const auto completed_mask = detail_simd::widen_mask(completed);
                    stdx::where(completed_mask, completed_counts) += detail_simd::DoubleV(1.0);
                    auto divisor = completed_counts;
                    stdx::where(divisor == detail_simd::DoubleV(0.0), divisor) = detail_simd::DoubleV(1.0);
                    const auto reciprocal = detail_simd::DoubleV(1.0) / divisor;
                    const auto ref = detail_simd::widen(state[2]);
                    for (std::size_t q = 0; q < Q; ++q) {
                        const auto value = detail_simd::widen(state[2+3*q]);
                        vm[q].add(value, completed_mask, reciprocal);
                        dm[q].add(value - ref, completed_mask, reciprocal);
                    }
                }
                const detail_simd::SurvivorPack pack(survivors);
                for (std::size_t row = 0; row < rows; ++row)
                    pack.store(state[row], b[row].data() + out);
                out += pack.count;
            }
            n = out; a.swap(b);
        }
        for (std::size_t q = 0; q < Q; ++q) { vm[q].merge_into(gv[g][q], completed_counts); dm[q].merge_into(gd[g][q], completed_counts); }
    } catch (...) { errors[g] = std::current_exception(); }
    for (auto& error : errors) if (error) std::rethrow_exception(error);
    auto result = detail_simd::reduce_groups(gv, gd, Q);
    for (const auto& q : result)
        if (!detail::engine_finite(q.mean) || !detail::engine_finite(q.std_error) ||
            !detail::engine_finite(q.difference) || !detail::engine_finite(q.difference_std_error))
            throw std::overflow_error("quote statistics overflow");
    return result;
}

// ---------------------------------------------------------------------------
} // namespace detail_simd

inline std::vector<QuoteResult> price_phoenix_compact(const Market& market,
        std::vector<PhoenixTerms> terms, std::size_t paths, std::uint64_t seed = 42, int workers = 0) {
    const bool extended = detail_simd::has_phoenix_extensions(terms);
    return extended ? detail_simd::price_phoenix_compact_impl<true>(market, std::move(terms), paths, seed, workers)
                    : detail_simd::price_phoenix_compact_impl<false>(market, std::move(terms), paths, seed, workers);
}

// Rainbow: a single maturity observation, no path state beyond the payoff.
// ---------------------------------------------------------------------------
namespace detail_simd {
template<bool Indexed>
inline std::vector<QuoteResult> price_rainbow_impl(const Market& market,
                                              std::vector<RainbowTerms> terms,
                                              std::size_t paths,
                                              std::uint64_t seed,
                                              int workers, ::sobol::Scramble mode = ::sobol::Scramble::DigitalShift) {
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

    std::optional<::sobol::PathNet> net;
    if constexpr (Indexed) net.emplace(make_net(paths, 1, seed, mode, workers));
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
        std::vector<detail_simd::VectorMoments> vm(Q), dm(Q);
        std::vector<FloatV> pv(Q, FloatV(0.0f));
        std::size_t blocks = 0, tail = 0;

        FixedDraws<Indexed> draws(net, seed, first);
        for (std::size_t base = first; base < last; ) {
            const std::size_t lanes = std::min(W, last - base);
            const MaskV valid = detail_simd::live_lanes(lanes);

            draws.begin(base);
            FloatV s0 = FloatV(spot0);
            FloatV s1 = FloatV(spot1);

            const auto [n0, n1] = draws.pair(0);
            if (!detail_simd::evolve(s0, s1, n0, n1, valid, l00, l10, l11, drift0, drift1, diff0, diff1)) { invalid[g] = 1; break; }

            for (std::size_t q = 0; q < Q; ++q) {
                FloatV ratio0 = s0 * FloatV(inv_ref0[q]);
                FloatV ratio1 = s1 * FloatV(inv_ref1[q]);
                if (detail_simd::invalid_positive(ratio0, valid) || detail_simd::invalid_positive(ratio1, valid)) invalid[g] = 1;
                FloatV perf = best_of[q] ? stdx::max(ratio0, ratio1) : stdx::min(ratio0, ratio1);
                FloatV payoff = is_call[q]
                    ? stdx::max(perf - FloatV(strike[q]), FloatV(0.0f))               // vmaxps
                    : stdx::max(FloatV(strike[q]) - perf, FloatV(0.0f));
                const auto flow = detail_simd::DoubleV(notional[q]) * detail_simd::widen(payoff);
                if (detail_simd::invalid_flow(flow, df_pay, detail_simd::widen_mask(valid))) invalid[g] = 1;
                pv[q] = FloatV(notional[q]) * payoff * FloatV(df_pay);
            }

            for (const auto& value : pv)
                if (detail_simd::invalid_finite(value, valid)) invalid[g] = 1;
            if (invalid[g]) break;
            ++blocks;
            tail = lanes == W ? 0 : lanes;
            detail_simd::accumulate(pv, lanes, vm, dm, blocks);
            base += lanes;
        }
        if (!invalid[g]) {
            for (std::size_t q = 0; q < Q; ++q) {
                vm[q].merge_into(gv[g][q], blocks, tail);
                dm[q].merge_into(gd[g][q], blocks, tail);
            }
        }
        } catch (...) { errors[g] = std::current_exception(); }
    }
    for (std::size_t g = 0; g < groups; ++g) {
        if (errors[g]) std::rethrow_exception(errors[g]);
        if (invalid[g]) throw detail_simd::EvolutionRangeError("SIMD evolution or payoff outside float range");
    }
    auto result = detail_simd::reduce_groups(gv, gd, Q);
    for (const auto& q : result)
        if (!detail::engine_finite(q.mean) || !detail::engine_finite(q.std_error) ||
            !detail::engine_finite(q.difference) || !detail::engine_finite(q.difference_std_error))
            throw std::overflow_error("quote statistics overflow");
    return result;
}

} // namespace detail_simd

inline std::vector<QuoteResult> price_rainbow(const Market& market, std::vector<RainbowTerms> terms,
        std::size_t paths, std::uint64_t seed = 42, int workers = 0) {
    return detail_simd::price_rainbow_impl<false>(market, std::move(terms), paths, seed, workers);
}

/// One randomisation. Only the means and differences are RQMC estimates.
inline std::vector<QuoteResult> price_rainbow_net(const Market& market, std::vector<RainbowTerms> terms,
        std::size_t paths, std::uint64_t seed = 42, int workers = 0,
        ::sobol::Scramble mode = ::sobol::Scramble::DigitalShift) {
    return detail_simd::price_rainbow_impl<true>(market, std::move(terms), paths, seed, workers, mode);
}

/// One randomisation, two coordinates per observation. Error fields remain pathwise.
inline std::vector<QuoteResult> price_phoenix_net(const Market& market, std::vector<PhoenixTerms> terms,
        std::size_t paths, std::uint64_t seed = 42, int workers = 0,
        ::sobol::Scramble mode = ::sobol::Scramble::DigitalShift,
        PathConstruction method = PathConstruction::Chronological) {
    const bool extended = detail_simd::has_phoenix_extensions(terms);
    return extended ? detail_simd::price_phoenix_impl<true, true>(market, std::move(terms), paths, seed, workers, mode, method)
                    : detail_simd::price_phoenix_impl<false, true>(market, std::move(terms), paths, seed, workers, mode, method);
}

/// Estimate uncertainty across independently seeded nets. The callback takes
/// a seed and returns the same ordered sheet of quotes on every invocation.
template<class Price>
std::vector<QuoteResult> replicate(std::size_t count, std::uint64_t seed, Price&& price) {
    if (count < 2) throw std::invalid_argument("at least two RQMC replicates required");
    std::vector<QuoteResult> result;
    std::vector<detail::Moments> values, differences;
    const auto key = detail::mix(seed);
    detail_simd::ReplicateNets batch(key, count);
    for (std::size_t r = 0; r < count; ++r) {
        batch.index = r;
        auto quotes = price(detail::mix(key + r));
        if (r == 0) {
            result = quotes;
            values.resize(quotes.size());
            differences.resize(quotes.size());
        }
        if (quotes.size() != result.size()) throw std::invalid_argument("replicate sheet size changed");
        for (std::size_t q = 0; q < quotes.size(); ++q) {
            if (quotes[q].engine != result[q].engine)
                throw std::invalid_argument("replicate engine changed");
            values[q].add(quotes[q].mean);
            differences[q].add(quotes[q].difference);
        }
    }
    for (std::size_t q = 0; q < result.size(); ++q) {
        result[q].mean = double(values[q].mean);
        result[q].std_error = values[q].standard_error();
        result[q].difference = double(differences[q].mean);
        result[q].difference_std_error = differences[q].standard_error();
    }
    return result;
}

} // namespace simd_mc::structured::simd

// Preserve the general price entry point for callers of this header.
#include "engine.hpp"
