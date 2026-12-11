#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <exception>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace simd_mc::structured {

struct Market {
    std::vector<double> spots;
    std::vector<double> volatilities;
    std::vector<double> dividend_yields;
    std::vector<std::vector<double>> correlation;
    double rate = 0.0;
};

enum class EngineUsed { Scalar, Simd };

struct QuoteResult {
    double mean = 0.0;
    double std_error = 0.0;
    double difference = 0.0;
    double difference_std_error = 0.0;
    // Which engine priced this quote. Scalar is the default: the scalar
    // engine always reports Scalar, and the dispatch fallback paths return
    // scalar::price results unchanged, so a quote only reports Simd when
    // the SIMD engine actually priced it.
    EngineUsed engine = EngineUsed::Scalar;
};

namespace detail {
// Bitwise check remains effective under -ffast-math.
inline bool engine_finite(double x) {
    return (std::bit_cast<std::uint64_t>(x) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}
inline std::uint64_t mix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline double uniform(std::uint64_t x) {
    return (static_cast<double>(mix(x) >> 12) + 0.5) * 0x1p-52;
}
struct Moments {
    std::size_t n = 0;
    long double mean = 0;
    long double m2 = 0;

    void add(long double x) {
        ++n;
        const long double delta = x - mean;
        mean += delta / static_cast<long double>(n);
        m2 += delta * (x - mean);
    }

    void merge(const Moments& other) {
        if (!other.n) return;
        if (!n) {
            *this = other;
            return;
        }
        const long double delta = other.mean - mean;
        const auto total = n + other.n;
        m2 += other.m2 + delta * delta * static_cast<long double>(n) *
              static_cast<long double>(other.n) / static_cast<long double>(total);
        mean += delta * static_cast<long double>(other.n) / static_cast<long double>(total);
        n = total;
    }

    double standard_error() const {
        if (n < 2) return 0.0;
        return static_cast<double>(std::sqrt(std::max(0.0L, m2) /
            (static_cast<long double>(n - 1) * static_cast<long double>(n))));
    }
};
inline std::vector<std::vector<double>> factor(const Market& m) {
    const auto n = m.spots.size();
    if (!n || m.volatilities.size() != n || m.dividend_yields.size() != n || m.correlation.size() != n || !engine_finite(m.rate))
        throw std::invalid_argument("inconsistent market dimensions or rate");
    for (std::size_t i=0; i<n; ++i) {
        if (!engine_finite(m.spots[i]) || m.spots[i] <= 0 || !engine_finite(m.volatilities[i]) || m.volatilities[i] < 0 || !engine_finite(m.dividend_yields[i]) || m.correlation[i].size() != n)
            throw std::invalid_argument("invalid asset parameters");
    }
    constexpr double tol = 1e-10;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double x = m.correlation[i][j];
            if (!engine_finite(x) || x < -1.0 - tol || x > 1.0 + tol ||
                std::abs(x - m.correlation[j][i]) > tol ||
                (i == j && std::abs(x - 1.0) > tol))
                throw std::invalid_argument("invalid correlation matrix");
        }
    }
    std::vector<std::vector<double>> l(n, std::vector<double>(n));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double x = m.correlation[i][j];
            for (std::size_t k = 0; k < j; ++k) x -= l[i][k] * l[j][k];
            if (i == j) {
                if (x < -tol) throw std::invalid_argument("correlation matrix is not positive semidefinite");
                l[i][j] = std::sqrt(std::max(0.0, x));
            } else if (l[j][j] > 1e-12) {
                l[i][j] = x / l[j][j];
            } else if (std::abs(x) > tol) {
                throw std::invalid_argument("correlation matrix is not positive semidefinite");
            }
        }
    }
    return l;
}
} // namespace detail

// Products are copied per fixed block; the caller's products are never mutated.
// Observation times are strictly increasing and measured in years from valuation.
namespace scalar {
template<class Product>
std::vector<QuoteResult> price(const Market& market, std::vector<Product> products,
                               std::size_t paths, std::uint64_t seed = 42, int workers = 0) {
    const auto l = detail::factor(market);
    if (paths < 2 || products.empty() || workers < 0) throw std::invalid_argument("at least two paths and one product required; workers must be nonnegative");
    std::vector<double> times;
    for (const auto& p : products) {
        if (p.asset_count() != market.spots.size() || p.observation_times().empty()) throw std::invalid_argument("invalid product dimensions or schedule");
        double previous = 0;
        for (double t : p.observation_times()) {
            if (!detail::engine_finite(t) || t <= previous) throw std::invalid_argument("observation times must be finite, positive and strictly increasing");
            times.push_back(t); previous=t;
        }
    }
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());
    const auto asset_count = market.spots.size();
    std::vector<std::vector<double>> drift(times.size(), std::vector<double>(asset_count));
    std::vector<std::vector<double>> diffusion(times.size(), std::vector<double>(asset_count));
    double last_time = 0.0;
    for (std::size_t step = 0; step < times.size(); ++step) {
        const double dt = times[step] - last_time;
        for (std::size_t i = 0; i < asset_count; ++i) {
            const double volatility = market.volatilities[i];
            drift[step][i] = (market.rate - market.dividend_yields[i] - 0.5 * volatility * volatility) * dt;
            diffusion[step][i] = volatility * std::sqrt(dt);
            if (!detail::engine_finite(drift[step][i]) || !detail::engine_finite(diffusion[step][i]))
                throw std::invalid_argument("market parameters overflow during evolution");
        }
        last_time = times[step];
    }
    constexpr std::size_t block_size = 256;
    const auto blocks = (paths - 1) / block_size + 1;
    struct Block { std::vector<detail::Moments> values, diffs; bool invalid=false; std::exception_ptr error; };
    std::vector<Block> results(blocks);
#ifdef _OPENMP
    const int threads = static_cast<int>(std::min<std::size_t>(blocks, static_cast<std::size_t>(workers ? workers : omp_get_max_threads())));
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (std::size_t block = 0; block < blocks; ++block) {
        auto& out = results[block];
        try {
            auto local = products;
            out.values.resize(local.size());
            out.diffs.resize(local.size());
            const auto n = market.spots.size();
            std::vector<double> spots(n), normals(n), values(local.size());
            std::vector<std::size_t> indices(local.size());
            std::vector<bool> done(local.size());
            const auto begin = block * block_size;
            const auto end = begin + std::min(block_size, paths - begin);
            for (std::size_t path = begin; path < end; ++path) {
                spots = market.spots;
                std::fill(indices.begin(), indices.end(), 0);
                std::fill(done.begin(), done.end(), false);
                std::fill(values.begin(), values.end(), 0.0);
                for (auto& product : local) product.reset();
                std::uint64_t random = detail::mix(seed ^ detail::mix(static_cast<std::uint64_t>(path)));
                for (std::size_t step = 0; step < times.size(); ++step) {
                    const double t = times[step];
                    for (std::size_t j = 0; j < n; j += 2) {
                        const double u1 = detail::uniform(random++), u2 = detail::uniform(random++);
                        const double radius = std::sqrt(-2.0 * std::log(u1));
                        const double angle = 2.0 * std::numbers::pi * u2;
                        normals[j] = radius * std::cos(angle);
                        if (j + 1 < n) normals[j + 1] = radius * std::sin(angle);
                    }
                    for (std::size_t i = 0; i < n; ++i) {
                        double z = 0;
                        for (std::size_t j = 0; j <= i; ++j) z += l[i][j] * normals[j];
                        spots[i] *= std::exp(drift[step][i] + diffusion[step][i] * z);
                        if (!detail::engine_finite(spots[i])) out.invalid = true;
                    }
                    for (std::size_t q = 0; q < local.size(); ++q) {
                        const auto& schedule = local[q].observation_times();
                        if (!done[q] && indices[q] < schedule.size() && schedule[indices[q]] == t) {
                            const auto flow = local[q].observe(indices[q]++, std::span<const double>(spots));
                            if (!detail::engine_finite(flow.amount) || !detail::engine_finite(flow.payment_time) ||
                                flow.payment_time < t) out.invalid = true;
                            const double pv = flow.amount * std::exp(-market.rate * flow.payment_time);
                            values[q] += pv;
                            if (!detail::engine_finite(pv) || !detail::engine_finite(values[q])) out.invalid = true;
                            done[q] = flow.terminated;
                        }
                    }
                    if (std::all_of(done.begin(), done.end(), [](bool value) { return value; })) break;
                }
                for (std::size_t q = 0; q < local.size(); ++q) {
                    out.values[q].add(values[q]);
                    out.diffs[q].add(static_cast<long double>(values[q]) - static_cast<long double>(values[0]));
                }
            }
        } catch (...) {
            out.error = std::current_exception();
        }
    }
    std::vector<detail::Moments> values(products.size()), diffs(products.size());
    for (const auto& b:results) {
        if (b.error) std::rethrow_exception(b.error);
        if (b.invalid) throw std::invalid_argument("invalid product cashflow");
        for (std::size_t q = 0; q < products.size(); ++q) {
            values[q].merge(b.values[q]);
            diffs[q].merge(b.diffs[q]);
        }
    }
    std::vector<QuoteResult> quotes(products.size());
    for (std::size_t q = 0; q < products.size(); ++q) {
        quotes[q] = {static_cast<double>(values[q].mean), values[q].standard_error(),
                     static_cast<double>(diffs[q].mean), diffs[q].standard_error(),
                     EngineUsed::Scalar};
        const auto& quote = quotes[q];
        if (!detail::engine_finite(quote.mean) || !detail::engine_finite(quote.std_error) ||
            !detail::engine_finite(quote.difference) || !detail::engine_finite(quote.difference_std_error))
            throw std::overflow_error("quote statistics overflow");
    }
    return quotes;
}
} // namespace scalar
} // namespace simd_mc::structured
