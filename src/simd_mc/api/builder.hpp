#pragma once
/// simd_mc/api/builder.hpp
/// splits n_paths across hardware threads, each running an independent
/// engine with a different RNG seed. results are merged via Chan's parallel Welford algorithm for numerically stable variance combination

#include "../core/simd_compat.hpp"
#include "../core/sim_config.hpp"
#include "../engine/monte_carlo_engine.hpp"
#include "../refill/policies.hpp"
#include "../compaction/strategies.hpp"
#include "../rng/sobol.hpp"
#include "../models/gbm.hpp"
#include "../barriers/single_barrier.hpp"
#include "../payoffs/european.hpp"
#include <algorithm>
#include <vector>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace simd_mc {

template <bool ConditionalFinalStep, typename Model, typename Barrier, typename PayoffFn>
SimulationResult price_impl(
    Model    model,
    Barrier  barrier,
    PayoffFn payoff,
    SimConfig config
) {
    using V = FloatV;

    config.validate();
    if constexpr (requires { barrier.validate(); }) barrier.validate();
    if constexpr (requires { payoff.validate(); }) payoff.validate();
    if constexpr (requires { barrier.initially_alive(config.initial_spot); }) {
        if (!barrier.initially_alive(config.initial_spot)) {
            return {.paths_simulated = config.n_paths,
                    .discount_factor = config.discount_factor()};
        }
    }
    model.set_timestep(config.dt());

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = std::min(config.thread_count(), omp_get_max_threads());
    if (config.n_threads == 0 && config.n_paths < 8192) n_threads = 1;
#endif
    n_threads = std::max(1, std::min(n_threads, config.n_paths));
    // Chunk IDs also key the RNG, so worker scheduling does not change the
    // result. Several chunks per worker balance asymmetric barrier lifetimes.
    int n_chunks = std::max(1, std::min(n_threads * 4,
        1 + (config.n_paths - 1) / 4096));
    int paths_per_chunk = config.n_paths / n_chunks;
    int remainder = config.n_paths % n_chunks;

    float dt = config.dt();
    float discount = config.discount_factor();

    std::vector<SimulationResult> partial(n_chunks);

    #ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
    #endif
    {
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
        #endif
        for (int chunk = 0; chunk < n_chunks; ++chunk) {
        int my_paths = paths_per_chunk + (chunk < remainder ? 1 : 0);

        refill::AntitheticPreferred refill_policy{
            .initial_spot = config.initial_spot,
            .total_steps  = config.n_steps,
        };

        compaction::Adaptive compact_strategy{
            .threshold = std::clamp(config.compaction_threshold > 0
                ? config.compaction_threshold : (config.n_steps >= 128 ? 1 : 2),
                1, static_cast<int>(V::size()))
        };

        rng::Sobol<V> random_engine(static_cast<uint32_t>(config.seed + static_cast<uint32_t>(chunk) * 1000003u));

        auto engine = MonteCarloEngine<
            V, Model, Barrier, PayoffFn,
            refill::AntitheticPreferred,
            compaction::Adaptive,
            rng::Sobol<V>,
            ConditionalFinalStep,
            false,
            false
        >(model, barrier, payoff, refill_policy, compact_strategy, random_engine);

        partial[chunk] = engine.run(my_paths, config.n_steps, dt, discount);
        }
    }

    SimulationResult merged;
    for (const auto& p : partial) merged = welford_merge(merged, p);
    return merged;
}

template <typename Model, typename Barrier, typename PayoffFn>
SimulationResult price(Model model, Barrier barrier, PayoffFn payoff, SimConfig config) {
    return price_impl<false>(model, barrier, payoff, config);
}

/// An opt-in conditional Monte Carlo estimator for discrete single barriers.
/// It simulates all but the final monitoring step through the SIMD engine,
/// then integrates that last GBM transition in double precision.
template <barriers::Direction Dir, payoffs::OptionType Type>
SimulationResult price_conditional_last_step(
    models::GBM model, barriers::SingleBarrier<Dir, false> barrier,
    payoffs::European<Type> payoff, SimConfig config) {
    config.validate();
    barrier.validate();
    payoff.validate();
    if (config.n_steps == 1) {
        const double undisc = barrier.initially_alive(config.initial_spot)
            ? detail::conditional_final_payoff(config.initial_spot, model,
                                               barrier, payoff, config.dt())
            : 0.0;
        const double discount = config.discount_factor();
        return {.price = undisc * discount,
                .paths_simulated = config.n_paths,
                .welford_mean = undisc,
                .discount_factor = discount};
    }
    return price_impl<true>(model, barrier, payoff, config);
}

} // namespace simd_mc
