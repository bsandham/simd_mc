#pragma once
/// simd_mc/engine/monte_carlo_engine.hpp

#include "../core/simd_compat.hpp"
#include "../core/lane_register.hpp"
#include "../core/sim_config.hpp"
#include "../concepts/all.hpp"
#include "final_step_conditioning.hpp"
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace simd_mc {

template <
    typename V,
    typename Model,
    typename Barrier,
    typename PayoffFn,
    typename Refill,
    typename Compaction,
    typename RNG,
    bool ConditionalFinalStep = false,
    bool TrackMetadata = true,
    bool TrackWeight = true
>
    requires concepts::DiffusionModel<Model, V>
          && concepts::BarrierCondition<Barrier, V>
          && concepts::Payoff<PayoffFn, V>
          && concepts::RefillPolicy<Refill, V, LaneRegister<V, TrackMetadata, TrackWeight>>
          && concepts::CompactionStrategy<Compaction, V, LaneRegister<V, TrackMetadata, TrackWeight>>
          && concepts::RandomEngine<RNG, V>
class MonteCarloEngine {
    using Mask   = typename V::mask_type;
    using Scalar = typename V::value_type;
    using Lanes  = LaneRegister<V, TrackMetadata, TrackWeight>;
    static constexpr std::size_t W = V::size();

public:
    MonteCarloEngine(
        Model model, Barrier barrier, PayoffFn payoff,
        Refill refill, Compaction compaction, RNG rng
    ) : model_(model), barrier_(barrier), payoff_(payoff),
        refill_(refill), compaction_(compaction), rng_(rng) {}

    [[nodiscard]] SimulationResult run(
        int n_paths, int n_steps, float dt, float discount_factor
    ) {
        Lanes lanes{};
        lanes.clear();
        if (n_paths <= 0 || n_steps <= 0) return {};
        Mask initial(false);
        int paths_admitted = std::min(n_paths, static_cast<int>(W));
        for (int i = 0; i < paths_admitted; ++i) initial[i] = true;
        refill_.fill(lanes, initial);
        lanes.alive = initial;
        lanes.needs_refill = !initial;
        int    paths_done = 0;
        int    completed_count = 0;
        double welford_mean = 0.0;
        double welford_m2   = 0.0;
        std::int64_t total_live_steps = 0;
        std::int64_t total_steps      = 0;
        bool was_truncated    = false;

        while (paths_done < n_paths) {

            if constexpr (ConditionalFinalStep) {
                for (std::size_t i = 0; i < W; ++i) {
                    if (lanes.alive[i] && lanes.steps_remaining[i] == 1) {
                        const double payout = detail::conditional_final_payoff(
                            static_cast<Scalar>(lanes.spot[i]), model_, barrier_, payoff_, dt);
                        ++paths_done;
                        add_completed(payout, completed_count, welford_mean, welford_m2);
                        lanes.alive[i] = false;
                        lanes.steps_remaining[i] = 0;
                    }
                }
                lanes.needs_refill = !lanes.alive;
                refill_available(lanes, paths_admitted, n_paths);
                if (paths_done >= n_paths) break;
                // A custom compaction strategy may decline to refill even an
                // empty register. No further path can then make progress.
                if (none_of(lanes.alive)) {
                    was_truncated = true;
                    break;
                }
                if (n_steps == 1) continue;
            }

            V Z = rng_.next_normal();
            V U(0.5f);
            if constexpr (requires { Barrier::uses_uniforms; }) {
                if constexpr (Barrier::uses_uniforms) U = rng_.next_uniform();
            } else {
                U = rng_.next_uniform();
            }

            // negate Z for antithetic-tagged lanes
            Z = apply_antithetic(lanes, Z);

            V spot_before = lanes.spot;
            Mask was_alive = lanes.alive;
            lanes.spot = model_.evolve(lanes.spot, Z, dt);

            lanes.alive = barrier_.check(
                spot_before, lanes.spot, U, dt, lanes.alive
            );

            Mask steps_done = decrement_counters(lanes);

            Mask completed = lanes.alive && steps_done;
            if (any_of(completed)) {
                V payout;
                if constexpr (TrackWeight)
                    payout = payoff_.evaluate(lanes.spot, lanes.survival_weight);
                else
                    payout = payoff_.evaluate(lanes.spot, V(Scalar(1)));

                for (std::size_t i = 0; i < W; ++i) {
                    if (completed[i]) {
                        double p = static_cast<double>(static_cast<Scalar>(payout[i]));
                        paths_done++;
                        add_completed(p, completed_count, welford_mean, welford_m2);
                    }
                }

                lanes.alive = lanes.alive && (!completed);
            }

            // Include knock-outs on the final monitoring date. Their known-zero
            // payoffs are combined with Welford statistics once at the end.
            Mask newly_dead = was_alive && (!lanes.alive) && (!completed);
            paths_done += popcount(newly_dead);
            stdx::where(float_mask_to_int(newly_dead), lanes.steps_remaining) = IntV(0);
            lanes.needs_refill = (!lanes.alive) || completed;

            total_live_steps += popcount(was_alive);
            total_steps++;

            refill_available(lanes, paths_admitted, n_paths);

            if (total_steps > static_cast<std::int64_t>(n_paths) * n_steps * 2) {
                was_truncated = true;
                break;
            }
        }

        if (completed_count > 0 && completed_count < paths_done) {
            const double n = paths_done;
            const double c = completed_count;
            const double k = n - c;
            welford_m2 += welford_mean * welford_mean * c * k / n;
            welford_mean *= c / n;
        }

        double variance = (paths_done > 1)
            ? welford_m2 / (paths_done - 1)
            : 0.0;
        double std_err = (paths_done > 1)
            ? std::sqrt(variance / paths_done)
            : 0.0;
        double utilisation = (total_steps > 0)
            ? static_cast<double>(total_live_steps) / (total_steps * static_cast<std::int64_t>(W))
            : 0.0;

        return SimulationResult{
            .price            = welford_mean * discount_factor,
            .std_error        = std_err * discount_factor,
            .paths_simulated  = paths_done,
            .lane_utilisation = utilisation,
            .truncated        = was_truncated,
            .welford_mean     = welford_mean,
            .welford_m2       = welford_m2,
            .discount_factor  = discount_factor,
            .live_lane_steps = total_live_steps,
            .issued_lane_steps = total_steps * static_cast<std::int64_t>(W)
        };
    }

private:
    Model      model_;
    Barrier    barrier_;
    PayoffFn   payoff_;
    Refill     refill_;
    Compaction compaction_;
    RNG        rng_;

    static void add_completed(double p, int& count, double& mean, double& m2) {
        ++count;
        const double delta = p - mean;
        mean += delta / count;
        m2 += delta * (p - mean);
    }

    void refill_available(Lanes& lanes, int& paths_admitted, int n_paths) {
        if (paths_admitted >= n_paths) return;
        bool compacted = false;
        if constexpr (requires { compaction_.maybe_compact(lanes, false); })
            compacted = compaction_.maybe_compact(lanes, false);
        else
            compacted = compaction_.maybe_compact(lanes);
        if (!compacted) return;

        Mask to_fill(false);
        for (std::size_t i = 0; i < W && paths_admitted < n_paths; ++i) {
            if (lanes.needs_refill[i]) {
                to_fill[i] = true;
                ++paths_admitted;
            }
        }
        refill_.fill(lanes, to_fill);
        lanes.alive = lanes.alive || to_fill;
        lanes.needs_refill = !lanes.alive;
        for (std::size_t i = 0; i < W; ++i) {
            if (lanes.needs_refill[i]) {
                lanes.spot[i] = Scalar(0);
                if constexpr (TrackWeight) lanes.survival_weight[i] = Scalar(1);
                lanes.steps_remaining[i] = 0;
            }
        }
    }

    /// negate Z for antithetic lanes
    static V apply_antithetic(const Lanes& lanes, V Z) {
        Mask is_anti;
        for (std::size_t i = 0; i < W; ++i)
            is_anti[i] = (lanes.role[i] == LaneRole::Antithetic);
        return select(is_anti, -Z, Z);
    }

    /// decrement step counters — 3 SIMD instructions:
    /// vpcmpd  (steps > 0 > k mask)
    /// vpsubd  (steps - 1, masked)
    /// vpcmpeqd (steps == 0 > done mask)
    static Mask decrement_counters(Lanes& lanes) {
        IntV zero(0);
        IntV one(1);
        auto positive = lanes.steps_remaining > zero;                   // vpcmpd
        stdx::where(positive, lanes.steps_remaining) =
            lanes.steps_remaining - one;                                // vpsubd{k}
        IntMaskV done_i = (lanes.steps_remaining == zero);              // vpcmpeqd
        return int_mask_to_float(done_i);                               // bit_cast (no-op)
    }
};

} // namespace simd_mc
