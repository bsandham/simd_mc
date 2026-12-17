#include <simd_mc/simd_mc.hpp>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace simd_mc;

struct CountingRng {
    int* normals;
    int* uniforms;
    FloatV next_normal() { ++*normals; return FloatV(0.0f); }
    FloatV next_uniform() { ++*uniforms; return FloatV(0.5f); }
};

struct NeverCompact {
    bool maybe_compact(LaneRegister<FloatV>&) { return false; }
};

// A deterministic final monitoring date with both knock-outs and survivors.
struct AlternatingTerminal {
    FloatV evolve(FloatV, FloatV, float) const {
        return FloatV([](auto lane) { return lane % 2 == 0 ? 80.0f : 120.0f; });
    }
};

template <typename Barrier>
static std::pair<int, int> count_draws(Barrier barrier) {
    int normals = 0, uniforms = 0;
    models::GBM model{.volatility = 0.0f};
    model.set_timestep(0.2f);
    MonteCarloEngine<FloatV, models::GBM, Barrier, payoffs::Call,
        refill::Independent, compaction::EveryStep, CountingRng> engine(
        model, barrier, payoffs::Call{}, refill::Independent{.total_steps = 5},
        compaction::EveryStep{}, CountingRng{&normals, &uniforms});
    auto result = engine.run(1, 5, 0.2f, 1.0f);
    assert(result.paths_simulated == 1 && !result.truncated);
    return {normals, uniforms};
}

int main() {
    {
        constexpr int width = FloatV::size();
        LaneRegister<FloatV> lanes;
        lanes.clear();
        lanes.alive = FloatV::mask_type(false);
        lanes.needs_refill = FloatV::mask_type(true);
        compaction::Adaptive adaptive{.threshold = width + 1};
        assert(adaptive.maybe_compact(lanes));

        models::GBM model{.volatility = 0.0f};
        model.set_timestep(0.5f);
        int normals = 0, uniforms = 0;
        MonteCarloEngine<FloatV, models::GBM, barriers::DownAndOut,
            payoffs::Call, refill::Independent, compaction::Adaptive,
            CountingRng, true> engine(model, barriers::DownAndOut{.level = 90.0f},
                payoffs::Call{.strike = 50.0f},
                refill::Independent{.initial_spot = 100.0f, .total_steps = 2},
                adaptive, CountingRng{&normals, &uniforms});
        const auto result = engine.run(width + 1, 2, 0.5f, 1.0f);
        assert(result.paths_simulated == width + 1 && !result.truncated);
    }
    {
        int normals = 0, uniforms = 0;
        constexpr int width = FloatV::size();
        constexpr int paths = 2 * width + 3;
        MonteCarloEngine<FloatV, AlternatingTerminal, barriers::DownAndOut,
            payoffs::Call, refill::Independent, compaction::EveryStep,
            CountingRng> engine(AlternatingTerminal{},
                barriers::DownAndOut{.level = 90.0f},
                payoffs::Call{.strike = 100.0f},
                refill::Independent{.total_steps = 1}, compaction::EveryStep{},
                CountingRng{&normals, &uniforms});
        const auto result = engine.run(paths, 1, 1.0f, 1.0f);
        const int survivors = width + 1;
        const double expected_mean = 20.0 * survivors / paths;
        const double expected_m2 = survivors * (20.0 - expected_mean)
            * (20.0 - expected_mean)
            + (paths - survivors) * expected_mean * expected_mean;
        assert(result.paths_simulated == paths && !result.truncated);
        assert(result.live_lane_steps == paths);
        assert(std::abs(result.price - expected_mean) < 1e-12);
        assert(std::abs(result.welford_m2 - expected_m2) < 1e-10);
        assert(std::abs(result.std_error
            - std::sqrt(expected_m2 / (paths - 1) / paths)) < 1e-12);
    }
    {
        models::GBM model{.volatility = 0.0f};
        model.set_timestep(0.5f);
        int normals = 0, uniforms = 0;
        MonteCarloEngine<FloatV, models::GBM, barriers::DownAndOut,
            payoffs::Call, refill::Independent, NeverCompact, CountingRng, true>
            engine(model, barriers::DownAndOut{.level = 90.0f}, payoffs::Call{},
                refill::Independent{.initial_spot = 100.0f, .total_steps = 2},
                NeverCompact{}, CountingRng{&normals, &uniforms});
        const auto result = engine.run(FloatV::size() + 1, 2, 0.5f, 1.0f);
        assert(result.truncated && result.paths_simulated == FloatV::size());
    }
    assert(count_draws(barriers::DownAndOut{.level = 80.0f})
        == std::pair(5, 0));
    assert(count_draws(barriers::DownAndOutBridge{.level = 80.0f, .vol = .2f})
        == std::pair(5, 5));
    // Final-step knock-outs, SIMD tails, and parallel chunk boundaries must
    // all count exactly the requested number of samples.
    for (int paths : {1, 7, 8, 9, 4097, 8193}) {
        auto config = SimConfig{.initial_spot = 100.0f, .n_paths = paths,
            .n_steps = 1, .T = 1.0f, .n_threads = 4};
        auto dead = price(models::GBM{.volatility = 0.0f},
            barriers::DownAndOut{.level = 200.0f},
            payoffs::Call{.strike = 50.0f}, config);
        assert(dead.paths_simulated == paths && !dead.truncated);
        assert(dead.price == 0 && dead.std_error == 0);
        auto live = price(models::GBM{.volatility = 0.0f},
            barriers::DownAndOut{.level = 1.0f},
            payoffs::Call{.strike = 50.0f}, config);
        assert(live.paths_simulated == paths && !live.truncated);
        assert(live.price > 0 && std::isfinite(live.std_error));
    }
    // Adaptive compaction fires exactly at its threshold: one dead lane
    // fewer and the register is left alone, at the threshold it compacts.
    // (A fully dead register compacts whatever the threshold, so the
    // boundary cases keep at least one lane alive.)
    for (int threshold = 1; threshold <= FloatV::size(); ++threshold) {
        for (int dead : {threshold - 1, threshold}) {
            if (dead < 0 || dead >= FloatV::size()) continue;
            LaneRegister<FloatV> lanes;
            lanes.clear();
            for (int i = 0; i < FloatV::size(); ++i) {
                lanes.spot[i] = float(100 + i);
                lanes.steps_remaining[i] = 1;
                lanes.role[i] = LaneRole::Independent;
                lanes.alive[i] = i >= dead;
                lanes.needs_refill[i] = i < dead;
            }
            compaction::Adaptive adaptive{.threshold = threshold};
            assert(adaptive.maybe_compact(lanes) == (dead >= threshold));
        }
    }
    // Through the engine, the compaction threshold is a scheduling choice,
    // not a pricing one: eager (1) and lazy (full width) compaction must
    // simulate every path and agree on price within Monte Carlo error,
    // with eager compaction keeping lane utilisation at least as high.
    {
        SimulationResult eager{}, lazy{};
        for (int threshold : {1, int(FloatV::size())}) {
            auto config = SimConfig{.n_paths = 20'000, .n_steps = 63,
                .n_threads = 1, .compaction_threshold = threshold};
            auto result = price(models::GBM{.volatility = .2f},
                barriers::DownAndOut{.level = 95.0f},
                payoffs::Call{.strike = 100.0f}, config);
            assert(result.paths_simulated == config.n_paths
                && !result.truncated);
            (threshold == 1 ? eager : lazy) = result;
        }
        const double combined_se = std::sqrt(
            eager.std_error * eager.std_error
            + lazy.std_error * lazy.std_error);
        assert(std::abs(eager.price - lazy.price) < 5.0 * combined_se);
        assert(eager.lane_utilisation >= lazy.lane_utilisation);
    }
    auto initially_dead = price(models::GBM{.volatility = .2f},
        barriers::DownAndOut{.level = 120.0f}, payoffs::Call{},
        SimConfig{.n_paths = 17, .n_steps = 5, .n_threads = 4});
    assert(initially_dead.paths_simulated == 17);
    assert(initially_dead.price == 0.0 && initially_dead.std_error == 0.0);

    auto parallel_config = SimConfig{.n_paths = 10'003, .n_steps = 63,
        .n_threads = 4};
    auto once = price(models::GBM{.volatility = .2f},
        barriers::DownAndOut{.level = 95.0f}, payoffs::Call{}, parallel_config);
    auto twice = price(models::GBM{.volatility = .2f},
        barriers::DownAndOut{.level = 95.0f}, payoffs::Call{}, parallel_config);
    assert(once.paths_simulated == parallel_config.n_paths);
    assert(once.price == twice.price && once.std_error == twice.std_error);

    // A user seed makes pricing reproducible on demand without changing
    // the default stream: the default seed is 42, so an explicit 42 must
    // reproduce the default price bit-for-bit, and another seed must move it.
    {
        const auto gbm = models::GBM{.volatility = .2f};
        const auto barrier = barriers::DownAndOut{.level = 95.0f};
        const auto payoff = payoffs::Call{.strike = 100.0f};
        auto config = SimConfig{.n_paths = 10'003, .n_steps = 63,
            .n_threads = 4};
        const auto default_seed = price(gbm, barrier, payoff, config);
        config.seed = 42;
        const auto explicit_default = price(gbm, barrier, payoff, config);
        assert(explicit_default.price == default_seed.price
            && explicit_default.std_error == default_seed.std_error);
        config.seed = 12345;
        const auto other_seed = price(gbm, barrier, payoff, config);
        assert(other_seed.price != default_seed.price);
        const auto repeat = price(gbm, barrier, payoff, config);
        assert(repeat.price == other_seed.price
            && repeat.std_error == other_seed.std_error);
    }

    SimulationResult first{.price = 9.0, .paths_simulated = 2,
        .welford_mean = 10.0, .welford_m2 = 8.0, .discount_factor = .9,
        .live_lane_steps = 2, .issued_lane_steps = 4};
    SimulationResult second{.price = 18.0, .paths_simulated = 2,
        .welford_mean = 20.0, .welford_m2 = 8.0, .discount_factor = .9,
        .live_lane_steps = 8, .issued_lane_steps = 8};
    auto merged = welford_merge(first, second);
    assert(merged.paths_simulated == 4);
    assert(std::abs(merged.price - 13.5) < 1e-12);
    assert(std::abs(merged.welford_m2 - 116.0) < 1e-12);
    assert(std::abs(merged.lane_utilisation - 10.0 / 12.0) < 1e-12);

    if constexpr (FloatV::size() == 4) {
        for (unsigned bits = 0; bits < 16; ++bits) {
            LaneRegister<FloatV> lanes;
            lanes.clear();
            for (unsigned i = 0; i < 4; ++i) {
                lanes.spot[i] = float(i + 10);
                lanes.survival_weight[i] = float(i + 20);
                lanes.steps_remaining[i] = int(i + 30);
                lanes.path_id[i] = i + 40;
                lanes.role[i] = i == 1 ? LaneRole::HasPartner : LaneRole::Independent;
                lanes.needs_refill[i] = (bits & (1u << i)) == 0;
            }
            compaction::detail::compact_lanes(lanes, false);
            unsigned out = 0;
            for (unsigned i = 0; i < 4; ++i) if (bits & (1u << i)) {
                assert(lanes.spot[out] == float(i + 10));
                assert(lanes.survival_weight[out] == float(i + 20));
                assert(lanes.steps_remaining[out] == int(i + 30));
                assert(lanes.path_id[out] == i + 40);
                assert(lanes.role[out] == LaneRole::Independent);
                assert(lanes.alive[out] && !lanes.needs_refill[out]);
                ++out;
            }
            for (; out < 4; ++out) {
                assert(lanes.spot[out] == 0 && lanes.steps_remaining[out] == 0);
                assert(lanes.survival_weight[out] == 1);
                assert(lanes.role[out] == LaneRole::Dead);
                assert(!lanes.alive[out] && lanes.needs_refill[out]);
            }
        }
    }

    if constexpr (FloatV::size() == 8) {
        // All possible AVX2 lane masks preserve survivor order and metadata.
        for (unsigned bits = 0; bits < 256; ++bits) {
            LaneRegister<FloatV> lanes;
            lanes.clear();
            for (unsigned i = 0; i < 8; ++i) {
                lanes.spot[i] = float(i + 10);
                lanes.survival_weight[i] = float(i + 20);
                lanes.steps_remaining[i] = int(i + 30);
                lanes.path_id[i] = i + 40;
                lanes.partner_lane[i] = int(7 - i);
                lanes.role[i] = LaneRole::Independent;
                lanes.needs_refill[i] = (bits & (1u << i)) == 0;
            }
            compaction::detail::compact_lanes(lanes);
            unsigned j = 0;
            for (unsigned i = 0; i < 8; ++i) {
                if (bits & (1u << i)) {
                    assert(lanes.spot[j] == float(i + 10));
                    assert(lanes.survival_weight[j] == float(i + 20));
                    assert(lanes.steps_remaining[j] == int(i + 30));
                    assert(lanes.path_id[j] == i + 40);
                    assert(lanes.partner_lane[j] == -1);
                    assert(lanes.alive[j] && !lanes.needs_refill[j]);
                    ++j;
                }
            }
            for (; j < 8; ++j) {
                assert(lanes.spot[j] == 0 && lanes.steps_remaining[j] == 0);
                assert(lanes.path_id[j] == 0 && lanes.partner_lane[j] == -1);
                assert(!lanes.alive[j] && lanes.needs_refill[j]);
            }
        }
        for (unsigned bits = 0; bits < 256; ++bits) {
            LaneRegister<FloatV, false, false> lanes;
            lanes.clear();
            for (unsigned i = 0; i < 8; ++i) {
                lanes.spot[i] = float(i + 10);
                lanes.steps_remaining[i] = int(i + 30);
                lanes.needs_refill[i] = (bits & (1u << i)) == 0;
            }
            compaction::detail::compact_lanes(lanes);
            unsigned j = 0;
            for (unsigned i = 0; i < 8; ++i) {
                if (bits & (1u << i)) {
                    assert(lanes.spot[j] == float(i + 10));
                    assert(lanes.steps_remaining[j] == int(i + 30));
                    ++j;
                }
            }
            for (; j < 8; ++j)
                assert(lanes.spot[j] == 0 && lanes.steps_remaining[j] == 0);
        }
    }

    if constexpr (FloatV::size() == 16) {
        // Representative AVX-512 masks: the VCOMPRESSPS/VPCOMPRESSD path in
        // compact_lanes_avx512() must preserve survivor order and metadata
        // and clear the tail exactly like the 4- and 8-lane paths above.
        // (All 65536 masks would also work; these cover all-live, all-dead,
        // alternating, halves, first/last live and every singleton.)
        unsigned masks[] = {0x0000u, 0xffffu, 0xaaaau, 0x5555u, 0x0001u,
                            0x8000u, 0x8001u, 0x00ffu, 0xff00u, 0x1234u};
        auto check_mask = [](unsigned bits) {
            LaneRegister<FloatV> lanes;
            lanes.clear();
            for (unsigned i = 0; i < 16; ++i) {
                lanes.spot[i] = float(i + 10);
                lanes.survival_weight[i] = float(i + 20);
                lanes.steps_remaining[i] = int(i + 30);
                lanes.path_id[i] = i + 40;
                lanes.partner_lane[i] = int(15 - i);
                lanes.role[i] = i == 1 ? LaneRole::HasPartner
                                       : LaneRole::Independent;
                lanes.needs_refill[i] = (bits & (1u << i)) == 0;
            }
            compaction::detail::compact_lanes(lanes);
            unsigned j = 0;
            for (unsigned i = 0; i < 16; ++i) {
                if (bits & (1u << i)) {
                    assert(lanes.spot[j] == float(i + 10));
                    assert(lanes.survival_weight[j] == float(i + 20));
                    assert(lanes.steps_remaining[j] == int(i + 30));
                    assert(lanes.path_id[j] == i + 40);
                    assert(lanes.partner_lane[j] == -1);
                    // HasPartner is demoted: compaction breaks the pairing.
                    assert(lanes.role[j] == LaneRole::Independent);
                    assert(lanes.alive[j] && !lanes.needs_refill[j]);
                    ++j;
                }
            }
            for (; j < 16; ++j) {
                assert(lanes.spot[j] == 0 && lanes.steps_remaining[j] == 0);
                assert(lanes.survival_weight[j] == 1);
                assert(lanes.path_id[j] == 0 && lanes.partner_lane[j] == -1);
                assert(lanes.role[j] == LaneRole::Dead);
                assert(!lanes.alive[j] && lanes.needs_refill[j]);
            }
        };
        for (unsigned bits : masks) check_mask(bits);
        for (unsigned i = 0; i < 16; ++i) check_mask(1u << i);
    }

    // AntitheticPreferred pairing: a refilled lane pairs with a live
    // Independent lane, never with one that has no steps left, and falls
    // back to Independent when no partner is available. Compaction breaks
    // pairings: HasPartner demotes to Independent and an orphaned
    // Antithetic lane's partner_lane is reset.
    {
        LaneRegister<FloatV> lanes;
        lanes.clear();
        for (int i = 0; i < FloatV::size(); ++i) {
            lanes.role[i] = LaneRole::Dead;
            lanes.steps_remaining[i] = 0;
        }
        lanes.role[0] = LaneRole::Independent;  // finished: steps_remaining 0
        lanes.role[1] = LaneRole::Independent;
        lanes.steps_remaining[1] = 5;
        refill::AntitheticPreferred refill{.initial_spot = 100.0f,
            .total_steps = 7, .next_path_id = 100};
        auto vacated = FloatV::mask_type(false);
        vacated[2] = true;
        refill.fill(lanes, vacated);
        assert(lanes.role[2] == LaneRole::Antithetic);
        assert(lanes.partner_lane[2] == 1 && lanes.partner_lane[1] == 2);
        assert(lanes.role[1] == LaneRole::HasPartner);
        assert(lanes.spot[2] == 100.0f && lanes.steps_remaining[2] == 7);
        assert(lanes.path_id[2] == 100 && refill.next_path_id == 101);
        // The finished lane was not chosen and is untouched.
        assert(lanes.role[0] == LaneRole::Independent
            && lanes.partner_lane[0] == -1);

        // No live Independent lane (lane 1 now HasPartner, lane 0 finished):
        // the next refill is Independent with no partner.
        vacated = FloatV::mask_type(false);
        vacated[3] = true;
        refill.fill(lanes, vacated);
        assert(lanes.role[3] == LaneRole::Independent);
        assert(lanes.partner_lane[3] == -1 && lanes.path_id[3] == 101);

        // Partner (lane 1) completes and is compacted away: the orphaned
        // antithetic lane survives at the front with partner_lane reset.
        for (int i = 0; i < FloatV::size(); ++i)
            lanes.needs_refill[i] = i != 2;
        compaction::detail::compact_lanes(lanes);
        assert(lanes.role[0] == LaneRole::Antithetic);
        assert(lanes.partner_lane[0] == -1 && lanes.path_id[0] == 100);
        assert(lanes.steps_remaining[0] == 7 && lanes.alive[0]);
    }
    {
        // The mirror image: the antithetic lane goes, its HasPartner
        // partner survives demoted to Independent with partner_lane reset.
        LaneRegister<FloatV> lanes;
        lanes.clear();
        for (int i = 0; i < FloatV::size(); ++i) {
            lanes.role[i] = LaneRole::Dead;
            lanes.steps_remaining[i] = 0;
            lanes.needs_refill[i] = true;
        }
        lanes.role[0] = LaneRole::HasPartner;
        lanes.steps_remaining[0] = 3;
        lanes.partner_lane[0] = 1;
        lanes.role[1] = LaneRole::Antithetic;
        lanes.steps_remaining[1] = 3;
        lanes.partner_lane[1] = 0;
        lanes.needs_refill[0] = false;
        compaction::detail::compact_lanes(lanes);
        assert(lanes.role[0] == LaneRole::Independent);
        assert(lanes.partner_lane[0] == -1 && lanes.steps_remaining[0] == 3);
    }

    // Invalid configs must fail loudly instead of silently pricing nothing.
    {
        const auto gbm = models::GBM{.volatility = .2f};
        const auto barrier = barriers::DownAndOut{.level = 95.0f};
        const auto payoff = payoffs::Call{.strike = 100.0f};
        const std::array quotes{BatchQuote{
            .direction = barriers::Direction::Down,
            .barrier = 80.0f, .strike = 100.0f}};
        auto expect_throw = [&](const SimConfig& bad) {
            bool threw_price = false, threw_batch = false;
            try { (void)price(gbm, barrier, payoff, bad); }
            catch (const std::invalid_argument&) { threw_price = true; }
            try { (void)price_batch(gbm, quotes, bad); }
            catch (const std::invalid_argument&) { threw_batch = true; }
            assert(threw_price && threw_batch);
        };
        const SimConfig base{.initial_spot = 100.0f, .n_paths = 100,
            .n_steps = 5, .T = 1.0f};
        auto bad = base; bad.n_paths = 0; expect_throw(bad);
        bad = base; bad.n_steps = 0; expect_throw(bad);
        bad = base; bad.T = 0.0f; expect_throw(bad);
        bad = base; bad.initial_spot = 0.0f; expect_throw(bad);
        bad = base;
        bad.initial_spot = std::numeric_limits<float>::quiet_NaN();
        expect_throw(bad);
        bad = base;
        bad.risk_free_rate = std::numeric_limits<float>::infinity();
        expect_throw(bad);
        bad = base; bad.n_threads = -1; expect_throw(bad);
        bad = base; bad.compaction_threshold = -1; expect_throw(bad);
        // A valid config still prices: no throw, all paths simulated.
        const auto ok = price(gbm, barrier, payoff, base);
        assert(ok.paths_simulated == base.n_paths);
    }
}
