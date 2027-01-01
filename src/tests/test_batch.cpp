#include <simd_mc/simd_mc.hpp>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

namespace {
void test_small_steps_near_barrier() {
    using namespace simd_mc;
    const SimConfig config{.initial_spot = 100.0f, .n_paths = simd_width + 1,
                           .n_steps = 4, .T = 1.0f, .risk_free_rate = 0.0f, .n_threads = 1};
    for (const auto direction : {barriers::Direction::Down, barriers::Direction::Up}) {
        const bool down = direction == barriers::Direction::Down;
        const float rate = down ? -1.0e-7f : 1.0e-7f;
        const float near = std::nextafter(config.initial_spot, down ? 0.0f : 200.0f);
        const float far = std::nextafter(near, down ? 0.0f : 200.0f);
        const double terminal = config.initial_spot * std::exp(double(rate));
        assert(down ? (terminal < near && terminal > far) : (terminal > near && terminal < far));
        const models::GBM model{.risk_free_rate = rate, .volatility = 0.0f};
        const std::array quotes{
            BatchQuote{.direction = direction, .barrier = config.initial_spot, .strike = 90.0f},
            BatchQuote{.direction = direction, .barrier = near, .strike = 90.0f},
            BatchQuote{.direction = direction, .barrier = far, .strike = 90.0f}};
        for (const auto price_sheet : {price_batch, price_batch_paired, price_batch_compact}) {
            const auto result = price_sheet(model, quotes, config, {});
            assert(result.quotes[0].price == 0.0); // Initial equality knocks out.
            assert(result.quotes[1].price == 0.0); // Four tiny moves cross the barrier.
            assert(std::abs(result.quotes[2].price - (terminal - 90.0)) < 2e-5);
        }
    }
}

void test_wide_log_return() {
    using namespace simd_mc;
    // Mix ordinary and extreme returns in one register. Check the packed
    // result against double exp rounded once to a terminal float.
    for (float base : {1e-37f, 1e37f}) {
        for (int i = 0; i < 80; ++i) {
            FloatV x(0.0f);
            x[0] = (base < 1 ? 1.f : -1.f) * (88.125f + i);
            x[1] = -10000.0f;
            const FloatV spot = batch_detail::terminal_spots(x, MaskV(true), base);
            const float expected = static_cast<float>(double(base) * std::exp(double(x[0])));
            assert(spot[0] == expected && spot[1] == 0 && spot[2] == base);
        }
    }
    for (const float rate : {-100.0f, 100.0f}) {
        const SimConfig config{.initial_spot = rate > 0.0f ? 1.0e-30f : 1.0e30f,
                               .n_paths = simd_width + 1, .n_steps = 100,
                               .risk_free_rate = 0.0f, .n_threads = 1};
        const models::GBM model{.risk_free_rate = rate, .volatility = 0.0f};
        const std::array quotes{BatchQuote{.barrier = 0.0f, .strike = 0.0f}};
        const double expected = config.initial_spot * std::exp(double(rate));
        for (const auto price_sheet : {price_batch, price_batch_paired, price_batch_compact}) {
            const auto result = price_sheet(model, quotes, config, {});
            assert(std::abs(result.quotes[0].price / expected - 1.0) < 2e-5);
        }
    }
}
void test_nonfinite_batch_inputs_throw() {
    using namespace simd_mc;
    const SimConfig config{.initial_spot = 100.0f, .n_paths = 64,
                           .n_steps = 4, .T = 1.0f, .n_threads = 1};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::array bad_quotes{
        BatchQuote{.barrier = nan},
        BatchQuote{.barrier = inf},
        BatchQuote{.barrier = -inf},
        BatchQuote{.strike = nan},
        BatchQuote{.strike = inf},
        BatchQuote{.strike = -inf}};
    for (const auto price_sheet : {price_batch, price_batch_paired, price_batch_compact}) {
        for (const auto& quote : bad_quotes) {
            const std::array quotes{quote};
            bool threw = false;
            try { (void)price_sheet(models::GBM{}, quotes, config, {}); }
            catch (const std::invalid_argument&) { threw = true; }
            assert(threw);
        }
        const std::array quotes{BatchQuote{}};
        for (const double weight : {std::numeric_limits<double>::quiet_NaN(),
                                    std::numeric_limits<double>::infinity(),
                                    -std::numeric_limits<double>::infinity()}) {
            const std::array weights{weight};
            bool threw = false;
            try { (void)price_sheet(models::GBM{}, quotes, config, weights); }
            catch (const std::invalid_argument&) { threw = true; }
            assert(threw);
        }
    }
}
} // namespace

int main() {
    using namespace simd_mc;
    test_small_steps_near_barrier();
    test_wide_log_return();
    test_nonfinite_batch_inputs_throw();
    const SimConfig config{.initial_spot = 100.0f, .n_paths = 8193,
        .n_steps = 16, .T = 1.0f, .n_threads = 4};
    const std::array quotes{
        BatchQuote{.direction = barriers::Direction::Down,
                   .barrier = 80.0f, .strike = 100.0f},
        BatchQuote{.direction = barriers::Direction::Down,
                   .barrier = 80.0f, .strike = 100.0f},
        BatchQuote{.direction = barriers::Direction::Down,
                   .barrier = 120.0f, .strike = 100.0f},
        BatchQuote{.direction = barriers::Direction::Up,
                   .barrier = 120.0f, .option = payoffs::OptionType::Put,
                   .strike = 100.0f}
    };
    const std::array weights{1.0, -1.0, 0.0, 0.0};
    // Seed reproducibility through the Sobol pricing path: the same seed
    // reproduces every quote bit-for-bit and a different seed moves at
    // least one price. At n_paths=8193 the chunk count
    // min(threads*4, 1+(n_paths-1)/4096) is 3 for both 1 and 4 threads, so
    // the two also agree bit-for-bit; that invariance holds only while the
    // path cap pins the chunk count (n_paths <= 16384) — above that the
    // chunk count, hence the seeded partition, depends on n_threads by
    // design, so do not assert thread-invariance at large n_paths.
    for (const auto price_sheet : {price_batch, price_batch_paired, price_batch_compact}) {
        auto seeded = config;
        seeded.seed = 12345;
        seeded.n_threads = 1;
        const auto first = price_sheet(models::GBM{.volatility = 0.20f}, quotes, seeded, weights);
        const auto repeat = price_sheet(models::GBM{.volatility = 0.20f}, quotes, seeded, weights);
        seeded.n_threads = 4;
        const auto threaded = price_sheet(models::GBM{.volatility = 0.20f}, quotes, seeded, weights);
        seeded.seed = 54321;
        seeded.n_threads = 1;
        const auto reseeded = price_sheet(models::GBM{.volatility = 0.20f}, quotes, seeded, weights);
        bool moved = false;
        for (std::size_t q = 0; q < quotes.size(); ++q) {
            assert(first.quotes[q].price == repeat.quotes[q].price);
            assert(first.quotes[q].std_error == repeat.quotes[q].std_error);
            assert(first.quotes[q].price == threaded.quotes[q].price);
            assert(first.quotes[q].std_error == threaded.quotes[q].std_error);
            moved = moved || first.quotes[q].price != reseeded.quotes[q].price;
        }
        assert(moved);
    }
    auto batch = price_batch(models::GBM{.volatility = 0.20f}, quotes,
                             config, weights);
    assert(batch.quotes.size() == quotes.size());
    for (const auto& quote : batch.quotes)
        assert(quote.paths_simulated == config.n_paths && !quote.truncated);
    assert(batch.quotes[0].lane_utilisation > 0.0);
    assert(batch.quotes[0].lane_utilisation < 1.0);
    assert(batch.quotes[0].lane_utilisation ==
        double(batch.quotes[0].live_lane_steps) /
        batch.quotes[0].issued_lane_steps);
    assert(batch.quotes[0].price == batch.quotes[1].price);
    assert(batch.quotes[0].std_error == batch.quotes[1].std_error);
    assert(batch.quotes[2].price == 0.0);
    assert(batch.portfolio && batch.portfolio->price == 0.0);
    assert(batch.portfolio->std_error == 0.0);

    for (int steps : {1, 3, 8, 9, 252}) {
        auto cfg = config;
        cfg.n_steps = steps;
        const auto paired = price_batch_paired(models::GBM{}, quotes, cfg, weights);
        assert(paired.portfolio->price == 0.0);
        assert(paired.quotes[0].paths_simulated == cfg.n_paths);
        assert(paired.quotes[2].price == 0.0);
        if (steps == 1)
            assert(paired.quotes[0].price == price_batch(models::GBM{}, quotes, cfg).quotes[0].price);
        else
            assert(std::abs(paired.quotes[0].price - 10.4) < 0.8);
    }

    // A weighted sum of duplicate quotes retains their full covariance.
    const std::array doubled_weights{1.0, 1.0, 0.0, 0.0};
    auto doubled = price_batch(models::GBM{.volatility = 0.20f}, quotes,
                               config, doubled_weights);
    assert(doubled.portfolio);
    assert(std::abs(doubled.portfolio->price - 2 * doubled.quotes[0].price) < 1e-10);
    assert(std::abs(doubled.portfolio->std_error - 2 * doubled.quotes[0].std_error) < 1e-10);

    const std::array all_dead{BatchQuote{.barrier = 120.0f}};
    auto dead_batch = price_batch(models::GBM{.volatility = 0.20f},
                                  all_dead, config);
    assert(dead_batch.quotes[0].paths_simulated == config.n_paths);
    assert(dead_batch.quotes[0].price == 0.0);
    assert(dead_batch.quotes[0].lane_utilisation == 0.0);

    auto single = price(models::GBM{.volatility = 0.20f},
        barriers::DownAndOut{.level = 80.0f},
        payoffs::Call{.strike = 100.0f}, config);
    // Edge cases: empty quotes, mismatched weights, invalid config.
    // A non-positive path count used to return empty quotes silently;
    // SimConfig::validate() now throws instead.
    {
        auto empty_quotes = price_batch(models::GBM{.volatility = 0.20f},
                                        std::span<const BatchQuote>{}, config);
        assert(empty_quotes.quotes.empty());
        assert(!empty_quotes.portfolio);

        const std::array one_weight{1.0};
        bool threw = false;
        try {
            (void)price_batch(models::GBM{.volatility = 0.20f}, quotes,
                              config, one_weight);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);

        const SimConfig no_paths{.initial_spot = 100.0f, .n_paths = 0,
            .n_steps = 16, .T = 1.0f};
        bool threw_no_paths = false;
        try {
            (void)price_batch(models::GBM{.volatility = 0.20f}, quotes, no_paths);
        } catch (const std::invalid_argument&) {
            threw_no_paths = true;
        }
        assert(threw_no_paths);
    }

    const double tolerance = 5.0 * std::hypot(single.std_error,
                                                batch.quotes[0].std_error);
    assert(std::abs(single.price - batch.quotes[0].price) < tolerance);
    // Streaming compaction retains pathwise covariance and exact tail counts.
    auto compact = price_batch_compact(models::GBM{.volatility = 0.20f}, quotes,
                                       config, doubled_weights);
    assert(compact.quotes.size() == quotes.size());
    for (const auto& quote : compact.quotes)
        assert(quote.paths_simulated == config.n_paths);
    assert(compact.quotes[2].price == 0.0);
    assert(compact.portfolio);
    assert(std::abs(compact.portfolio->price - 2 * compact.quotes[0].price) < 1e-10);
    assert(std::abs(compact.portfolio->std_error - 2 * compact.quotes[0].std_error) < 1e-10);
    auto compact_dead = price_batch_compact(models::GBM{.volatility = 0.20f}, all_dead, config);
    assert(compact_dead.quotes[0].paths_simulated == config.n_paths);
    assert(compact_dead.quotes[0].price == 0.0);
    assert(compact_dead.quotes[0].issued_lane_steps == 0);
    const double compact_tolerance = 5.0 * std::hypot(batch.quotes[0].std_error,
                                                       compact.quotes[0].std_error);
    assert(std::abs(batch.quotes[0].price - compact.quotes[0].price) < compact_tolerance);
    const std::array cancel_weights{1.0, -1.0, 3.0, 0.0};
    auto cancelled = price_batch_compact(models::GBM{.volatility = 0.20f}, quotes,
                                         config, cancel_weights);
    assert(cancelled.portfolio && cancelled.portfolio->price == 0.0);
    assert(cancelled.portfolio->std_error == 0.0);
    // Both directions stay alive until their own barriers are crossed; the
    // deterministic rising path also tests maturity monitoring and tails.
    const SimConfig deterministic{.initial_spot = 100.0f, .n_paths = 19,
                                  .n_steps = 4, .T = 1.0f, .n_threads = 1};
    const std::array mixed{
        BatchQuote{.direction = barriers::Direction::Up, .barrier = 102.0f, .strike = 90.0f},
        BatchQuote{.direction = barriers::Direction::Up, .barrier = 106.0f, .strike = 90.0f},
        BatchQuote{.direction = barriers::Direction::Down, .barrier = 99.0f, .strike = 90.0f},
        BatchQuote{.direction = barriers::Direction::Down, .barrier = 100.0f, .strike = 90.0f}};
    auto deterministic_batch = price_batch_compact(models::GBM{.risk_free_rate = 0.08f, .volatility = 0.0f},
                                                    mixed, deterministic);
    assert(deterministic_batch.quotes[0].price == 0.0);
    assert(deterministic_batch.quotes[1].price == 0.0);
    assert(deterministic_batch.quotes[2].price > 0.0);
    assert(deterministic_batch.quotes[3].price == 0.0);
    for (const auto& quote : deterministic_batch.quotes)
        assert(quote.paths_simulated == deterministic.n_paths && quote.std_error == 0.0);
    bool rejected = false;
    try { price_batch_compact(models::GBM{}, quotes, config, std::span<const double>(weights).first(1)); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    // Every sparse survivor mask keeps all four path fields associated.
    for (unsigned bits = 0; bits < (1u << FloatV::size()); ++bits) {
        FloatV spot([](auto i) { return float(10 + i); });
        FloatV low([](auto i) { return float(20 + i); });
        FloatV high([](auto i) { return float(30 + i); });
        IntV steps([](auto i) { return int(40 + i); });
        FloatV::mask_type survivors(false);
        for (unsigned i = 0; i < FloatV::size(); ++i) survivors[i] = bits & (1u << i);
        batch_detail::compact_state(survivors, spot, low, high, steps);
        unsigned out = 0;
        for (unsigned i = 0; i < FloatV::size(); ++i) if (bits & (1u << i)) {
            assert(spot[out] == float(10 + i));
            assert(low[out] == float(20 + i));
            assert(high[out] == float(30 + i));
            assert(steps[out] == int(40 + i));
            ++out;
        }
    }
    const SimConfig one_vector{.initial_spot = 100.0f, .n_paths = simd_width,
                               .n_steps = 8, .T = 1.0f, .n_threads = 1};
    const std::array no_ko{BatchQuote{.barrier = 0.0f, .strike = 100.0f}};
    auto fixed_one = price_batch(models::GBM{}, no_ko, one_vector);
    auto compact_one = price_batch_compact(models::GBM{}, no_ko, one_vector);
    assert(std::abs(fixed_one.quotes[0].price - compact_one.quotes[0].price) < 1e-12);
    assert(std::abs(fixed_one.quotes[0].std_error - compact_one.quotes[0].std_error) < 1e-12);
    const std::array tight{BatchQuote{.barrier = 99.0f, .strike = 100.0f}};
    auto tight_result = price_batch_compact(models::GBM{}, tight, config);
    assert(tight_result.quotes[0].paths_simulated == config.n_paths);
    assert(tight_result.quotes[0].live_lane_steps < std::int64_t(config.n_paths) * config.n_steps / 2);
}
