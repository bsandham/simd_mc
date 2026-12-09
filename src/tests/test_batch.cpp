#include <simd_mc/simd_mc.hpp>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>

int main() {
    using namespace simd_mc;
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
}
