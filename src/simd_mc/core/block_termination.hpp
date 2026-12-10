#pragma once
/// simd_mc/core/block_termination.hpp
/// Reusable early-exit checks for fixed-width SIMD blocks: whether every valid
/// lane of one quote has completed, and which quotes of a block are retired.

#include "simd_compat.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>

namespace simd_mc {

// Tracks which lanes belong to a fixed SIMD block, including a partial tail.
// Callers own the product-specific completed masks.
template<class Mask>
class BlockTermination {
public:
    explicit BlockTermination(Mask valid) : valid_(valid) {}

    bool finished(Mask done) const {
        return none_of(valid_ && !done);
    }

    // For an active mask already restricted to valid lanes.
    static bool finished_active(Mask active) {
        return none_of(active);
    }

private:
    Mask valid_;
};

// Reusable per-quote retirement state for a block. A quote is retired once
// every valid lane has completed it; repeated retirement attempts are safe.
// Call reset(valid) before processing a block. An empty block is complete.
template<class Mask>
class BlockQuoteTermination {
public:
    explicit BlockQuoteTermination(std::size_t quotes)
        : finished_(quotes, 1), remaining_(0), block_(Mask(false)) {}

    void reset(Mask valid) {
        const bool empty = none_of(valid);
        std::fill(finished_.begin(), finished_.end(), static_cast<unsigned char>(empty));
        remaining_ = empty ? 0 : finished_.size();
        block_ = BlockTermination<Mask>(valid);
    }

    bool finished(std::size_t quote) const { return finished_[quote] != 0; }
    bool all_finished() const { return remaining_ == 0; }

    void retire(std::size_t quote, Mask done) {
        if (!finished_[quote] && block_.finished(done)) {
            finished_[quote] = 1;
            --remaining_;
        }
    }

private:
    std::vector<unsigned char> finished_;
    std::size_t remaining_;
    BlockTermination<Mask> block_;
};

} // namespace simd_mc
