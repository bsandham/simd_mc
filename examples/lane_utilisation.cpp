// Lane utilisation of a barrier-option Monte Carlo, with and without stream
// compaction. Each step is one monitoring date; paths that touch the barrier
// die. Without compaction a dead path keeps its SIMD lane and the register
// fills with corpses. Compacting survivors to the left and refilling the
// vacancy with fresh paths keeps the register busy.
//
// The mechanism from https://github.com/bsandham/simd_mc, stripped of the RNG
// and the Brownian bridge so that lane accounting is all that is left.
#include <experimental/simd>
#include <cstdio>

namespace stdx = std::experimental;
using V = stdx::native_simd<float>;
using M = stdx::native_simd_mask<float>;

// Returns the share of lane-steps that did useful work.
float run(bool compact, int steps, float barrier) {
    constexpr int W = V::size();                  // 8 on AVX2, 16 on AVX-512

    V    spot([](int i) { return 100.0f + 0.5f * i; });  // stands in for GBM paths
    M    alive(true);
    long live_lane_steps = 0, issued_lane_steps = 0;
    float fresh_spot = 100.0f;

    for (int step = 0; step < steps; ++step) {
        issued_lane_steps += W;
        live_lane_steps += stdx::popcount(alive);  // one vpcmpd + popcount

        spot  = spot - V(0.12f + 0.01f * step);   // stands in for a GBM step
        alive = alive && (spot > V(barrier));     // barrier check: one vcmpps

        if (!compact) continue;

        // Compaction + refill. The real thing uses VCOMPRESSPS on AVX-512 and a
        // table-driven permutation on AVX2; the scalar walk below is the same
        // permutation written out, so the lane accounting stays visible.
        float keep[W];
        int   n = 0;
        for (int i = 0; i < W; ++i)
            if (alive[i]) keep[n++] = spot[i];
        for (int i = n; i < W; ++i)
            keep[i] = fresh_spot += 1.0f;         // new paths, start alive
        for (int i = 0; i < W; ++i)
            spot[i] = keep[i];
        alive = M(true);
    }
    return static_cast<float>(live_lane_steps) / issued_lane_steps;
}

int main() {
    std::printf("%zu-wide register, 252 monitoring dates, barrier 5%% below spot\n",
                V::size());
    std::printf("  without compaction: %.1f%%\n", 100.0f * run(false, 252, 95.0f));
    std::printf("  with compaction:    %.1f%%\n", 100.0f * run(true, 252, 95.0f));
}
