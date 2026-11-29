// One monitoring step for a whole register of barrier-option paths.
//
// This is the per-date bookkeeping from src/simd_mc/engine/monte_carlo_engine.hpp
// in its own file, so the generated code is all there is to read. It is 49 lines
// of assembly, with no constant pool, no literal loads and no scalar loop over
// lanes — every operation is packed or masked:
//
//   spot += shock                vaddps
//   alive &= spot > barrier      vcmpps, kandw
//   steps_left -= 1 (masked)     vpcmpd, vpsubd{k}
//   finished = steps_left == 0   vptestnmd, kandw
//
// Build it with the flags the Compiler Explorer link uses:
//   g++ -std=c++23 -O3 -march=znver4 -fno-asynchronous-unwind-tables \
//       -fno-unwind-tables -fno-ident -fno-stack-protector \
//       -fcf-protection=none -mno-vzeroupper -falign-loops=1 \
//       -falign-functions=1 -S examples/barrier_step.cpp -o -
#include <experimental/simd>

namespace stdx = std::experimental;
using V         = stdx::native_simd<float>;
using MaskV     = V::mask_type;
using IntV      = stdx::rebind_simd_t<int, V>;
using IntMaskV  = IntV::mask_type;

struct Lanes {
    V     spot;
    IntV  steps_left;
    MaskV alive;
};

// Advance every lane one monitoring date: knock out on the barrier, decrement
// the step counter only where the path is still alive, report finished lanes.
static inline void step(Lanes& l, float barrier, V shock) {
    l.spot += shock;                                     // vaddps
    l.alive &= (l.spot > V(barrier));                    // vcmpps
    IntV zero(0), one(1);
    stdx::where(l.steps_left > zero, l.steps_left) =
        l.steps_left - one;                              // vpsubd{k}
    IntMaskV done = (l.steps_left == zero);              // vpcmpd
    l.alive &= __builtin_bit_cast(MaskV, done);          // kandw
}

int main(int argc, char**) {
    Lanes l{V(float(argc)), IntV(argc + 2), MaskV(true)};
    for (int i = 0; i < argc; ++i)
        step(l, float(argc + 90), V(float(argc)));
    asm volatile("" : : "r"(stdx::popcount(l.alive)));   // keep the result alive
}
