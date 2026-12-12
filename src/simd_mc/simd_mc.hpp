#pragma once
/// simd_mc/simd_mc.hpp

// core
#include "core/simd_compat.hpp"
#include "core/block_termination.hpp"
#include "core/lane_register.hpp"
#include "core/sim_config.hpp"

// concepts
#include "concepts/all.hpp"

// models
#include "models/gbm.hpp"

// barriers
#include "barriers/single_barrier.hpp"
#include "barriers/double_knock_out.hpp"
#include "barriers/none.hpp"

// payoffs
#include "payoffs/european.hpp"

// refill policies
#include "refill/policies.hpp"

// compaction strategies
#include "compaction/strategies.hpp"

// RNG
#include "rng/sobol.hpp"

// engine
#include "engine/monte_carlo_engine.hpp"

// American option lattice
#include "lattice/american.hpp"

// closed forms
#include "analytic/black_scholes.hpp"
#include "analytic/barrier.hpp"

// convenience API
#include "api/builder.hpp"
#include "api/batch.hpp"
#include "api/knock_in.hpp"

// structured products
#include "structured/products.hpp"
#include "structured/engine.hpp"
#include "structured/engine_simd.hpp"
#include "structured/risk.hpp"

#include <simd_mc/structured/lifecycle.hpp>
