#include <iostream>
#include <stdexcept>
#include <string>

#include "sim/experiments/ljc_langevin_experiments_new.hpp"

// Compile-time configuration injected by scripts/run_langevin_new.py.
#ifndef MC_CFG_DIM
#define MC_CFG_DIM 3
#endif
#ifndef MC_CFG_C_SIZE
#define MC_CFG_C_SIZE 38
#endif
#ifndef MC_CFG_N_REPLICAS
#define MC_CFG_N_REPLICAS 42
#endif
#ifndef MC_CFG_BLOCK_SIZE
#define MC_CFG_BLOCK_SIZE 4
#endif
#ifndef MC_CFG_STEPS_PER_UPDATE
#define MC_CFG_STEPS_PER_UPDATE 10
#endif
#ifndef MC_CFG_ALGO_NAME
#define MC_CFG_ALGO_NAME "pt"
#endif

int main(int argc, char** argv) {
    try {
        const std::string algo = MC_CFG_ALGO_NAME;
#if defined(MC_EXP_RELAXATION)
        ljc_langevin_experiments::dispatch_relaxation<
            MC_CFG_DIM, MC_CFG_C_SIZE, MC_CFG_N_REPLICAS,
            MC_CFG_BLOCK_SIZE, MC_CFG_STEPS_PER_UPDATE>(
            argc, argv, algo);
#else
        ljc_langevin_experiments::dispatch_equilibrium<
            MC_CFG_DIM, MC_CFG_C_SIZE, MC_CFG_N_REPLICAS,
            MC_CFG_BLOCK_SIZE, MC_CFG_STEPS_PER_UPDATE>(
            argc, argv, algo);
#endif
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
