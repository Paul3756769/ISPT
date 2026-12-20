#include <iostream>
#include <stdexcept>
#include <string>

#include "sim/experiments/ljc_experiments.hpp"
#include "sim/experiments/potts_experiments.hpp"

// Compile-time configuration injected by scripts/run_experiment.py (prefixed to avoid colliding with template parameter names).
#ifndef MC_CFG_DIM
#define MC_CFG_DIM 3
#endif
#ifndef MC_CFG_N_REPLICAS
#define MC_CFG_N_REPLICAS 4
#endif
#ifndef MC_CFG_BLOCK_SIZE
#define MC_CFG_BLOCK_SIZE 2
#endif
#ifndef MC_CFG_MOVES_PER_UPDATE
#define MC_CFG_MOVES_PER_UPDATE 1
#endif
#ifndef MC_CFG_C_SIZE
#define MC_CFG_C_SIZE 13
#endif
#ifndef MC_CFG_L_SIZE
#define MC_CFG_L_SIZE 16
#endif
#ifndef MC_CFG_Q_STATES
#define MC_CFG_Q_STATES 10
#endif
#ifndef MC_CFG_ALGO_NAME
#define MC_CFG_ALGO_NAME "pt"
#endif

int main(int argc, char** argv) {
    try {
        const std::string algo = MC_CFG_ALGO_NAME;
#if defined(MC_MODEL_POTTS)
#if defined(MC_EXP_RELAXATION)
        potts_experiments::dispatch_relaxation<
            MC_CFG_Q_STATES, MC_CFG_L_SIZE, MC_CFG_DIM,
            MC_CFG_N_REPLICAS, MC_CFG_BLOCK_SIZE, MC_CFG_MOVES_PER_UPDATE>(
            argc, argv, algo);
#else
        potts_experiments::dispatch_equilibrium<
            MC_CFG_Q_STATES, MC_CFG_L_SIZE, MC_CFG_DIM,
            MC_CFG_N_REPLICAS, MC_CFG_BLOCK_SIZE, MC_CFG_MOVES_PER_UPDATE>(
            argc, argv, algo);
#endif
#else
#if defined(MC_EXP_RELAXATION)
        ljc_experiments::dispatch_relaxation<
            MC_CFG_DIM, MC_CFG_C_SIZE, MC_CFG_N_REPLICAS,
            MC_CFG_BLOCK_SIZE, MC_CFG_MOVES_PER_UPDATE>(
            argc, argv, algo);
#else
        ljc_experiments::dispatch_equilibrium<
            MC_CFG_DIM, MC_CFG_C_SIZE, MC_CFG_N_REPLICAS,
            MC_CFG_BLOCK_SIZE, MC_CFG_MOVES_PER_UPDATE>(
            argc, argv, algo);
#endif
#endif
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
