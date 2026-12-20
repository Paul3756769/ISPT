#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include "io/data_reader.hpp"
#include "sim/experiments/ljc_experiments.hpp"

struct RefData {
    double beta;
    double energy;
    double tolerance;
};

int main() {
    constexpr std::size_t N_TEMPS = 4;
    const std::array<RefData, N_TEMPS> ref = {{
        {20.00, -5.8370, 0.006}, // kBT = 0.05
        {16.67, -5.8007, 0.006}, // kBT = 0.06
        {12.50, -5.7219, 0.010}, // kBT = 0.08
        {10.00, -5.6300, 0.020}, // kBT = 0.10
    }};
    const std::array<double, N_TEMPS> betas = {20.00, 16.67, 12.50, 10.00};
    const std::array<double, N_TEMPS> step_sizes = {0.03, 0.04, 0.05, 0.07}; // per-replica step sizes!
    const double box_size = 2.5;
    const int n_measurements = 80000;
    const int burnin = 20000;
    const int sweep_len = 4;
    const std::string fname = "/tmp/lj4_val.dat";

    int failures = 0;
    auto check_file = [&](const std::string& label) {
        std::cout << "\n[" << label << "]\n";
        for (std::size_t i = 0; i < N_TEMPS; ++i) {
            const double E = calculateColumnAverage(fname, ';', '#', "E_" + std::to_string(i), burnin);
            const double diff = std::abs(E - ref[i].energy);
            const bool ok = diff <= ref[i].tolerance;
            std::cout << "  beta=" << ref[i].beta << "  E=" << E << "  ref=" << ref[i].energy
                      << "  |diff|=" << diff << "  tol=" << ref[i].tolerance
                      << (ok ? "  [OK]\n" : "  [FAIL]\n");
            if (!ok) {
                ++failures;
            }
        }
        std::remove(fname.c_str());
    };

    ljc_experiments::run_pt_equilibrium<3, 4, N_TEMPS, 1>(
        fname, betas, step_sizes, box_size, 0.1, n_measurements, sweep_len, 42, true);
    check_file("LJ4 PT (per-replica step_size)");

    ljc_experiments::run_pins_equilibrium<3, 4, N_TEMPS, 2, 1>(
        fname, betas, step_sizes, box_size, n_measurements, sweep_len, 42, true);
    check_file("LJ4 PINS-F (block=2)");

    ljc_experiments::run_pins_dual_equilibrium<3, 4, N_TEMPS, 2, 1>(
        fname, betas, step_sizes, box_size, n_measurements, sweep_len, 42, true);
    check_file("LJ4 PINS-D (block=2, ergodic shifted)");

    ljc_experiments::run_pins_dual_equilibrium<3, 4, N_TEMPS, 3, 1>(
        fname, betas, step_sizes, box_size, n_measurements, sweep_len, 42, true);
    check_file("LJ4 PINS-D (block=3)");

    return failures == 0 ? 0 : 1;
}
