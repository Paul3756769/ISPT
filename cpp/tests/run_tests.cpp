#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

#include "io/data_reader.hpp"
#include "io/file_writer.hpp"
#include "io/json_tools.hpp"
#include "sim/ispt.hpp"
#include "sim/models/ljc_metropolis.hpp"
#include "sim/models/potts.hpp"
#include "sim/permutation.hpp"
#include "sim/potentials.hpp"
#include "sim/pt.hpp"
#include "sim/replica_exchange.hpp"
#include "sim/simulation.hpp"
#include "sim/vector_ops.hpp"

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << '\n';
    }
}

void check_near(double a, double b, double tol, const std::string& msg) {
    if (std::abs(a - b) <= tol) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << " (got " << a << ", expected " << b << ", tol " << tol
                  << ")\n";
    }
}

void test_vector_and_potentials() {
    std::array<double, 3> a = {1.0, 2.0, 3.0};
    std::array<double, 3> b = {4.0, 5.0, 6.0};
    check_near(distance_squared(a, b), 27.0, 1e-12, "distance_squared");
    check_near(lennard_jones_potential(1.0), 0.0, 1e-12, "LJ at r^2=1");
    check_near(lennard_jones_potential(2.0), -0.4375, 1e-12, "LJ at r^2=2");
    check(std::isinf(lennard_jones_potential(0.01)), "LJ hard-core returns +inf");
    check_near(box_potential(0.0, 2.5), 0.0, 1e-12, "box potential at 0");
    check_near(box_potential(6.25, 2.5), 1.0, 1e-12, "box potential at r=R");
}

template <std::size_t K>
void verify_perm_table() {
    std::array<std::uint8_t, K> ref{};
    std::iota(ref.begin(), ref.end(), static_cast<std::uint8_t>(0));
    const auto& table = PERM_TABLE<K>;
    for (std::size_t p = 0; p < factorial(K); ++p) {
        check(table[p] == ref, "PERM_TABLE matches std::next_permutation for K=" + std::to_string(K));
        std::next_permutation(ref.begin(), ref.end());
    }
}

void test_permutations() {
    static_assert(factorial(5) == 120);
    verify_perm_table<2>();
    verify_perm_table<3>();
    verify_perm_table<4>();
    verify_perm_table<5>();

    auto p = Permutation<4>::init(0);
    check(p.verify_bijection(), "identity bijection");
    p.swap(1, 3);
    check(p[1] == 3 && p[3] == 1 && p.verify_bijection(), "swap bijection");
}

void test_ljc_metropolis() {
    // Center update test
    std::array<std::array<double, 2>, 3> c = {{{1, -1}, {2, 3}, {6, -5}}};
    auto center = calculate_center(c);
    check_near(center[0], 3.0, 1e-12, "center x");
    check_near(center[1], -1.0, 1e-12, "center y");
    std::array<double, 2> old_p = c[2];
    std::array<double, 2> new_p = {3, -2};
    c[2] = new_p;
    update_center(center, new_p, old_p, 3);
    check_near(center[0], 2.0, 1e-12, "updated center x");
    check_near(center[1], 0.0, 1e-12, "updated center y");

    // Incremental dE matches full energy recomputation
    using Model = LJC_Metropolis<3, 13, 1>;
    Model::State::Parameters sp{2.5};
    auto state = Model::State::init(sp, 123);
    Model::Ensemble::Parameters ep{5.0, 0.08};
    auto ens = Model::Ensemble::init(ep, 456);
    for (int i = 0; i < 500; ++i) {
        Model::update(state, ens);
    }
    const double E_exact = total_energy<3, 13>(state.positions, state.p.box_size, state.center);
    check_near(state.E, E_exact, 1e-10, "LJC incremental energy matches exact");
    check(state.max_energy_drift < 1e-10, "LJC energy drift < 1e-10");

    // Verify per-replica step_size is NOT locked to a static distribution
    std::mt19937_64 rng1(7), rng2(7);
    const auto s_small = random_step<3>(0.01, rng1);
    const auto s_large = random_step<3>(1.00, rng2);
    check(std::abs(s_large[0]) > 10.0 * std::abs(s_small[0]), "random_step respects distinct step_size");
}

void test_potts() {
    // Non-square dim vs L test (catches legacy <DIM, L> swap bug!)
    constexpr std::size_t L = 6;
    constexpr std::size_t DIM = 2;
    constexpr std::size_t Q = 5;
    std::mt19937_64 rng(99);
    auto spins = initialize_spins<L, DIM>(Q, rng);
    const double J = 1.0;
    const double E0 = potts_total_energy<Q, L, DIM>(spins, J);
    for (std::size_t site = 0; site < int_pow(L, DIM); ++site) {
        const auto dEs = potts_calculate_dEs<Q, L, DIM>(spins, site, J);
        const std::uint8_t old_q = spins[site];
        for (std::size_t q = 0; q < Q; ++q) {
            spins[site] = static_cast<std::uint8_t>(q);
            const double Eq = potts_total_energy<Q, L, DIM>(spins, J);
            check_near(Eq - E0, dEs[q], 1e-12, "Potts dE matches total energy diff");
        }
        spins[site] = old_q;
    }

    // Aligned spins order parameter == 1.0
    std::array<std::size_t, Q> counts{};
    counts[2] = int_pow(L, DIM);
    check_near(potts_order_parameter<Q, L, DIM>(counts), 1.0, 1e-12, "Potts aligned order param == 1");

    // Heat-bath numerical stability at very large beta
    std::array<double, Q> big_dE = {0.0, 4.0, 2.0, -4.0, 1.0};
    const std::uint8_t chosen = heat_bath_criterion<Q>(big_dE, 500.0, rng);
    check(chosen == 3, "Potts log-sum-exp heat-bath selects lowest energy at beta=500");

    // Potts + PT & Potts + PINS_DUAL model-agnostic smoke test
    using PottsModel = Potts<Q, L, DIM, 36>;
    using PottsPT = PT<PottsModel, 4, 3>;
    using PottsPINSD = PINS_DUAL<PottsModel, 4, 2>;
    typename PottsPT::State::Parameters sp;
    typename GeneralizedEnsemble<PottsModel, 4>::Parameters gep;
    const std::array<double, 4> betas = {2.0, 1.2, 0.9, 0.5};
    for (std::size_t i = 0; i < 4; ++i) {
        sp.params[i] = {1.0};
        gep.params[i] = {betas[i]};
    }
    typename PottsPT::Ensemble::Parameters ep_pt{gep, 0.5};
    const std::string f_pt = "/tmp/test_potts_pt.dat";
    const auto st_pt = simulation<PottsPT>(sp, ep_pt, f_pt, 1, 200, 42, true);
    check(st_pt.n_measurements == 200 && st_pt.max_energy_drift < 1e-12, "Potts + PT smoke");
    std::remove(f_pt.c_str());

    typename PottsPINSD::Ensemble::Parameters ep_pd{gep};
    const std::string f_pd = "/tmp/test_potts_pinsd.dat";
    const auto st_pd = simulation<PottsPINSD>(sp, ep_pd, f_pd, 1, 200, 43, true);
    check(st_pd.n_measurements == 200 && st_pd.max_energy_drift < 1e-12, "Potts + PINS_DUAL smoke");
    std::remove(f_pd.c_str());
}

void test_pins_dual_ergodicity_and_pt_init() {
    // Swap_Rates zero initialization
    auto sr = Swap_Rates<4>::init();
    check(sr.total_acc_count == 0 && sr.total_trial_count == 0, "Swap_Rates zero-initialized");

    // Critical regression test: PINS_DUAL with N=4, BIG_SIZE=2 (N % BIG_SIZE == 0) MUST mix across boundary!
    using Model = LJC_Metropolis<3, 4, 4>;
    using Algo = PINS_DUAL<Model, 4, 2>;
    typename Algo::State::Parameters sp;
    typename GeneralizedEnsemble<Model, 4>::Parameters gep;
    const std::array<double, 4> betas = {2.0, 1.5, 1.0, 0.5};
    for (std::size_t i = 0; i < 4; ++i) {
        sp.params[i] = {2.5};
        gep.params[i] = {betas[i], 0.2};
    }
    typename Algo::Ensemble::Parameters ep{gep};
    auto state = Algo::State::init(sp, 100);
    auto ens = Algo::Ensemble::init(ep, 200);
    bool visited_slot_3 = false;
    bool visited_slot_0 = false;
    for (int i = 0; i < 1000; ++i) {
        Algo::update(state, ens);
        check(state.permutation.verify_bijection(), "PINS_DUAL bijection invariant");
        if (state.permutation[3] == 0) visited_slot_3 = true;
        if (state.permutation[0] == 0) visited_slot_0 = true;
    }
    check(visited_slot_0 && visited_slot_3, "PINS_DUAL N=4, BIG_SIZE=2 mixes ergodically across boundaries");

    // Also test log-sum-exp stability under extreme energies (E ~ -500, beta ~ 20)
    std::array<double, 4> extreme_lw = {-10000.0, -9999.0, -10001.0, -9998.5};
    auto weights = log_weights_to_weights(extreme_lw);
    double wsum = 0.0;
    for (double w : weights) {
        check(std::isfinite(w) && w >= 0.0, "log-sum-exp weight finite & non-negative");
        wsum += w;
    }
    check(wsum >= 1.0 && wsum <= 4.0, "log-sum-exp shifted weights bounded in [1, N]");
}

void test_io_helpers() {
    json j;
    j["step_size"] = 0.05;
    auto arr_scalar = get_scalar_or_array<double, 3>(j, "step_size", "step_sizes");
    check_near(arr_scalar[0], 0.05, 1e-12, "scalar broadcast [0]");
    check_near(arr_scalar[2], 0.05, 1e-12, "scalar broadcast [2]");
    j["step_sizes"] = {0.01, 0.05, 0.1};
    auto arr_vec = get_scalar_or_array<double, 3>(j, "step_size", "step_sizes");
    check_near(arr_vec[0], 0.01, 1e-12, "array override [0]");
    check_near(arr_vec[2], 0.1, 1e-12, "array override [2]");

    const std::string tmp = "/tmp/test_fw.dat";
    {
        FileWriter<64> fw(tmp);
        check(fw.write_line("E;R"), "FileWriter write header");
        check(fw.write_line("1.5;2.0"), "FileWriter write row 1");
        check(fw.write_line("2.5;3.0"), "FileWriter write row 2");
    }
    check_near(calculateColumnAverage(tmp, ';', '#', "E", 0), 2.0, 1e-12, "data_reader average");
    std::remove(tmp.c_str());
}

} // namespace

int main() {
    test_vector_and_potentials();
    test_permutations();
    test_ljc_metropolis();
    test_potts();
    test_pins_dual_ergodicity_and_pt_init();
    test_io_helpers();

    std::cout << "C++ unit tests: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
