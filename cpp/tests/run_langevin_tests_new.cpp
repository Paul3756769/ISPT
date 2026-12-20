#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>

#include "sim/concepts.hpp"
#include "sim/ispt.hpp"
#include "sim/models/ljc_langevin_new.hpp"
#include "sim/pt.hpp"
#include "sim/replica_exchange.hpp"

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

void test_concept_and_instantiation() {
    using Model = LJC_Langevin<3, 4, 10>;
    static_assert(LocalReplicaModel<Model>);
    static_assert(MarkovChain<PT<Model, 4, 3>>);
    static_assert(MarkovChain<PINS<Model, 4, 2>>);
    static_assert(MarkovChain<PINS_DUAL<Model, 4, 2>>);
    check(true, "Concept static_asserts passed");
}

void test_forces_finite_difference_and_net_zero() {
    constexpr std::size_t DIM = 3;
    constexpr std::size_t N = 5;
    const double box_size = 2.0;

    LJC_Langevin<DIM, N, 1>::State::Parameters sp{box_size};
    auto st = LJC_Langevin<DIM, N, 1>::State::init(sp, 12345ULL);

    // Move one atom near the soft confining wall to exercise box forces too.
    st.positions[0][0] += 1.25;
    st.center = calculate_center<DIM, N>(st.positions);
    centralize_positions<DIM, N>(st.positions, st.center);

    std::array<std::array<double, DIM>, N> forces{};
    (void)compute_ljc_forces_and_energy<DIM, N>(st.positions, st.center, box_size, forces);

    // Check sum_i F_i == 0 identically (COM momentum conservation)
    double max_net_f = 0.0;
    for (std::size_t d = 0; d < DIM; ++d) {
        double sum = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            sum += forces[i][d];
        }
        max_net_f = std::max(max_net_f, std::abs(sum));
    }
    check(max_net_f < 1e-10, "Net force is zero: " + std::to_string(max_net_f));

    // Check central finite differences against analytical forces
    const double eps = 1e-6;
    double max_err = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t d = 0; d < DIM; ++d) {
            auto p_plus = st.positions;
            auto p_minus = st.positions;
            p_plus[i][d] += eps;
            p_minus[i][d] -= eps;
            const auto c_plus = calculate_center<DIM, N>(p_plus);
            const auto c_minus = calculate_center<DIM, N>(p_minus);
            const double e_plus = total_energy<DIM, N>(p_plus, box_size, c_plus);
            const double e_minus = total_energy<DIM, N>(p_minus, box_size, c_minus);
            const double f_fd = -(e_plus - e_minus) / (2.0 * eps);
            max_err = std::max(max_err, std::abs(forces[i][d] - f_fd));
        }
    }
    std::cout << "[forces] max_fd_err=" << max_err << ", max_net_f=" << max_net_f << '\n';
    check(max_err < 1e-6, "Analytical forces match central finite differences");
}

void test_nve_energy_conservation() {
    using Model = LJC_Langevin<3, 4, 1>;
    Model::State::Parameters sp{2.0};
    Model::Ensemble::Parameters ep{10.0, 0.001, /*gamma=*/0.0, false};
    auto st = Model::State::init(sp, 777ULL);
    auto en = Model::Ensemble::init(ep, 778ULL);

    Model::sync_temperature(st, en);
    const double H0 = st.E + st.K;
    double max_drift = 0.0;
    for (int i = 0; i < 5000; ++i) {
        Model::step(st, en);
        const double H = st.E + st.K;
        max_drift = std::max(max_drift, std::abs(H - H0));
    }
    std::cout << "[nve] H0=" << H0 << ", max_abs_drift=" << max_drift << '\n';
    check(std::isfinite(max_drift) && max_drift < 1e-2, "NVE Velocity Verlet total energy conserved");
}

void test_nvt_equipartition() {
    using Model = LJC_Langevin<3, 4, 1>;
    const double beta = 10.0;
    const double target_T = 1.0 / beta;
    Model::State::Parameters sp{2.0};
    Model::Ensemble::Parameters ep{beta, 0.0025, /*gamma=*/2.0, false};
    auto st = Model::State::init(sp, 901ULL);
    auto en = Model::Ensemble::init(ep, 902ULL);

    Model::sync_temperature(st, en);
    const int n_burn = 5000;
    const int n_prod = 40000;
    for (int i = 0; i < n_burn; ++i) {
        Model::step(st, en);
    }
    double sum_T = 0.0;
    for (int i = 0; i < n_prod; ++i) {
        Model::step(st, en);
        sum_T += (2.0 * st.K) / static_cast<double>(Model::N_DOF);
    }
    const double mean_T = sum_T / static_cast<double>(n_prod);
    const double rel_err = std::abs(mean_T - target_T) / target_T;
    std::cout << "[nvt] mean_T_kin=" << mean_T << ", target=" << target_T << ", rel_err=" << rel_err << '\n';
    check(rel_err < 0.08, "NVT equipartition kinetic temperature matches 1/beta");
}

template <typename Algo, std::size_t N_REPLICAS>
void run_lj4_algo_validation(
    const std::string& label,
    const std::array<double, N_REPLICAS>& betas,
    const std::array<double, N_REPLICAS>& ref_e,
    typename Algo::Ensemble::Parameters& ep,
    std::uint64_t seed) {
    typename Algo::State::Parameters sp;
    for (std::size_t i = 0; i < N_REPLICAS; ++i) {
        sp.params[i] = {2.0};
    }
    auto state = Algo::State::init(sp, seed);
    auto ens = Algo::Ensemble::init(ep, seed + 1ULL);

    constexpr int n_burn = 6000;
    constexpr int n_prod = 18000;
    for (int i = 0; i < n_burn; ++i) {
        Algo::update(state, ens);
    }

    std::array<double, N_REPLICAS> sum_e{};
    std::array<double, N_REPLICAS> sum_tkin{};
    for (int i = 0; i < n_prod; ++i) {
        Algo::update(state, ens);
        for (std::size_t s = 0; s < N_REPLICAS; ++s) {
            sum_e[s] += state[s].get_energy();
            double K_eff = state[s].K;
            if (state[s].last_beta > 0.0 && state[s].last_beta != betas[s]) {
                K_eff *= (state[s].last_beta / betas[s]);
            }
            const double tkin = (2.0 * K_eff) / static_cast<double>(LJC_Langevin<3, 4, 10>::N_DOF);
            sum_tkin[s] += tkin;
        }
    }

    const std::size_t rt = state.rtc.total_count();
    std::cout << "[lj4 " << label << "] round_trips=" << rt << '\n';
    for (std::size_t s = 0; s < N_REPLICAS; ++s) {
        const double mean_e = sum_e[s] / static_cast<double>(n_prod);
        const double mean_t = sum_tkin[s] / static_cast<double>(n_prod);
        const double diff = mean_e - ref_e[s];
        std::cout << std::fixed << std::setprecision(5)
                  << "  beta=" << betas[s] << " <E>=" << mean_e << " ref=" << ref_e[s]
                  << " diff=" << diff << " <T_kin>=" << mean_t << " (1/b=" << (1.0 / betas[s]) << ")\n";
        check(std::abs(diff) < 0.03, label + " LJ4 energy close to ref at slot " + std::to_string(s));
        check(std::isfinite(mean_t) && std::abs(mean_t - 1.0 / betas[s]) / (1.0 / betas[s]) < 0.12,
              label + " kinetic temperature consistent at slot " + std::to_string(s));
    }
    check(rt > 0, label + " produces positive round trips on LJ4");
}

void test_lj4_replica_exchange() {
    using Model = LJC_Langevin<3, 4, 10>;
    const std::array<double, 4> betas{20.0, 16.6666666667, 12.5, 10.0};
    const std::array<double, 4> ref_e{-5.8370, -5.8007, -5.7219, -5.6300};
    GeneralizedEnsemble<Model, 4>::Parameters gep;
    for (std::size_t i = 0; i < 4; ++i) {
        gep.params[i] = {betas[i], 0.0025, 2.0, false};
    }

    {
        using Algo = PT<Model, 4, 3>;
        Algo::Ensemble::Parameters ep{gep, 0.5};
        run_lj4_algo_validation<Algo, 4>("PT", betas, ref_e, ep, 42001ULL);
    }
    {
        using Algo = PINS<Model, 4, 2>;
        Algo::Ensemble::Parameters ep{gep};
        run_lj4_algo_validation<Algo, 4>("PINS-F2", betas, ref_e, ep, 43001ULL);
    }
    {
        using Algo = PINS_DUAL<Model, 4, 2>;
        Algo::Ensemble::Parameters ep{gep};
        run_lj4_algo_validation<Algo, 4>("PINS-D2", betas, ref_e, ep, 44001ULL);
    }
}

} // namespace

int main() {
    test_concept_and_instantiation();
    test_forces_finite_difference_and_net_zero();
    test_nve_energy_conservation();
    test_nvt_equipartition();
    test_lj4_replica_exchange();

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
