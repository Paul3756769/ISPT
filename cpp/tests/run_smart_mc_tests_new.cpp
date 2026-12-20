#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>

#include "sim/concepts.hpp"
#include "sim/ispt.hpp"
#include "sim/models/ljc_smart_mc_new.hpp"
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
    using Model = LJC_SmartMC<3, 4, 1>;
    static_assert(LocalReplicaModel<Model>);
    static_assert(MarkovChain<PT<Model, 4, 3>>);
    static_assert(MarkovChain<PINS<Model, 4, 2>>);
    static_assert(MarkovChain<PINS_DUAL<Model, 4, 2>>);
    check(true, "Concept static_asserts passed");
}

void test_strict_forces_and_hard_core() {
    constexpr std::size_t DIM = 3;
    constexpr std::size_t N = 5;
    const double box_size = 2.0;

    LJC_SmartMC<DIM, N, 1>::State::Parameters sp{box_size};
    auto st = LJC_SmartMC<DIM, N, 1>::State::init(sp, 5555ULL);
    st.positions[0][0] += 1.2;
    st.center = calculate_center<DIM, N>(st.positions);
    centralize_positions<DIM, N>(st.positions, st.center);

    std::array<std::array<double, DIM>, N> forces{};
    const double E = compute_ljc_forces_and_energy_strict<DIM, N>(
        st.positions, st.center, box_size, forces);
    check(std::isfinite(E), "Valid configuration produces finite energy");

    double max_net_f = 0.0;
    for (std::size_t d = 0; d < DIM; ++d) {
        double sum = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            sum += forces[i][d];
        }
        max_net_f = std::max(max_net_f, std::abs(sum));
    }
    check(max_net_f < 1e-10, "Net strict force is zero");

    const double eps = 1e-6;
    double max_err = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t d = 0; d < DIM; ++d) {
            auto p_plus = st.positions;
            auto p_minus = st.positions;
            p_plus[i][d] += eps;
            p_minus[i][d] -= eps;
            const double ep = total_energy<DIM, N>(p_plus, box_size, calculate_center<DIM, N>(p_plus));
            const double em = total_energy<DIM, N>(p_minus, box_size, calculate_center<DIM, N>(p_minus));
            const double f_fd = -(ep - em) / (2.0 * eps);
            max_err = std::max(max_err, std::abs(forces[i][d] - f_fd));
        }
    }
    std::cout << "[strict_forces] max_fd_err=" << max_err << ", max_net_f=" << max_net_f << '\n';
    check(max_err < 1e-6, "Strict forces match central finite differences");

    // Hard-core overlap check
    auto overlap_pos = st.positions;
    overlap_pos[1] = overlap_pos[0];
    overlap_pos[1][0] += 0.1; // r < 0.2 sigma
    const double E_ov = compute_ljc_forces_and_energy_strict<DIM, N>(
        overlap_pos, calculate_center<DIM, N>(overlap_pos), box_size, forces);
    check(std::isinf(E_ov) && E_ov > 0.0, "Hard-core overlap returns +inf");
}

void test_step_size_invariance_detailed_balance() {
    using Model = LJC_SmartMC<3, 4, 1>;
    const double beta = 10.0;
    const double ref_e = -5.6300;
    const std::array<double, 2> As{5e-5, 3e-4};

    for (std::size_t k = 0; k < As.size(); ++k) {
        Model::State::Parameters sp{2.0};
        Model::Ensemble::Parameters ep{beta, As[k]};
        auto st = Model::State::init(sp, 7000ULL + k);
        auto en = Model::Ensemble::init(ep, 7100ULL + k);
        for (int i = 0; i < 8000; ++i) {
            Model::update(st, en);
        }
        const std::size_t acc0 = en.accepted;
        const std::size_t t0 = en.time;
        double sum_e = 0.0;
        constexpr int n_prod = 40000;
        for (int i = 0; i < n_prod; ++i) {
            Model::update(st, en);
            sum_e += st.get_energy();
        }
        const double mean_e = sum_e / static_cast<double>(n_prod);
        const double acc_rate = static_cast<double>(en.accepted - acc0) / static_cast<double>(en.time - t0);
        std::cout << "[invariance] A=" << As[k] << " <E>=" << mean_e << " ref=" << ref_e
                  << " diff=" << (mean_e - ref_e) << " acc=" << acc_rate << '\n';
        check(std::abs(mean_e - ref_e) < 0.03, "Smart MC zero-bias energy matches ref for A=" + std::to_string(As[k]));
        check(acc_rate > 0.25 && acc_rate < 0.99, "Smart MC healthy acceptance rate for A=" + std::to_string(As[k]));
    }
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

    constexpr int n_burn = 8000;
    constexpr int n_prod = 40000;
    for (int i = 0; i < n_burn; ++i) {
        Algo::update(state, ens);
    }

    std::array<double, N_REPLICAS> sum_e{};
    for (int i = 0; i < n_prod; ++i) {
        Algo::update(state, ens);
        for (std::size_t s = 0; s < N_REPLICAS; ++s) {
            sum_e[s] += state[s].get_energy();
        }
    }

    const std::size_t rt = state.rtc.total_count();
    std::cout << "[lj4 " << label << "] round_trips=" << rt << '\n';
    for (std::size_t s = 0; s < N_REPLICAS; ++s) {
        const double mean_e = sum_e[s] / static_cast<double>(n_prod);
        const double diff = mean_e - ref_e[s];
        std::cout << std::fixed << std::setprecision(5)
                  << "  beta=" << betas[s] << " <E>=" << mean_e << " ref=" << ref_e[s]
                  << " diff=" << diff << '\n';
        check(std::abs(diff) < 0.025, label + " LJ4 energy close to ref at slot " + std::to_string(s));
    }
    check(rt > 0, label + " produces positive round trips on LJ4");
}

void test_lj4_replica_exchange() {
    using Model = LJC_SmartMC<3, 4, 1>;
    const std::array<double, 4> betas{20.0, 16.6666666667, 12.5, 10.0};
    const std::array<double, 4> ref_e{-5.8370, -5.8007, -5.7219, -5.6300};
    const std::array<double, 4> As{1.5e-4, 2.0e-4, 2.8e-4, 3.8e-4};

    GeneralizedEnsemble<Model, 4>::Parameters gep;
    for (std::size_t i = 0; i < 4; ++i) {
        gep.params[i] = {betas[i], As[i]};
    }

    {
        using Algo = PT<Model, 4, 3>;
        Algo::Ensemble::Parameters ep{gep, 0.5};
        run_lj4_algo_validation<Algo, 4>("PT", betas, ref_e, ep, 61001ULL);
    }
    {
        using Algo = PINS<Model, 4, 2>;
        Algo::Ensemble::Parameters ep{gep};
        run_lj4_algo_validation<Algo, 4>("PINS-F2", betas, ref_e, ep, 62001ULL);
    }
    {
        using Algo = PINS_DUAL<Model, 4, 2>;
        Algo::Ensemble::Parameters ep{gep};
        run_lj4_algo_validation<Algo, 4>("PINS-D2", betas, ref_e, ep, 63001ULL);
    }
}

} // namespace

int main() {
    test_concept_and_instantiation();
    test_strict_forces_and_hard_core();
    test_step_size_invariance_detailed_balance();
    test_lj4_replica_exchange();

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
