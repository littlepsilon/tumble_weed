#include "optimizer_pipeline.hpp"
#include "anchor_synth.hpp"
#include "deep_horner_peel.hpp"
#include "graver_hub_gauge.hpp"
#include "optimizer_io.hpp"
#include "register_peak_compactor.hpp"
#include "oracle_rewriter.hpp"

#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace tumbleweed;

int main(int argc, char** argv) {
    std::string puz_path, warm_path, out_path = "compacted_solutions.csv";
    bool run_mitm = false;
    int threads = 2;
    double mitm_budget = 0.25;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puz_path = argv[++i];
        else if (a == "--warm" && i + 1 < argc) warm_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--mitm") run_mitm = true;
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--mitm-budget" && i + 1 < argc) mitm_budget = std::stod(argv[++i]);
    }

    auto puzzles = parse_puzzles_formatted(puz_path);
    auto warm_map = load_warm_start_csv(warm_path);
    int N = (int)puzzles.size();

    std::vector<PackableCandidate> results(N);
    std::vector<int> init_ops_v(N, 0), init_peak_v(N, 0);
    std::vector<GraverStats> gstats_v(N);
    std::atomic<int> imp_puz{0}, peak_imp{0}, dag_imp{0};

    auto t_all = std::chrono::steady_clock::now();
    omp_set_num_threads(threads);

    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < N; ++i) {
        const auto& puz = puzzles[i];
        auto it = warm_map.find(puz.id);
        if (it == warm_map.end()) continue;

        std::mt19937_64 rng(42ULL ^ std::hash<std::string>{}(puz.id));
        auto v0 = validate_program(puz, it->second);
        PackableCandidate best;
        best.prog = it->second;
        best.dag = program_to_val_insts(puz, it->second);
        best.ops = v0.ops;
        best.peak_live = v0.peak_live;
        best.valid = v0.ok;
        init_ops_v[i] = best.ops;
        init_peak_v[i] = best.peak_live;

        // Pass 1: Graver-Basis Algebraic Ring & Covariant Hub Gauge (G1..G5)
        auto cur = run_graver_hub_gauge(puz, best.dag, gstats_v[i], 10, 0.35);

        // Pass 2: Two-Pointer K1xK1 MITM Cone Rewrite + Graver cleanup
        if (run_mitm) {
            cur = run_deep_horner_cone_rewrite(puz, cur, 4, mitm_budget, false, 300);
            cur = run_graver_hub_gauge(puz, cur, gstats_v[i], 6, 0.2);
        }

        if ((int)cur.size() < best.ops) {
            dag_imp++;
            // Try Peak-35 packer first, then fallback to full 48-reg packer so no DAG win is lost!
            auto pk = compact_serial_register_chain(puz, cur, rng, 20, 4000);
            if (!pk.has_value() || !pk->valid || pk->ops >= best.ops) {
                pk = pack_to_48_registers(puz, cur, rng, 6000, true);
            }
            if (pk.has_value() && pk->valid && pk->ops < best.ops) {
                #pragma omp critical
                {
                    std::cout << "  [IMPROVED " << puz.id << "] " << best.ops << " -> " << pk->ops
                              << " (gain=" << (best.ops - pk->ops) << ", peak=" << best.peak_live
                              << "->" << pk->peak_live << ")\n" << std::flush;
                }
                best = std::move(*pk);
                imp_puz++;
            }
        } else {
            auto pk = compact_serial_register_chain(puz, best.dag, rng, 6, 1500);
            if (pk.has_value() && pk->valid && pk->ops == best.ops && pk->peak_live < best.peak_live) {
                best = std::move(*pk);
                peak_imp++;
            }
        }
        results[i] = std::move(best);
    }

    std::ofstream ofs(out_path);
    ofs << "id,program\n";
    long long init_tot = 0, final_tot = 0, init_peak_sum = 0, final_peak_sum = 0;
    GraverStats gtot;
    for (int i = 0; i < N; ++i) {
        init_tot += init_ops_v[i];
        init_peak_sum += init_peak_v[i];
        final_tot += results[i].ops;
        final_peak_sum += results[i].peak_live;
        gtot.g1_dist += gstats_v[i].g1_dist;
        gtot.g2_assoc += gstats_v[i].g2_assoc;
        gtot.g3_pivot += gstats_v[i].g3_pivot;
        gtot.g4_add_gauge += gstats_v[i].g4_add_gauge;
        gtot.g5_mul_gauge += gstats_v[i].g5_mul_gauge;
        gtot.total_ops_saved += gstats_v[i].total_ops_saved;
        ofs << puzzles[i].id << "," << csv_escape(program_to_json(results[i].prog)) << "\n";
    }

    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    std::cout << "Done [W9-B-1000] in " << wall << "s | ops: " << init_tot << " -> " << final_tot
              << " (saved=" << (init_tot - final_tot) << ", improved_puzzles=" << imp_puz.load()
              << "/1000, raw_dag_imp=" << dag_imp.load() << ")\n"
              << "  Graver hits: G1=" << gtot.g1_dist << " G2=" << gtot.g2_assoc
              << " G3=" << gtot.g3_pivot << " G4=" << gtot.g4_add_gauge
              << " G5=" << gtot.g5_mul_gauge << " (raw_graver_saved=" << gtot.total_ops_saved << ")\n"
              << "  Peak-35: avg_peak " << (double(init_peak_sum)/N) << " -> "
              << (double(final_peak_sum)/N) << " (peak_improved=" << peak_imp.load() << " puzzles)\n";
    return 0;
}
