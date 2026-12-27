#pragma once

#include "optimizer_core.hpp"
#include "optimizer_profile.hpp"

#include <cctype>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace tumbleweed {

inline std::string trim_str(const std::string& s) {
    size_t l = 0, r = s.size();
    while (l < r && std::isspace(static_cast<unsigned char>(s[l]))) ++l;
    while (r > l && std::isspace(static_cast<unsigned char>(s[r - 1]))) --r;
    return s.substr(l, r - l);
}

inline u64 parse_u64_underscores(const std::string& raw) {
    u64 val = 0;
    for (char c : raw) {
        if (c == '_' || std::isspace(static_cast<unsigned char>(c))) continue;
        if (c >= '0' && c <= '9') {
            val = val * 10 + static_cast<u64>(c - '0');
        }
    }
    return val;
}

inline std::vector<u64> parse_u64_list(const std::string& line) {
    std::vector<u64> out;
    size_t l = line.find('[');
    size_t r = line.rfind(']');
    if (l == std::string::npos || r == std::string::npos || r <= l) return out;
    std::string body = line.substr(l + 1, r - l - 1);
    std::stringstream ss(body);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        std::string t = trim_str(tok);
        if (!t.empty()) out.push_back(parse_u64_underscores(t));
    }
    return out;
}

inline std::vector<Puzzle> parse_puzzles_formatted(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Error: cannot open puzzle file " << path << "\n";
        return {};
    }
    std::vector<Puzzle> puzzles;
    Puzzle cur;
    bool in_puzzle = false;
    std::string line;
    while (std::getline(ifs, line)) {
        std::string t = trim_str(line);
        if (t.rfind("scored_", 0) == 0 || t.rfind("example_", 0) == 0 ||
            t.rfind("xtreme_", 0) == 0 || t.rfind("toy_", 0) == 0 ||
            t.rfind("blind_", 0) == 0 || t.rfind("puzzle_", 0) == 0) {
            if (in_puzzle && !cur.id.empty() && !cur.targets.empty()) {
                puzzles.push_back(cur);
            }
            cur = Puzzle{};
            in_puzzle = true;
            size_t sp = t.find(' ');
            cur.id = (sp == std::string::npos) ? t : t.substr(0, sp);
        } else if (in_puzzle) {
            if (t.rfind("starts:", 0) == 0) {
                cur.starts = parse_u64_list(t);
            } else if (t.rfind("limit:", 0) == 0) {
                cur.limit = parse_u64_underscores(t.substr(6));
            } else if (t.rfind("targets:", 0) == 0) {
                cur.targets = parse_u64_list(t);
            } else if (t.rfind("hint:", 0) == 0) {
                std::string body = t.substr(5);
                size_t pos = 0;
                while (pos < body.size()) {
                    size_t nxt = body.find("->", pos);
                    std::string tok = trim_str(body.substr(pos, nxt == std::string::npos ? std::string::npos : nxt - pos));
                    if (!tok.empty()) cur.hint_order.push_back(parse_u64_underscores(tok));
                    if (nxt == std::string::npos) break;
                    pos = nxt + 2;
                }
            }
        }
    }
    if (in_puzzle && !cur.id.empty() && !cur.targets.empty()) {
        puzzles.push_back(cur);
    }
    return puzzles;
}

inline std::optional<std::vector<PhysicalInst>> parse_program_json(const std::string& json) {
    std::vector<PhysicalInst> prog;
    size_t i = 0;
    const size_t n = json.size();
    auto skip_ws = [&]() {
        while (i < n && (std::isspace(static_cast<unsigned char>(json[i])) || json[i] == ',')) ++i;
    };
    while (i < n && json[i] != '[') ++i;
    if (i >= n) return std::nullopt;
    ++i;
    while (i < n) {
        skip_ws();
        if (i >= n) break;
        if (json[i] == ']') break;
        if (json[i] != '[') return std::nullopt;
        ++i;
        skip_ws();
        if (i >= n || json[i] != '"') return std::nullopt;
        ++i;
        if (i >= n) return std::nullopt;
        auto op = char_to_op(json[i++]);
        if (!op.has_value()) return std::nullopt;
        if (i >= n || json[i] != '"') return std::nullopt;
        ++i;

        int nums[3];
        for (int k = 0; k < 3; ++k) {
            skip_ws();
            int v = 0;
            bool any = false;
            while (i < n && std::isdigit(static_cast<unsigned char>(json[i]))) {
                v = v * 10 + (json[i++] - '0');
                any = true;
            }
            if (!any) return std::nullopt;
            nums[k] = v;
        }
        skip_ws();
        if (i >= n || json[i] != ']') return std::nullopt;
        ++i;
        prog.push_back({*op, static_cast<uint8_t>(nums[0]), static_cast<uint8_t>(nums[1]), static_cast<uint8_t>(nums[2])});
    }
    return prog;
}

inline std::string csv_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out.push_back('"');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out += "\\n";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

inline std::unordered_map<std::string, std::vector<PhysicalInst>> load_warm_start_csv(const std::string& path) {
    std::unordered_map<std::string, std::vector<PhysicalInst>> map;
    std::ifstream ifs(path);
    if (!ifs) return map;
    std::string line;
    bool first = true;
    while (std::getline(ifs, line)) {
        if (first) { first = false; continue; }
        size_t comma = line.find(',');
        if (comma == std::string::npos) continue;
        std::string id = trim_str(line.substr(0, comma));
        std::string cell = trim_str(line.substr(comma + 1));
        if (cell.size() >= 2 && cell.front() == '"' && cell.back() == '"') {
            std::string unq;
            for (size_t i = 1; i + 1 < cell.size(); ++i) {
                if (cell[i] == '"' && i + 2 < cell.size() && cell[i + 1] == '"') {
                    unq.push_back('"');
                    ++i;
                } else {
                    unq.push_back(cell[i]);
                }
            }
            cell = std::move(unq);
        }
        if (auto p = parse_program_json(cell)) {
            map[id] = std::move(*p);
        }
    }
    return map;
}

inline std::string solve_result_to_json(const SolveResult& r, const SolverProfile& prof) {
    std::ostringstream oss;
    oss << "{"
        << "\"engine_version\":\"" << ELF_ENGINE_VERSION << "\","
        << "\"puzzle_id\":\"" << json_escape(r.puzzle_id) << "\","
        << "\"init_ops\":" << r.init_ops << ","
        << "\"best_ops\":" << r.best_ops << ","
        << "\"peak_live\":" << r.peak_live << ","
        << "\"covered_targets\":" << r.covered_targets << ","
        << "\"total_targets\":" << r.total_targets << ","
        << "\"valid\":" << (r.valid ? "true" : "false") << ","
        << "\"best_seed\":" << r.best_seed << ","
        << "\"elapsed_sec\":" << r.elapsed_sec << ","
        << "\"profile\":{"
        << "\"alns_iters\":" << prof.alns_iters << ","
        << "\"mcts_iters\":" << prof.mcts_iters << ","
        << "\"topk\":" << prof.topk << ","
        << "\"use_ils_kick\":" << (prof.use_ils_kick ? "true" : "false") << ","
        << "\"use_backbone_compaction\":" << (prof.use_backbone_compaction ? "true" : "false") << ","
        << "\"ils_kicks\":" << prof.ils_kicks << ","
        << "\"threads\":" << prof.threads
        << "},"
        << "\"telemetry\":{"
        << "\"factor_synth_best_dag\":" << r.telemetry.factor_synth_best_dag << ","
        << "\"memetic_best_dag\":" << r.telemetry.memetic_best_dag << ","
        << "\"post_harvest_init_ops\":" << r.telemetry.post_harvest_init_ops << ","
        << "\"post_mcts_ops\":" << r.telemetry.post_mcts_ops << ","
        << "\"post_squeeze_ops\":" << r.telemetry.post_squeeze_ops << ","
        << "\"pack_attempts\":" << r.telemetry.pack_attempts << ","
        << "\"pack_failures\":" << r.telemetry.pack_failures << ","
        << "\"factor_sec\":" << r.telemetry.factor_sec << ","
        << "\"memetic_sec\":" << r.telemetry.memetic_sec << ","
        << "\"mcts_sec\":" << r.telemetry.mcts_sec
        << "},"
        << "\"program\":" << program_to_json(r.best_prog)
        << "}";
    return oss.str();
}

} // namespace tumbleweed
