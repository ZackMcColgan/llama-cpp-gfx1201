// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Per verify round: choose between the MTP window and a suffix-lookup window
// by comparing online-learned expected committed tokens per millisecond.
#pragma once

#include <array>

namespace common_spec {

class DraftPolicy {
public:
    static constexpr int kMaxT = 8;
    static constexpr int kBuckets = 4;

    explicit DraftPolicy(int max_t, double margin = 0.03);

    struct Pick {
        bool lookup = false;
        int t = 1; // window size (1 + drafts)
    };
    /// `t_mtp`: the MTP's window; `lookup_k`: the lookup proposal's length (0 = none); `match`: its match length.
    Pick choose(int t_mtp, int lookup_k, int match) const;
    /// After the round: the window it used, the drafts accepted, and the round's time (verify + commit + draft).
    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    double lookup_rate(int match) const; // current q for a match length
    double cost_ms(int t) const;         // measured or scaled round time of a window of t tokens

private:
    static int bucket(int match);
    double mtp_tokens(int t) const;

    int max_t_;
    double margin_;
    std::array<double, kMaxT + 1> cost_{}, cost_n_{};   // round ms by window size
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{}; // tokens committed by MTP windows of that size
    std::array<double, kBuckets> ok_{}, bad_{};         // lookup drafts accepted / windows cut short, decayed
};

}  // namespace common_spec
