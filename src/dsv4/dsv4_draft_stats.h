#pragma once
// [dsv4-draft-stats] The draft counters of the DSV4 C API: qe_draft_stats, the call the server already reads for the
// other engines (server/engine_stats.py: `draft_n` / `draft_n_accepted` in a response's timings, the [stats]
// SpecDecoding line). out[5] = {decode steps, DSpark drafts verified, of them accepted, prompt-lookup drafts verified,
// of them accepted}, per server slot since dsv4_create; the server takes the difference over a request.
//
// The engine holds one sequence and serves requests in turns, so the server names the slot whose steps follow
// (dsv4_draft_slot, before each pass) and every dsv4_step is booked there. A library user that never names a slot gets
// no counters (all zero), never another request's. No CUDA in here: tests/dsv4_draft_stats_unit.cpp.
#include <array>
#include <cstddef>
#include <vector>

namespace dsv4 {

struct DraftSlots {
    static constexpr int MAX_SLOTS = 1024;   // (the server has --max-active slots, 8 by default; a bound for a bad id)
    // the slot the next steps belong to; an id outside 0 .. MAX_SLOTS - 1 = none
    void bind(int slot) {
        cur_ = slot >= 0 && slot < MAX_SLOTS ? slot : -1;
        if (cur_ >= (int)s_.size()) s_.resize((size_t)cur_ + 1, std::array<long long, 5>{});
    }
    // one decode step: the tokens it emitted (0 or less: nothing was fed, no step), the drafts its pass verified (0: a
    // plain step) and whether they were the prompt lookup's. Accepted drafts = the tokens beyond the first
    void add(int tokens, int drafted, bool lookup) {
        if (cur_ < 0 || tokens <= 0) return;
        std::array<long long, 5>& c = s_[(size_t)cur_];
        const int d = drafted > 0 ? drafted : 0, a = tokens - 1 < d ? tokens - 1 : d;
        c[0] += 1;
        c[lookup ? 3 : 1] += d;
        c[lookup ? 4 : 2] += a;
    }
    void read(int slot, long long* out5) const {
        for (int i = 0; i < 5; i++) out5[i] = slot >= 0 && slot < (int)s_.size() ? s_[(size_t)slot][(size_t)i] : 0;
    }
    int current() const { return cur_; }
    int slots() const { return (int)s_.size(); }

private:
    std::vector<std::array<long long, 5>> s_;
    int cur_ = -1;
};

}  // namespace dsv4
