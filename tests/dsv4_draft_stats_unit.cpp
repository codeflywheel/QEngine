// CPU-only unit test of the DSV4 C API's draft counters (src/dsv4/dsv4_draft_stats.h) [dsv4-draft-stats]: what
// qe_draft_stats reports per server slot (the counters behind `draft_n` / `draft_n_accepted` in a response's timings
// and the [stats] SpecDecoding line). The engine has one sequence and serves requests in turns, so every decode step
// is booked on the slot the server named before it.
// Build: g++ -std=c++20 -O1 -Isrc tests/dsv4_draft_stats_unit.cpp -o /tmp/dds && /tmp/dds
#include "dsv4/dsv4_draft_stats.h"

#include <cstdio>
#include <cstring>

using namespace dsv4;

static int fails = 0;
#define EXPECT(c)                                                                            \
    do {                                                                                     \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

struct Out {
    long long v[5];
    bool is(long long a, long long b, long long c, long long d, long long e) const {
        return v[0] == a && v[1] == b && v[2] == c && v[3] == d && v[4] == e;
    }
};
static Out rd(const DraftSlots& s, int slot) {
    Out o;
    for (long long& x : o.v) x = -7;   // (read must write all five)
    s.read(slot, o.v);
    return o;
}

int main() {
    DraftSlots s;
    // nothing bound, nothing counted: every slot reads zero (also slots that never existed, and bad ids)
    EXPECT(rd(s, 0).is(0, 0, 0, 0, 0) && rd(s, 3).is(0, 0, 0, 0, 0) && rd(s, -1).is(0, 0, 0, 0, 0));
    EXPECT(rd(s, 1 << 30).is(0, 0, 0, 0, 0));
    // a step before any slot was named is not booked anywhere (an older server: no counters, never wrong ones)
    s.add(4, 5, false);
    EXPECT(rd(s, 0).is(0, 0, 0, 0, 0) && s.current() == -1);
    // slot 0: a pass that verified 5 drafts and emitted 4 tokens = 3 accepted drafts + the bonus token
    s.bind(0);
    s.add(4, 5, false);
    EXPECT(rd(s, 0).is(1, 5, 3, 0, 0));
    // a pass whose 5 drafts were all accepted (6 tokens), one with none accepted (1 token)
    s.add(6, 5, false);
    s.add(1, 5, false);
    EXPECT(rd(s, 0).is(3, 15, 8, 0, 0));
    // a plain step (the confidence gate or max_tokens left no draft): a step, no draft
    s.add(1, 0, false);
    EXPECT(rd(s, 0).is(4, 15, 8, 0, 0));
    // a step that fed nothing (context full, nothing pending) is no step
    s.add(0, 0, false);
    s.add(0, 5, false);
    s.add(-2, 5, false);
    EXPECT(rd(s, 0).is(4, 15, 8, 0, 0));
    // prompt-lookup drafts (DSV4_LOOKUP) go to the lookup pair
    s.add(3, 4, true);
    EXPECT(rd(s, 0).is(5, 15, 8, 4, 2));
    // the turn moves to slot 2: its steps are its own; slot 0 keeps its numbers, slot 1 was never used
    s.bind(2);
    s.add(2, 3, false);
    EXPECT(rd(s, 2).is(1, 3, 1, 0, 0) && rd(s, 0).is(5, 15, 8, 4, 2) && rd(s, 1).is(0, 0, 0, 0, 0));
    // back to slot 0 (time-sliced requests): the counters go on (the server takes the difference over a request)
    s.bind(0);
    s.add(5, 5, false);
    EXPECT(rd(s, 0).is(6, 20, 12, 4, 2) && rd(s, 2).is(1, 3, 1, 0, 0));
    // never more accepted than drafted, never negative (a caller that passes odd numbers cannot break the rate)
    s.bind(1);
    s.add(9, 2, false);
    EXPECT(rd(s, 1).is(1, 2, 2, 0, 0));
    s.add(3, -4, false);
    EXPECT(rd(s, 1).is(2, 2, 2, 0, 0));
    // a bad slot id unbinds: the following steps are booked nowhere, and no memory grows with the id
    s.bind(-5);
    s.add(4, 5, false);
    EXPECT(s.current() == -1 && rd(s, 1).is(2, 2, 2, 0, 0));
    s.bind(DraftSlots::MAX_SLOTS);
    s.add(4, 5, false);
    EXPECT(s.current() == -1 && s.slots() <= 3);
    s.bind(DraftSlots::MAX_SLOTS - 1);
    s.add(4, 5, false);
    EXPECT(s.current() == DraftSlots::MAX_SLOTS - 1 && rd(s, DraftSlots::MAX_SLOTS - 1).is(1, 5, 3, 0, 0));
    EXPECT(s.slots() == DraftSlots::MAX_SLOTS);
    if (fails) { fprintf(stderr, "dsv4_draft_stats_unit: %d failure(s)\n", fails); return 1; }
    printf("dsv4_draft_stats_unit: ok\n");
    return 0;
}
