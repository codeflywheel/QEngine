#pragma once
// The DSV4 C API's reuse decisions (dsv4_capi.cpp), CPU only (unit test tests/dsv4_reuse_unit.cpp): which cached state
// may serve a prompt, and how far. A state is a token sequence the engine computed (the held conversation, an archive
// entry, a shared prefix entry), optionally with a pending token (the last one emitted, not fed yet) and a prompt-end
// snapshot (the last prompt without its last token).
//
// [dsv4-vision] A state also carries the pictures it was computed from. A span's token ids are the same for every
// picture of its size, so the token rules alone would hand one picture's K/V to another: every rule here also asks
// dsv4vis::pics_ok for the length it is about to reuse (the pictures that start inside that part must be the same ones
// at the same places). Two text prompts: the token rules alone, as before.
// The steering selection and the in-service mark of a state are the caller's to check: they do not depend on tokens.
#include "dsv4_vision_plan.h"

#include <algorithm>
#include <unordered_set>
#include <vector>

namespace dsv4reuse {

using dsv4vis::Pic;

struct Conv {   // a cached state (views: the caller owns the vectors)
    const std::vector<int>* toks;    // the tokens the engine holds for it
    int next;                        // the pending token, -1 = none
    const std::vector<int>* snap;    // tokens of its prompt-end snapshot (empty = none)
    bool snap_ok;                    // the snapshot can be restored now
    const std::vector<Pic>* pics;    // the pictures it was computed from
};
struct Prompt {
    const int* ids;
    int n;
    const std::vector<Pic>* pics;    // the pictures registered for it
};

// leading tokens of t that equal the prompt's
inline int lcp(const std::vector<int>& t, const Prompt& p) {
    int q = 0;
    while (q < (int)t.size() && q < p.n && t[q] == p.ids[q]) q++;
    return q;
}
// tokens of the state the prompt continues: all of them (only a whole sequence continues: no cut inside the K/V), 0
// when the prompt differs inside them, when the pictures inside them differ, when the pending token is not the prompt's
// next one, or when nothing new would be fed (a regenerate)
inline int held_continues(const Conv& c, const Prompt& p) {
    const int m = (int)c.toks->size();
    int k = lcp(*c.toks, p) == m ? m : 0;
    if (k > 0 && !dsv4vis::pics_ok(*c.pics, *p.pics, k)) k = 0;
    if (k > 0 && c.next >= 0 && k < p.n && p.ids[k] != c.next) k = 0;
    if (k == p.n) k = 0;
    return k;
}
// may the state's prompt-end snapshot serve the prompt, k tokens being reusable without it: the prompt extends the
// snapshot beyond k, with the same pictures inside it
inline bool snap_serves(const Conv& c, const Prompt& p, int k) {
    const int P = (int)c.snap->size();
    return c.snap_ok && k < P && P < p.n && dsv4vis::pics_ok(*c.pics, *p.pics, P) &&
           std::equal(c.snap->begin(), c.snap->end(), p.ids);
}
// tokens of the state a start of the prompt reuses: the whole sequence (mode 1), or the snapshot when that is longer
// (mode 2); 0 = nothing (mode 0)
inline int reuse_len(const Conv& c, const Prompt& p, int* mode) {
    int k = held_continues(c, p);
    *mode = k ? 1 : 0;
    if (snap_serves(c, p, k)) {
        k = (int)c.snap->size();
        *mode = 2;
    }
    return k;
}
// a prompt part the state already holds: exactly its tokens, nothing pending, the same pictures
inline bool part_held(const Conv& c, const Prompt& p) {
    return c.next < 0 && (int)c.toks->size() == p.n && dsv4vis::pics_ok(*c.pics, *p.pics, p.n) &&
           std::equal(c.toks->begin(), c.toks->end(), p.ids);
}
// a resume: the state's tokens + its pending token are exactly the ids, computed from the prompt's pictures
inline bool resumes(const Conv& c, const Prompt& p) {
    return c.next >= 0 && (int)c.toks->size() + 1 == p.n && p.ids[p.n - 1] == c.next &&
           dsv4vis::pics_ok(*c.pics, *p.pics, p.n) && std::equal(c.toks->begin(), c.toks->end(), p.ids);
}
// does the state share the prompt's first `hint` tokens (a shared prefix, e.g. the system part), pictures included
inline bool shares_prefix(const Conv& c, const Prompt& p, int hint) {
    return lcp(*c.toks, p) >= hint && dsv4vis::pics_ok(*c.pics, *p.pics, hint);
}
// the archive's supersede rule: the entry's tokens (and its pending token) are a prefix of the conversation `seq`
// saved now, computed from the same pictures (`held`: the saved conversation's)
inline bool supersedes(const Conv& entry, const std::vector<int>& seq, const std::vector<Pic>& held) {
    const size_t m = entry.toks->size();
    return m <= seq.size() && std::equal(entry.toks->begin(), entry.toks->end(), seq.begin()) &&
           dsv4vis::pics_ok(*entry.pics, held, (int)m) && (entry.next < 0 || m == seq.size() || seq[m] == entry.next);
}

// host bytes of the rows a picture list keeps alive, and of several lists together (the archive's entries share the
// rows of a picture they have in common: each buffer counts once)
inline size_t pics_bytes_unique(const std::vector<const std::vector<Pic>*>& lists) {
    std::unordered_set<const void*> seen;
    size_t b = 0;
    for (const std::vector<Pic>* l : lists)
        for (const Pic& p : *l)
            if (p.rows && seen.insert(p.rows.get()).second) b += p.rows->size() * sizeof(uint16_t);
    return b;
}
inline size_t pics_bytes(const std::vector<Pic>& pics) { return pics_bytes_unique({&pics}); }

}  // namespace dsv4reuse
