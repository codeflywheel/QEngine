// CPU-only unit test of the DSV4 C API's reuse decisions (src/dsv4/dsv4_reuse.h, the rules dsv4_capi.cpp calls):
// which cached state may serve a prompt, and how far. Text prompts: the rules as they were. Prompts with pictures: a
// state serves only as far as the pictures that start inside the reused part are the same ones at the same places,
// for the held conversation, its prompt-end snapshot, archive entries, a resume, a held prompt part, a shared prefix
// and the archive's supersede rule. No GPU, no model.
#include "dsv4/dsv4_reuse.h"

#include <cstdio>
#include <list>
#include <vector>

using namespace dsv4reuse;
using dsv4vis::Pic;

static int fails = 0;
#define EXPECT(c)                                                                            \
    do {                                                                                     \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

static const int IMG = 900;
typedef std::vector<int> Toks;
typedef std::vector<Pic> Pics;

static Pic pic(int start, uint64_t id, int n_h = 1, int n_w = 1) {   // a span of n_h * (n_w + 1) + 2 tokens
    Pic p;
    p.start = start, p.n_h = n_h, p.n_w = n_w;
    p.fp.a = id, p.fp.b = ~id;
    return p;
}
static Toks seq(int n, int from = 10) {
    Toks t;
    for (int i = 0; i < n; i++) t.push_back(from + i);
    return t;
}
static Toks cat(Toks a, const Toks& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
// a prompt: `head` text tokens, a 4-token image span at `head`, `tail` text tokens (tokens differ by `salt` after the span)
static Toks img_prompt(int head, int tail, int salt = 0) {
    return cat(cat(seq(head), Toks(4, IMG)), seq(tail, 500 + salt));
}
struct St {   // a state as the C API keeps it
    Toks toks, snap;
    int next = -1;
    bool snap_ok = false;
    Pics pics;
    Conv conv() const { return Conv{&toks, next, &snap, snap_ok, &pics}; }
};
static Prompt prompt(const Toks& ids, const Pics& pics) { return Prompt{ids.data(), (int)ids.size(), &pics}; }

static void test_text_rules() {   // without pictures: the rules of the text-only C API
    const Pics none;
    St h;
    h.toks = seq(20), h.next = 77;
    int mode = -1;
    Toks p = cat(cat(seq(20), Toks{77}), seq(5, 300));              // continues the held sequence through its pending token
    EXPECT(reuse_len(h.conv(), prompt(p, none), &mode) == 20 && mode == 1);
    EXPECT(held_continues(h.conv(), prompt(p, none)) == 20);
    Toks q = cat(cat(seq(20), Toks{78}), seq(5, 300));              // another token where the pending one is
    EXPECT(reuse_len(h.conv(), prompt(q, none), &mode) == 0 && mode == 0);
    EXPECT(held_continues(h.conv(), prompt(q, none)) == 0);
    Toks r = cat(seq(19), seq(8, 300));                             // diverges inside the held tokens: never a partial reuse
    EXPECT(reuse_len(h.conv(), prompt(r, none), &mode) == 0 && held_continues(h.conv(), prompt(r, none)) == 0);
    St e;                                                           // nothing pending: the prompt that equals the tokens
    e.toks = seq(20);
    Toks same = seq(20);
    EXPECT(reuse_len(e.conv(), prompt(same, none), &mode) == 0);    // nothing new to feed
    EXPECT(held_continues(e.conv(), prompt(same, none)) == 0);      // (a regenerate: fed again)
    EXPECT(part_held(e.conv(), prompt(same, none)));                // ... but a prompt part of exactly these tokens is held
    EXPECT(!part_held(h.conv(), prompt(seq(20), none)));            // (a pending token: not a held part)
    EXPECT(!part_held(e.conv(), prompt(seq(21), none)) && !part_held(e.conv(), prompt(seq(19), none)));
    // the prompt-end snapshot: the last prompt without its last token, when this prompt extends it
    St s;
    s.toks = cat(seq(20), seq(30, 700)), s.next = 5;                // prompt (20) + a reply
    s.snap = seq(19), s.snap_ok = true;
    Toks t2 = cat(seq(20), seq(6, 800));                            // the same prompt, another continuation
    EXPECT(reuse_len(s.conv(), prompt(t2, none), &mode) == 19 && mode == 2);
    EXPECT(held_continues(s.conv(), prompt(t2, none)) == 0);
    EXPECT(snap_serves(s.conv(), prompt(t2, none), 0));
    EXPECT(!snap_serves(s.conv(), prompt(t2, none), 19));           // (already reused that far)
    // a prompt that IS the snapshot (nothing after it): the snapshot does not serve it. A start must feed at least
    // one token (the snapshot holds the state before the prompt's last token: a prompt of exactly its tokens would
    // have nothing left to feed and no row to sample from)
    const Toks eq = seq(19);
    EXPECT(!snap_serves(s.conv(), prompt(eq, none), 0));
    EXPECT(reuse_len(s.conv(), prompt(eq, none), &mode) == 0 && mode == 0);
    const Toks one_more = seq(20);                                  // one token past the snapshot: it serves
    EXPECT(snap_serves(s.conv(), prompt(one_more, none), 0));
    EXPECT(reuse_len(s.conv(), prompt(one_more, none), &mode) == 19 && mode == 2);
    s.snap_ok = false;
    EXPECT(reuse_len(s.conv(), prompt(t2, none), &mode) == 0 && !snap_serves(s.conv(), prompt(t2, none), 0));
    // a resume: the tokens + the pending one are exactly the ids
    EXPECT(resumes(h.conv(), prompt(cat(seq(20), Toks{77}), none)));
    EXPECT(!resumes(h.conv(), prompt(cat(seq(20), Toks{78}), none)) && !resumes(h.conv(), prompt(seq(20), none)));
    EXPECT(!resumes(e.conv(), prompt(seq(20), none)));              // nothing pending
    // the archive's supersede rule: an entry whose tokens (+ pending token) are a prefix of the conversation saved now
    const Toks now = cat(cat(seq(20), Toks{77}), seq(9, 300));
    EXPECT(supersedes(h.conv(), now, none));
    EXPECT(!supersedes(h.conv(), cat(cat(seq(20), Toks{78}), seq(9, 300)), none));
    EXPECT(supersedes(e.conv(), now, none) && !supersedes(s.conv(), now, none));
    // a shared prefix of `hint` tokens
    EXPECT(shares_prefix(h.conv(), prompt(p, none), 20) && shares_prefix(h.conv(), prompt(r, none), 19) &&
           !shares_prefix(h.conv(), prompt(r, none), 20));
}

static void test_pictures() {
    const Pics none, A = {pic(8, 1)}, B = {pic(8, 2)}, AC = {pic(8, 1), pic(30, 3)};
    int mode = -1;
    // turn 1: 8 text tokens, picture A (4 tokens at 8), 6 text tokens; held with its reply's first token pending
    St h;
    h.toks = img_prompt(8, 6), h.next = 77, h.pics = A;
    h.snap = Toks(h.toks.begin(), h.toks.end() - 1), h.snap_ok = true;   // (the prompt-end snapshot at 17)
    const Toks t2 = cat(cat(h.toks, Toks{77}), seq(4, 300));             // the next turn's prompt: 18 held + pending + 4
    // the same picture: the whole conversation serves
    EXPECT(reuse_len(h.conv(), prompt(t2, A), &mode) == 18 && mode == 1);
    EXPECT(held_continues(h.conv(), prompt(t2, A)) == 18);
    // another picture of the same size under the same tokens: nothing past the picture serves. The snapshot (17 > 8)
    // is of the first picture too
    EXPECT(reuse_len(h.conv(), prompt(t2, B), &mode) == 0 && mode == 0);
    EXPECT(held_continues(h.conv(), prompt(t2, B)) == 0);
    EXPECT(!snap_serves(h.conv(), prompt(t2, B), 0));
    // the prompt has the image token there as plain text (no picture): not the held picture's K/V either
    EXPECT(reuse_len(h.conv(), prompt(t2, none), &mode) == 0 && held_continues(h.conv(), prompt(t2, none)) == 0);
    // a text conversation never serves a prompt that has a picture inside the reused part
    St txt;
    txt.toks = h.toks, txt.next = 77;
    EXPECT(reuse_len(txt.conv(), prompt(t2, A), &mode) == 0 && held_continues(txt.conv(), prompt(t2, A)) == 0);
    // a follow-up turn that adds a second picture past what is held: all of it serves
    Toks t3 = cat(cat(cat(h.toks, Toks{77}), seq(11, 300)), Toks(4, IMG));   // picture C's span at 30
    t3.push_back(999);
    EXPECT(reuse_len(h.conv(), prompt(t3, AC), &mode) == 18 && held_continues(h.conv(), prompt(t3, AC)) == 18);
    // ... and the other way round: a conversation of two pictures serves a prompt that has only the first, up to the
    // second one's start
    St h2;
    h2.toks = Toks(t3.begin(), t3.end() - 1), h2.pics = AC;             // 34 tokens, nothing pending
    h2.snap = Toks(t3.begin(), t3.begin() + 30), h2.snap_ok = true;     // (a snapshot right before the second span)
    const Toks t4 = cat(Toks(t3.begin(), t3.begin() + 30), seq(5, 600));
    EXPECT(reuse_len(h2.conv(), prompt(t4, A), &mode) == 30 && mode == 2);
    EXPECT(snap_serves(h2.conv(), prompt(t4, A), 0) && !snap_serves(h2.conv(), prompt(t4, B), 0));
    // the snapshot of a text prefix serves whatever picture follows it
    St h3;
    h3.toks = img_prompt(8, 6), h3.next = 77, h3.pics = A;
    h3.snap = seq(8), h3.snap_ok = true;
    const Toks t5 = cat(cat(seq(8), Toks(4, IMG)), seq(3, 650));
    EXPECT(reuse_len(h3.conv(), prompt(t5, B), &mode) == 8 && mode == 2 && snap_serves(h3.conv(), prompt(t5, B), 0));

    // a resume: the very conversation, with its pictures
    const Toks r = cat(h.toks, Toks{77});
    EXPECT(resumes(h.conv(), prompt(r, A)) && !resumes(h.conv(), prompt(r, B)) && !resumes(h.conv(), prompt(r, none)));
    EXPECT(!resumes(txt.conv(), prompt(r, A)) && resumes(txt.conv(), prompt(r, none)));
    // a prompt part that is held
    St part;
    part.toks = Toks(h.toks.begin(), h.toks.begin() + 10), part.pics = A;   // the part ends inside the span
    const Toks pt = part.toks;
    EXPECT(part_held(part.conv(), prompt(pt, A)) && !part_held(part.conv(), prompt(pt, B)));
    EXPECT(part_held(part.conv(), prompt(Toks(pt.begin(), pt.begin() + 8), A)) == false);   // (another length)
    // a part that ends before the picture is held for any picture
    St head;
    head.toks = seq(8), head.pics = A;
    EXPECT(part_held(head.conv(), prompt(seq(8), B)) && part_held(head.conv(), prompt(seq(8), none)));
    // the next part of the same prompt continues it only with the same picture
    const Toks more = Toks(h.toks.begin(), h.toks.begin() + 14);
    EXPECT(held_continues(part.conv(), prompt(more, A)) == 10 && held_continues(part.conv(), prompt(more, B)) == 0);

    // a shared prefix (the system part): before the picture any prompt shares it, past it only the same picture
    EXPECT(shares_prefix(h.conv(), prompt(t2, B), 8) && !shares_prefix(h.conv(), prompt(t2, B), 9) &&
           shares_prefix(h.conv(), prompt(t2, A), 12));

    // the archive: the entry with the longest reusable part wins, an entry of another picture is no candidate, and an
    // entry is superseded only by a conversation of the same pictures
    std::list<St> arch;
    St e1 = h, e2 = h, e3;
    e2.pics = B;
    e3.toks = seq(8), e3.snap_ok = false;                               // a text prefix entry
    arch.push_back(e3), arch.push_back(e2), arch.push_back(e1);
    auto best = [&](const Toks& ids, const Pics& want) {
        int kb = 0;
        const St* b = nullptr;
        for (const St& e : arch) {
            int m = 0;
            const int k = reuse_len(e.conv(), prompt(ids, want), &m);
            if (k > kb) kb = k, b = &e;
        }
        return std::make_pair(kb, b);
    };
    EXPECT(best(t2, A).first == 18 && best(t2, A).second->pics[0].fp == A[0].fp);
    EXPECT(best(t2, B).first == 18 && best(t2, B).second->pics[0].fp == B[0].fp);
    const Pics D = {pic(8, 9)};
    EXPECT(best(t2, D).first == 8 && best(t2, D).second->pics.empty());   // only the text prefix serves a third picture
    const Toks grown = cat(cat(h.toks, Toks{77}), seq(20, 300));
    EXPECT(supersedes(e1.conv(), grown, A) && !supersedes(e2.conv(), grown, A) && supersedes(e3.conv(), grown, A));
    EXPECT(!supersedes(e1.conv(), grown, none));
}

static void test_bytes() {   // the rows the archive's entries keep alive count against its limit, each buffer once
    auto rows = [](size_t n) { return std::make_shared<const std::vector<uint16_t>>(n, (uint16_t)1); };
    Pic a = pic(8, 1), b = pic(30, 2), c = pic(8, 3);
    a.rows = rows(1000), b.rows = rows(500);                            // 2000 and 1000 bytes; c has none
    const Pics e1 = {a}, e2 = {a, b}, e3 = {c}, e4;
    EXPECT(pics_bytes(e1) == 2000 && pics_bytes(e2) == 3000 && pics_bytes(e3) == 0 && pics_bytes(e4) == 0);
    std::vector<const Pics*> all = {&e1, &e2, &e3, &e4, &e1};
    EXPECT(pics_bytes_unique(all) == 3000);                             // a's rows are shared by three entries
    Pic a2 = a;
    a2.rows = rows(1000);                                               // the same picture encoded again: another buffer
    const Pics e5 = {a2};
    all.push_back(&e5);
    EXPECT(pics_bytes_unique(all) == 5000);
    EXPECT(pics_bytes_unique({}) == 0);
}

int main() {
    test_text_rules();
    test_pictures();
    test_bytes();
    if (fails) {
        fprintf(stderr, "%d checks failed\n", fails);
        return 1;
    }
    printf("dsv4_reuse_unit: ok\n");
    return 0;
}
