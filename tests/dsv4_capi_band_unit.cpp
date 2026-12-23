// CPU-only unit test of the DSV4 C API's banded prefill bookkeeping (src/dsv4/dsv4_capi.cpp) [dsv4-pf-band]: the C API
// built against a fake engine (below: a sequence of tokens, parked sequences, one band), so that what the C API holds
// after each call can be checked without a GPU. The engine's own band code (dsv4.cu: the cuts, the rows, the ver-5
// blob) needs the GPU.
//   - a call that stops at a cut (-7) leaves no hold, also when it is continued after a decoder ran and the decoder's
//     save to the archive was skipped (review band F4: the decoder's next resume then stepped into the half pass);
//   - a lost band (-8: its park failed, its parked K/V dropped) leaves no hold;
//   - an exception out of the engine's continuation leaves no band and no hold (F10);
//   - the band's sequence is parked aside (never an archive entry), a release drops it, one band at a time, the
//     reuse count is reported on -7 and on the continuation, a cancel between bands answers -5 with no hold.
// Build: g++ -std=c++20 -O1 -Isrc -Isrc/dsv4 -Itests/cuda_stub -pthread tests/dsv4_capi_band_unit.cpp -o /tmp/cb && /tmp/cb
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <vector>

#include "dsv4/dsv4_capi.cpp"

static int fails = 0;
#define EXPECT(c)                                                                            \
    do {                                                                                     \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

// ---------------------------------------------------------------- the fake engine
namespace fake {
int cuts = 2;              // a call with a budget stops this many times
size_t seq_bytes = 1000;   // what the archive thinks a save costs (huge = every save skipped)
bool park_fail = false;    // seq_park answers 0
int unpark_rc = 0;         // != 0: seq_unpark answers this (-1: K/V dropped, -4: no VRAM now)
int resume_throw = 0;      // 1: prefill_resume throws a runtime_error; 2: the abort flag (as the engine: a pass at 0
                           // drops, after a held part it finishes and then throws PrefillAborted); 3: CtxNoRoom; 4: lost
int violations = 0;        // a decode step on a half pass
bool lz_above = false;     // lz_held_above (the context give-back path)
std::vector<int> band_ms_seen;   // the band budget of every prefill call
int resume_vec = -2;       // the steering vector and pictures active at the last prefill_resume
int resume_pics = -1, resume_pic0 = -1;
dsv4vis::Geo geo;          // image token 5
long lost = 0;
size_t reserved = 0;       // prefill_band_reserve's last request
}  // namespace fake

namespace dsv4 {
class Engine {
public:
    Options o;
    std::vector<int> toks;   // the active sequence
    struct Band {
        bool on = false;
        int rid = 0, left = 0, s = 0;   // s: the positions held before the pass
        std::vector<int> ids;
    } band;
    int vec = -1, npics = 0, pic0 = -1;   // the steering and pictures set now
    int want_snap = -1, snap = -1;        // snap_mark's request, the snapshot taken
    struct Parked {
        std::vector<int> toks;
        bool band = false;
        int want_snap = -1;   // (a band carries its call's snapshot request, as the band header does)
    };
    std::map<int, Parked> parked;
    int rid = 0;
};
static int next_tok(const std::vector<int>& t) { return 1000 + (int)(t.size() % 97); }
Engine* create(const Options& o) {
    Engine* E = new Engine();
    E->o = o;
    return E;
}
void destroy(Engine* E) { delete E; }
int engine_max_ctx(Engine* E) { return E->o.maxctx; }
int prefill(Engine* E, const std::vector<int>& ids, std::vector<float>*, std::vector<int>*, int, int band_ms) {
    if (E->band.on && E->band.rid == 0) {   // (as the engine: a half pass the C API failed to park goes)
        E->band = Engine::Band();
        E->toks.clear();
    }
    fake::band_ms_seen.push_back(band_ms);
    if (band_ms > 0 && !E->band.on && fake::cuts > 0) {
        E->band.on = true;
        E->band.left = fake::cuts;
        E->band.ids = ids;
        E->band.s = (int)E->toks.size();
        return kPfMore;
    }
    E->toks.insert(E->toks.end(), ids.begin(), ids.end());
    if (E->want_snap >= 0 && (int)E->toks.size() > E->want_snap) E->snap = E->want_snap, E->want_snap = -1;
    return next_tok(E->toks);
}
static int band_finish(Engine* E) {
    E->toks.insert(E->toks.end(), E->band.ids.begin(), E->band.ids.end());
    E->band = Engine::Band();
    if (E->want_snap >= 0 && (int)E->toks.size() > E->want_snap) E->snap = E->want_snap, E->want_snap = -1;
    return next_tok(E->toks);
}
int prefill_resume(Engine* E, int band_ms) {
    if (!E->band.on || E->band.rid != 0) return -1;
    fake::resume_vec = E->vec;
    fake::resume_pics = E->npics;
    fake::resume_pic0 = E->pic0;
    if (fake::resume_throw == 1) throw std::runtime_error("fake engine failure");
    if (fake::resume_throw == 2) {
        if (E->band.s == 0) {
            E->band = Engine::Band();
            E->toks.clear();
        } else {
            band_finish(E);
        }
        throw PrefillAborted("prefill cancelled");
    }
    if (fake::resume_throw == 3) {
        E->band = Engine::Band();
        E->toks.clear();
        throw CtxNoRoom("fake: no VRAM");
    }
    if (fake::resume_throw == 4) {
        E->band = Engine::Band();
        E->toks.clear();
        fake::lost++;
        return kPfLost;
    }
    if (band_ms > 0 && E->band.left > 1) {
        E->band.left--;
        return kPfMore;
    }
    return band_finish(E);
}
int prefill_band_pos(Engine* E) { return E->band.on ? E->band.s : -1; }
void prefill_band_reserve(Engine*, size_t bytes) { fake::reserved = bytes; }
void prefill_band_counts(Engine*, long out[5]) {
    for (int i = 0; i < 5; i++) out[i] = 0;
    out[2] = fake::lost;
}
void prefill_drop(Engine* E) {
    if (!E->band.on) return;
    if (E->band.rid == 0) {
        E->band = Engine::Band();
        E->toks.clear();
        return;
    }
    E->parked.erase(E->band.rid);
    E->band = Engine::Band();
}
int prefill_band(Engine* E) { return !E->band.on ? 0 : E->band.rid == 0 ? 1 : 2; }
void reset(Engine* E) {
    if (E->band.on && E->band.rid == 0) E->band = Engine::Band();
    E->toks.clear();
    E->snap = E->want_snap = -1;
}
int decode_spec(Engine* E, int t, std::vector<int>& out, StepTimes*, int) {
    if (E->band.on && E->band.rid == 0) fake::violations++;
    E->toks.push_back(t);
    out.assign(1, next_tok(E->toks));
    return (int)out.size();
}
int decode_logits_plain(Engine* E, int t, float*) {
    if (E->band.on && E->band.rid == 0) fake::violations++;
    E->toks.push_back(t);
    return t;
}
int spec_drafted(Engine*, bool* lookup) {
    if (lookup) *lookup = false;
    return 0;
}
size_t seq_bytes(Engine* E, bool) { return E->toks.empty() ? 0 : fake::seq_bytes; }
static void blob_of(Engine* E, std::vector<uint8_t>& out) {
    out.assign((const uint8_t*)E->toks.data(), (const uint8_t*)(E->toks.data() + E->toks.size()));
}
size_t seq_save(Engine* E, std::vector<uint8_t>& out) {
    out.clear();
    if (E->toks.empty() || (E->band.on && E->band.rid == 0)) return 0;
    blob_of(E, out);
    return out.size();
}
int seq_park(Engine* E, std::vector<uint8_t>& out) {
    const bool band = E->band.on && E->band.rid == 0;
    if (fake::park_fail || (E->toks.empty() && !band)) return 0;
    blob_of(E, out);
    const int id = ++E->rid;
    E->parked[id] = {E->toks, band, band ? E->want_snap : -1};
    if (band) E->band.rid = id;
    E->toks.clear();
    return id;
}
int seq_unpark(Engine* E, const std::vector<uint8_t>&, int id) {
    auto it = E->parked.find(id);
    if (it == E->parked.end()) return -1;
    if (fake::unpark_rc) {
        const int rc = fake::unpark_rc;
        reset(E);
        if (rc != -4) {   // (as seq_unpark: the id goes, a band with it)
            if (E->band.rid == id) E->band = Engine::Band();
            E->parked.erase(it);
        }
        return rc;
    }
    reset(E);
    E->toks = it->second.toks;
    if (it->second.band) E->band.rid = 0, E->want_snap = it->second.want_snap;
    E->parked.erase(it);
    return (int)E->toks.size();
}
int seq_load(Engine* E, const std::vector<uint8_t>& in) {
    reset(E);
    E->toks.assign((const int*)in.data(), (const int*)(in.data() + in.size()));
    return (int)E->toks.size();
}
void seq_res_free(Engine* E, int id) {
    if (E->band.on && E->band.rid == id) E->band = Engine::Band();
    E->parked.erase(id);
}
bool seq_res_alive(Engine* E, int id) { return E->parked.count(id) != 0; }
size_t seq_res_host(Engine*, int) { return 0; }
void seq_res_floor(Engine*, double) {}
void seq_res_info(Engine*, int* n, double* v, double* hm, long cnt[5]) {
    if (n) *n = 0;
    if (v) *v = 0;
    if (hm) *hm = 0;
    for (int i = 0; cnt && i < 5; i++) cnt[i] = 0;
}
void seq_res_hostinfo(Engine*, double* p, double* c, long cnt[3]) {
    if (p) *p = 0;
    if (c) *c = 0;
    for (int i = 0; cnt && i < 3; i++) cnt[i] = 0;
}
void seq_res_trim(Engine*) {}
int engine_pos(Engine* E) { return (int)E->toks.size(); }
const std::vector<int>& engine_tokens(Engine* E) { return E->toks; }
void snap_mark(Engine* E, int P) {
    E->snap = -1;
    E->want_snap = P >= 1 && P >= (int)E->toks.size() ? P : -1;
}
int snap_pos(Engine* E) { return E->snap; }
int snap_restore(Engine*) { return -1; }
int trim(Engine*, int) { return 0; }
double tier_reset(Engine*) { return 0; }
int ctx_idle(Engine*) { return 1; }
void set_lz_seed(Engine*, bool) {}
bool lz_held_above(Engine*, bool) { return fake::lz_above; }
void set_car(Engine*, float) {}
void set_dspark(Engine*, int, float) {}
void set_sampling(Engine*, float, float, int, float, unsigned long long) {}
void set_prefill_abort(Engine*, const int*) {}
std::string set_steer_vectors(Engine*, const float*, int) { return ""; }
void set_steer(Engine* E, int vec, int, int, int, float) { E->vec = vec; }
const dsv4vis::Geo* vision_geo(Engine*) { return &fake::geo; }
std::string vision_encode(Engine*, int, int, const uint8_t*, const dsv4vis::ImgFp*, dsv4vis::Pic*, int* code, bool, bool*) {
    if (code) *code = -1;
    return "no vision";
}
bool vision_release(Engine*, const dsv4vis::ImgFp&) { return false; }
void vision_counts(Engine*, long* a, long* b, double* c, long* d, double* e) {
    if (a) *a = 0;
    if (b) *b = 0;
    if (c) *c = 0;
    if (d) *d = 0;
    if (e) *e = 0;
}
void set_images(Engine* E, const std::vector<dsv4vis::Pic>& pics) {
    E->npics = (int)pics.size();
    E->pic0 = pics.empty() ? -1 : pics[0].start;
}
void vision_info(Engine*, long* a, long* b, double* c, double* d) {
    if (a) *a = 0;
    if (b) *b = 0;
    if (c) *c = 0;
    if (d) *d = 0;
}
}  // namespace dsv4

// ---------------------------------------------------------------- the tests
static std::vector<int> prompt(int first, int n) {
    std::vector<int> v(n, 7);
    v[0] = first;
    return v;
}
static void* make() {
    fake::cuts = 2;
    fake::seq_bytes = 1000;
    fake::park_fail = false;
    fake::unpark_rc = 0;
    fake::resume_throw = 0;
    fake::violations = 0;
    fake::lz_above = false;
    fake::band_ms_seen.clear();
    fake::geo.image_token = 5;
    void* p = dsv4_create("--gguf /nonexistent --ctx 65536 --archive-gib 8");
    if (!p) {
        fprintf(stderr, "dsv4_create failed\n");
        exit(1);
    }
    return p;
}
static Engine* eng(void* p) { return ((H*)p)->e; }
static int start(void* p, const std::vector<int>& ids, int* reuse = nullptr) {
    int r = 0;
    return dsv4_start(p, ids.data(), (int)ids.size(), reuse ? reuse : &r);
}
static int resume(void* p, const std::vector<int>& seq) { return dsv4_resume(p, seq.data(), (int)seq.size()); }
static int step(void* p) {
    int out[32];
    return dsv4_step(p, out, 4);
}
// X decoding (its sequence = prompt + the pending token), then P's call stopped at its first cut
struct Two {
    void* p;
    std::vector<int> X, P;
};
static Two decoder_and_band() {
    Two t{make(), prompt(100, 40), prompt(200, 300)};
    const int tx = start(t.p, t.X);
    t.X.push_back(tx);
    dsv4_prefill_budget(t.p, 500);
    EXPECT(start(t.p, t.P) == kPfMore);
    return t;
}

static void test_flow() {
    Two t = decoder_and_band();
    void* p = t.p;
    EXPECT(dsv4_pos(p) == 0);                          // (no hold while the pass is half done)
    EXPECT(prefill_band(eng(p)) == 1);
    EXPECT(resume(p, t.X) == 1);                       // the decoder from the archive; the band parked aside
    EXPECT(prefill_band(eng(p)) == 2);
    EXPECT(((H*)p)->arch.size() == 0);                 // (the archive holds no entry of the band: X left it)
    EXPECT(step(p) == 1);
    dsv4_prefill_budget(p, 500);
    int reuse = -1;
    EXPECT(dsv4_prefill_more(p, &reuse) == kPfMore);   // (the second cut)
    EXPECT(reuse == 0 && dsv4_pos(p) == 0 && prefill_band(eng(p)) == 1);
    EXPECT(((H*)p)->arch.size() == 1);                 // (X went to the archive)
    EXPECT(resume(p, std::vector<int>(t.X.begin(), t.X.end())) == 0);   // (X stepped once: its old sequence is gone)
    EXPECT(dsv4_prefill_more(p, &reuse) > 0);          // no budget: the rest at once
    EXPECT(dsv4_pos(p) == (int)t.P.size() && prefill_band(eng(p)) == 0);
    EXPECT(dsv4_prefill_more(p, &reuse) == -1);        // (no band in flight)
    EXPECT(fake::violations == 0);
    dsv4_destroy(p);
}

static void test_skipped_save_leaves_no_hold() {   // review band F4
    Two t = decoder_and_band();
    void* p = t.p;
    EXPECT(resume(p, t.X) == 1);
    int out[32];
    const int n = dsv4_step(p, out, 4);
    EXPECT(n == 1);
    t.X.push_back(out[0]);
    fake::seq_bytes = (size_t)1 << 50;   // the decoder's save is skipped (no room)
    dsv4_prefill_budget(p, 500);
    EXPECT(dsv4_prefill_more(p, nullptr) == kPfMore);
    EXPECT(dsv4_pos(p) == 0);
    EXPECT(resume(p, t.X) == 0);         // the decoder is gone (not saved): no stale hold says it is held
    EXPECT(step(p) == 0);                // and no step runs on the half pass
    EXPECT(fake::violations == 0);
    // its re-prefill (the server's path after a failed resume) parks the band again; the band then completes
    fake::seq_bytes = 1000;
    EXPECT(start(p, t.X) > 0);
    EXPECT(prefill_band(eng(p)) == 2);
    EXPECT(dsv4_prefill_more(p, nullptr) > 0);
    EXPECT(dsv4_pos(p) == (int)t.P.size());
    EXPECT(fake::violations == 0);
    dsv4_destroy(p);
}

static void test_lost_band_leaves_no_hold() {
    {   // its parked K/V dropped, the decoder's save skipped
        Two t = decoder_and_band();
        void* p = t.p;
        EXPECT(resume(p, t.X) == 1);
        fake::seq_bytes = (size_t)1 << 50;
        fake::unpark_rc = -1;
        EXPECT(dsv4_prefill_more(p, nullptr) == -8);
        EXPECT(dsv4_pos(p) == 0 && prefill_band(eng(p)) == 0 && !((H*)p)->band.on);
        EXPECT(resume(p, t.X) == 0 && step(p) == 0);
        EXPECT(fake::violations == 0);
        fake::unpark_rc = 0;
        EXPECT(start(p, t.P) > 0);   // the prompt again: served (no budget: unbanded)
        dsv4_destroy(p);
    }
    {   // no VRAM for its rows now (-4: the parked id stays at the engine): the band goes all the same
        Two t = decoder_and_band();
        void* p = t.p;
        EXPECT(resume(p, t.X) == 1);
        fake::unpark_rc = -4;
        EXPECT(dsv4_prefill_more(p, nullptr) == -8);
        EXPECT(prefill_band(eng(p)) == 0 && eng(p)->parked.size() <= 1 && dsv4_pos(p) == 0);
        dsv4_destroy(p);
    }
    {   // its park failed
        Two t = decoder_and_band();
        void* p = t.p;
        fake::park_fail = true;
        EXPECT(resume(p, t.X) == 1 || true);   // (the decoder comes back from the archive or not)
        fake::park_fail = false;
        EXPECT(dsv4_prefill_more(p, nullptr) == -8);
        EXPECT(prefill_band(eng(p)) == 0 && !((H*)p)->band.on);
        dsv4_destroy(p);
    }
}

static void test_failures_inside_the_continuation() {
    {   // review band F10: an engine exception: no band, no hold, the exception goes on
        Two t = decoder_and_band();
        void* p = t.p;
        fake::resume_throw = 1;
        bool thrown = false;
        try {
            dsv4_prefill_more(p, nullptr);
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        EXPECT(thrown);
        EXPECT(prefill_band(eng(p)) == 0 && !((H*)p)->band.on && dsv4_pos(p) == 0);
        fake::resume_throw = 0;
        EXPECT(start(p, t.P) > 0);
        dsv4_destroy(p);
    }
    {   // a cancel between two bands: -5, no hold
        Two t = decoder_and_band();
        void* p = t.p;
        fake::resume_throw = 2;
        EXPECT(dsv4_prefill_more(p, nullptr) == -5);
        EXPECT(prefill_band(eng(p)) == 0 && !((H*)p)->band.on && dsv4_pos(p) == 0);
        dsv4_destroy(p);
    }
}

static void test_drop_and_one_at_a_time() {
    Two t = decoder_and_band();
    void* p = t.p;
    EXPECT(resume(p, t.X) == 1);
    // a second prompt while the band is parked: its budget is ignored (one band at a time)
    dsv4_prefill_budget(p, 500);
    EXPECT(start(p, prompt(300, 200)) > 0);
    EXPECT(prefill_band(eng(p)) == 2);
    dsv4_prefill_drop(p);   // (its request was released)
    EXPECT(prefill_band(eng(p)) == 0 && !((H*)p)->band.on && eng(p)->parked.empty() == (((H*)p)->arch.empty()));
    EXPECT(dsv4_prefill_more(p, nullptr) == -1);
    EXPECT(dsv4_pos(p) == 200);   // (the second prompt's hold is untouched)
    // dropped while active: the engine is reset, nothing held
    dsv4_prefill_budget(p, 500);
    EXPECT(start(p, prompt(400, 300)) == kPfMore);
    dsv4_prefill_drop(p);
    EXPECT(prefill_band(eng(p)) == 0 && dsv4_pos(p) == 0 && engine_pos(eng(p)) == 0);
    EXPECT(fake::violations == 0);
    dsv4_destroy(p);
}

// a held conversation X, then X extended (its reply's token + more), banded: the pass has a held part (s > 0)
struct Held {
    void* p;
    std::vector<int> X2;
    int reuse = -1;
};
static Held held_then_band() {
    Held t{make(), {}};
    std::vector<int> X = prompt(100, 40);
    const int tx = start(t.p, X);
    t.X2 = X;
    t.X2.push_back(tx);
    for (int i = 0; i < 300; i++) t.X2.push_back(7);
    dsv4_prefill_budget(t.p, 500);
    EXPECT(start(t.p, t.X2, &t.reuse) == kPfMore);
    return t;
}

static void test_release_keeps_a_held_part() {
    {   // a release between two bands after a held part: the pass finishes, its tokens stay held (reusable)
        Held t = held_then_band();
        void* p = t.p;
        EXPECT(t.reuse >= 40 && prefill_band_pos(eng(p)) >= 40);   // (the reused prefix is reported on -7)
        EXPECT(dsv4_prefill_band_pos(p) == prefill_band_pos(eng(p)));   // (the C API's view: pfband_check mode D)
        dsv4_prefill_drop(p);
        EXPECT(prefill_band(eng(p)) == 0 && !((H*)p)->band.on);
        EXPECT(dsv4_pos(p) == (int)t.X2.size());
        EXPECT(dsv4_reusable(p, t.X2.data(), (int)t.X2.size()) >= (int)t.X2.size() - 1);
        long info[8];
        // (released bands; a release that finished the pass to keep a hold counts as a finished cancel too: a GPU run showed
        // released +2 and cancel_finished 0 for two server-side cancels)
        EXPECT(dsv4_band_info(p, info, 8) == 8 && info[7] == 1 && info[4] == 1);
        dsv4_destroy(p);
    }
    {   // the same while it is parked (another conversation decodes): it comes back, finishes, stays held
        Held t = held_then_band();
        void* p = t.p;
        std::vector<int> Y = prompt(300, 30);
        EXPECT(start(p, Y) > 0);   // (no budget: unbanded; the band parked aside)
        EXPECT(prefill_band(eng(p)) == 2);
        dsv4_prefill_drop(p);
        EXPECT(prefill_band(eng(p)) == 0 && dsv4_pos(p) == (int)t.X2.size());
        dsv4_destroy(p);
    }
    {   // the abort flag between two bands after a held part: -5, the pass finished, the hold stays
        Held t = held_then_band();
        void* p = t.p;
        fake::resume_throw = 2;
        EXPECT(dsv4_prefill_more(p, nullptr) == -5);
        EXPECT(prefill_band(eng(p)) == 0 && dsv4_pos(p) == (int)t.X2.size());
        dsv4_destroy(p);
    }
    {   // a pass at 0 (nothing held): released = dropped, no hold, not counted as finished
        Two t = decoder_and_band();
        EXPECT(dsv4_prefill_band_pos(t.p) == 0);
        dsv4_prefill_drop(t.p);
        EXPECT(prefill_band(eng(t.p)) == 0 && dsv4_prefill_band_pos(t.p) == -1);
        long info[8];
        dsv4_band_info(t.p, info, 8);
        EXPECT(info[7] == 1 && info[4] == 0);
        dsv4_destroy(t.p);
    }
}

static void test_call_state_across_bands() {
    {   // the band's steering and pictures are the engine's again when it continues (the decoder had its own)
        void* p = make();
        H* h = (H*)p;
        std::vector<int> X = prompt(100, 40);
        h->sel.vec = -1;
        const int tx = start(p, X);
        X.push_back(tx);
        std::vector<int> P = prompt(200, 300);
        for (int i = 10; i < 18; i++) P[i] = 5;   // a 2 x 2 picture: 8 image tokens at 10
        Pic pic;
        pic.start = 10;
        pic.n_h = pic.n_w = 2;
        pic.rows = std::make_shared<const std::vector<uint16_t>>(16, 0);
        h->want = {pic};
        h->sel.vec = 1;
        dsv4_prefill_budget(p, 500);
        EXPECT(start(p, P) == kPfMore);
        h->want.clear();
        h->sel.vec = -1;
        EXPECT(resume(p, X) == 1);
        EXPECT(eng(p)->vec == -1 && eng(p)->npics == 0);   // (the decoder's)
        dsv4_prefill_budget(p, 500);
        EXPECT(dsv4_prefill_more(p, nullptr) == kPfMore);
        EXPECT(dsv4_set_next(p, 9) == 0);
        EXPECT(fake::resume_vec == 1 && fake::resume_pics == 1 && fake::resume_pic0 == 10);
        dsv4_set_next(p, 9);
        EXPECT(h->next == -1);   // (refused on a half pass)
        const int t = dsv4_prefill_more(p, nullptr);
        EXPECT(t > 0 && h->held.size() == 1 && h->hsel.vec == 1);
        // more_finish: the pending token is the call's first, the prompt-end snapshot is the prompt's
        EXPECT(h->next == t && dsv4_snap_pos(p) == (int)P.size() - 1 && step(p) == 1);
        dsv4_destroy(p);
    }
    {   // the budget is one shot: consumed by the next start / part / more only (a resume keeps it)
        Two t = decoder_and_band();
        void* p = t.p;
        dsv4_prefill_drop(p);
        dsv4_prefill_budget(p, 500);
        EXPECT(resume(p, t.X) == 1 || true);
        fake::band_ms_seen.clear();
        EXPECT(start(p, prompt(500, 100)) == kPfMore);
        EXPECT(fake::band_ms_seen.size() == 1 && fake::band_ms_seen[0] == 500);
        dsv4_prefill_drop(p);
        fake::band_ms_seen.clear();
        EXPECT(start(p, prompt(600, 100)) > 0);
        EXPECT(fake::band_ms_seen.size() == 1 && fake::band_ms_seen[0] == 0);
        dsv4_destroy(p);
    }
    {   // a part's band: its completion answers 0, nothing pending
        void* p = make();
        std::vector<int> P = prompt(700, 300);
        dsv4_prefill_budget(p, 500);
        int r = -1;
        EXPECT(dsv4_prefill_part(p, P.data(), (int)P.size(), &r) == kPfMore);
        dsv4_prefill_budget(p, 500);
        EXPECT(dsv4_prefill_more(p, nullptr) == kPfMore);
        EXPECT(dsv4_prefill_more(p, nullptr) == 0 && ((H*)p)->next == -1 && dsv4_pos(p) == (int)P.size());
        dsv4_destroy(p);
    }
}

static void test_engine_outcomes() {
    {   // -2: no VRAM for its context: no band, no hold
        Two t = decoder_and_band();
        fake::resume_throw = 3;
        EXPECT(dsv4_prefill_more(t.p, nullptr) == -2);
        EXPECT(prefill_band(eng(t.p)) == 0 && dsv4_pos(t.p) == 0 && !((H*)t.p)->band.on);
        dsv4_destroy(t.p);
    }
    {   // -8 from the engine (no buffers for the rows): no band, no hold, counted
        Two t = decoder_and_band();
        fake::resume_throw = 4;
        EXPECT(dsv4_prefill_more(t.p, nullptr) == -8);
        EXPECT(prefill_band(eng(t.p)) == 0 && dsv4_pos(t.p) == 0 && !((H*)t.p)->band.on);
        long info[8];
        dsv4_band_info(t.p, info, 8);
        EXPECT(info[2] >= 1);
        dsv4_destroy(t.p);
    }
    {   // dsv4_reset drops the band
        Two t = decoder_and_band();
        dsv4_reset(t.p);
        EXPECT(prefill_band(eng(t.p)) == 0 && dsv4_prefill_more(t.p, nullptr) == -1);
        dsv4_destroy(t.p);
    }
    {   // nit: the context give-back between requests never resets a band's half pass
        Two t = decoder_and_band();
        fake::lz_above = true;
        dsv4_ctx_idle(t.p);
        EXPECT(prefill_band(eng(t.p)) == 1);
        dsv4_destroy(t.p);
    }
    {   // a call not banded because another band is in flight is counted
        Two t = decoder_and_band();
        EXPECT(resume(t.p, t.X) == 1);
        dsv4_prefill_budget(t.p, 500);
        EXPECT(start(t.p, prompt(800, 200)) > 0);
        long info[8];
        EXPECT(dsv4_band_info(t.p, info, 8) == 8 && info[6] == 1);
        dsv4_destroy(t.p);
    }
}

static void test_rows_reserve() {   // the rows buffer at start, not inside the first band
    void* p = make();
    unsetenv("DSV4_PFBAND_ROWS_MIB");
    fake::reserved = 0;
    dsv4_prefill_band_reserve(p, -1);   // (the default: 400 MiB)
    EXPECT(fake::reserved == (size_t)400 << 20);
    setenv("DSV4_PFBAND_ROWS_MIB", "123", 1);
    dsv4_prefill_band_reserve(p, -1);
    EXPECT(fake::reserved == (size_t)123 << 20);
    setenv("DSV4_PFBAND_ROWS_MIB", "junk", 1);   // (refused: the default)
    dsv4_prefill_band_reserve(p, -1);
    EXPECT(fake::reserved == (size_t)400 << 20);
    unsetenv("DSV4_PFBAND_ROWS_MIB");
    fake::reserved = 7;
    dsv4_prefill_band_reserve(p, 0);   // (0 = none)
    EXPECT(fake::reserved == 7);
    dsv4_prefill_band_reserve(p, 64);
    EXPECT(fake::reserved == (size_t)64 << 20);
    dsv4_destroy(p);
}

int main() {
    setenv("DSV4_GUARD_GIB", "-1000000", 1);   // (the archive's floor: every save fits, whatever this host has free)
    test_flow();
    test_skipped_save_leaves_no_hold();
    test_lost_band_leaves_no_hold();
    test_failures_inside_the_continuation();
    test_drop_and_one_at_a_time();
    test_release_keeps_a_held_part();
    test_call_state_across_bands();
    test_engine_outcomes();
    test_rows_reserve();
    if (fails) {
        fprintf(stderr, "dsv4_capi_band_unit: %d failure(s)\n", fails);
        return 1;
    }
    printf("dsv4_capi_band_unit: all passed\n");
    return 0;
}
