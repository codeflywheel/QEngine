#include <thread>
// Release prep [dsv4-rel-capi]: C API of the DSV4 engine for the server (ctypes): one sequence (one KV cache).
// The defaults are the measured best GGUF-only configuration (DSpark on, confidence gate 0.5, cache-aware routing off,
// 32K context); the arguments string takes the dsv4_run flags that make sense in a server.
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>
#include <list>
#include <unistd.h>

#include "dsv4.h"
#include "dsv4_capi_args.h"   // [dsv4-dspark-iq] capi_parse (the arguments string -> Options)
#include "dsv4_reuse.h"   // the reuse decisions (which state serves a prompt, and how far): CPU only, unit-tested
#include "dsv4_draft_stats.h" // [dsv4-draft-stats] qe_draft_stats (per server slot)
#include "../steer.h"
#include "../gpu_diag.h"

using namespace dsv4;
using qsteer::SteerSel;
using dsv4vis::Pic;   // [dsv4-vision] a picture of a prompt: its span, its fingerprint, the tower's rows
using dsv4reuse::Conv;
using dsv4reuse::Prompt;

namespace {
struct H {
    Engine* e = nullptr;
    Options o;
    std::vector<int> toks;   // the sequence as the engine holds it (prompt + emitted tokens except the next input)
    int next = -1;           // the next input token (the last emitted one), -1 = none
    std::vector<int> snap;   // [dsv4-srv-pesnap] tokens of the engine's prompt-end snapshot (the last prompt without its
                             // last token), empty = none
    int tier_reset = 0;      // [dsv4-rel-tierreset]: 1 = the dynamic tier back to its post-load state after each request
    std::thread rt;          // that reset, run after the request (the next call waits for it)
    double rt_ms = 0;
    void wait() {
        if (rt.joinable()) rt.join();
    }
    // [dsv4-rel1-arch] idle conversations in host RAM (LRU, front = oldest): the engine's blob + the C API's view
    struct Entry {
        std::vector<int> toks, snap;
        int next = -1;
        std::vector<uint8_t> blob;
        int snap_ok = 0;   // the blob holds the prompt-end snapshot at snap.size()
        int rid = 0;       // [dsv4-rel4-p2] the engine's parked id (its compressed K/V: VRAM pool or engine host copy)
        int live = 0;      // [dsv4-rel6-sched] a request still in service (its id): never a reuse source, never superseded
        int pfx = 0;       // [dsv4-rel6-xprefix] a shared prompt prefix: copied on use (stays), never superseded
        SteerSel sel;      // [dsv4-steer] the steering its K/V was computed with: reused / resumed only with an equal one
        std::vector<Pic> pics;   // [dsv4-vision] the pictures its K/V was computed from (its rows come back with it)
    };
    std::list<Entry> arch;
    size_t arch_bytes = 0;
    double arch_cap_gib = 32;   // --archive-gib (0 = off)
    size_t park_failed = 0;     // [dsv4-rel9] review M1: a give-back park that did not fit, tried once per held length
    int last_src = 0;           // the last start's reuse: 0 none, 1 held sequence, 2 snapshot, 3 archive
    int live = 0;               // [dsv4-rel6-sched] the held conversation belongs to a request in service (its id), 0 = none
    int pfx_hint = 0;           // [dsv4-rel6-xprefix] the next start's shared prefix length (the system part), 0 = none
    int pf_follow = 0;          // [dsv4-xcall] the next dsv4_prefill_part: prompt tokens later prefill calls still feed
    int pf_band_ms = 0;         // [dsv4-pf-band] the next dsv4_start / dsv4_prefill_part / dsv4_prefill_more: its band budget
    // [dsv4-pf-band] the prompt call whose prefill stopped at a band cut (one at a time): what that call's end needs,
    // and while another conversation is active its parked sequence (rid, blob: never an archive entry, which another
    // prompt could reuse or the archive could drop; a half pass is no state anyone else may continue)
    struct Band {
        bool on = false, part = false;
        std::vector<int> ids;       // the call's prompt
        int k_reused = 0, src = 0;  // its reuse (reported) and the archive source it ends with
        int rid = 0;                // parked: the engine's id (0 = the active sequence)
        std::vector<uint8_t> blob;
        std::vector<Pic> pics;      // [dsv4-vision] its pictures
        SteerSel sel;               // [dsv4-steer] its steering
    } band;
    // [dsv4-pf-band] not banded: a shared prefix's own part, another band in flight; released; lost here; releases that
    // finished the pass to keep a hold
    long band_n[5] = {};
    // [dsv4-vision] pictures. A span's token ids say nothing about its picture (every position is the image token; the
    // rows enter at the embedding layer), so every state carries the pictures it was computed from, by fingerprint and
    // position, and serves a prompt only as far as the pictures agree (src/dsv4/dsv4_reuse.h; fingerprints in
    // the reuse keys are upstream PR #159's idea, wannagoxuf; the fingerprint itself is SHA-256 here).
    // want = the pictures of the prompt the next dsv4_start / dsv4_prefill_part / dsv4_reusable / dsv4_resume carries:
    // dsv4_add_image appends, dsv4_clear_images empties, nothing else touches it (the server sets it before each such
    // call of a request: requests are time-sliced, the list is the call's, not a global state).
    // held = the pictures of the conversation the engine holds (toks; its prompt-end snapshot too); the engine has
    // the same list (set_images) and reads the rows when it prefills a span's positions, also when it prefills held
    // tokens again. An archive entry keeps its own (Entry::pics).
    std::vector<Pic> want, held;
    long n_pfx_made = 0, n_pfx_used = 0;
    long n_saved = 0, n_loaded = 0, n_dropped = 0, n_skipped = 0;
    int nocache = 0;
    long steps = 0;            // the next start reuses nothing (one shot; cache_prompt false)
    // [dsv4-steer] activation steering (src/steer.h; QE_STEER / QE_STEER_DIR / QE_STEER_DEFAULT read at dsv4_create):
    // the loaded vectors, the server default, their info JSON; sel = the next start's selection (qe_set_steering_ex),
    // hsel = the held sequence's (its K/V, its prompt-end snapshot). Every reuse (held, snapshot, archive, shared
    // prefix, resume, probe) needs hsel / the entry's sel == sel; the engine runs with hsel (apply)
    std::vector<qsteer::SteerSpec> sv;
    int sdef = -1;
    std::string sinfo = "{\"default\": null, \"vectors\": [], \"dropped\": []}";
    SteerSel sel, hsel;
    // [dsv4-rel6-sched] DSV4_STATS=1 (benches): decode pass statistics summed over dsv4_step calls (as dsv4_run's spec
    // job reports them); off by default (the step then passes no timer struct, as before)
    bool stats = getenv("DSV4_STATS") && atoi(getenv("DSV4_STATS")) == 1;
    double st_ms = 0, st_lane = 0, st_route = 0, st_hostb = 0, st_laneb = 0;
    long st_pass = 0, st_tok = 0;
    DraftSlots dst;   // [dsv4-draft-stats] decode steps, drafts verified / accepted per server slot (qe_draft_stats)
};
// The reuse rules themselves are in dsv4_reuse.h ([dsv4-rel1-arch] the whole sequence or its prompt-end snapshot; with
// pictures only as far as they agree). Here: the states as that header sees them
Conv held_conv(const H* h) {   // the held conversation; its snapshot counts when the engine still has it
    return Conv{&h->toks, h->next, &h->snap, !h->snap.empty() && snap_pos(h->e) == (int)h->snap.size(), &h->held};
}
Conv entry_conv(const H::Entry& e) { return Conv{&e.toks, e.next, &e.snap, e.snap_ok != 0, &e.pics}; }
Prompt want_prompt(const H* h, const int* ids, int n) { return Prompt{ids, n, &h->want}; }
// [dsv4-vision] the prompt ids[0, n) as the engine may take it: every id inside the vocabulary (none ever indexes a
// token table from outside it) and the pictures of `want` on their spans (whole: a full prompt; else a prompt part,
// which a span may run past). "" = fine
std::string prompt_check(H* h, const int* ids, int n, bool whole) {
    if (!dsv4vis::ids_ok(ids, n, V)) return "a token id outside the vocabulary";
    if (h->want.empty()) return "";
    const dsv4vis::Geo* g = vision_geo(h->e);
    if (g == nullptr) return "pictures without image input";
    return dsv4vis::pics_check(h->want, ids, n, g->image_token, whole, true);   // (fed next: every picture with its rows)
}
double meminfo_gib(const char* key) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    double v = -1;
    const size_t kl = strlen(key);
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, key, kl) && line[kl] == ':') {
            v = atof(line + kl + 1) / (1024.0 * 1024.0);
            break;
        }
    fclose(f);
    return v;
}
// the archive's floor: it gives memory back before the engine's memory guard (DSV4_GUARD_GIB, 8 GiB, freeing up to
// + 4) drops expert host copies: guard + 4 + max(4 GiB, 3 % of RAM)
double arch_floor_gib() {
    static const double g = getenv("DSV4_GUARD_GIB") ? atof(getenv("DSV4_GUARD_GIB")) : 8.0;
    static const double tot = meminfo_gib("MemTotal");
    return g + 4.0 + std::max(4.0, 0.03 * std::max(0.0, tot));
}
// [dsv4-rel4-p2] host bytes of an entry: its blob + the engine's host copy of its compressed K/V (0 while in VRAM)
// ([dsv4-vision] + the rows of its pictures, which the entry keeps alive)
size_t ebytes(H* h, const H::Entry& e) {
    return e.blob.size() + (e.rid ? seq_res_host(h->e, e.rid) : 0) + dsv4reuse::pics_bytes(e.pics);
}
size_t arch_host(H* h) {   // the archive's host bytes (blobs + the engine's host copies of parked K/V)
    double hm = 0;
    seq_res_info(h->e, nullptr, nullptr, &hm, nullptr);
    // [dsv4-vision] + the picture rows its entries keep alive (entries of one conversation share them: each buffer once),
    // so --archive-gib bounds them too
    std::vector<const std::vector<Pic>*> pl;
    for (const H::Entry& e : h->arch)
        if (!e.pics.empty()) pl.push_back(&e.pics);
    return h->arch_bytes + (size_t)(hm * 1e6) + (pl.empty() ? 0 : dsv4reuse::pics_bytes_unique(pl));
}
void arch_drop_front(H* h, const char* why) {
    H::Entry& e = h->arch.front();
    fprintf(stderr, "[dsv4] archive: dropped a conversation of %zu tokens (%.1f MB, %s); %zu left\n", e.toks.size(),
            ebytes(h, e) / 1e6, why, h->arch.size() - 1);
    h->arch_bytes -= e.blob.size();
    if (e.rid) seq_res_free(h->e, e.rid);
    h->arch.pop_front();
    h->n_dropped++;
}
// host memory pressure: LRU entries go while MemAvailable is below the floor
void arch_pressure(H* h) {
    double av = meminfo_gib("MemAvailable");
    const double fl = arch_floor_gib();
    if (av >= 0 && av < fl && h->e) {   // [dsv4-rel5-p3] the engine's cache of free pinned buffers goes before any entry
        seq_res_trim(h->e);
        av = meminfo_gib("MemAvailable");
    }
    while (!h->arch.empty() && av >= 0 && av < fl) {
        const double b = ebytes(h, h->arch.front()) / (double)(1 << 30);
        arch_drop_front(h, "host memory pressure");
        av += b;
    }
    // review rel4 M1: the engine's host copies of evicted K/V count against --archive-gib too
    while (!h->arch.empty() && arch_host(h) / (double)(1 << 30) > h->arch_cap_gib) arch_drop_front(h, "archive full");
    // review rel5 M2: the engine's cache of free pinned buffers fits in what the archive leaves under its cap
    double cmb = 0;
    if (h->e) seq_res_hostinfo(h->e, nullptr, &cmb, nullptr);
    if (cmb > 0 && (arch_host(h) + cmb * 1e6) / (double)(1 << 30) > h->arch_cap_gib) seq_res_trim(h->e);
}
// [dsv4-pf-band] no conversation is held (the engine moved to another sequence or holds a half pass)
void hold_clear(H* h) {
    h->toks.clear();
    h->next = -1;
    h->snap.clear();
    h->held.clear();
    h->live = 0;
}
// [dsv4-pf-band] the call in flight is over or lost: no band, the engine holds none
void band_lost(H* h) {
    if (prefill_band(h->e)) prefill_drop(h->e);
    h->band = H::Band();
}
// [dsv4-pf-band] the active sequence is a band's: parked into the band slot (not the archive). true = it was (or it is
// gone: a park that failed drops the band, logged; the call then answers -8)
bool band_park(H* h) {
    if (!h->band.on || h->band.rid || prefill_band(h->e) != 1) return false;
    int rid = 0;
    try {
        rid = seq_park(h->e, h->band.blob);
    } catch (const std::bad_alloc&) {
        rid = 0;
    }
    if (rid == 0) {
        fprintf(stderr, "[dsv4] prefill band: its sequence could not be parked: dropped (the prompt starts again)\n");
        prefill_drop(h->e);
        h->band.blob.clear();
        h->band.rid = -1;   // (lost: dsv4_prefill_more answers -8)
    } else {
        h->band.rid = rid;
    }
    h->toks.clear();
    h->next = -1;
    h->snap.clear();
    h->held.clear();
    h->live = 0;
    return true;
}
// the active sequence into the archive (before the engine moves to another one). Entries it supersedes (a prefix of
// it) go; LRU entries make room; a save that cannot fit even with the archive empty evicts nothing and is skipped
void arch_save_active(H* h, int skip_rid = 0) {
    if (band_park(h)) return;   // [dsv4-pf-band]
    if (h->arch_cap_gib <= 0 || h->toks.empty()) return;
    std::vector<int> seq = h->toks;
    arch_pressure(h);
    // [dsv4-rel4-p2] parked: the compressed K/V stays in the VRAM pool
    // ([dsv4-vision] + the rows of its pictures, which the entry will keep alive; counted as new even where another
    // entry already shares them: an upper bound)
    const size_t seq_need = seq_bytes(h->e, true);
    const size_t need = seq_need ? seq_need + dsv4reuse::pics_bytes(h->held) : 0;
    const double av = meminfo_gib("MemAvailable");
    // review rel4 M4: skip_rid = the entry being restored (left the archive; its host copy goes with the unpark)
    auto held_now = [&] {
        const size_t a = arch_host(h), s = skip_rid ? seq_res_host(h->e, skip_rid) : 0;
        return a > s ? a - s : 0;
    };
    const size_t held = held_now();
    const double room = std::min(h->arch_cap_gib, (av < 0 ? h->arch_cap_gib : av - arch_floor_gib()) +
                                                      held / (double)(1 << 30));
    if (need == 0 || need / (double)(1 << 30) > room) {
        if (need) {
            h->n_skipped++;
            fprintf(stderr, "[dsv4] archive: a conversation of %zu tokens (%.1f MB) not kept: %.2f GiB room\n", seq.size(),
                    need / 1e6, room);
        }
        return;
    }
    for (auto it = h->arch.begin(); it != h->arch.end();) {   // superseded: its tokens are a prefix of this one
        // ([dsv4-steer] only an entry of the same steering: another one's K/V is not this conversation's)
        // ([dsv4-vision] and of the same pictures: an entry computed from another picture is no prefix of this one)
        if (!it->live && !it->pfx && it->sel == h->hsel && dsv4reuse::supersedes(entry_conv(*it), seq, h->held)) {
            h->arch_bytes -= it->blob.size();
            if (it->rid) seq_res_free(h->e, it->rid);
            it = h->arch.erase(it);
        } else {
            ++it;
        }
    }
    while (!h->arch.empty() && (held_now() + need) / (double)(1 << 30) > room)
        arch_drop_front(h, "archive full");
    H::Entry e;
    bool snap_pre = false;
    try {   // review rel1 L: an allocation failure skips the save (degrade), never escapes the C API
        snap_pre = snap_pos(h->e) == (int)h->snap.size();   // (before the park resets the engine)
        if ((e.rid = seq_park(h->e, e.blob)) == 0) return;   // (the engine holds no sequence after a park)
    } catch (const std::bad_alloc&) {
        h->n_skipped++;
        fprintf(stderr, "[dsv4] archive: no host memory for a conversation of %zu tokens: not kept\n", seq.size());
        return;
    }
    e.toks.swap(seq);
    e.next = h->next;
    e.sel = h->hsel;    // [dsv4-steer]
    e.live = h->live;   // [dsv4-rel6-sched]
    h->live = 0;
    e.snap = h->snap;
    e.snap_ok = !h->snap.empty() && snap_pre;
    e.pics.swap(h->held);   // [dsv4-vision] the pictures go with the conversation (the park reset the engine's list)
    h->held.clear();
    h->toks.clear();   // [dsv4-rel4-p2] parked: the engine holds no sequence now
    h->next = -1;
    h->snap.clear();
    h->arch_bytes += e.blob.size();
    h->arch.push_back(std::move(e));
    h->n_saved++;
}
// review rel4 M2: entries whose parked K/V the engine dropped under memory pressure leave the archive
void arch_prune(H* h) {
    for (auto it = h->arch.begin(); it != h->arch.end();)
        if (it->rid && !seq_res_alive(h->e, it->rid)) {
            h->arch_bytes -= it->blob.size();
            seq_res_free(h->e, it->rid);
            it = h->arch.erase(it);
            h->n_dropped++;
        } else {
            ++it;
        }
}
// [dsv4-steer] the engine's passes run with this selection (no-op when unchanged)
void apply(H* h, const SteerSel& s) { set_steer(h->e, s.vec, s.mode, s.lo, s.hi, s.scale); }
}  // namespace

extern "C" {
// args: "--gguf DIR [--ctx N] [--dspark 0|1] ..."; null on a bad argument (message on stderr)
void* dsv4_create(const char* args) {
    qe_diag::install_fatal_handler();  // a native backtrace on SIGSEGV & co. (issue #3, #83), then Python's faulthandler
    H* h = new H();
    h->o.dspark = 1;
    h->o.dspark_tau = 0.5f;    // measured best (R16-R23 duel config)
    h->o.car_margin = -1.f;    // cache-aware routing off with DSpark (measured)
    // [dsv4-dec7-mg] user 11-17: opt-in routing margin (approximates the routing: a cold expert choice within the
    // margin of a resident one is swapped for it, so a different expert runs); DSV4_ROUTE_MARGIN=<value>, --car-margin
    // in the args wins; default off
    if (const char* rm = getenv("DSV4_ROUTE_MARGIN"); rm && *rm) {   // review mg L1: a finite value in (0, 1], else off
        char* end = nullptr;
        const float v = strtof(rm, &end);
        if (end != rm && *end == 0 && std::isfinite(v) && v > 0.f && v <= 1.f) h->o.car_margin = v;
        else if (!(end != rm && *end == 0 && v <= 0.f))
            fprintf(stderr, "dsv4_create: DSV4_ROUTE_MARGIN=%s ignored (a value in (0, 1]; <= 0 = off)\n", rm);
    }
    // [dsv4-rel2-dropw] the R8 adaptive top-k (drop a 5th / 6th choice whose weight is below drop_w; lossy; default 0 = off):
    // DSV4_DROP_W=<value in [0, 1.5]> (0 = exact routing), --drop-w in the args wins
    if (const char* dw = getenv("DSV4_DROP_W"); dw && *dw) {
        char* end = nullptr;
        const float v = strtof(dw, &end);
        if (end != dw && *end == 0 && std::isfinite(v) && v >= 0.f && v <= 1.5f) h->o.drop_w = v;
        else fprintf(stderr, "dsv4_create: DSV4_DROP_W=%s ignored (a value in [0, 1.5]; 0 = exact routing)\n", dw);
    }
    h->o.maxctx = 32768;
    std::string err;
    if (!capi_parse(args, h->o, err)) {
        fprintf(stderr, "dsv4_create: %s\n", err.c_str());
        delete h;
        return nullptr;
    }
    if (h->o.car_margin >= 0.f)   // review mg M2: approximate routing is never silent
        fprintf(stderr, "dsv4_create: routing margin %.3f ON: approximate routing (a cold expert choice within the margin of a "
                        "resident one is replaced by it)\n", h->o.car_margin);
    if (h->o.drop_w > 0.f)   // review dsv4_rel2 rel2b L2: lossy routing is never silent either
        fprintf(stderr, "dsv4_create: drop_w %.3f ON: adaptive top-k (a 5th / 6th expert choice below this weight is left "
                        "out: lossy)\n", h->o.drop_w);
    {   // --tier-reset 0|1 (default 0)
        std::istringstream is(args ? args : "");
        std::string a, v;
        while (is >> a)
            if (a == "--tier-reset" && (is >> v)) h->tier_reset = atoi(v.c_str());
            else if (a == "--archive-gib" && (is >> v)) h->arch_cap_gib = std::max(0.0, atof(v.c_str()));
    }
    try {   // [dsv4-steer] vectors first (a refused QE_STEER / QE_STEER_DEFAULT fails before the long load)
        h->sv = qsteer::steer_load_env(D, NL, h->o.gguf_model, &h->sdef);
        h->sinfo = qsteer::steer_info_json(h->sv, h->sdef);
        for (auto& v : h->sv) fprintf(stderr, "[dsv4] %s\n", v.log_line().c_str());
        if (qsteer::steer_select(h->sv, h->sdef, -2, 1.f, -1, -1, -1, &h->sel) != 0) h->sel = SteerSel();
    } catch (const std::exception& ex) {
        fprintf(stderr, "dsv4_create: %s\n", ex.what());
        delete h;
        return nullptr;
    }
    h->e = create(h->o);
    if (h->e && !h->sv.empty()) {
        const std::vector<float> w = qsteer::steer_pack(h->sv);
        const std::string why = set_steer_vectors(h->e, w.data(), (int)h->sv.size());
        if (!why.empty()) {
            fprintf(stderr, "dsv4_create: steering: %s\n", why.c_str());
            destroy(h->e);
            delete h;
            return nullptr;
        }
    }
    if (h->e) h->o.maxctx = engine_max_ctx(h->e);   // [dsv4-rel8-ctxcap] a load that could not map it all capped it
    if (h->e) set_lz_seed(h->e, h->tier_reset != 0);   // [dsv4-rel8-giveback] review rel8 M1
    if (h->e) seq_res_floor(h->e, arch_floor_gib());   // review rel4 M1: evictions keep host copies above the archive's floor
    set_car(h->e, h->o.car_margin);
    set_dspark(h->e, -1, h->o.dspark_tau);
    return h;
}
void dsv4_destroy(void* p) {
    H* h = (H*)p;
    if (!h) return;
    h->wait();
    destroy(h->e);
    delete h;
}
int dsv4_vocab() { return V; }
int dsv4_eos() { return EOS; }
int dsv4_max_ctx(void* p) { return ((H*)p)->o.maxctx; }
// temperature <= 0: greedy; top_k 0: 64 (the sampler's candidates)
void dsv4_set_sampling(void* p, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    ((H*)p)->wait();
    set_sampling(((H*)p)->e, temperature, top_p, top_k, min_p, seed);
}
// tokens the engine already holds that prefix ids (the reusable part of a new prompt)
int dsv4_common_prefix(void* p, const int* ids, int n) {
    H* h = (H*)p;
    int k = 0;
    const int m = (int)h->toks.size();
    while (k < m && k < n && h->toks[k] == ids[k]) k++;
    return k == m ? k : 0;   // only a whole-sequence prefix continues (no truncation inside the KV)
    // ([dsv4-pf15-cone]: after a coned prefill the upper layers' window K/V is valid only on the last positions; a
    //  partial-prefix continuation would need a re-prefill: keep it whole-sequence or reset)
}
// start a turn: ids = the whole prompt; reuses the held sequence when it is a prefix (reuse_out: tokens reused).
// Returns the first generated token (sampled with the current parameters), -1 on a context overflow.
static int start_impl(H* h, const int* ids, int n, int* reuse_out, bool part) {
    h->wait();
    const int hint = h->pfx_hint;   // [dsv4-rel6-xprefix] one shot, cleared before any return (review rel6x L1)
    h->pfx_hint = 0;
    // [dsv4-xcall] one shot too; a dsv4_start ends the prompt (its head row is the reply's first token)
    static const bool noxcall = getenv("DSV4_NOXCALL") != nullptr;   // off-switch
    const int follow = part && !noxcall ? h->pf_follow : 0;
    h->pf_follow = 0;
    const int band_ms = h->band.on ? 0 : h->pf_band_ms;   // [dsv4-pf-band] one shot; one band at a time
    if (h->band.on && h->pf_band_ms > 0) h->band_n[1]++;
    h->pf_band_ms = 0;
    if (n < 1 || n + 16 > h->o.maxctx) return -1;   // (before anything moves: the held sequence stays)
    // [dsv4-vision] -6: a token id outside the vocabulary, or pictures that do not sit on this prompt's image tokens
    if (const std::string bad = prompt_check(h, ids, n, !part); !bad.empty()) {
        fprintf(stderr, "[dsv4] prompt refused: %s\n", bad.c_str());
        h->nocache = 0;   // (one shot, as on every other way out of a start)
        return -6;
    }
    const Prompt pr = want_prompt(h, ids, n);
    if (part && h->hsel == h->sel && dsv4reuse::part_held(held_conv(h), pr)) {
        if (reuse_out) *reuse_out = n;   // [dsv4-rel6-sched] this part is held already
        h->nocache = 0;   // (review rel6 L2)
        return 0;
    }
    h->last_src = 0;
    // [dsv4-rel6-xprefix] a second prompt with the same shared part (>= 1,024 tokens) as a conversation held or archived
    // (not a request in service, not a prefix entry): that part is fed on its own first and kept as a prefix entry
    bool shared_seen = false;
    if (hint >= 1024 && hint < n && h->arch_cap_gib > 0 && !h->nocache) {
        // (review rel6x M1: requests in service count too: only their tokens are compared)
        // ([dsv4-vision] and the same pictures within the shared part)
        shared_seen = h->hsel == h->sel && dsv4reuse::shares_prefix(held_conv(h), pr, hint);   // [dsv4-steer] same steering only
        for (auto& e : h->arch)
            if (!shared_seen && !e.pfx && e.sel == h->sel && dsv4reuse::shares_prefix(entry_conv(e), pr, hint)) shared_seen = true;
        // review rel6x M2 / L6: split only when an entry of about this size can be kept (after LRU evictions of idle
        // conversations): ~3.3 KB per token of compressed K/V + index keys and ~24 MB of window rings
        const double av = meminfo_gib("MemAvailable");
        const double room = std::min(h->arch_cap_gib, av < 0 ? h->arch_cap_gib : av - arch_floor_gib() + arch_host(h) / (double)(1 << 30));
        if ((3400.0 * hint + 24e6) / (double)(1 << 30) > room) shared_seen = false;
    }
    if (h->nocache) {   // [dsv4-rel1-arch] cache_prompt false: a fresh prefill (the held conversation is kept first)
        h->nocache = 0;
        arch_save_active(h);
        reset(h->e);
        h->toks.clear();
        h->next = -1;
        h->snap.clear();
        h->live = 0;
    } else if (h->arch_cap_gib > 0) {   // [dsv4-rel1-arch] the conversation with the longest reusable part
        int mode = 0;
        // [dsv4-rel6-sched] review rel6 H1: a conversation of a request still in service is never reused by another
        // prompt (it would be rewound or extended under that request): it goes to the archive, the prompt starts fresh
        // [dsv4-steer] the held one (and its snapshot) only with the same steering
        // [dsv4-vision] and only as far as its pictures are this prompt's (reuse_len; the archive's entries below too)
        const int ka = h->live || h->hsel != h->sel ? 0 : dsv4reuse::reuse_len(held_conv(h), pr, &mode);
        arch_prune(h);   // review rel4 M2: K/V dropped under memory pressure
        auto best = h->arch.end();
        int kb = ka;
        for (auto it = h->arch.begin(); it != h->arch.end(); ++it) {
            if (it->live || it->sel != h->sel) continue;   // [dsv4-steer]
            int m2 = 0;
            const int k2 = dsv4reuse::reuse_len(entry_conv(*it), pr, &m2);
            if (k2 > kb) kb = k2, best = it;
        }
        if (best != h->arch.end() && best->pfx) {   // [dsv4-rel6-xprefix] loaded from the prefix entry (it stays, LRU touch)
            std::list<H::Entry> keep;   // review rel6x L3: out of the list while the held one is saved (no copy; bytes stay counted)
            keep.splice(keep.end(), h->arch, best);
            arch_save_active(h);
            H::Entry& pe = keep.front();
            apply(h, pe.sel);   // [dsv4-steer] (= sel)
            const int lr = seq_load(h->e, pe.blob);
            if (lr == (int)pe.toks.size()) {
                h->toks = pe.toks;
                h->held = pe.pics;   // [dsv4-vision]
                set_images(h->e, h->held);
                h->hsel = pe.sel;
                h->next = -1;
                h->snap.clear();
                h->live = 0;
                h->n_pfx_used++;
                h->last_src = 3;
                h->arch.splice(h->arch.end(), keep);
            } else if (lr == -4) {   // [kb-dsv4-ctxgrow] no VRAM for its rows now: the entry stays, a fresh prefill
                h->arch.splice(h->arch.end(), keep);
                reset(h->e);
                h->toks.clear();
                h->next = -1;
                h->snap.clear();
                h->live = 0;
            } else {   // review rel6x L2: a broken entry leaves the archive
                fprintf(stderr, "[dsv4] archive: a shared prefix of %zu tokens did not load: dropped\n", pe.toks.size());
                h->arch_bytes -= pe.blob.size();
                h->n_dropped++;
                reset(h->e);
                h->toks.clear();
                h->next = -1;
                h->snap.clear();
                h->live = 0;
            }
        } else if (best != h->arch.end()) {
            H::Entry e = std::move(*best);
            h->arch_bytes -= e.blob.size();
            h->arch.erase(best);
            arch_save_active(h, e.rid);
            apply(h, e.sel);   // [dsv4-steer] (= sel)
            // [dsv4-rel4-p2] (seq_unpark drops the id when it fails)
            const int lr = e.rid ? seq_unpark(h->e, e.blob, e.rid) : seq_load(h->e, e.blob);
            if (lr == (int)e.toks.size()) {
                h->toks.swap(e.toks);
                h->held.swap(e.pics);   // [dsv4-vision]
                set_images(h->e, h->held);
                h->hsel = e.sel;
                h->next = e.next;
                h->snap.swap(e.snap);
                if (!e.snap_ok) h->snap.clear();
                h->live = e.live;
                h->n_loaded++;
                h->last_src = 3;
            } else if (lr == -4) {   // [kb-dsv4-ctxgrow] no VRAM for its rows now: the entry stays (review kb M3)
                h->arch_bytes += e.blob.size();
                h->arch.push_back(std::move(e));
                reset(h->e);
                h->toks.clear();
                h->next = -1;
                h->snap.clear();
            } else {   // not this engine's blob (never expected): a fresh sequence
                fprintf(stderr, "[dsv4] archive: restore failed (%zu tokens; its K/V was dropped under memory pressure): re-prefill\n",
                        e.toks.size());
                reset(h->e);
                h->toks.clear();
                h->next = -1;
                h->snap.clear();
            }
        } else if (ka == 0) {
            arch_save_active(h);   // another conversation: the held one is kept before the reset below
        }
    }
    if (h->live || (h->hsel != h->sel && (!h->toks.empty() || !h->snap.empty()))) {   // review rel6 H1: a request in
        // service whose save was skipped: never reused by this prompt; [dsv4-steer] a held one of another steering (its
        // save skipped or the archive off) neither, nor its prompt-end snapshot (kept after a failed trim; review H1)
        reset(h->e);
        h->toks.clear();
        h->next = -1;
        h->snap.clear();
        h->live = 0;
    }
    h->hsel = h->sel;   // [dsv4-steer] what the engine holds from here on is computed with this request's steering
    apply(h, h->sel);
    // the held sequence continues when the prompt extends all of it; a pending token (emitted, not fed yet) must equal
    // the prompt's next one; nothing new = a regenerate (the last token's step runs again). [dsv4-vision] And only as
    // far as its pictures are this prompt's (also with the archive off, or when its save was skipped above)
    int k = dsv4reuse::held_continues(held_conv(h), pr);
    // [dsv4-srv-pesnap] the held sequence does not continue (or less than the snapshot): the last prompt's end state,
    // when this prompt extends it (a next turn without the earlier reasoning, a regenerate, an edited reply)
    const int P = (int)h->snap.size();
    // ([dsv4-vision] the snapshot is the last prompt with its pictures: the same rule)
    if (dsv4reuse::snap_serves(held_conv(h), pr, k)) {
        if (snap_restore(h->e) == P) {
            h->toks = h->snap;
            k = P;
        } else {
            k = 0;
        }
    }
    if (k == 0) {
        reset(h->e);
        h->toks.clear();
    }
    h->next = -1;
    // [dsv4-vision] from here on the engine's sequence is a prefix of this prompt: its pictures are this prompt's (the
    // reused part was computed from the same ones: every reuse rule above asks for that). The engine gets the list
    // before any row is fed; the prompt-end snapshot marked below is of the same pictures
    h->held = h->want;
    set_images(h->e, h->held);
    const int k_reused = k;   // (reported: the shared part fed here is not reused)
    if (shared_seen && k < hint) {   // [dsv4-rel6-xprefix] the shared part on its own (its prefill ends there: every layer valid)
        if (band_ms > 0) h->band_n[0]++;   // [dsv4-pf-band] (that part is prefilled without cuts: counted)
        std::vector<int> pre(ids + k, ids + hint);
        (void)prefill(h->e, pre);
        h->toks.insert(h->toks.end(), pre.begin(), pre.end());
        h->next = -1;
        k = hint;
        H::Entry pe;
        try {
            snap_mark(h->e, 0);   // review rel6x L4: no stale prompt-end snapshot in the entry (snap_mark(n - 1) follows)
            const double need = seq_bytes(h->e, false) / (double)(1 << 30);
            auto room = [&] {
                const double av = meminfo_gib("MemAvailable");
                return std::min(h->arch_cap_gib - arch_host(h) / (double)(1 << 30), av < 0 ? 1e9 : av - arch_floor_gib());
            };
            // review rel6x M2: idle conversations (LRU, not in service, not shared prefixes) make room
            for (auto it = h->arch.begin(); it != h->arch.end() && need > room();) {
                if (it->live || it->pfx) { ++it; continue; }
                fprintf(stderr, "[dsv4] archive: dropped a conversation of %zu tokens for a shared prefix\n", it->toks.size());
                h->arch_bytes -= it->blob.size();
                if (it->rid) seq_res_free(h->e, it->rid);
                it = h->arch.erase(it);
                h->n_dropped++;
            }
            if (need <= room() && seq_save(h->e, pe.blob) > 0) {
                pe.toks = h->toks;
                pe.pfx = 1;
                pe.sel = h->sel;   // [dsv4-steer]
                pe.pics = dsv4vis::pics_cut(h->want, hint);   // [dsv4-vision] the pictures inside the shared part
                h->arch_bytes += pe.blob.size();
                h->arch.push_back(std::move(pe));
                h->n_pfx_made++;
                arch_pressure(h);
            }
        } catch (const std::bad_alloc&) {   // no host memory: no prefix entry (degrade)
        }
    }
    std::vector<int> rest(ids + k, ids + n);
    static const bool nopesnap = getenv("DSV4_NOPESNAP") && atoi(getenv("DSV4_NOPESNAP")) == 1;   // off-switch
    if (!nopesnap && !part) snap_mark(h->e, n - 1);   // [dsv4-srv-pesnap] this prompt's end state (n - 1 >= k: rest >= 1 token)
    const int t = prefill(h->e, rest, nullptr, nullptr, follow, band_ms);
    if (t == kPfMore) {   // [dsv4-pf-band] the pass stopped at a cut: dsv4_prefill_more continues this call
        H::Band& B = h->band;
        B = H::Band();
        B.on = true;
        B.part = part;
        B.ids.assign(ids, ids + n);
        B.k_reused = k_reused;
        B.src = k_reused == 0 ? 0 : h->last_src == 3 ? 3 : k_reused == P && P > 0 ? 2 : 1;
        B.pics = h->held;
        B.sel = h->hsel;
        h->toks.clear();   // (no reusable hold while the pass is half done)
        h->next = -1;
        h->snap.clear();
        h->held.clear();
        h->live = 0;
        h->last_src = B.src;
        if (reuse_out) *reuse_out = k_reused;
        return kPfMore;
    }
    h->toks.insert(h->toks.end(), rest.begin(), rest.end());
    h->next = part ? -1 : t;   // [dsv4-rel6-sched] a prompt part: every token fed, nothing pending (the next part extends it)
    if (snap_pos(h->e) == n - 1) h->snap.assign(ids, ids + n - 1);
    else h->snap.clear();
    if (reuse_out) *reuse_out = k_reused;
    if (k_reused == 0) h->last_src = 0;
    else if (h->last_src != 3) h->last_src = k_reused == P && P > 0 ? 2 : 1;   // (review rel6x L5)
    return part ? 0 : t;
}
// [kb-dsv4-ctxgrow] a prefill whose context K/V cannot grow (CtxNoRoom, thrown before its rows moved): this request
// fails with -2; the engine keeps what it held at the throw (h->toks: a reusable prefix, no pending token)
// [dsv4-xcall] a CtxNoRoom thrown inside the re-prefill that completes a pending prompt part (xcone_flush) leaves the
// engine empty: the hold is gone then (the next start re-prefills)
static void hold_check(H* h) {
    if (engine_pos(h->e) == (int)h->toks.size()) return;
    h->toks.clear();
    h->next = -1;
    h->snap.clear();
}
static int start_safe(H* h, const int* ids, int n, int* reuse_out, bool part) {
    try {
        return start_impl(h, ids, n, reuse_out, part);
    } catch (const CtxNoRoom& ex) {
        // (review kb M3: the throw came before the prefill moved anything: the engine still holds h->toks, which stays
        // a reusable hold; only the prompt-end snapshot mark is dropped)
        fprintf(stderr, "[dsv4] request failed: %s\n", ex.what());
        hold_check(h);
        snap_mark(h->e, 0);
        h->next = -1;
        h->snap.clear();
        h->live = 0;
        h->last_src = 0;
        if (reuse_out) *reuse_out = 0;
        return -2;
    } catch (const PrefillAborted&) {
        // [srv-disconnect] the client left mid-prefill: prefill() stopped at a chunk start, so the engine holds a valid
        // prefix (the reused part + the chunks done; after a chunk that skipped layers 21-39 the state is pending,
        // xpend_until, which the next prefill continues or completes, as after a prompt part): it stays a reusable hold
        // (review disconnect H1: a reset lost the conversation the prompt extended, a resend re-prefilled all of it)
        const std::vector<int>& et = engine_tokens(h->e);
        if ((int)et.size() == engine_pos(h->e)) {
            h->toks = et;
        } else {   // (never expected: no hold)
            reset(h->e);
            h->toks.clear();
        }
        snap_mark(h->e, 0);
        h->next = -1;
        h->snap.clear();
        h->live = 0;
        h->last_src = 0;
        if (reuse_out) *reuse_out = 0;
        return -5;
    }
}
// [srv-disconnect] the cancel flag of the prompt the next dsv4_start / dsv4_prefill_part prefills (nullptr = none): read
// before every prefill chunk; non-zero stops the prefill there and the call returns -5 (the engine holds the prefix done)
void dsv4_set_abort(void* p, const int* flag) { set_prefill_abort(((H*)p)->e, flag); }
// [dsv4-vision] image input (--vision 1; the engine runs the vision tower). The call shape is upstream PR #159's
// (wannagoxuf); the list it fills is the next call's, not a state of the handle.
// dsv4_vision_info: 1 = image input is on; out[8] = patch size, aligner merge, max image tokens per picture, min pixels,
// image token id, row width, 0, 0 (the tower's container config: the server sizes its pictures from it).
int dsv4_vision_info(void* p, int* out) {
    const dsv4vis::Geo* g = vision_geo(((H*)p)->e);
    if (g == nullptr) return 0;
    if (out) {
        const int v[8] = {g->patch, g->merge, g->max_tokens, g->min_pixels, g->image_token, g->out, 0, 0};
        memcpy(out, v, sizeof v);
    }
    return 1;
}
// dsv4_add_image: one picture of the prompt the next dsv4_reusable / dsv4_prefill_part / dsv4_start / dsv4_resume call
// carries, in prompt order. start = the position of its span's first token in that prompt (the span: n_h * (n_w + 1) + 2
// positions, all the image token; n_h x n_w = the picture's patch grid merged merge x merge, rounded up); rgb = height x
// width x 3 bytes, row-major, both sides multiples of the patch size. The tower encodes it here unless the encoder
// cache (by picture fingerprint) or a conversation still holds its rows (a server encodes ahead with
// dsv4_encode_image, so this call normally finds them); the engine's held sequence is not touched.
// 0 = added; -1 = image input is off; -2 = the picture is refused (its sides, more than the max image tokens, a span
// that overlaps the one before it); -3 = the encode failed or its rows are not finite (the reason is on stderr, as for
// every call here).
// The list stays until dsv4_clear_images: a request sets it once and it serves each of that request's calls; the
// caller sets another request's list before that request's calls.
// dsv4_add_image_fp: the same with the picture's fingerprint from the caller (fp = the 16 bytes dsv4_image_fp writes
// for these pixels: the first 16 of SHA-256 over width | height as 4 bytes little endian each | the pixels; a server
// computes it once per picture, off the engine's thread, instead of the engine hashing the pixels at every call).
// rgb may be null: the picture is then known by its fingerprint and span only. That is all dsv4_reusable needs (a
// probe encodes nothing and reads no pixels); a dsv4_start / dsv4_prefill_part with such a picture is refused (-6).
static int add_image(H* h, int start, int width, int height, const dsv4vis::ImgFp* fp, const uint8_t* rgb) {
    h->wait();
    Pic pic;
    int code = 0;
    std::string why;
    try {
        why = vision_encode(h->e, width, height, rgb, fp, &pic, &code);
    } catch (const std::bad_alloc&) {
        why = "no host memory for the picture's rows", code = 3;
    }
    if (why.empty()) {
        pic.start = start;
        if (!dsv4vis::span_fits(h->want, dsv4vis::Span{start, pic.n_h, pic.n_w}))
            why = "its span at " + std::to_string(start) + " is out of order or overlaps the picture before it", code = 2;
    }
    if (!why.empty()) {
        fprintf(stderr, "[dsv4] dsv4_add_image (%d x %d at %d): %s\n", width, height, start, why.c_str());
        return -code;
    }
    h->want.push_back(std::move(pic));
    return 0;
}
int dsv4_add_image(void* p, int start, int width, int height, const uint8_t* rgb) {
    if (rgb == nullptr) return -2;
    return add_image((H*)p, start, width, height, nullptr, rgb);
}
int dsv4_add_image_fp(void* p, int start, int width, int height, const uint8_t* fp16, const uint8_t* rgb) {
    if (fp16 == nullptr) return -2;
    const dsv4vis::ImgFp fp = dsv4vis::fp_from(fp16);
    return add_image((H*)p, start, width, height, &fp, rgb);
}
// the fingerprint of a picture's pixels (16 bytes -> fp16): what dsv4_add_image computes itself
void dsv4_image_fp(int width, int height, const uint8_t* rgb, uint8_t* fp16) {
    if (width <= 0 || height <= 0 || rgb == nullptr || fp16 == nullptr) return;
    dsv4vis::fp_bytes(dsv4vis::img_fp(width, height, rgb, (size_t)width * (size_t)height * 3), fp16);
}
// dsv4_encode_image: encodes a picture ahead of the prompt that carries it and holds its rows for that prompt, so the
// dsv4_add_image of the prompt finds them and the thread that drives the handle never runs the tower (350 ms for a
// 1,024-token picture, during which no other request would get a token). It and dsv4_release_image are the calls a
// second thread may make while another thread is inside any other call on the handle: they read no list of the
// handle and touch only the tower, the encoder cache and the table of held rows, all locked. fp16 as for
// dsv4_add_image_fp (null: computed here).
// 0 = encoded (here, earlier, or by a call that ran at the same time) and HELD: the rows stay, whatever the encoder
// cache keeps (also with --vision-cache-mib 0), until dsv4_release_image(fp16); every 0 needs its release, held twice
// is released twice. 1 = encoded but not held: --vision-pin-mib (512 MiB of rows by default) is full; the rows live
// by the cache's rules and a prompt that no longer finds them encodes in dsv4_add_image as before; nothing to
// release. -1 = image input is off; -2 = the picture is refused; -3 = the encode failed or its rows are not finite.
// The caller must be out of these calls before dsv4_destroy.
int dsv4_encode_image(void* p, int width, int height, const uint8_t* fp16, const uint8_t* rgb) {
    H* h = (H*)p;
    if (rgb == nullptr) return -2;
    Pic pic;
    int code = 0;
    bool held = false;
    std::string why;
    try {
        if (fp16 != nullptr) {
            const dsv4vis::ImgFp fp = dsv4vis::fp_from(fp16);
            why = vision_encode(h->e, width, height, rgb, &fp, &pic, &code, true, &held);
        } else why = vision_encode(h->e, width, height, rgb, nullptr, &pic, &code, true, &held);
    } catch (const std::bad_alloc&) {
        why = "no host memory for the picture's rows", code = 3;
    }
    if (!why.empty()) {
        fprintf(stderr, "[dsv4] dsv4_encode_image (%d x %d): %s\n", width, height, why.c_str());
        return -code;
    }
    return held ? 0 : 1;
}
// dsv4_release_image: the request that a dsv4_encode_image returned 0 for is over (finished, failed, cancelled): its
// hold on the rows ends. 1 = released; 0 = nothing was held under this fingerprint. Any thread.
int dsv4_release_image(void* p, const uint8_t* fp16) {
    if (fp16 == nullptr) return 0;
    return vision_release(((H*)p)->e, dsv4vis::fp_from(fp16)) ? 1 : 0;
}
// dsv4_clear_images: the next call carries no pictures (a text prompt). The held conversation and the archive keep theirs
void dsv4_clear_images(void* p) { ((H*)p)->want.clear(); }
// dsv4_vision_stats: out[4] = pictures encoded, encoder cache hits, encoder cache MB, encode ms (sum); 0 = image input off
int dsv4_vision_stats(void* p, double* out) {
    H* h = (H*)p;
    if (vision_geo(h->e) == nullptr) return 0;
    long enc = 0, hits = 0;
    double mb = 0, ms = 0;
    vision_info(h->e, &enc, &hits, &mb, &ms);
    if (out) out[0] = (double)enc, out[1] = (double)hits, out[2] = mb, out[3] = ms;
    return 1;
}
// dsv4_vision_counters: up to n values into out, the number written returned (0 = image input off): pictures encoded,
// encoder cache hits, encoder cache MB, encode ms (sum) as dsv4_vision_stats; then pictures encoded ahead
// (dsv4_encode_image), calls of dsv4_add_image that found neither the rows nor a finished encode and ran the tower or
// waited for it on the calling thread (the fallback: 0 when every picture was encoded ahead), and the ms those took;
// then the pictures held for their requests now (dsv4_encode_image without its dsv4_release_image yet) and their MB.
// Any thread.
int dsv4_vision_counters(void* p, double* out, int n) {
    H* h = (H*)p;
    if (vision_geo(h->e) == nullptr || out == nullptr || n <= 0) return 0;
    long enc = 0, hits = 0, ahead = 0, inl = 0, held = 0;
    double mb = 0, ms = 0, inl_ms = 0, held_mb = 0;
    vision_info(h->e, &enc, &hits, &mb, &ms);
    vision_counts(h->e, &ahead, &inl, &inl_ms, &held, &held_mb);
    const double v[9] = {(double)enc, (double)hits, mb, ms, (double)ahead, (double)inl, inl_ms, (double)held, held_mb};
    const int k = std::min(n, 9);
    for (int i = 0; i < k; i++) out[i] = v[i];
    return k;
}
int dsv4_start(void* p, const int* ids, int n, int* reuse_out) { return start_safe((H*)p, ids, n, reuse_out, false); }
// [dsv4-rel6-sched] chunked prefill: feed the prompt prefix ids[0, n) (reusing what the engine or the archive holds, as
// dsv4_start) without a pending token and without the prompt-end snapshot; a later dsv4_start / dsv4_prefill_part of a
// longer prompt continues it. 0 = done, -1 = context overflow
int dsv4_prefill_part(void* p, const int* ids, int n, int* reuse_out) { return start_safe((H*)p, ids, n, reuse_out, true); }
// [dsv4-xcall] the next dsv4_prefill_part's prompt goes on for n more tokens, all fed by later dsv4_prefill_part /
// dsv4_start calls (not by a step): its tail may skip layers 21-39 (the cone across chunks, order-only as within one
// call). A wrong count costs a re-prefill of the held tokens, never a wrong state. DSV4_NOXCALL=1 off
void dsv4_prefill_follow(void* p, int n) { ((H*)p)->pf_follow = std::max(0, n); }
// [dsv4-pf-band] banded prefill. dsv4_prefill_budget(ms): the next dsv4_start / dsv4_prefill_part / dsv4_prefill_more may
// stop its prefill pass at a layer boundary of the pass's band plan (bands of about ms of modelled time; one shot, 0 =
// no cut; ignored while another call's band is in flight). A call that stopped returns -7 (more): its prompt is
// neither held nor reusable, *reuse_out already says what it reused, and only dsv4_prefill_more continues it; between
// the two any other call may run (dsv4_resume and dsv4_step of other conversations, other prompts): the band's
// sequence is parked aside, never in the archive. dsv4_prefill_more returns what the call would have (the first
// token of a dsv4_start, 0 for a part), -7 again, -2 (no VRAM for its context; no hold), -5 (the abort flag: no hold),
// -8 (the band was lost: its parked K/V dropped under memory pressure or not parked: the prompt starts again from
// what the cache holds), -1 (no band in flight). dsv4_prefill_drop: the band goes (a cancelled request)
void dsv4_prefill_budget(void* p, int ms) { ((H*)p)->pf_band_ms = std::max(0, ms); }
// [dsv4-pf-band] the stopped pass's first position (the positions held before it: a cancel then keeps them), -1 = no
// band in flight
int dsv4_prefill_band_pos(void* p) { return ((H*)p)->band.on ? prefill_band_pos(((H*)p)->e) : -1; }
// [dsv4-pf-band] the rows buffer at start (a server with --prefill-band-ms): mib > 0 that size, < 0 DSV4_PFBAND_ROWS_MIB
// (default 400: the rows of a ~4,700-row pass), 0 none. The first band then does not pin it inside its gap
void dsv4_prefill_band_reserve(void* p, int mib) {
    H* h = (H*)p;
    h->wait();
    if (mib < 0) {
        mib = 400;
        if (const char* v = getenv("DSV4_PFBAND_ROWS_MIB")) {
            char* e = nullptr;
            const long x = strtol(v, &e, 10);
            if (e != v && *e == 0 && x >= 0 && x <= (1 << 20)) mib = (int)x;
            else fprintf(stderr, "[dsv4] DSV4_PFBAND_ROWS_MIB=%s ignored (MiB, 0 .. 1048576)\n", v);
        }
    }
    if (mib > 0) prefill_band_reserve(h->e, (size_t)mib << 20);
}
// [dsv4-pf-band] out[n] (n <= 8) = bands yielded, calls banded, bands lost, calls not banded for
// their held part (DSV4_PFBAND_MAX_HELD), cancels between bands that finished the pass to keep a hold (the abort flag in
// a continuation, or a release between two calls; a release of a pass at 0 is only a release), prompts whose shared prefix
// part ran without cuts, calls not banded because another band was in flight, bands released between two calls.
// Returns the number written
int dsv4_band_info(void* p, long* out, int n) {
    H* h = (H*)p;
    long e[5] = {};
    prefill_band_counts(h->e, e);
    const long v[8] = {e[0], e[1], e[2] + h->band_n[3], e[3], e[4] + h->band_n[4], h->band_n[0], h->band_n[1], h->band_n[2]};
    const int k = std::max(0, std::min(n, 8));
    for (int i = 0; i < k; i++) out[i] = v[i];
    return k;
}
static int more_finish(H* h, int t) {   // the call's end, as start_impl's
    H::Band B = std::move(h->band);
    h->band = H::Band();
    const int n = (int)B.ids.size();
    h->toks = B.ids;   // (the engine holds the whole prompt now)
    h->held = B.pics;
    h->hsel = B.sel;
    h->next = B.part ? -1 : t;
    if (snap_pos(h->e) == n - 1) h->snap.assign(B.ids.begin(), B.ids.end() - 1);
    else h->snap.clear();
    h->live = 0;
    h->last_src = B.src;
    return B.part ? 0 : t;
}
static int more_impl(H* h, int bms) {
    H::Band& B = h->band;
    if (B.rid < 0) {   // (its park failed)
        h->band_n[3]++;
        band_lost(h);
        hold_check(h);
        return -8;
    }
    if (B.rid > 0) {   // parked: the active conversation goes to the archive, the band's sequence comes back
        arch_save_active(h);
        // review band F4: a save that was skipped (no room, a failed park) left h's view of the held conversation as it
        // was, while the unpark below replaces the engine's sequence: no hold stays, whatever happens next
        hold_clear(h);
        apply(h, B.sel);
        const int rid = B.rid;
        const int lr = seq_unpark(h->e, B.blob, rid);
        B.blob.clear();
        B.rid = 0;
        if (lr < 0 || prefill_band(h->e) != 1) {
            fprintf(stderr, "[dsv4] prefill band: its parked sequence did not come back (%s): the prompt starts again\n",
                    lr == -4 ? "no VRAM for its rows now" : "its K/V was dropped under memory pressure");
            h->band_n[3]++;
            band_lost(h);
            reset(h->e);
            hold_clear(h);
            return -8;
        }
        set_images(h->e, B.pics);   // [dsv4-vision] (the unpark's reset emptied the engine's list)
    } else if (prefill_band(h->e) != 1) {   // (the engine dropped it: a reset)
        band_lost(h);
        hold_check(h);
        return -8;
    }
    h->hsel = B.sel;
    apply(h, B.sel);
    const int t = prefill_resume(h->e, bms);
    if (t == kPfMore) {
        hold_clear(h);   // (as start_impl's -7: the engine holds a half pass, nothing reusable)
        return kPfMore;
    }
    if (t == kPfLost) {   // no buffers for its rows (the engine dropped it and holds nothing)
        band_lost(h);
        hold_clear(h);
        return -8;
    }
    if (t == -1 && prefill_band(h->e) == 0 && !B.part) {   // (never expected: no band at the engine)
        band_lost(h);
        hold_check(h);
        return -8;
    }
    return more_finish(h, t);
}
int dsv4_prefill_more(void* p, int* reuse_out) {
    H* h = (H*)p;
    h->wait();
    const int bms = h->pf_band_ms;
    h->pf_band_ms = 0;
    if (!h->band.on) return -1;
    if (reuse_out) *reuse_out = h->band.k_reused;
    try {
        return more_impl(h, bms);
    } catch (const CtxNoRoom& ex) {   // (prefill_resume dropped the band and reset the engine: no hold)
        fprintf(stderr, "[dsv4] request failed: %s\n", ex.what());
        band_lost(h);
        hold_check(h);
        snap_mark(h->e, 0);
        h->next = -1;
        h->snap.clear();
        h->live = 0;
        h->last_src = 0;
        return -2;
    } catch (const PrefillAborted&) {
        // [srv-disconnect] between two bands: no hold (the engine was reset). At a later chunk start of the same call:
        // the engine holds the prefix done (no band any more), which stays a reusable hold, as start_safe keeps it
        const std::vector<Pic> pics = h->band.pics;
        const SteerSel sel = h->band.sel;
        band_lost(h);
        const std::vector<int>& et = engine_tokens(h->e);
        if (!et.empty() && (int)et.size() == engine_pos(h->e)) {
            h->toks = et;
            h->held = pics;
            h->hsel = sel;
        } else {
            reset(h->e);
            h->toks.clear();
            h->held.clear();
        }
        snap_mark(h->e, 0);
        h->next = -1;
        h->snap.clear();
        h->live = 0;
        h->last_src = 0;
        return -5;
    } catch (...) {   // review band F10: any other failure: no band, no hold, then the error goes on as elsewhere
        band_lost(h);
        reset(h->e);
        hold_clear(h);
        throw;
    }
}
void dsv4_prefill_drop(void* p) {
    H* h = (H*)p;
    h->wait();
    if (!h->band.on) return;
    h->band_n[2]++;
    // a pass after a held part (the conversation the prompt extends, earlier chunks of the call)
    // finishes without cuts and the call's tokens stay held, as start_safe keeps a cancelled prompt's prefix; the layers
    // below the cut hold rows past the held part, so there is no shorter hold to fall back to. A pass at 0: dropped
    const int s = prefill_band_pos(h->e);
    if (s > 0 && h->band.rid >= 0) {
        fprintf(stderr, "[dsv4] prefill band: released between two bands: the pass finishes, %d held positions stay\n", s);
        try {
            const int r = more_impl(h, 0);
            if (r >= 0 || r == -1) {
                h->live = 0;
                h->band_n[4]++;   // (a release that finished the pass to keep a hold: counted with the cancels)
                return;
            }
        } catch (const std::exception& ex) {
            fprintf(stderr, "[dsv4] prefill band: finishing the released pass failed (%s): no hold\n", ex.what());
            band_lost(h);
            reset(h->e);
            hold_clear(h);
            return;
        }
        if (!h->band.on) return;   // (lost: band_lost ran, nothing held)
    } else {
        fprintf(stderr, "[dsv4] prefill band: released between two bands: dropped (%s)\n",
                h->band.rid < 0 ? "its park had failed" : "a pass at position 0: nothing held before it");
    }
    const bool active = h->band.rid == 0;
    band_lost(h);   // (active: the engine is reset with it)
    if (active) {
        h->toks.clear();
        h->next = -1;
        h->snap.clear();
        h->held.clear();
        h->live = 0;
    }
}
// [dsv4-rel6-sched] time-sliced service: make the conversation whose tokens + pending next token are exactly ids[0, n)
// the active one, without any prefill: the next dsv4_step feeds the pending token as if the conversation had never
// left (the held one goes to the archive). 1 = active (held already, or restored from the archive), 0 = not there
// (the caller continues with dsv4_start(ids), a re-prefill of what is not reusable)
int dsv4_resume(void* p, const int* ids, int n) {
    H* h = (H*)p;
    h->wait();
    if (n < 1) return 0;
    if (!dsv4vis::ids_ok(ids, n, V)) return 0;   // [dsv4-vision] (no id outside the vocabulary reaches a table)
    // [dsv4-vision] a resume makes a conversation active as it is: only one computed from this request's pictures
    const Prompt pr = want_prompt(h, ids, n);
    if (h->hsel == h->sel && dsv4reuse::resumes(held_conv(h), pr)) return 1;   // [dsv4-steer] the same steering only
    if (h->arch_cap_gib <= 0) return 0;
    arch_prune(h);
    for (auto it = h->arch.begin(); it != h->arch.end(); ++it) {
        if (it->sel != h->sel || !dsv4reuse::resumes(entry_conv(*it), pr)) continue;
        H::Entry e = std::move(*it);
        h->arch_bytes -= e.blob.size();
        h->arch.erase(it);
        arch_save_active(h, e.rid);
        apply(h, e.sel);   // [dsv4-steer]
        const int lr = e.rid ? seq_unpark(h->e, e.blob, e.rid) : seq_load(h->e, e.blob);
        if (lr == (int)e.toks.size()) {
            h->toks.swap(e.toks);
            h->held.swap(e.pics);   // [dsv4-vision]
            set_images(h->e, h->held);
            h->hsel = e.sel;
            h->next = e.next;
            h->snap.swap(e.snap);
            if (!e.snap_ok) h->snap.clear();
            h->live = e.live;
            h->n_loaded++;
            h->last_src = 3;
            return 1;
        }
        if (lr == -4) {   // [kb-dsv4-ctxgrow] no VRAM for its rows now: the entry stays, the caller re-prefills (review kb M3)
            h->arch_bytes += e.blob.size();
            h->arch.push_back(std::move(e));
            reset(h->e);
            h->toks.clear();
            h->next = -1;
            h->snap.clear();
            h->live = 0;
            return 0;
        }
        fprintf(stderr, "[dsv4] archive: resume failed (%zu tokens; its K/V was dropped under memory pressure)\n", e.toks.size());
        reset(h->e);
        h->toks.clear();
        h->next = -1;
        h->snap.clear();
        h->live = 0;
        h->n_dropped++;   // (review rel6 L3)
        return 0;
    }
    return 0;
}
// [dsv4-srv-stop] the reply ended before the last tokens the engine took (a stop string): keep the first `keep`
// tokens of the held sequence (prompt + reply, the last one as the next input). Returns 1 when the engine could move
// back exactly, 0 when it could not: then the hold is dropped (the next prompt continues from the snapshot or
// re-prefills)
int dsv4_trim(void* p, int keep) {
    H* h = (H*)p;
    h->wait();
    std::vector<int> seq = h->toks;
    if (h->next >= 0) seq.push_back(h->next);
    if (keep >= (int)seq.size()) return 1;
    if (keep >= 1 && trim(h->e, keep - 1)) {
        h->next = seq[keep - 1];
        seq.resize(keep - 1);
        h->toks.swap(seq);
        if (snap_pos(h->e) != (int)h->snap.size()) h->snap.clear();
        return 1;
    }
    h->toks.clear();   // dsv4_common_prefix of an empty hold is 0: the snapshot or a re-prefill
    h->next = -1;
    return 0;
}
int dsv4_snap_pos(void* p) { return ((H*)p)->snap.empty() ? -1 : (int)((H*)p)->snap.size(); }
// one step: feeds the pending token, writes up to cap new tokens (DSpark: 1 + accepted drafts) to out, returns the
// count (0 = the context is full). [dsv4-dec3-cap]: the pass itself accepts at most cap tokens, so the held sequence
// never runs past what the caller keeps at max_tokens (it broke the next turn's prefix reuse)
int dsv4_step(void* p, int* out, int cap) {
    H* h = (H*)p;
    h->wait();
    if (cap <= 0) return 0;   // (review dec3 L2: nothing fed, toks stays in step with the engine)
    if (++h->steps % 32 == 0) arch_pressure(h);   // review rel1 M2: also during a long reply (before the expert guard)
    if (h->next < 0 || (int)h->toks.size() + 16 > h->o.maxctx) return 0;
    apply(h, h->hsel);   // [dsv4-steer] the held sequence's steering (a probe may have changed sel)
    std::vector<int> got;
    try {   // [kb-dsv4-ctxgrow] -2: the context K/V cannot grow (thrown before the pass moved anything: the hold stays)
        if (h->stats) {
            StepTimes tm;
            decode_spec(h->e, h->next, got, &tm, cap);
            h->st_ms += tm.total, h->st_lane += tm.cpu, h->st_route += tm.wait_route, h->st_hostb += tm.host_bytes;
            h->st_laneb += tm.lane_bytes, h->st_pass += tm.npass, h->st_tok += (long)got.size();
        } else {
            decode_spec(h->e, h->next, got, nullptr, cap);
        }
    } catch (const CtxNoRoom& ex) {
        fprintf(stderr, "[dsv4] request failed: %s\n", ex.what());
        hold_check(h);
        return -2;
    }
    h->toks.push_back(h->next);
    int n = 0;
    for (size_t i = 0; i < got.size() && n < cap; i++) out[n++] = got[i];
    {   // [dsv4-draft-stats] this step on the slot the server named: n tokens = the accepted drafts + 1
        bool lk = false;
        const int nd = spec_drafted(h->e, &lk);
        h->dst.add(n, nd, lk);
    }
    for (int i = 0; i + 1 < n; i++) h->toks.push_back(out[i]);   // all but the last are inputs already fed
    h->next = n ? out[n - 1] : -1;
    return n;
}
// [shared-srv] grammar-constrained decode (server/dsv4_engine.py): one plain step that feeds the pending token and
// writes the step's logits [V] to out (returns V; 0 = nothing pending or the context is full); the caller picks the
// next token from them (its mask, its sampling) and sets it with dsv4_set_next
int dsv4_step_logits(void* p, float* out) {
    H* h = (H*)p;
    h->wait();
    if (++h->steps % 32 == 0) arch_pressure(h);
    if (h->next < 0 || (int)h->toks.size() + 16 > h->o.maxctx) return 0;
    apply(h, h->hsel);   // [dsv4-steer]
    try {
        decode_logits_plain(h->e, h->next, out);
    } catch (const CtxNoRoom& ex) {   // [kb-dsv4-ctxgrow] as dsv4_step: -2, nothing fed
        fprintf(stderr, "[dsv4] request failed: %s\n", ex.what());
        hold_check(h);
        return -2;
    }
    h->toks.push_back(h->next);
    h->next = -1;
    return V;
}
// [shared-srv] the pending token when none is: after dsv4_step_logits, or after a dsv4_prefill_part of a prompt
// without its last token (that token is then fed by the next step). 1 = set, 0 = refused (one is pending, bad id)
int dsv4_set_next(void* p, int t) {
    H* h = (H*)p;
    h->wait();
    if (h->next >= 0 || t < 0 || t >= V) return 0;
    if (h->band.on && h->band.rid == 0) return 0;   // [dsv4-pf-band] the active sequence is half a pass
    h->next = t;
    return 1;
}
int dsv4_pos(void* p) { return (int)((H*)p)->toks.size(); }
// [dsv4-rel9] the held run lies above the base context: into the archive so the loan can go back (exact restore on the
// conversation's next turn). Archive off / a save that did not fit: tried once per held length, nothing logged again
// (review M1). A hold the C API already dropped (failed trim) is released in the engine.
static void park_for_giveback(H* h, const char* why) {
    if (h->band.on) return;   // [dsv4-pf-band] a call in flight (its band active or parked): not between requests
    if (h->toks.empty()) {
        reset(h->e);
        return;
    }
    if (h->arch_cap_gib <= 0 || h->toks.size() == h->park_failed) return;
    const size_t n = h->toks.size();
    arch_save_active(h);
    if (!h->toks.empty()) {
        h->park_failed = n;
        fprintf(stderr, "[dsv4] context: the held conversation (%zu tokens) not parked (%s): the loan stays until it leaves\n", n, why);
        return;
    }
    h->park_failed = 0;
    fprintf(stderr, "[dsv4] context: the held conversation (%zu tokens) to the archive %s (context give-back)\n", n, why);
}
// [dsv4-rel-tierreset]: the end of a request (after its last step): with --tier-reset 1 the dynamic tier goes back to
// its post-load state in the background (off the response; the next call waits for it). Returns the previous reset's ms
double dsv4_end_request(void* p) {
    H* h = (H*)p;
    h->wait();
    arch_pressure(h);   // [dsv4-rel1-arch]
    const double last = h->rt_ms;
    // dsv4_rel_review re-review M1 (long after longer): a held run above the base keeps the loan through the tier reset;
    // parked first, the reset gives it back and refills the seeds (the next turn restores the entry exactly)
    if (h->tier_reset && lz_held_above(h->e, false)) park_for_giveback(h, "before the tier reset");
    if (h->tier_reset) h->rt = std::thread([h] { h->rt_ms = tier_reset(h->e); });
    return last;
}
// [dsv4-rel1-arch] archive state: entries, bytes; the last start's source (0 none, 1 held, 2 snapshot, 3 archive);
// counters saved / loaded / dropped / skipped
int dsv4_archive_info(void* p, double* bytes, int* last_src, long* cnt4) {
    H* h = (H*)p;
    if (bytes) *bytes = (double)arch_host(h);
    if (last_src) *last_src = h->last_src;
    if (cnt4) cnt4[0] = h->n_saved, cnt4[1] = h->n_loaded, cnt4[2] = h->n_dropped, cnt4[3] = h->n_skipped;
    return (int)h->arch.size();
}
// [dsv4-rel4-p2] the compressed K/V pool: parked conversations whose K/V is in VRAM, their MB per card, the engine's host
// copies (MB); counters activated in place / moved on the device / restored from host / evicted to host / dropped
int dsv4_kvpool_info(void* p, double* vram_mb, double* host_mb, long* cnt5) {
    int n = 0;
    seq_res_info(((H*)p)->e, &n, vram_mb, host_mb, cnt5);
    return n;
}
// [dsv4-rel5-p3] host buffers of evicted K/V: pinned MB (in use + cache), cache MB; reused / new pinned / new pageable
void dsv4_kvhost_info(void* p, double* pinned_mb, double* cache_mb, long* cnt3) {
    seq_res_hostinfo(((H*)p)->e, pinned_mb, cache_mb, cnt3);
}
// between requests: give host memory back when MemAvailable is low (the server calls it about once a second)
void dsv4_archive_pressure(void* p) { arch_pressure((H*)p); }
// [dsv4-rel8-giveback] between requests (no request in service): a stale lazy-context loan goes back to the pool with
// the experts restored, off any request's TTFT. 1 = the context buffers are at their base
int dsv4_ctx_idle(void* p) {
    H* h = (H*)p;
    h->wait();
    // rel8 open item: the idle give-back could not run while the long conversation was still the held one; after the hold
    // time it goes to the archive first (exact restore on its next turn), then the loan goes back
    if (!h->live && lz_held_above(h->e, true)) park_for_giveback(h, "idle");
    return ctx_idle(h->e);
}
// the next dsv4_start reuses nothing (a fresh prefill; the held conversation goes to the archive first)
void dsv4_set_nocache(void* p) { ((H*)p)->nocache = 1; }
void dsv4_reset(void* p) {
    H* h = (H*)p;
    h->wait();
    band_lost(h);   // [dsv4-pf-band]
    reset(h->e);
    h->toks.clear();
    h->next = -1;
    h->snap.clear();
    h->live = 0;
    h->held.clear();   // [dsv4-vision] no conversation, no pictures (want is the next call's: dsv4_clear_images empties it)
}
// [dsv4-rel6-sched] the held conversation belongs to request `id` (> 0) while it is in service: no other prompt reuses
// it (review rel6 H1); dsv4_end_live(id) when the request ends, wherever its conversation is (held or archived)
void dsv4_set_live(void* p, int id) { ((H*)p)->live = id; }
void dsv4_end_live(void* p, int id) {
    H* h = (H*)p;
    if (id <= 0) return;
    if (h->live == id) h->live = 0;
    for (auto& e : h->arch)
        if (e.live == id) e.live = 0;
}
// [dsv4-rel6-sched] tokens of ids a dsv4_start would reuse (held conversation, its snapshot or the archive; requests in
// service excluded), without changing anything (review rel6 H2: a chunked prompt starts after them)
int dsv4_reusable(void* p, const int* ids, int n) {
    H* h = (H*)p;
    h->wait();
    if (n < 1) return 0;
    // [dsv4-vision] the length the next start will really reuse: the pictures gate it here as there (reuse_len)
    const Prompt pr = want_prompt(h, ids, n);
    int m = 0, k = h->live || h->hsel != h->sel ? 0 : dsv4reuse::reuse_len(held_conv(h), pr, &m);
    if (h->arch_cap_gib > 0)   // [dsv4-steer] entries of the next start's steering only
        for (auto& e : h->arch)
            if (!e.live && e.sel == h->sel && (!e.rid || seq_res_alive(h->e, e.rid))) k = std::max(k, dsv4reuse::reuse_len(entry_conv(e), pr, &m));
    return k;
}
// [dsv4-rel6-xprefix] the next dsv4_start / dsv4_prefill_part: its first `n` tokens are a part other prompts may share
// (the system message); counters: prefix entries made / used
void dsv4_set_prefix_hint(void* p, int n) { ((H*)p)->pfx_hint = std::max(0, n); }
void dsv4_prefix_info(void* p, long* made, long* used) {
    if (made) *made = ((H*)p)->n_pfx_made;
    if (used) *used = ((H*)p)->n_pfx_used;
}
// [dsv4-steer] activation steering, the server's tier-10 calls (server/steering.py SteeringMixin): the next start's
// vector (index in qe_steer_info, -1 off, -2 the server default with its defaults), scale, mode (-1 default / 0 add /
// 1 project), layers lo..hi (-1 -1: the mode's default). 0 = set, -1 = refused (unchanged)
int qe_set_steering_ex(void* p, int vec, float scale, int mode, int lo, int hi) {
    H* h = (H*)p;
    return qsteer::steer_select(h->sv, h->sdef, vec, scale, mode, lo, hi, &h->sel);
}
int qe_set_steering(void* p, int vec, float scale) { return qe_set_steering_ex(p, vec, scale, -1, -1, -1); }
const char* qe_steer_info(void* p) { return ((H*)p)->sinfo.c_str(); }
// [dsv4-draft-stats] the draft counters the server reads for every engine (server/engine_stats.py: draft_n /
// draft_n_accepted in a response's timings, the [stats] SpecDecoding line). The engine serves its requests in turns on
// one sequence, so the server names the slot whose dsv4_step calls follow; qe_draft_stats: out[5] = {decode steps,
// DSpark drafts verified, accepted, lookup drafts verified, accepted} of a slot since dsv4_create (dsv4_draft_stats.h)
void dsv4_draft_slot(void* p, int slot) { ((H*)p)->dst.bind(slot); }
void qe_draft_stats(void* p, int slot, long long* out) { ((H*)p)->dst.read(slot, out); }
// [dsv4-rel6-sched] DSV4_STATS=1: out7 = passes, tokens, pass ms, CPU lane ms, route wait ms, host GB read, lane GB
// (sums since the start); 0 = statistics off
int dsv4_stats(void* p, double* out7) {
    H* h = (H*)p;
    if (!h->stats) return 0;
    const double v[7] = {(double)h->st_pass, (double)h->st_tok, h->st_ms, h->st_lane, h->st_route, h->st_hostb / 1e9, h->st_laneb / 1e9};
    for (int i = 0; i < 7; i++) out7[i] = v[i];
    return 1;
}
}
