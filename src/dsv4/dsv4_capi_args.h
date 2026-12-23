#pragma once
// The C API's argument string (dsv4_create) -> Options: the dsv4_run flags that make sense in a server. In its own
// header so that a CPU unit can run it (tests/dspark_args_unit.cpp); used by dsv4_capi.cpp only.
// [dsv4-dspark-iq] moved here from dsv4_capi.cpp as it was, plus --dspark-name and --dspark-iq; [dsv4-dspark-n]
// plus --dspark-n.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>

#include "dsv4.h"
#include "dspark_fmt.h"

namespace dsv4 {

inline bool capi_parse(const char* args, Options& o, std::string& err) {
    std::istringstream is(args ? args : "");
    std::string a;
    auto nx = [&](std::string& v) { return (bool)(is >> v); };
    while (is >> a) {
        std::string v;
        if (!nx(v)) { err = "missing value for " + a; return false; }
        if (a == "--gguf") o.gguf_model = v;
        else if (a == "--dspark-dir") o.dspark_dir = v;
        else if (a == "--dspark-name") {   // [dsv4-dspark-iq] a file stem in the drafter dir (e.g. dspark-xs2)
            if (!(err = dsp_stem_check(v)).empty()) return false;
            o.dspark_name = v;
        }
        else if (a == "--dspark-iq") {   // [dsv4-dspark-iq] 1 = run a drafter's i-quant experts natively (opt-in)
            if (!(err = dsp_parse_iq(v, &o.dspark_iq)).empty()) return false;
        }
        else if (a == "--cache-dir") o.cache_dir = v;
        else if (a == "--profile") o.profile = v;
        else if (a == "--ctx") o.maxctx = atoi(v.c_str());
        else if (a == "--ctx-static") o.ctx_static = std::max(0, atoi(v.c_str()));   // [dsv4-rel8-ctxdef]
        else if (a == "--kv-pool-mib") o.kv_pool_mib = std::max(0, atoi(v.c_str()));   // [dsv4-rel4-p2]
        else if (a == "--dspark") o.dspark = atoi(v.c_str());
        else if (a == "--dspark-n") {   // [dsv4-dspark-n] drafts verified per pass (dsv4_run's flag; the engine clamps
            // to 1 .. 5, so a value outside is refused here instead of running as another one)
            if (v.size() != 1 || v[0] < '1' || v[0] > '5') {
                err = "--dspark-n: a whole number from 1 to 5 (drafts verified per pass)";
                return false;
            }
            o.dspark_n = v[0] - '0';
        }
        else if (a == "--dspark-tau") o.dspark_tau = (float)atof(v.c_str());
        else if (a == "--car-margin") o.car_margin = (float)atof(v.c_str());
        else if (a == "--drop-w") {   // [dsv4-rel2-dropw] 0 = exact routing (all 6); review dsv4_rel2 rel2b L1: validated
            char* end = nullptr;
            const float dv = strtof(v.c_str(), &end);
            if (end == v.c_str() || *end != 0 || !std::isfinite(dv) || dv < 0.f || dv > 1.5f) {
                err = "--drop-w: a value in [0, 1.5] (0 = exact routing)";
                return false;
            }
            o.drop_w = dv;
        }
        else if (a == "--cpu-threads") o.cpu_threads = atoi(v.c_str());
        else if (a == "--dyn-window") o.dyn_window = atoi(v.c_str());   // [dsv4-rel6-sched] tests: -1 = frozen tier
        else if (a == "--reserve-gb") o.reserve_gb = atof(v.c_str());
        else if (a == "--chunk") o.chunk = atoi(v.c_str());
        else if (a == "--host-budget-gib") o.host_budget_gib = atof(v.c_str());
        // [dsv4-vision] image input (default off: nothing of it is read)
        else if (a == "--vision") o.vision = atoi(v.c_str()) != 0;
        else if (a == "--vision-dir") o.vision_dir = v;
        else if (a == "--vision-resident") o.vision_resident = atoi(v.c_str()) != 0;
        else if (a == "--vision-card") o.vision_card = atoi(v.c_str());
        else if (a == "--vision-cache-mib") o.vision_cache_mib = std::max(0, atoi(v.c_str()));
        else if (a == "--vision-pin-mib") o.vision_pin_mib = std::max(0, atoi(v.c_str()));
        else if (a == "--tier-reset" || a == "--archive-gib") continue;   // (read by dsv4_create)
        else { err = "unknown argument " + a; return false; }
    }
    if (o.gguf_model.empty()) { err = "--gguf DIR is required"; return false; }
    return true;
}

}  // namespace dsv4
