// Native PM4 launches for HIP kernels on gfx11 (tested on gfx1101 only).  Loaded with HSA_TOOLS_LIB=<this library>; without that it does nothing.
//
// ROCr's queue interception hands over the AQL packets HIP writes.  A run of plain kernel dispatches becomes one indirect buffer of PM4 commands behind a
// vendor packet: a dependent launch costs about 1.5 us that way against 2.8 us from a HIP graph.  Anything not understood stays an AQL packet.
//   STRATA_PM4_MIN_RUN  shortest run that is converted (4)       STRATA_PM4_MAX_RUN  longest run in one buffer (512)
// A job of one thread whose first argument is OVERLAP is a mark, not work (engine: pm4_overlap): it is left out, and the job after it starts without waiting
// for the one before.  Without this library the mark runs as an empty job and the order stays strict.
//   STRATA_PM4_TIMES=<file>  (off when unset) the card's clock before and after every converted job, written to <file>.<pid> with the kernels' names
//                        in <file>.<pid>.kern; read by bench/idle.py.  STRATA_PM4_TIMES_MAX: records kept (4194304), later jobs are not timed.
//   STRATA_PM4_LIMIT    stop after this many converted jobs (0: never)     STRATA_PM4_STATS=1  counts at exit
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_api_trace.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <atomic>
#include <cxxabi.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
namespace {
CoreApiTable core; AmdExtTable amd;
long env(const char* n, long d) { const char* v = getenv(n); return v && *v ? atol(v) : d; }
long min_run = 4, max_run = 512, limit = 0; bool stats = false, regs_first = false;
std::atomic<uint64_t> n_conv{0}, n_disp{0}, n_runs{0}, n_other{0}, w_sig{0}, w_scr{0}, w_prop{0}, w_short{0}, w_grid{0}, n_wait{0}, n_nobar{0}, n_over{0};

struct Desc { uint32_t grp, prv, kas, r0; int64_t entry; uint32_t r1[5], rsrc3, rsrc1, rsrc2; uint16_t prop, pre; uint32_t r2; };
static_assert(sizeof(Desc) == 64);
struct Kern { bool ok; uint64_t pc; uint32_t rsrc1, rsrc2, rsrc3; uint16_t prop; };
std::mutex kern_mu; std::unordered_map<uint64_t, Kern> kerns;
const Kern& kern(uint64_t obj) {
    std::lock_guard<std::mutex> g(kern_mu);
    auto it = kerns.find(obj); if (it != kerns.end()) return it->second;
    static hsa_ven_amd_loader_1_01_pfn_t ld{}; static bool have = core.hsa_system_get_major_extension_table_fn(HSA_EXTENSION_AMD_LOADER, 1, sizeof ld, &ld) == HSA_STATUS_SUCCESS;
    Kern k{}; const void* h = nullptr;
    if (have && ld.hsa_ven_amd_loader_query_host_address((const void*) obj, &h) == HSA_STATUS_SUCCESS && h) {
        Desc d; memcpy(&d, h, 64);
        k = {true, obj + (uint64_t) d.entry, d.rsrc1 | (1u << 20), d.rsrc2, d.rsrc3, d.prop};   // PRIV: gfx11's context save needs it (as tinygrad)
        const uint32_t users = (d.prop & 2 ? 2 : 0) + (d.prop & 8 ? 2 : 0);
        k.ok = !(d.prop & ~(0x2 | 0x8 | 0x400)) && !d.pre && !(k.pc & 255) && ((d.rsrc2 >> 1) & 31) == users && !(d.rsrc2 & 1);
    }
    return kerns.emplace(obj, k).first->second;
}

// Job times (STRATA_PM4_TIMES).  One record per job or other packet, in the order they were handed over.
enum : uint16_t { F_AQL = 1, F_DRAIN = 2, F_LIGHT = 4, F_FULL = 8, F_OVER = 16, F_NOBAR = 32, F_PACKET = 64, F_SIGNAL = 128 };   // F_PACKET: not a dispatch
struct Rec { uint64_t host, kobj; uint32_t ib, gx, gy, gz; uint16_t wx, wy, wz, flags; uint32_t lds; uint16_t queue, ready; };
static_assert(sizeof(Rec) == 48);
struct Times {
    Rec* rec = nullptr; volatile uint64_t* ts = nullptr; size_t cap = 0; std::atomic<size_t> n{0}; std::atomic<uint32_t> ibs{0}, queues{0};
    FILE* out = nullptr; FILE* names = nullptr; size_t done = 0; std::mutex mu; std::unordered_map<uint64_t, bool> known;
    std::vector<hsa_executable_t> exes; std::mutex exe_mu; hsa_agent_t gpu{};
    uint32_t* marks = nullptr; std::atomic<uint32_t> mark{0};
}* tim = nullptr;
uint64_t now() { uint64_t t = 0; core.hsa_system_get_info_fn(HSA_SYSTEM_INFO_TIMESTAMP, &t); return t; }
// The index of a new record, or SIZE_MAX when the table is full.
size_t record(uint16_t queue, const void* pkt, uint32_t ib, uint16_t flags) {
    const size_t i = tim->n.fetch_add(1); if (i >= tim->cap) return SIZE_MAX;
    Rec& r = tim->rec[i]; const auto& a = *(const hsa_kernel_dispatch_packet_t*) pkt;
    r = Rec{}; r.host = now(); r.ib = ib; r.queue = queue; r.flags = flags;
    if ((a.header & 0xff) == HSA_PACKET_TYPE_KERNEL_DISPATCH) {
        r.kobj = a.kernel_object; r.gx = a.grid_size_x; r.gy = a.grid_size_y; r.gz = a.grid_size_z; r.wx = a.workgroup_size_x; r.wy = a.workgroup_size_y; r.wz = a.workgroup_size_z; r.lds = a.group_segment_size;
        if (a.completion_signal.handle) r.flags |= F_SIGNAL;
    } else {
        r.flags |= F_PACKET; const uint32_t ty = a.header & 0xff; const auto& b = *(const hsa_barrier_and_packet_t*) pkt;   // F_SIGNAL: a barrier that waits for signals
        if (ty == HSA_PACKET_TYPE_BARRIER_AND || ty == HSA_PACKET_TYPE_BARRIER_OR) for (auto x : b.dep_signal) if (x.handle) r.flags |= F_SIGNAL;
    }
    __atomic_store_n(&r.ready, 1, __ATOMIC_RELEASE); return i;
}
void clocks(const char* tag) {   // the card's and the host's clock read together
    struct { uint64_t gpu, cpu, sys, freq; } c{};
    if (tim->gpu.handle && core.hsa_agent_get_info_fn(tim->gpu, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_CLOCK_COUNTERS, &c) == HSA_STATUS_SUCCESS)
        fprintf(tim->names, "C %s %lu %lu %lu\n", tag, c.gpu, c.sys, c.freq);
}
void kernel_names() {
    std::lock_guard<std::mutex> g(tim->exe_mu);
    for (auto e : tim->exes) core.hsa_executable_iterate_symbols_fn(e, [](hsa_executable_t, hsa_executable_symbol_t s, void*) {
        uint64_t obj = 0; hsa_symbol_kind_t kind{}; uint32_t len = 0;
        core.hsa_executable_symbol_get_info_fn(s, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &kind); if (kind != HSA_SYMBOL_KIND_KERNEL) return HSA_STATUS_SUCCESS;
        core.hsa_executable_symbol_get_info_fn(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &obj);
        auto it = tim->known.find(obj); if (it == tim->known.end() || it->second) return HSA_STATUS_SUCCESS;
        core.hsa_executable_symbol_get_info_fn(s, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &len); std::string n(len, 0);
        core.hsa_executable_symbol_get_info_fn(s, HSA_EXECUTABLE_SYMBOL_INFO_NAME, &n[0]);
        if (n.size() > 3 && !n.compare(n.size() - 3, 3, ".kd")) n.resize(n.size() - 3);
        int st = 0; char* d = abi::__cxa_demangle(n.c_str(), nullptr, nullptr, &st);
        fprintf(tim->names, "K %lu %s\n", obj, st ? n.c_str() : d); free(d); it->second = true; return HSA_STATUS_SUCCESS;
    }, nullptr);
}
// Writes the records whose end time has arrived, in order.  all: the rest too.
void flush(bool all) {
    std::lock_guard<std::mutex> g(tim->mu); if (!tim->out) return;
    const size_t n = std::min(tim->n.load(), tim->cap); bool fresh = false;
    for (; tim->done < n; ++tim->done) {
        const size_t i = tim->done; Rec& r = tim->rec[i];
        if (!__atomic_load_n(&r.ready, __ATOMIC_ACQUIRE)) break;
        const uint64_t t[2] = {tim->ts[2 * i], tim->ts[2 * i + 1]};
        if (!(r.flags & F_PACKET) && (!t[0] || !t[1]) && !all) break;
        if (r.kobj && tim->known.emplace(r.kobj, false).second) fresh = true;
        fwrite(&r, sizeof r, 1, tim->out); fwrite(t, sizeof t, 1, tim->out);
    }
    if (fresh) kernel_names();
    clocks("run"); fflush(tim->out); fflush(tim->names);
}
decltype(hsa_executable_freeze)* real_freeze = nullptr;
hsa_status_t freeze(hsa_executable_t e, const char* o) {
    const hsa_status_t r = real_freeze(e, o); if (r == HSA_STATUS_SUCCESS) { std::lock_guard<std::mutex> g(tim->exe_mu); tim->exes.push_back(e); } return r;
}
constexpr uint32_t MARKS = 1 << 16;   // 32-byte indirect buffers around AQL jobs, used in a circle
// Called once, when the first queue of the card is taken over.
void times_open(hsa_agent_t agent, hsa_amd_memory_pool_t pool) {
    static std::once_flag once; std::call_once(once, [&] {
        const std::string path = std::string(getenv("STRATA_PM4_TIMES")) + "." + std::to_string(getpid()); void* ts = nullptr;
        tim->cap = std::max(1l, env("STRATA_PM4_TIMES_MAX", 1 << 22)); tim->gpu = agent;
        if (amd.hsa_amd_memory_pool_allocate_fn(pool, tim->cap * 16, 0, &ts) != HSA_STATUS_SUCCESS || amd.hsa_amd_agents_allow_access_fn(1, &agent, nullptr, ts) != HSA_STATUS_SUCCESS) { fprintf(stderr, "strata pm4: no memory for times\n"); tim->cap = 0; return; }
        memset(ts, 0, tim->cap * 16); tim->ts = (volatile uint64_t*) ts; tim->rec = (Rec*) calloc(tim->cap, sizeof(Rec));
        tim->out = fopen(path.c_str(), "wb"); tim->names = fopen((path + ".kern").c_str(), "w");
        if (!tim->rec || !tim->out || !tim->names) { fprintf(stderr, "strata pm4: cannot write %s\n", path.c_str()); tim->cap = 0; tim->out = nullptr; return; }
        if (amd.hsa_amd_memory_pool_allocate_fn(pool, (size_t) MARKS * 32, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, (void**) &tim->marks) != HSA_STATUS_SUCCESS || amd.hsa_amd_agents_allow_access_fn(1, &agent, nullptr, tim->marks) != HSA_STATUS_SUCCESS) { tim->marks = nullptr; fprintf(stderr, "strata pm4: AQL jobs are not timed\n"); }
        clocks("open"); std::thread([] { for (;;) { usleep(100000); flush(false); } }).detach(); atexit([] { flush(true); });
        fprintf(stderr, "strata pm4: job times to %s (%lu records)\n", path.c_str(), tim->cap);
    });
}

constexpr uint32_t CHUNKS = 16, CHUNK_DW = 1 << 17;   // 512 KiB each
struct Queue {
    uint32_t* mem = nullptr; hsa_signal_t busy[CHUNKS]{}; bool used[CHUNKS]{}; uint32_t chunk = 0, at = 0; std::mutex mu;
    std::vector<hsa_kernel_dispatch_packet_t> out;
    long reg[0x300]; uint16_t id = 0;
};
struct Vendor { uint16_t header, ven; uint32_t jump[4], remain, res[8]; hsa_signal_t signal; }; static_assert(sizeof(Vendor) == 64);
constexpr uint64_t OVERLAP = 0x31564F3447505453ull;
// Reads the arguments of a one-thread kernel once: they may lie in the card's memory.
bool is_mark(const hsa_kernel_dispatch_packet_t& d) {
    if (d.grid_size_x != 1 || d.grid_size_y != 1 || d.grid_size_z != 1 || !d.kernarg_address || d.completion_signal.handle) return false;
    static std::mutex mu; static std::unordered_map<uint64_t, bool> seen; std::lock_guard<std::mutex> g(mu);
    auto it = seen.find(d.kernel_object); if (it == seen.end()) it = seen.emplace(d.kernel_object, *(const volatile uint64_t*) d.kernarg_address == OVERLAP).first;
    return it->second;
}
constexpr uint32_t STAMP_DW = 14;   // the two time stamps of a timed job
constexpr uint32_t JOB_DW = 64;   // the most one job writes, with its 16-dword packet copy
constexpr uint32_t LIGHT = 0x380, FULL = 0xC3B0;   // GCR_CNTL: L0 / L1 / scalar invalidate; the same and L2 written back and invalidated (RADV's value)

struct Writer {
    Queue& q; uint32_t* p;
    void sh(uint32_t r, std::initializer_list<uint32_t> v) {   // SET_SH_REG, left out when this buffer already set the same values
        bool same = true; uint32_t i = r;
        for (uint32_t x : v) { if (q.reg[i] != (long) x) { same = false; q.reg[i] = x; } ++i; }
        if (same) return;
        *p++ = 0xC0007600u | ((uint32_t) v.size() << 16); *p++ = r; for (uint32_t x : v) *p++ = x;
    }
    void drain() { *p++ = 0xC0004600; *p++ = 0x407; }   // CS_PARTIAL_FLUSH
    void cache(uint32_t gcr) { for (uint32_t x : {0xC0065800u, 0u, 0xffffffffu, 0xffu, 0u, 0u, 0xAu, gcr}) *p++ = x; }
};
// A vendor packet that runs a tiny indirect buffer: one time stamp.  It adds no ordering of its own beyond the barrier bit asked for.
hsa_kernel_dispatch_packet_t marker(size_t t, bool end, bool barrier) {
    uint32_t* const ib = tim->marks + (size_t) (tim->mark++ % MARKS) * 8; uint32_t n = 0; const uint64_t va = (uint64_t) (tim->ts + 2 * t + end);
    if (end) for (uint32_t x : {0xC0064900u, 0x28u | (5u << 8), 3u << 29, (uint32_t) va, (uint32_t) (va >> 32), 0u, 0u, 0u}) ib[n++] = x;
    else for (uint32_t x : {0xC0044000u, 9u | (5u << 8) | (1u << 16), 0u, 0u, (uint32_t) va, (uint32_t) (va >> 32)}) ib[n++] = x;
    Vendor v{}; const uint64_t at = (uint64_t) ib;
    v.header = (HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE) | (barrier << HSA_PACKET_HEADER_BARRIER);
    v.ven = 1; v.jump[0] = 0xC0023F00; v.jump[1] = (uint32_t) at & ~3u; v.jump[2] = (at >> 32) & 0xffff; v.jump[3] = n | (1u << 23); v.remain = 0xA;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    hsa_kernel_dispatch_packet_t o; memcpy(&o, &v, 64); return o;
}
inline uint32_t acq(uint16_t h) { return (h >> HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) & 3; }
inline uint32_t rel(uint16_t h) { return (h >> HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE) & 3; }

std::atomic<uint64_t> n_batch{0}, n_len[11]{}, n_kind[3][2]{}, n_vend{0};   // packets handed over at once (powers of two); barrier packets by dependencies and signal
std::atomic<uint64_t> n_head[32]{};   // dispatches by barrier bit, acquire and release scope
bool convertible(const hsa_kernel_dispatch_packet_t& d) {
    if ((d.header & 0xff) != HSA_PACKET_TYPE_KERNEL_DISPATCH) {
        n_other++; const uint32_t t = d.header & 0xff; const auto& b = (const hsa_barrier_and_packet_t&) d; int deps = 0;
        if (t == HSA_PACKET_TYPE_BARRIER_AND || t == HSA_PACKET_TYPE_BARRIER_OR) { for (auto x : b.dep_signal) deps += x.handle != 0; n_kind[std::min(deps, 2)][b.completion_signal.handle != 0]++; } else n_vend++;
        return false;
    }
    n_disp++;
    n_head[(d.header >> HSA_PACKET_HEADER_BARRIER & 1) * 16 + acq(d.header) * 4 + rel(d.header)]++;
    if (d.private_segment_size) { w_scr++; return false; }
    if (!d.workgroup_size_x || !d.workgroup_size_y || !d.workgroup_size_z || d.grid_size_x % d.workgroup_size_x || d.grid_size_y % d.workgroup_size_y || d.grid_size_z % d.workgroup_size_z || !d.grid_size_x || !d.grid_size_y || !d.grid_size_z) { w_grid++; return false; }
    if (!kern(d.kernel_object).ok) { w_prop++; return false; }
    return true;
}

void convert(Queue& q, const hsa_kernel_dispatch_packet_t* d, uint32_t n) {
    const uint32_t job_dw = tim ? JOB_DW + STAMP_DW + 2 : JOB_DW;
    const uint32_t need = n * job_dw + 64; hsa_signal_t sig{0};
    if (q.at + need > CHUNK_DW) {   // the next piece of the ring; wait until the card has left it
        q.chunk = (q.chunk + 1) % CHUNKS; q.at = 0;
        if (q.used[q.chunk]) { n_wait++; while (core.hsa_signal_wait_scacquire_fn(q.busy[q.chunk], HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_BLOCKED) >= 1) {} }
        q.used[q.chunk] = false;
    }
    if (q.at + 2 * (max_run * job_dw + 64) > CHUNK_DW) { sig = q.busy[q.chunk]; core.hsa_signal_store_relaxed_fn(sig, 1); q.used[q.chunk] = true; }   // the last buffer of this piece
    uint32_t* const ib = q.mem + (size_t) q.chunk * CHUNK_DW + q.at; uint32_t* const end = ib + n * job_dw + 64;
    for (long& r : q.reg) r = -1;
    Writer w{q, ib}; uint32_t* tail = end; bool sys = false; uint32_t a_max = 1, r_max = 1; const hsa_signal_t own = d[n - 1].completion_signal;
    bool over = false, first = true; const uint32_t ib_no = tim ? ++tim->ibs : 0;
    for (uint32_t i = 0; i < n; ++i) {
        const auto& a = d[i];
        if (is_mark(a)) {   // its own fences still count: they move to the next job, which then may not overlap
            a_max = std::max(a_max, acq(a.header)); r_max = std::max(r_max, rel(a.header)); if (acq(a.header) == 2 || rel(a.header) == 2) sys = true;
            over = !first && acq(a.header) != 2 && rel(a.header) != 2; n_over++; continue;
        }
        const Kern& k = kern(a.kernel_object); const bool bar = (a.header >> HSA_PACKET_HEADER_BARRIER & 1) && !over;
        if (!bar) n_nobar++;
        const bool drain = bar && !first; uint32_t gcr = 0;   // (the vendor packet's barrier bit covers the first)
        a_max = std::max(a_max, acq(a.header)); r_max = std::max(r_max, rel(a.header));
        if (acq(a.header) == 2 || (sys && bar)) { gcr = FULL; if (bar) sys = false; } else if ((acq(a.header) == 1 && !over) || first) gcr = LIGHT;
        const bool overlapped = over; first = over = false;
        auto sync = [&] { if (drain) w.drain(); if (gcr) w.cache(gcr); };
        if (!regs_first) sync();
        w.sh(0x20C, {(uint32_t) (k.pc >> 8), (uint32_t) (k.pc >> 40)});
        w.sh(0x212, {k.rsrc1, k.rsrc2 | ((a.group_segment_size + 511) / 512) << 15});
        w.sh(0x228, {k.rsrc3}); w.sh(0x215, {0});
        w.sh(0x204, {0, 0, 0, a.workgroup_size_x, a.workgroup_size_y, a.workgroup_size_z});
        const uint64_t ka = (uint64_t) a.kernarg_address;
        if (k.prop & 2) {   // the job reads its dispatch packet: a copy at the end of the buffer
            tail = (uint32_t*) (((uintptr_t) (tail - 16)) & ~(uintptr_t) 63); memcpy(tail, &a, 64); const uint64_t dp = (uint64_t) tail;
            if (k.prop & 8) w.sh(0x240, {(uint32_t) dp, (uint32_t) (dp >> 32), (uint32_t) ka, (uint32_t) (ka >> 32)}); else w.sh(0x240, {(uint32_t) dp, (uint32_t) (dp >> 32)});
        } else if (k.prop & 8) w.sh(0x240, {(uint32_t) ka, (uint32_t) (ka >> 32)});
        if (regs_first) sync();   // the registers were read while the last job still ran; they are latched at the dispatch
        size_t t = SIZE_MAX;
        if (tim) t = record(q.id, &a, ib_no, (drain ? F_DRAIN : 0) | (gcr == FULL ? F_FULL : gcr ? F_LIGHT : 0) | (overlapped ? F_OVER : 0) | (a.header >> HSA_PACKET_HEADER_BARRIER & 1 ? 0 : F_NOBAR));
        if (t != SIZE_MAX) {   // COPY_DATA of the card's clock (64 bits) as the job is launched
            const uint64_t va = (uint64_t) (tim->ts + 2 * t);
            for (uint32_t x : {0xC0044000u, 9u | (5u << 8) | (1u << 16), 0u, 0u, (uint32_t) va, (uint32_t) (va >> 32)}) *w.p++ = x;
        }
        for (uint32_t x : {0xC0031502u, a.grid_size_x / a.workgroup_size_x, a.grid_size_y / a.workgroup_size_y, a.grid_size_z / a.workgroup_size_z, k.prop & 0x400 ? 0x8005u : 0x5u}) *w.p++ = x;
        if (t != SIZE_MAX) {   // RELEASE_MEM: the clock when this job, and all launched before it, have finished (BOTTOM_OF_PIPE_TS, no cache action)
            const uint64_t va = (uint64_t) (tim->ts + 2 * t + 1);
            for (uint32_t x : {0xC0064900u, 0x28u | (5u << 8), 3u << 29, (uint32_t) va, (uint32_t) (va >> 32), 0u, 0u, 0u}) *w.p++ = x;
        }
        if (rel(a.header) == 2) sys = true;
    }
    w.drain(); if (sys || r_max == 2) w.cache(FULL);   // card scope: the next job's acquire does the rest
    if (w.p > tail) { fprintf(stderr, "strata pm4: buffer overrun\n"); abort(); }
    q.at += need; q.at = (q.at + 63) & ~63u;
    if (sig.handle) q.at = CHUNK_DW;   // nothing may follow the buffer whose signal frees this piece
    Vendor v{}; const uint64_t at = (uint64_t) ib;
    v.header = (HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) | (a_max << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) | (r_max << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    v.ven = 1; v.jump[0] = 0xC0023F00; v.jump[1] = (uint32_t) at & ~3u; v.jump[2] = (at >> 32) & 0xffff; v.jump[3] = (uint32_t) (w.p - ib) | (1u << 23); v.remain = 0xA; v.signal = own.handle ? own : sig;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    hsa_kernel_dispatch_packet_t o; memcpy(&o, &v, 64); q.out.push_back(o);
    if (own.handle && sig.handle) {   // both wanted: an empty barrier packet frees the piece
        hsa_barrier_and_packet_t b{}; b.header = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER); b.completion_signal = sig; memcpy(&o, &b, 64); q.out.push_back(o);
    }
    n_conv += n; n_runs++;
}

void on_packets(const void* pk, uint64_t n, uint64_t, void* data, hsa_amd_queue_intercept_packet_writer write) {
    Queue& q = *(Queue*) data; auto* d = (const hsa_kernel_dispatch_packet_t*) pk;
    std::lock_guard<std::mutex> g(q.mu); q.out.clear(); n_batch++; n_len[std::min(10, 63 - __builtin_clzll(n | 1))]++;
    for (uint64_t i = 0; i < n;) {
        uint64_t j = i; const bool on = !limit || (long) n_conv.load() < limit;
        while (on && j < n && (long) (j - i) < max_run && convertible(d[j])) { ++j; if (d[j - 1].completion_signal.handle) { w_sig++; break; } }   // a job with a signal ends the run: the buffer's packet carries it
        if ((long) (j - i) >= min_run) { convert(q, d + i, (uint32_t) (j - i)); i = j; continue; }
        w_short += j - i; if (j == i) ++j;
        for (; i < j; ++i) {
            size_t t = SIZE_MAX; if (tim && tim->cap) t = record(q.id, d + i, 0, F_AQL);
            const bool mk = t != SIZE_MAX && tim->marks && (d[i].header & 0xff) == HSA_PACKET_TYPE_KERNEL_DISPATCH;
            if (mk) q.out.push_back(marker(t, false, d[i].header >> HSA_PACKET_HEADER_BARRIER & 1));
            q.out.push_back(d[i]);
            if (mk) q.out.push_back(marker(t, true, false));
        }
    }
    write(q.out.data(), q.out.size());
}

hsa_status_t queue_create(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type, void (*cb)(hsa_status_t, hsa_queue_t*, void*), void* data, uint32_t prv, uint32_t grp, hsa_queue_t** out) {
    char name[64] = ""; core.hsa_agent_get_info_fn(agent, HSA_AGENT_INFO_NAME, name);
    if (strcmp(name, "gfx1101")) return core.hsa_queue_create_fn(agent, size, type, cb, data, prv, grp, out);
    struct Find { hsa_amd_memory_pool_t pool{}; } f;
    core.hsa_iterate_agents_fn([](hsa_agent_t a, void* p) { hsa_device_type_t t; core.hsa_agent_get_info_fn(a, HSA_AGENT_INFO_DEVICE, &t);
        if (t == HSA_DEVICE_TYPE_CPU) amd.hsa_amd_agent_iterate_memory_pools_fn(a, [](hsa_amd_memory_pool_t m, void* p) { hsa_amd_segment_t s; uint32_t fl = 0; amd.hsa_amd_memory_pool_get_info_fn(m, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &s);
            if (s == HSA_AMD_SEGMENT_GLOBAL) { amd.hsa_amd_memory_pool_get_info_fn(m, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl); if ((fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !((Find*) p)->pool.handle) ((Find*) p)->pool = m; } return HSA_STATUS_SUCCESS; }, p);
        return HSA_STATUS_SUCCESS; }, &f);
    if (tim) times_open(agent, f.pool);
    auto* q = new Queue; if (tim) q->id = (uint16_t) tim->queues++; bool ok = f.pool.handle && amd.hsa_amd_memory_pool_allocate_fn(f.pool, (size_t) CHUNKS * CHUNK_DW * 4, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, (void**) &q->mem) == HSA_STATUS_SUCCESS && amd.hsa_amd_agents_allow_access_fn(1, &agent, nullptr, q->mem) == HSA_STATUS_SUCCESS;
    for (auto& s : q->busy) ok = ok && core.hsa_signal_create_fn(1, 0, nullptr, &s) == HSA_STATUS_SUCCESS;
    if (ok && amd.hsa_amd_queue_intercept_create_fn(agent, size, type, cb, data, prv, grp, out) == HSA_STATUS_SUCCESS) {
        if (amd.hsa_amd_queue_intercept_register_fn(*out, on_packets, q) == HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
        core.hsa_queue_destroy_fn(*out);
    }
    fprintf(stderr, "strata pm4: could not take over a queue; it runs as before\n");
    return core.hsa_queue_create_fn(agent, size, type, cb, data, prv, grp, out);
}
// HIP's call since ROCm 10: descriptors.  Compute queues for the card go through queue_create above, the rest straight on.
hsa_status_t queue_create_desc(hsa_agent_t agent, hsa_amd_queue_create_desc_t* d, uint32_t n) {
    hsa_status_t first = HSA_STATUS_SUCCESS;
    for (uint32_t i = 0; d && i < n; ++i) {
        const auto& c = d[i].engine.compute; char name[64] = ""; core.hsa_agent_get_info_fn(agent, HSA_AGENT_INFO_NAME, name); hsa_status_t r;
        if (stats) fprintf(stderr, "strata pm4: queue asked for: engine %u flags %u bytes %u priority %d cu mask %u\n", d[i].engine_type, d[i].flags, d[i].queue_size_bytes, (int) d[i].priority, d[i].engine_type ? 0 : c.cu_mask_count);
        if (d[i].engine_type != HSA_AMD_QUEUE_ENGINE_COMPUTE || c.cu_mask_count || strcmp(name, "gfx1101")) r = amd.hsa_amd_queue_create_fn(agent, d + i, 1);
        else {
            d[i].queue = nullptr;
            r = queue_create(agent, d[i].queue_size_bytes / 64, c.type, d[i].callback, d[i].callback_data, c.private_segment_size, UINT32_MAX, &d[i].queue);
            if (r == HSA_STATUS_SUCCESS && d[i].priority != HSA_AMD_QUEUE_PRIORITY_NORMAL && amd.hsa_amd_queue_set_priority_fn(d[i].queue, d[i].priority) != HSA_STATUS_SUCCESS) fprintf(stderr, "strata pm4: queue priority not set\n");
        }
        if (r != HSA_STATUS_SUCCESS && first == HSA_STATUS_SUCCESS) first = r;
    }
    return d && n ? first : amd.hsa_amd_queue_create_fn(agent, d, n);
}
void report() {
    fprintf(stderr, "strata pm4: %lu of %lu jobs native in %lu buffers; ended by a signal %lu; kept: scratch %lu, registers %lu, grid %lu, short run %lu; other packets %lu; jobs without barrier %lu; ring waits %lu; overlap marks %lu\n",
            n_conv.load(), n_disp.load(), n_runs.load(), w_sig.load(), w_scr.load(), w_prop.load(), w_grid.load(), w_short.load(), n_other.load(), n_nobar.load(), n_wait.load(), n_over.load());
    fprintf(stderr, "strata pm4:   %lu batches; by size 1,2,4,..:", n_batch.load()); for (auto& x : n_len) fprintf(stderr, " %lu", x.load());
    fprintf(stderr, "\nstrata pm4:   barrier packets with 0/1/2+ dependencies: %lu+%lu %lu+%lu %lu+%lu (without+with signal), vendor %lu\n", n_kind[0][0].load(), n_kind[0][1].load(), n_kind[1][0].load(), n_kind[1][1].load(), n_kind[2][0].load(), n_kind[2][1].load(), n_vend.load());
    for (int i = 0; i < 32; ++i) if (n_head[i]) fprintf(stderr, "strata pm4:   barrier %d acquire %d release %d: %lu jobs\n", i >> 4, i >> 2 & 3, i & 3, n_head[i].load());
}
}
extern "C" __attribute__((visibility("default"))) bool OnLoad(HsaApiTable* t, uint64_t, uint64_t, const char* const*) {
    memcpy(&core, t->core_, std::min(sizeof core, (size_t) t->core_->version.minor_id)); memcpy(&amd, t->amd_ext_, std::min(sizeof amd, (size_t) t->amd_ext_->version.minor_id));
    min_run = std::max(1l, env("STRATA_PM4_MIN_RUN", 4)); max_run = std::min(512l, std::max(min_run, env("STRATA_PM4_MAX_RUN", 512))); limit = env("STRATA_PM4_LIMIT", 0);
    stats = env("STRATA_PM4_STATS", 0) != 0; regs_first = env("STRATA_PM4_REGS_FIRST", 0) != 0; t->core_->hsa_queue_create_fn = queue_create;
    if (amd.hsa_amd_queue_create_fn) t->amd_ext_->hsa_amd_queue_create_fn = queue_create_desc;
    fprintf(stderr, "strata pm4: native launches on (runs of %ld to %ld)\n", min_run, max_run); if (stats) atexit(report);
    const char* tp = getenv("STRATA_PM4_TIMES");
    if (tp && *tp) { tim = new Times; real_freeze = t->core_->hsa_executable_freeze_fn; t->core_->hsa_executable_freeze_fn = freeze; } return true;
}
extern "C" __attribute__((visibility("default"))) void OnUnload() {}
