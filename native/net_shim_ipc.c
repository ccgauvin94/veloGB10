// net_shim_ipc.c — single-host multi-GPU POSIX shm_open + cudaHostRegister TP transport shim.
//
// Drop-in flat C ABI mirror of native/net_shim.c for single-host multi-GPU setups (e.g. PCIe RTX
// PRO / RTX 50-series workstations, or --no-default-features builds without libibverbs/libmlx5).
//
// Design invariants (preserving native/tp_doorbell.h I1-I9 without modifying any GPU kernel):
//   - One POSIX shared-memory segment per (namespace, tcp_port): /velo_tp_ipc_<ns>_p<tcp_port>.
//   - Header page (4 KiB) carries magic/version/world/rank_stride/join barrier/per-rank PIDs.
//   - Each rank r owns a 2 MiB-aligned region with the EXACT same offsets as net_shim.c's hbuf:
//     [flags 512B][len_local][len_peer][send_ring][recv_ring][nway_recv][oneshot_recv][nway_flags]
//     [ctrl_recv][ctrl_last][ctrl_send][diag_send][diag_recv].
//   - world == 2 FAST PATH (TRUE ZERO-COPY): rank 0's dev_ctx->send_ring points directly at rank 1's
//     recv_ring inside the shared mmap, and rank 1's dev_ctx->send_ring points directly at rank 0's
//     recv_ring. Neither payload nor tail-epoch bytes are ever copied by the CPU on the hot path;
//     the lightweight proxy only mirrors len_local -> len_peer, peer_committed, cpu_done, tx_retired,
//     and agree tokens in shared memory (zero syscalls, zero CQEs, zero NIC DMAs).
//   - world > 2 (3..=16): recursive-doubling tree + one-shot all-peers push copy each epoch payload
//     directly between rank mmaps (memory-speed memcpy, no RDMA/NIC).
//   - Liveness: each rank records its pid_t in the shared header; dead peers are detected instantly
//     via kill(pid, 0) (zero extra TCP liveness ports, so loopback multi-rank never hits EADDRINUSE).
//   - Multi-GPU selection: ipc_net_set_cuda_device(dev) pins the calling thread before registering
//     pinned memory; CUDA_VISIBLE_DEVICES=<id> with dev=0 also works identically.
#define _GNU_SOURCE
#include "tp_doorbell.h"
#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define IPC_MAGIC        0x56454C4F49504331ULL /* "VELOIPC1" */
#define IPC_VERSION      2u
#define IPC_HDR_BYTES    4096u
#define IPC_P2P_HDR_BYTES 4096u
#define IPC_ALIGN_2M     (2u << 20)
#define IPC_WDOG_NS      10000000000ULL
#define IPC_TAIL_WAIT_NS TP_TAIL_WAIT_NS
#define IPC_DIAG_EPOCHS  65536ULL

static inline void ipc_log_prefix(void) {
    struct timespec ts;
    struct tm tm_loc;
    char tbuf[24];
    clock_gettime(CLOCK_REALTIME, &ts);
    localtime_r(&ts.tv_sec, &tm_loc);
    strftime(tbuf, sizeof(tbuf), "%Y-%m-%d %H:%M:%S", &tm_loc);
    if (isatty(STDERR_FILENO)) {
        fprintf(stderr, "\x1b[1;36m[ipc_shim]\x1b[0m \x1b[2m%s\x1b[0m ", tbuf);
    } else {
        fprintf(stderr, "[ipc_shim] %s ", tbuf);
    }
}
#define ILOGE(fmt, ...) do { flockfile(stderr); ipc_log_prefix(); fprintf(stderr, fmt "\n", ##__VA_ARGS__); funlockfile(stderr); } while (0)

static inline uint64_t ipc_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void ipc_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

static inline uint64_t ipc_fnv64(const void* data, size_t n) {
    const uint8_t* b = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static inline size_t ipc_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

/* Global options (set from Rust before ipc_net_init). */
static uint64_t g_ipc_spin_us = 20000ULL;
static int      g_ipc_tail_drill = 0;
static int      g_ipc_oneshot = 0;
static int      g_ipc_tp_diag = 0;
static int      g_ipc_oneshot_uniform_once = 0;
static uint32_t g_ipc_probe_hold_ms = 0;
static int      g_ipc_abort_fd = -1;
static uint64_t g_ipc_proxy_idle_us = 300ULL;
static int      g_ipc_cuda_dev = 0;
static int      g_ipc_p2p_mode = 1; /* 0 = off (ipc-shm), 1 = auto (p2p if peers visible & accessible), 2 = force (ipc-p2p) */
static char     g_ipc_ns[64] = "default";

static uint64_t g_ipc_wait_sleeps = 0;
static uint64_t g_ipc_proxy_parks = 0;
static uint64_t g_ipc_proxy_park_ns = 0;

void ipc_net_set_cuda_device(int dev) { g_ipc_cuda_dev = (dev >= 0) ? dev : 0; }
void ipc_net_set_p2p(int mode) { g_ipc_p2p_mode = (mode >= 0 && mode <= 2) ? mode : 1; }
void ipc_net_set_ns(const char* ns) {
    if (!ns || !ns[0]) { strcpy(g_ipc_ns, "default"); return; }
    size_t j = 0;
    for (size_t i = 0; ns[i] && j < sizeof(g_ipc_ns) - 1; i++) {
        char ch = ns[i];
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '_' || ch == '-') {
            g_ipc_ns[j++] = ch;
        }
    }
    g_ipc_ns[j] = '\0';
    if (j == 0) strcpy(g_ipc_ns, "default");
}
void ipc_net_set_opts(unsigned long long spin_us, int tail_drill, int oneshot, int tp_diag) {
    g_ipc_spin_us = (spin_us > 0) ? (uint64_t)spin_us : 20000ULL;
    g_ipc_tail_drill = tail_drill;
    g_ipc_oneshot = oneshot;
    g_ipc_tp_diag = tp_diag;
}
void ipc_net_set_probe(unsigned hold_ms) { g_ipc_probe_hold_ms = hold_ms; }
void ipc_net_set_abort_fd(int fd) { g_ipc_abort_fd = fd; }
void ipc_net_set_oneshot_uniform_once(int on) { g_ipc_oneshot_uniform_once = on; }
void ipc_net_set_proxy_idle(unsigned long long us) { g_ipc_proxy_idle_us = us; }
void ipc_net_set_proxy_owed(int wfet) { (void)wfet; }
uint64_t ipc_net_wait_sleeps(void) { return __atomic_load_n(&g_ipc_wait_sleeps, __ATOMIC_RELAXED); }
uint64_t ipc_net_proxy_parks(void) { return __atomic_load_n(&g_ipc_proxy_parks, __ATOMIC_RELAXED); }
uint64_t ipc_net_proxy_park_ns(void) { return __atomic_load_n(&g_ipc_proxy_park_ns, __ATOMIC_RELAXED); }

static int ipc_bringup_aborted(void) {
    int fd = g_ipc_abort_fd;
    if (fd < 0) return 0;
    char b = 0;
    ssize_t n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return 1;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 1;
    return 0;
}

int ipc_net_abort_check(void) { return ipc_bringup_aborted(); }

/* Shared header placed at offset 0 of the shm segment. */
typedef struct IpcShmHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t world;
    uint64_t rank_stride;
    uint64_t region_bytes;
    uint32_t slot_stride;
    uint32_t oneshot;
    uint32_t oneshot_uniform;
    uint32_t tp_diag;
    uint32_t ready;                          /* rank 0 sets 1 after zeroing all regions */
    uint32_t joined;                         /* incremented once per joining rank */
    uint32_t shutdown_count;                 /* incremented on net_shutdown */
    uint32_t _pad0;
    pid_t    pids[TP_NWAY_MAX_WORLD];
    /* World==2 pairwise exchange slots (disjoint from hot-path rings, gen-slotted). */
    uint64_t w2_xchg_tag[2][TP_CTRL_RING];
    uint64_t w2_xchg_off[2];                 /* byte offset of each sender's ctrl_recv base */
    /* PCIe BAR1 P2P negotiation (CUDA IPC VRAM rings). */
    char     pci_bus_id[TP_NWAY_MAX_WORLD][24];
    uint32_t p2p_req[TP_NWAY_MAX_WORLD];
    uint32_t p2p_open_ok[TP_NWAY_MAX_WORLD];
    uint32_t p2p_vote_done;
    uint32_t p2p_handles_ready;
    uint32_t p2p_open_done;
    uint32_t reg_phase0;                     /* world==2 shm registration handshake (0=init, 1=r0 full ok, 2=r0 full fail, 3=r0 unregistered) */
    uint32_t reg_own_only;                   /* 1=disjoint per-rank cudaHostRegister(hbuf), 2=full shm ok */
    uint32_t _pad1;
    uint64_t p2p_vram_bytes;
    cudaIpcMemHandle_t p2p_handles[TP_NWAY_MAX_WORLD];
} IpcShmHeader;
_Static_assert(sizeof(IpcShmHeader) <= IPC_HDR_BYTES, "IpcShmHeader must fit in IPC_HDR_BYTES");

typedef struct IpcCtx {
    int            shm_fd;
    char           shm_name[128];
    void*          shm_base;
    size_t         shm_total;
    int            cuda_registered;
    int            shm_own_only;             /* 1: only c->hbuf (rank_stride) registered with CUDA (Linux 7.0+ / drv 620+) */
    IpcShmHeader*  hdr;

    void*          hbuf;                     /* this rank's host view in shm */
    void*          dbuf;                     /* this rank's device view in shm */
    void*          peer_hbuf[TP_NWAY_MAX_WORLD];
    void*          peer_dbuf[TP_NWAY_MAX_WORLD]; /* zero-copy alias for world==2 send_ring (NULL when shm_own_only) */
    unsigned long long* peer_cpu_done_h;     /* private pinned shadow of peer cpu_done when shm_own_only + P2P */
    unsigned long long* peer_cpu_done_d;

    size_t         rank_stride;
    size_t         region_bytes;
    unsigned       slot_stride;
    unsigned       payload_bytes;

    tp_dev_ctx*    dev_ctx_h;
    void*          dev_ctx_host_d;           /* mapped device pointer to host-pinned dev_ctx_h */
    void*          dev_ctx_vram;             /* local VRAM copy of tp_dev_ctx when P2P active */
    void*          dev_ctx_d;                /* active device ctx pointer (VRAM if P2P, else host_d) */
    void*          qp_mask_dev;

    /* Single-host PCIe BAR1 P2P VRAM rings (NULL / 0 when running in IPC-SHM mode). */
    int            p2p_active;
    size_t         p2p_vram_bytes;
    void*          p2p_vram;
    void*          p2p_peer_vram[TP_NWAY_MAX_WORLD];
    TpP2pPeers*    p2p_h;
    void*          p2p_d;

    int            rank;
    int            world;
    int            rounds;
    int            oneshot;
    int            oneshot_uniform;
    int            tp_diag;
    int            recv_gpu;
    int            cuda_dev;
    int            tcp_port;
    struct IpcCtx* parent;

    uint64_t       nway_recv_off;
    uint64_t       oneshot_recv_off;
    uint64_t       nway_flags_off;
    uint64_t       ctrl_recv_off;
    uint64_t       ctrl_last_off;
    uint64_t       ctrl_send_off;
    uint64_t       diag_send;
    uint64_t       diag_recv;
    uint64_t       diag_send_idx;
    uint64_t       diag_recv_idx;
    uint64_t       diag_send_fold[TP_NWAY_MAX_WORLD];
    uint64_t       diag_recv_fold[TP_NWAY_MAX_WORLD];

    uint64_t       gen;
    uint64_t       last_xchg_gen;
    uint64_t       xchg_gen[TP_NWAY_MAX_WORLD];
    volatile int   proxy_running;
    volatile int   aborted;

    uint64_t       posted_epochs;
    uint64_t       retired_epochs;
    uint64_t       released_epochs;
    uint64_t       agree_last;
    uint64_t       tail_fires;
    uint64_t       tail_waits;
    uint64_t       gpu_rx_skips;
    uint64_t       len_waits;
    volatile uint64_t flush_req;

    /* Bench hooks */
    unsigned       inject_delay_us_max;
    unsigned       cq_hold;
    uint64_t       cq_hold_ns;
    uint64_t       hold_since;
    int            ts_on;
    uint64_t*      cpu_ts;
    uint64_t*      gpu_ts_h;
    uint32_t       rng;
    uint32_t       probe_hold_ms;
    uint64_t       probe_hits;

    char           peer_ip[64];
} IpcCtx;

static inline volatile uint64_t* iflagp_base(void* base, int off) {
    return (volatile uint64_t*)((char*)base + off);
}
static inline volatile uint64_t* iflagp(const IpcCtx* c, int off) {
    return iflagp_base(c->hbuf, off);
}
static inline volatile uint64_t* inway_flagp_base(const IpcCtx* c, void* base, int peer, size_t sub_off) {
    return (volatile uint64_t*)((char*)base + c->nway_flags_off + (size_t)peer * TP_CL + sub_off);
}
static inline volatile uint64_t* inway_flagp(const IpcCtx* c, int peer, size_t sub_off) {
    return inway_flagp_base(c, c->hbuf, peer, sub_off);
}

static inline char* ipc_send_slot_of(const IpcCtx* c, void* base, uint64_t e) {
    return (char*)base + TP_RING_BASE + (size_t)(e & (TP_RING_SLOTS - 1)) * c->slot_stride;
}
static inline char* ipc_recv_slot_of(const IpcCtx* c, void* base, uint64_t e) {
    return (char*)base + TP_RING_BASE + ((size_t)TP_RING_SLOTS + (size_t)(e & (TP_RING_SLOTS - 1))) * c->slot_stride;
}
static inline char* ipc_nway_recv_slot_of(const IpcCtx* c, void* base, uint64_t e) {
    uint64_t r = (uint64_t)c->rounds;
    uint64_t round = e % r;
    uint64_t slot = (e / r) & (TP_RING_SLOTS - 1);
    return (char*)base + c->nway_recv_off + (round * (uint64_t)TP_RING_SLOTS + slot) * (uint64_t)c->slot_stride;
}
static inline char* ipc_oneshot_recv_slot_of(const IpcCtx* c, void* base, int sender, uint64_t e) {
    return (char*)base + c->oneshot_recv_off + ((size_t)sender * TP_RING_SLOTS + (size_t)(e & (TP_RING_SLOTS - 1))) * c->slot_stride;
}

static inline char* ipc_ctrl_recv_slot(const IpcCtx* c, void* base, int src, uint64_t g) {
    return (char*)base + c->ctrl_recv_off + ((size_t)src * TP_CTRL_RING + (size_t)(g & (TP_CTRL_RING - 1))) * c->slot_stride;
}
static inline char* ipc_ctrl_last_slot(const IpcCtx* c, int src) {
    return (char*)c->hbuf + c->ctrl_last_off + (size_t)src * c->slot_stride;
}
static inline char* ipc_ctrl_send_slot(const IpcCtx* c) {
    return (char*)c->hbuf + c->ctrl_send_off;
}

static inline int ipc_partner_of(const IpcCtx* c, uint64_t e) {
    return c->rank ^ (1 << (int)(e % (uint64_t)c->rounds));
}
static inline int ipc_use_oneshot(const IpcCtx* c, uint64_t wire_len) {
    return (c && c->oneshot && wire_len && (c->oneshot_uniform || wire_len <= (uint64_t)c->payload_bytes)) ? 1 : 0;
}

static inline void ipc_set_abort(IpcCtx* c, uint64_t code) {
    if (!c) return;
    __atomic_store_n(&c->aborted, 1, __ATOMIC_RELEASE);
    uint64_t zero = 0;
    __atomic_compare_exchange_n(iflagp(c, TP_F_ABORT), &zero, code, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    if (c->world > 2) {
        for (int p = 0; p < c->world; p++) {
            if (p == c->rank || !c->peer_hbuf[p]) continue;
            __atomic_store_n(inway_flagp_base(c, c->peer_hbuf[p], c->rank, TP_NWAY_ABORT_OFF), code, __ATOMIC_RELEASE);
        }
    } else if (c->peer_hbuf[1 - c->rank]) {
        uint64_t pz = 0;
        __atomic_compare_exchange_n(iflagp_base(c->peer_hbuf[1 - c->rank], TP_F_ABORT), &pz, code, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    }
    if (c->parent) {
        __atomic_store_n(&c->parent->aborted, 1, __ATOMIC_RELEASE);
        uint64_t pz = 0;
        __atomic_compare_exchange_n(iflagp(c->parent, TP_F_ABORT), &pz, code, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    }
}

static int ipc_peer_alive(const IpcCtx* c, int peer) {
    if (!c || !c->hdr || peer < 0 || peer >= c->world) return 0;
    pid_t pid = __atomic_load_n(&c->hdr->pids[peer], __ATOMIC_ACQUIRE);
    if (pid <= 0) return 0;
    if (kill(pid, 0) == 0) return 1;
    return errno == EPERM;
}

static void ipc_host_backoff(uint64_t dt_ns) {
    if (dt_ns < g_ipc_spin_us * 1000ULL) { ipc_cpu_relax(); return; }
    __atomic_fetch_add(&g_ipc_wait_sleeps, 1, __ATOMIC_RELAXED);
    struct timespec d = { .tv_sec = 0, .tv_nsec = 1000000 };
    nanosleep(&d, NULL);
}

static void ipc_stamp(IpcCtx* c, uint64_t e, int col, uint64_t t) {
    if (c->ts_on && c->cpu_ts) {
        c->cpu_ts[(e % TP_GTS_EPOCHS) * 5 + col] = t;
    }
}

static void ipc_record_diag(IpcCtx* c, int is_send, uint64_t e, int partner, const void* ptr, size_t n) {
    if (!c->tp_diag) return;
    uint64_t h = ipc_fnv64(ptr, n);
    uint64_t* idx = is_send ? &c->diag_send_idx : &c->diag_recv_idx;
    uint64_t off = is_send ? c->diag_send : c->diag_recv;
    uint64_t* ring = (uint64_t*)((char*)c->hbuf + off);
    uint64_t slot = (*idx) % IPC_DIAG_EPOCHS;
    ring[slot * 3 + 0] = e;
    ring[slot * 3 + 1] = (uint64_t)partner;
    ring[slot * 3 + 2] = h;
    (*idx)++;
    if (partner >= 0 && partner < TP_NWAY_MAX_WORLD) {
        uint64_t* fold = is_send ? c->diag_send_fold : c->diag_recv_fold;
        fold[partner] ^= h ^ (e * 0x9E3779B97F4A7C15ULL);
    }
}

static void* ipc_alloc_pinned_devctx(tp_dev_ctx** out_h, void** out_d) {
    void* p = NULL;
    cudaError_t err = cudaHostAlloc(&p, sizeof(tp_dev_ctx), cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        ILOGE("cudaHostAlloc(tp_dev_ctx) failed: %s", cudaGetErrorString(err));
        return NULL;
    }
    memset(p, 0, sizeof(tp_dev_ctx));
    void* dp = NULL;
    err = cudaHostGetDevicePointer(&dp, p, 0);
    if (err != cudaSuccess) {
        ILOGE("cudaHostGetDevicePointer(tp_dev_ctx) failed: %s", cudaGetErrorString(err));
        cudaFreeHost(p);
        return NULL;
    }
    *out_h = (tp_dev_ctx*)p;
    *out_d = dp;
    return p;
}

/* Compute exact per-rank region layout matching net_shim.c. */
static void ipc_compute_layout(IpcCtx* c, int fp32_capacity_bytes) {
    c->slot_stride = (unsigned)(((size_t)fp32_capacity_bytes + TP_TAIL_BYTES + TP_CL - 1) & ~(size_t)(TP_CL - 1));
    uint64_t rings_end = TP_RING_BASE + (size_t)2 * TP_RING_SLOTS * c->slot_stride;
    if (c->world == 2) {
        c->nway_recv_off = 0;
        c->oneshot_recv_off = 0;
        c->nway_flags_off = 0;
        c->ctrl_recv_off = rings_end;
        c->ctrl_last_off = c->ctrl_recv_off + (size_t)2 * TP_CTRL_RING * c->slot_stride;
        c->ctrl_send_off = c->ctrl_last_off + (size_t)2 * c->slot_stride;
        c->diag_send = c->ctrl_send_off + c->slot_stride;
        c->diag_recv = c->diag_send;
        c->region_bytes = c->diag_send;
    } else {
        c->nway_recv_off = rings_end;
        c->oneshot_recv_off = c->nway_recv_off + (size_t)c->rounds * TP_RING_SLOTS * c->slot_stride;
        c->nway_flags_off = c->oneshot_recv_off
            + (size_t)(c->oneshot ? c->world : 0) * TP_RING_SLOTS * c->slot_stride;
        c->ctrl_recv_off = c->nway_flags_off + TP_NWAY_FLAGS_BYTES;
        c->ctrl_last_off = c->ctrl_recv_off + (size_t)c->world * TP_CTRL_RING * c->slot_stride;
        c->ctrl_send_off = c->ctrl_last_off + (size_t)c->world * c->slot_stride;
        c->diag_send = c->ctrl_send_off + c->slot_stride;
        c->diag_recv = c->diag_send + (uint64_t)(c->tp_diag ? 1 : 0) * IPC_DIAG_EPOCHS * 3 * 8;
        c->region_bytes = c->diag_recv + (uint64_t)(c->tp_diag ? 1 : 0) * IPC_DIAG_EPOCHS * 3 * 8;
    }
    c->rank_stride = ipc_align_up(c->region_bytes, IPC_ALIGN_2M);
}

static int ipc_shm_exists_live(const char* name) {
    int fd = shm_open(name, O_RDWR, 0600);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < IPC_HDR_BYTES) { close(fd); return 0; }
    IpcShmHeader* h = (IpcShmHeader*)mmap(NULL, IPC_HDR_BYTES, PROT_READ, MAP_SHARED, fd, 0);
    int live = 0;
    if (h != MAP_FAILED && h->magic == IPC_MAGIC && h->pids[0] > 0) {
        live = (kill(h->pids[0], 0) == 0 || errno == EPERM);
    }
    if (h != MAP_FAILED) munmap(h, IPC_HDR_BYTES);
    close(fd);
    return live;
}

IpcCtx* ipc_net_init(int rank, int world, const char* const* peer_ips, int n_peers,
                     int tcp_port, const char* dev_name, int gid_idx,
                     int fp32_capacity_bytes, int payload_bytes) {
    (void)peer_ips; (void)dev_name; (void)gid_idx;
    if (payload_bytes <= 0 || payload_bytes > fp32_capacity_bytes) {
        ILOGE("payload_bytes %d out of range (capacity %d)", payload_bytes, fp32_capacity_bytes);
        return NULL;
    }
    if (world < 2 || world > TP_NWAY_MAX_WORLD || n_peers != world - 1) {
        ILOGE("invalid world=%d n_peers=%d", world, n_peers);
        return NULL;
    }
    if (rank < 0 || rank >= world) {
        ILOGE("invalid rank=%d for world=%d", rank, world);
        return NULL;
    }

    cudaError_t ce = cudaSetDevice(g_ipc_cuda_dev);
    if (ce != cudaSuccess) {
        ILOGE("cudaSetDevice(%d) failed: %s", g_ipc_cuda_dev, cudaGetErrorString(ce));
        return NULL;
    }

    IpcCtx* c = (IpcCtx*)calloc(1, sizeof(IpcCtx));
    if (!c) return NULL;
    c->shm_fd = -1;
    c->rank = rank;
    c->world = world;
    c->cuda_dev = g_ipc_cuda_dev;
    c->tcp_port = tcp_port;
    c->payload_bytes = (unsigned)payload_bytes;
    c->rng = 0x9E3779B9u ^ (unsigned)rank;
    strcpy(c->peer_ip, "127.0.0.1");

    const int pow2 = (world & (world - 1)) == 0;
    c->rounds = 0;
    if (pow2) { while ((1 << c->rounds) < world) c->rounds++; }
    c->oneshot_uniform = ((world >= 3 && g_ipc_oneshot_uniform_once) || (!pow2 && world > 2)) ? 1 : 0;
    g_ipc_oneshot_uniform_once = 0;
    c->oneshot = ((world == 4 && g_ipc_oneshot) || c->oneshot_uniform) ? 1 : 0;
    c->tp_diag = g_ipc_tp_diag != 0;
    c->probe_hold_ms = g_ipc_probe_hold_ms;

    ipc_compute_layout(c, fp32_capacity_bytes);
    c->shm_total = IPC_HDR_BYTES + (size_t)world * c->rank_stride;
    snprintf(c->shm_name, sizeof(c->shm_name), "/velo_tp_ipc_%s_p%d", g_ipc_ns, tcp_port);

    const uint64_t t0 = ipc_now_ns();
    const uint64_t cap_ns = 3600ULL * 1000000000ULL;

    if (rank == 0) {
        if (ipc_shm_exists_live(c->shm_name)) {
            ILOGE("shm segment %s already owned by a live process; pass a unique --tp-ipc-id", c->shm_name);
            free(c);
            return NULL;
        }
        shm_unlink(c->shm_name);
        c->shm_fd = shm_open(c->shm_name, O_CREAT | O_EXCL | O_RDWR, 0600);
        if (c->shm_fd < 0) {
            ILOGE("shm_open(%s) failed: %s", c->shm_name, strerror(errno));
            free(c);
            return NULL;
        }
        if (ftruncate(c->shm_fd, (off_t)c->shm_total) != 0) {
            ILOGE("ftruncate(%zu) failed: %s", c->shm_total, strerror(errno));
            close(c->shm_fd); shm_unlink(c->shm_name); free(c);
            return NULL;
        }
        c->shm_base = mmap(NULL, c->shm_total, PROT_READ | PROT_WRITE, MAP_SHARED, c->shm_fd, 0);
        if (c->shm_base == MAP_FAILED) {
            ILOGE("mmap(%zu) failed: %s", c->shm_total, strerror(errno));
            close(c->shm_fd); shm_unlink(c->shm_name); free(c);
            return NULL;
        }
        memset(c->shm_base, 0, c->shm_total);
        c->hdr = (IpcShmHeader*)c->shm_base;
        c->hdr->magic = IPC_MAGIC;
        c->hdr->version = IPC_VERSION;
        c->hdr->world = (uint32_t)world;
        c->hdr->rank_stride = (uint64_t)c->rank_stride;
        c->hdr->region_bytes = (uint64_t)c->region_bytes;
        c->hdr->slot_stride = c->slot_stride;
        c->hdr->oneshot = (uint32_t)c->oneshot;
        c->hdr->oneshot_uniform = (uint32_t)c->oneshot_uniform;
        c->hdr->tp_diag = (uint32_t)c->tp_diag;
        c->hdr->pids[0] = getpid();
        (void)cudaDeviceGetPCIBusId(c->hdr->pci_bus_id[0], sizeof(c->hdr->pci_bus_id[0]), c->cuda_dev);
        __atomic_store_n(&c->hdr->joined, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&c->hdr->ready, 1u, __ATOMIC_RELEASE);
    } else {
        for (;;) {
            if (ipc_bringup_aborted()) {
                ILOGE("bring-up aborted while waiting for head shm %s", c->shm_name);
                free(c);
                return NULL;
            }
            c->shm_fd = shm_open(c->shm_name, O_RDWR, 0600);
            if (c->shm_fd >= 0) {
                struct stat st;
                if (fstat(c->shm_fd, &st) == 0 && (size_t)st.st_size == c->shm_total) {
                    void* base = mmap(NULL, c->shm_total, PROT_READ | PROT_WRITE, MAP_SHARED, c->shm_fd, 0);
                    if (base != MAP_FAILED) {
                        IpcShmHeader* h = (IpcShmHeader*)base;
                        if (__atomic_load_n(&h->ready, __ATOMIC_ACQUIRE) == 1u &&
                            h->magic == IPC_MAGIC && h->version == IPC_VERSION &&
                            h->world == (uint32_t)world &&
                            h->slot_stride == c->slot_stride &&
                            h->rank_stride == (uint64_t)c->rank_stride) {
                            c->shm_base = base;
                            c->hdr = h;
                            break;
                        }
                        if (__atomic_load_n(&h->ready, __ATOMIC_ACQUIRE) == 1u) {
                            ILOGE("shm header mismatch on %s (world %u/%d stride %u/%u)",
                                  c->shm_name, h->world, world, h->slot_stride, c->slot_stride);
                            munmap(base, c->shm_total); close(c->shm_fd); free(c);
                            return NULL;
                        }
                        munmap(base, c->shm_total);
                    }
                }
                close(c->shm_fd);
                c->shm_fd = -1;
            }
            if (ipc_now_ns() - t0 > cap_ns) {
                ILOGE("timed out waiting for shm %s", c->shm_name);
                free(c);
                return NULL;
            }
            struct timespec d = { .tv_sec = 0, .tv_nsec = 1000000 };
            nanosleep(&d, NULL);
        }
        (void)cudaDeviceGetPCIBusId(c->hdr->pci_bus_id[rank], sizeof(c->hdr->pci_bus_id[rank]), c->cuda_dev);
        __atomic_store_n(&c->hdr->pids[rank], getpid(), __ATOMIC_RELEASE);
        __atomic_fetch_add(&c->hdr->joined, 1u, __ATOMIC_ACQ_REL);
    }

    /* Wait until all `world` ranks have registered their PIDs in the shared header. */
    while (__atomic_load_n(&c->hdr->joined, __ATOMIC_ACQUIRE) < (uint32_t)world) {
        if (ipc_bringup_aborted()) {
            ILOGE("bring-up aborted waiting for peers (%u/%d joined)", c->hdr->joined, world);
            munmap(c->shm_base, c->shm_total); close(c->shm_fd);
            if (rank == 0) shm_unlink(c->shm_name);
            free(c);
            return NULL;
        }
        if (rank != 0 && !ipc_peer_alive(c, 0)) {
            ILOGE("rank 0 died during shm bring-up on %s", c->shm_name);
            munmap(c->shm_base, c->shm_total); close(c->shm_fd); free(c);
            return NULL;
        }
        if (ipc_now_ns() - t0 > cap_ns) {
            ILOGE("timed out waiting for all %d ranks to join %s", world, c->shm_name);
            munmap(c->shm_base, c->shm_total); close(c->shm_fd);
            if (rank == 0) shm_unlink(c->shm_name);
            free(c);
            return NULL;
        }
        struct timespec d = { .tv_sec = 0, .tv_nsec = 1000000 };
        nanosleep(&d, NULL);
    }

    for (int r = 0; r < world; r++) {
        size_t off = IPC_HDR_BYTES + (size_t)r * c->rank_stride;
        c->peer_hbuf[r] = (char*)c->shm_base + off;
        c->peer_dbuf[r] = NULL;
    }
    c->hbuf = c->peer_hbuf[rank];

    /* Register shm with CUDA. Linux 7.0 + NVIDIA driver 620+ reject overlapping cudaHostRegister()
     * across processes on the same tmpfs pages. For world > 2, GPUs never need peer_dbuf so we
     * directly register each rank's disjoint slice (c->hbuf, c->rank_stride). For world == 2, try
     * full-shm registration via a 2-step handshake to preserve zero-copy-aliased mode on older
     * drivers while falling back cleanly to disjoint own-slice registration (full BAR1 P2P still
     * engages identically!). */
    if (world > 2) {
        c->shm_own_only = 1;
    } else {
        if (rank == 0) {
            ce = cudaHostRegister(c->shm_base, c->shm_total, cudaHostRegisterMapped | cudaHostRegisterPortable);
            int r0_ok = (ce == cudaSuccess);
            if (!r0_ok) (void)cudaGetLastError();
            __atomic_store_n(&c->hdr->reg_phase0, r0_ok ? 1u : 2u, __ATOMIC_RELEASE);
            while (__atomic_load_n(&c->hdr->reg_own_only, __ATOMIC_ACQUIRE) == 0u) {
                if (ipc_bringup_aborted() || !ipc_peer_alive(c, 1)) break;
                struct timespec d = { .tv_sec = 0, .tv_nsec = 200000 };
                nanosleep(&d, NULL);
            }
            uint32_t mode = __atomic_load_n(&c->hdr->reg_own_only, __ATOMIC_ACQUIRE);
            if (mode == 2u && r0_ok) {
                c->shm_own_only = 0;
                c->cuda_registered = 1;
            } else {
                if (r0_ok) (void)cudaHostUnregister(c->shm_base);
                __atomic_store_n(&c->hdr->reg_phase0, 3u, __ATOMIC_RELEASE);
                c->shm_own_only = 1;
            }
        } else {
            while (__atomic_load_n(&c->hdr->reg_phase0, __ATOMIC_ACQUIRE) == 0u) {
                if (ipc_bringup_aborted() || !ipc_peer_alive(c, 0)) break;
                struct timespec d = { .tv_sec = 0, .tv_nsec = 200000 };
                nanosleep(&d, NULL);
            }
            uint32_t ph = __atomic_load_n(&c->hdr->reg_phase0, __ATOMIC_ACQUIRE);
            if (ph == 1u) {
                ce = cudaHostRegister(c->shm_base, c->shm_total, cudaHostRegisterMapped | cudaHostRegisterPortable);
                if (ce == cudaSuccess) {
                    c->shm_own_only = 0;
                    c->cuda_registered = 1;
                    __atomic_store_n(&c->hdr->reg_own_only, 2u, __ATOMIC_RELEASE);
                } else {
                    (void)cudaGetLastError();
                    __atomic_store_n(&c->hdr->reg_own_only, 1u, __ATOMIC_RELEASE);
                    while (__atomic_load_n(&c->hdr->reg_phase0, __ATOMIC_ACQUIRE) != 3u) {
                        if (ipc_bringup_aborted() || !ipc_peer_alive(c, 0)) break;
                        struct timespec d = { .tv_sec = 0, .tv_nsec = 200000 };
                        nanosleep(&d, NULL);
                    }
                    c->shm_own_only = 1;
                }
            } else {
                __atomic_store_n(&c->hdr->reg_own_only, 1u, __ATOMIC_RELEASE);
                c->shm_own_only = 1;
            }
        }
    }

    if (c->shm_own_only) {
        (void)mlock(c->hbuf, c->rank_stride);
        ce = cudaHostRegister(c->hbuf, c->rank_stride, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (ce != cudaSuccess) {
            ILOGE("cudaHostRegister(own slice %zu bytes) failed on dev %d: %s", c->rank_stride, c->cuda_dev, cudaGetErrorString(ce));
            munmap(c->shm_base, c->shm_total); close(c->shm_fd);
            if (rank == 0) shm_unlink(c->shm_name);
            free(c);
            return NULL;
        }
        c->cuda_registered = 1;
        void* own_d = NULL;
        ce = cudaHostGetDevicePointer(&own_d, c->hbuf, 0);
        if (ce != cudaSuccess) {
            ILOGE("cudaHostGetDevicePointer(own slice) failed: %s", cudaGetErrorString(ce));
            cudaHostUnregister(c->hbuf);
            munmap(c->shm_base, c->shm_total); close(c->shm_fd);
            if (rank == 0) shm_unlink(c->shm_name);
            free(c);
            return NULL;
        }
        c->peer_dbuf[rank] = own_d;
        c->dbuf = own_d;
    } else {
        (void)mlock(c->shm_base, c->shm_total);
        void* base_d = NULL;
        ce = cudaHostGetDevicePointer(&base_d, c->shm_base, 0);
        if (ce != cudaSuccess) {
            ILOGE("cudaHostGetDevicePointer(shm) failed: %s", cudaGetErrorString(ce));
            cudaHostUnregister(c->shm_base);
            munmap(c->shm_base, c->shm_total); close(c->shm_fd);
            if (rank == 0) shm_unlink(c->shm_name);
            free(c);
            return NULL;
        }
        for (int r = 0; r < world; r++) {
            size_t off = IPC_HDR_BYTES + (size_t)r * c->rank_stride;
            c->peer_dbuf[r] = (char*)base_d + off;
        }
        c->dbuf = c->peer_dbuf[rank];
    }

    if (!ipc_alloc_pinned_devctx(&c->dev_ctx_h, &c->dev_ctx_host_d)) {
        cudaHostUnregister(c->shm_own_only ? c->hbuf : c->shm_base);
        munmap(c->shm_base, c->shm_total); close(c->shm_fd);
        if (rank == 0) shm_unlink(c->shm_name);
        free(c);
        return NULL;
    }
    c->dev_ctx_d = c->dev_ctx_host_d;

    c->dev_ctx_h->epoch = 0;
    c->dev_ctx_h->flags = (unsigned long long*)c->dbuf;
    if (world == 2 && !c->shm_own_only) {
        /* TRUE ZERO-COPY: our K1 writes straight into peer's recv_ring in coherent shared RAM! */
        int peer = 1 - rank;
        c->dev_ctx_h->send_ring = (unsigned char*)c->peer_dbuf[peer] + TP_RING_BASE + (size_t)TP_RING_SLOTS * c->slot_stride;
        c->dev_ctx_h->recv_ring = (unsigned char*)c->dbuf + TP_RING_BASE + (size_t)TP_RING_SLOTS * c->slot_stride;
    } else {
        c->dev_ctx_h->send_ring = (unsigned char*)c->dbuf + TP_RING_BASE;
        c->dev_ctx_h->recv_ring = (unsigned char*)c->dbuf + TP_RING_BASE + (size_t)TP_RING_SLOTS * c->slot_stride;
    }
    c->dev_ctx_h->gpu_ts        = NULL;
    c->dev_ctx_h->slot_stride   = c->slot_stride;
    c->dev_ctx_h->payload_bytes = c->payload_bytes;
    c->dev_ctx_h->rank          = rank;
    c->dev_ctx_h->fp32_payload  = 0;
    c->dev_ctx_h->len_local     = (unsigned long long*)((char*)c->dbuf + TP_LEN_LOCAL_OFF);
    c->dev_ctx_h->world         = (unsigned int)world;
    c->dev_ctx_h->rounds        = (unsigned int)c->rounds;
    c->dev_ctx_h->oneshot       = (unsigned int)c->oneshot;
    c->dev_ctx_h->oneshot_recv  = (world > 2) ? ((unsigned char*)c->dbuf + c->oneshot_recv_off) : NULL;
    c->dev_ctx_h->nway_flags    = (world > 2) ? ((unsigned long long*)((char*)c->dbuf + c->nway_flags_off)) : NULL;
    c->dev_ctx_h->nway_recv     = (world > 2) ? ((unsigned char*)c->dbuf + c->nway_recv_off) : NULL;
    if (world > 2) {
        void* qm = NULL;
        if (cudaMalloc(&qm, (size_t)TP_QPMASK_SLOTS * sizeof(unsigned int)) != cudaSuccess) {
            ILOGE("cudaMalloc(qp_mask) failed");
            cudaFreeHost(c->dev_ctx_h);
            cudaHostUnregister(c->shm_own_only ? c->hbuf : c->shm_base);
            munmap(c->shm_base, c->shm_total); close(c->shm_fd);
            if (rank == 0) shm_unlink(c->shm_name);
            free(c);
            return NULL;
        }
        cudaMemset(qm, 0, (size_t)TP_QPMASK_SLOTS * sizeof(unsigned int));
        c->qp_mask_dev = qm;
        c->dev_ctx_h->qp_mask = (unsigned int*)qm;
    }

    /* Optional single-host PCIe BAR1 P2P negotiation (direct GPU-to-GPU VRAM rings via CUDA IPC).
     * Unanimous vote across all ranks ensures SPMD agreement and clean fallback to IPC-SHM whenever
     * peers are hidden by CUDA_VISIBLE_DEVICES or lack hardware P2P access. */
    {
        int local_p2p_ok = 0;
        int peer_devs[TP_NWAY_MAX_WORLD];
        for (int p = 0; p < TP_NWAY_MAX_WORLD; p++) peer_devs[p] = -1;
        if (g_ipc_p2p_mode > 0 && c->hdr->pci_bus_id[rank][0] != '\0') {
            local_p2p_ok = 1;
            for (int p = 0; p < world; p++) {
                if (p == rank) { peer_devs[p] = c->cuda_dev; continue; }
                if (c->hdr->pci_bus_id[p][0] == '\0') { local_p2p_ok = 0; break; }
                int pdev = -1;
                cudaError_t ge = cudaDeviceGetByPCIBusId(&pdev, c->hdr->pci_bus_id[p]);
                if (ge != cudaSuccess || pdev < 0 || pdev == c->cuda_dev) {
                    (void)cudaGetLastError();
                    local_p2p_ok = 0;
                    break;
                }
                int can = 0;
                ge = cudaDeviceCanAccessPeer(&can, c->cuda_dev, pdev);
                if (ge != cudaSuccess || !can) {
                    (void)cudaGetLastError();
                    local_p2p_ok = 0;
                    break;
                }
                peer_devs[p] = pdev;
            }
        }
        __atomic_store_n(&c->hdr->p2p_req[rank], (uint32_t)local_p2p_ok, __ATOMIC_RELEASE);
        __atomic_fetch_add(&c->hdr->p2p_vote_done, 1u, __ATOMIC_ACQ_REL);
        while (__atomic_load_n(&c->hdr->p2p_vote_done, __ATOMIC_ACQUIRE) < (uint32_t)world) {
            if (ipc_bringup_aborted() || (rank != 0 && !ipc_peer_alive(c, 0))) break;
            struct timespec d = { .tv_sec = 0, .tv_nsec = 200000 };
            nanosleep(&d, NULL);
        }
        int all_p2p = (__atomic_load_n(&c->hdr->p2p_vote_done, __ATOMIC_ACQUIRE) >= (uint32_t)world);
        for (int p = 0; p < world && all_p2p; p++) {
            if (__atomic_load_n(&c->hdr->p2p_req[p], __ATOMIC_ACQUIRE) != 1u) all_p2p = 0;
        }
        if (!all_p2p && g_ipc_p2p_mode == 2 && rank == 0) {
            ILOGE("IPC-P2P requested but peer GPUs are not mutually visible/accessible "
                  "(launch ranks with --cuda-device 0..%d without isolating CUDA_VISIBLE_DEVICES); falling back to IPC-SHM",
                  world - 1);
        }
        if (all_p2p) {
            size_t ring_bytes = (world == 2)
                ? ((size_t)TP_RING_SLOTS * c->slot_stride)
                : (((size_t)c->rounds * TP_RING_SLOTS + (size_t)(c->oneshot ? world : 0) * TP_RING_SLOTS) * c->slot_stride);
            size_t vbytes = IPC_P2P_HDR_BYTES + ring_bytes;
            int my_open_ok = 1;
            for (int p = 0; p < world && my_open_ok; p++) {
                if (p == rank) continue;
                cudaError_t pe = cudaDeviceEnablePeerAccess(peer_devs[p], 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                    ILOGE("IPC-P2P rank %d cudaDeviceEnablePeerAccess(%d) failed: %s", rank, peer_devs[p], cudaGetErrorString(pe));
                    my_open_ok = 0;
                }
                (void)cudaGetLastError();
            }
            if (my_open_ok) {
                cudaError_t me = cudaMalloc(&c->p2p_vram, vbytes);
                if (me != cudaSuccess || !c->p2p_vram) {
                    ILOGE("IPC-P2P rank %d cudaMalloc(%zu) failed: %s", rank, vbytes, cudaGetErrorString(me));
                    my_open_ok = 0;
                } else {
                    c->p2p_vram_bytes = vbytes;
                    (void)cudaMemset(c->p2p_vram, 0, vbytes);
                    (void)cudaDeviceSynchronize();
                    cudaIpcMemHandle_t h;
                    memset(&h, 0, sizeof(h));
                    me = cudaIpcGetMemHandle(&h, c->p2p_vram);
                    if (me != cudaSuccess) {
                        ILOGE("IPC-P2P rank %d cudaIpcGetMemHandle failed: %s", rank, cudaGetErrorString(me));
                        my_open_ok = 0;
                    } else {
                        c->hdr->p2p_handles[rank] = h;
                    }
                }
            }
            if (rank == 0) c->hdr->p2p_vram_bytes = (uint64_t)vbytes;
            __atomic_fetch_add(&c->hdr->p2p_handles_ready, 1u, __ATOMIC_ACQ_REL);
            while (__atomic_load_n(&c->hdr->p2p_handles_ready, __ATOMIC_ACQUIRE) < (uint32_t)world) {
                if (ipc_bringup_aborted() || (rank != 0 && !ipc_peer_alive(c, 0))) { my_open_ok = 0; break; }
                struct timespec d = { .tv_sec = 0, .tv_nsec = 200000 };
                nanosleep(&d, NULL);
            }
            if (my_open_ok) {
                for (int p = 0; p < world; p++) {
                    if (p == rank) { c->p2p_peer_vram[p] = c->p2p_vram; continue; }
                    cudaError_t oe = cudaIpcOpenMemHandle(&c->p2p_peer_vram[p], c->hdr->p2p_handles[p],
                                                          cudaIpcMemLazyEnablePeerAccess);
                    if (oe != cudaSuccess || !c->p2p_peer_vram[p]) {
                        ILOGE("IPC-P2P rank %d cudaIpcOpenMemHandle(peer %d) failed: %s",
                              rank, p, cudaGetErrorString(oe));
                        my_open_ok = 0;
                        break;
                    }
                }
            }
            if (my_open_ok) {
                /* Keep host mirror of TpP2pPeers; device reads directly from local VRAM (p2p_vram + 1024)
                 * and tp_dev_ctx from local VRAM (p2p_vram + 2048) -> 0 PCIe host-RAM reads per barrier! */
                c->p2p_h = (TpP2pPeers*)calloc(1, sizeof(TpP2pPeers));
                if (!c->p2p_h) my_open_ok = 0;
            }
            __atomic_store_n(&c->hdr->p2p_open_ok[rank], (uint32_t)my_open_ok, __ATOMIC_RELEASE);
            __atomic_fetch_add(&c->hdr->p2p_open_done, 1u, __ATOMIC_ACQ_REL);
            while (__atomic_load_n(&c->hdr->p2p_open_done, __ATOMIC_ACQUIRE) < (uint32_t)world) {
                if (ipc_bringup_aborted() || (rank != 0 && !ipc_peer_alive(c, 0))) break;
                struct timespec d = { .tv_sec = 0, .tv_nsec = 200000 };
                nanosleep(&d, NULL);
            }
            int all_open = (__atomic_load_n(&c->hdr->p2p_open_done, __ATOMIC_ACQUIRE) >= (uint32_t)world);
            for (int p = 0; p < world && all_open; p++) {
                if (__atomic_load_n(&c->hdr->p2p_open_ok[p], __ATOMIC_ACQUIRE) != 1u) all_open = 0;
            }
            if (all_open) {
                _Static_assert(sizeof(TpP2pPeers) <= 1024u, "TpP2pPeers must fit in [1024..2048) of p2p_vram header");
                _Static_assert(sizeof(tp_dev_ctx) <= 1024u, "tp_dev_ctx must fit in [2048..3072) of p2p_vram header");
                int shadow_ok = 1;
                if (c->shm_own_only) {
                    void* sh_h = NULL;
                    void* sh_d = NULL;
                    if (cudaHostAlloc(&sh_h, (size_t)TP_NWAY_MAX_WORLD * sizeof(unsigned long long),
                                      cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                        cudaHostGetDevicePointer(&sh_d, sh_h, 0) == cudaSuccess) {
                        memset(sh_h, 0, (size_t)TP_NWAY_MAX_WORLD * sizeof(unsigned long long));
                        c->peer_cpu_done_h = (unsigned long long*)sh_h;
                        c->peer_cpu_done_d = (unsigned long long*)sh_d;
                    } else {
                        if (sh_h) cudaFreeHost(sh_h);
                        shadow_ok = 0;
                    }
                }
                size_t nway_bytes = (size_t)c->rounds * TP_RING_SLOTS * c->slot_stride;
                for (int p = 0; p < world && shadow_ok; p++) {
                    unsigned char* pbase = (unsigned char*)c->p2p_peer_vram[p];
                    if (world == 2) {
                        c->p2p_h->w2_recv[p] = pbase + IPC_P2P_HDR_BYTES;
                        c->p2p_h->peer_cpu_done[p] = c->shm_own_only
                            ? &c->peer_cpu_done_d[p]
                            : (unsigned long long*)((char*)c->peer_dbuf[p] + TP_F_CPU_DONE);
                    } else {
                        c->p2p_h->nway_recv[p] = pbase + IPC_P2P_HDR_BYTES;
                        c->p2p_h->oneshot_recv[p] = c->oneshot ? (pbase + IPC_P2P_HDR_BYTES + nway_bytes) : NULL;
                        c->p2p_h->peer_cpu_done[p] = c->shm_own_only
                            ? &c->peer_cpu_done_d[p]
                            : (unsigned long long*)((char*)c->peer_dbuf[p] + c->nway_flags_off
                                                    + (size_t)rank * TP_CL + TP_NWAY_CPU_OFF);
                    }
                    c->p2p_h->local_ack[p] = (unsigned long long*)((unsigned char*)c->p2p_vram + (size_t)p * TP_CL);
                    c->p2p_h->peer_ack[p]  = (unsigned long long*)(pbase + (size_t)rank * TP_CL);
                }
                c->p2p_h->flags = 1u;
                c->p2p_h->epoch_host = (unsigned long long*)c->dev_ctx_host_d;
                c->p2p_d = (unsigned char*)c->p2p_vram + 1024u;
                c->dev_ctx_vram = (unsigned char*)c->p2p_vram + 2048u;
                c->dev_ctx_h->p2p = (TpP2pPeers*)c->p2p_d;
                if (shadow_ok &&
                    cudaMemcpy(c->p2p_d, c->p2p_h, sizeof(TpP2pPeers), cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(c->dev_ctx_vram, c->dev_ctx_h, sizeof(tp_dev_ctx), cudaMemcpyHostToDevice) == cudaSuccess) {
                    c->dev_ctx_d = c->dev_ctx_vram;
                    c->p2p_active = 1;
                } else {
                    ILOGE("IPC-P2P rank %d cudaMemcpy(p2p_d/dev_ctx_vram) failed; falling back to IPC-SHM", rank);
                    c->dev_ctx_h->p2p = NULL;
                    c->dev_ctx_vram = NULL;
                    c->p2p_d = NULL;
                }
            }
            if (!c->p2p_active) {
                for (int p = 0; p < world; p++) {
                    if (p != rank && c->p2p_peer_vram[p]) {
                        (void)cudaIpcCloseMemHandle(c->p2p_peer_vram[p]);
                        c->p2p_peer_vram[p] = NULL;
                    }
                }
                if (c->p2p_vram) { (void)cudaFree(c->p2p_vram); c->p2p_vram = NULL; }
                free(c->p2p_h); c->p2p_h = NULL; c->p2p_d = NULL; c->dev_ctx_vram = NULL;
            }
        }
    }

    if (c->p2p_active) {
        ILOGE("IPC-P2P UP: rank %d/%d dev=%d bus=%s shm=%s (%.1f MiB) p2p_vram=%.1f MiB/rank mode=%s (direct BAR1 GPU-to-GPU)",
              rank, world, c->cuda_dev, c->hdr->pci_bus_id[rank], c->shm_name,
              (double)c->shm_total / (1024.0 * 1024.0), (double)c->p2p_vram_bytes / (1024.0 * 1024.0),
              world == 2 ? "w2-bar1-push" : (c->oneshot_uniform ? "oneshot-bar1-push" : "tree-bar1-push"));
    } else {
        ILOGE("IPC-SHM UP: rank %d/%d dev=%d shm=%s total=%.2f MiB mode=%s",
              rank, world, c->cuda_dev, c->shm_name, (double)c->shm_total / (1024.0 * 1024.0),
              world == 2 ? (c->shm_own_only ? "own-slice-copy" : "zero-copy-aliased")
                         : (c->oneshot_uniform ? "oneshot-uniform" : (c->oneshot ? "mixed-oneshot" : "tree")));
    }
    return c;
}

int ipc_net_oneshot_on(IpcCtx* c) { return c ? c->oneshot : 0; }
int ipc_net_set_payload(IpcCtx* c, int payload_bytes, int fp32) {
    if (!c || payload_bytes <= 0 || (size_t)payload_bytes + TP_TAIL_BYTES > c->slot_stride) return -1;
    c->payload_bytes = (unsigned)payload_bytes;
    c->dev_ctx_h->payload_bytes = (unsigned)payload_bytes;
    c->dev_ctx_h->fp32_payload = fp32 ? 1u : 0u;
    if (c->dev_ctx_vram) {
        (void)cudaMemcpy((char*)c->dev_ctx_vram + offsetof(tp_dev_ctx, payload_bytes),
                         &c->dev_ctx_h->payload_bytes, sizeof(unsigned int), cudaMemcpyHostToDevice);
        (void)cudaMemcpy((char*)c->dev_ctx_vram + offsetof(tp_dev_ctx, fp32_payload),
                         &c->dev_ctx_h->fp32_payload, sizeof(unsigned int), cudaMemcpyHostToDevice);
    }
    return 0;
}
int ipc_net_set_recv_mode(IpcCtx* c, int gpu) {
    if (!c) return -1;
    c->recv_gpu = gpu ? 1 : 0;
    return 0;
}
int ipc_net_p2p_active(const IpcCtx* c) {
    return (c && c->p2p_active && c->p2p_h && (c->p2p_h->flags & 1u)) ? 1 : 0;
}
void ipc_net_set_p2p_active(IpcCtx* c, int on) {
    if (!c || !c->p2p_active || !c->p2p_h) return;
    unsigned int fl = on ? 1u : 0u;
    __atomic_store_n(&c->p2p_h->flags, fl, __ATOMIC_RELEASE);
    if (c->p2p_d) {
        (void)cudaMemcpy((char*)c->p2p_d + offsetof(TpP2pPeers, flags),
                         &fl, sizeof(unsigned int), cudaMemcpyHostToDevice);
    }
}
void ipc_net_mark_proxy_starting(IpcCtx* c) {
    if (c) __atomic_store_n(&c->proxy_running, 1, __ATOMIC_RELEASE);
}
void ipc_net_set_parent(IpcCtx* c, IpcCtx* parent) { if (c) c->parent = parent; }

uint64_t ipc_net_rx_done(const IpcCtx* c) { return *iflagp(c, TP_F_RX_DONE); }
uint64_t ipc_net_xchg_gen(const IpcCtx* c) { return c->gen; }
uint64_t ipc_net_gen_add(IpcCtx* c, uint64_t delta) { c->gen += delta; return c->gen; }
uint64_t ipc_net_probe_hits(const IpcCtx* c) { return c->probe_hits; }
const char* ipc_net_peer_ip(IpcCtx* c) { return c->peer_ip; }
void* ipc_net_ctx_dptr(IpcCtx* c) { return c->dev_ctx_d; }
void* ipc_net_flags_dptr(IpcCtx* c) { return c->dbuf; }
void* ipc_net_send_dptr(IpcCtx* c) { return c->dev_ctx_h->send_ring; }
void* ipc_net_recv_dptr(IpcCtx* c) { return c->dev_ctx_h->recv_ring; }
void* ipc_net_send_hptr(IpcCtx* c) { return ipc_ctrl_send_slot(c); }
void* ipc_net_recv_hptr(IpcCtx* c) { return ipc_ctrl_last_slot(c, 1 - c->rank); }
void* ipc_net_ctrl_recv_hptr(IpcCtx* c, int src) { return ipc_ctrl_last_slot(c, src); }
void* ipc_net_ctrl_send_hptr(IpcCtx* c) { return ipc_ctrl_send_slot(c); }
int   ipc_net_world(IpcCtx* c) { return c->world; }
int   ipc_net_rank(IpcCtx* c) { return c->rank; }
unsigned long long ipc_net_device_epoch(IpcCtx* c) { return c->dev_ctx_h->epoch; }
unsigned long long ipc_net_gate_waits(IpcCtx* c) { return c->dev_ctx_h->gate_waits; }
unsigned long long ipc_net_gpu_ready(IpcCtx* c) { return *iflagp(c, TP_F_GPU_READY); }
unsigned long long ipc_net_tail_fires(IpcCtx* c) { return c->tail_fires; }
unsigned long long ipc_net_gpu_rx_skips(IpcCtx* c) { return c->gpu_rx_skips; }
unsigned long long ipc_net_abort_status(IpcCtx* c) { return *iflagp(c, TP_F_ABORT); }

int ipc_net_pin_thread(int core) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(core, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set)) return -1;
    cpu_set_t rb; CPU_ZERO(&rb);
    if (pthread_getaffinity_np(pthread_self(), sizeof(rb), &rb)) return -1;
    return (CPU_ISSET(core, &rb) && CPU_COUNT(&rb) == 1) ? 0 : -1;
}

int ipc_net_bench_cq_hold(IpcCtx* c, unsigned hold, unsigned hold_us) {
    if (hold > TP_RING_SLOTS) return -1;
    c->cq_hold = hold;
    c->cq_hold_ns = (uint64_t)hold_us * 1000ULL;
    return 0;
}

void ipc_net_bench_config(IpcCtx* c, unsigned inject_delay_us_max, int ts_on) {
    c->inject_delay_us_max = inject_delay_us_max;
    c->ts_on = ts_on;
    if (ts_on && !c->cpu_ts) {
        c->cpu_ts = (uint64_t*)calloc((size_t)TP_GTS_EPOCHS * 5, sizeof(uint64_t));
        void* h = NULL;
        if (cudaHostAlloc(&h, (size_t)TP_GTS_EPOCHS * TP_GTS_STRIDE * sizeof(uint64_t),
                          cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
            memset(h, 0, (size_t)TP_GTS_EPOCHS * TP_GTS_STRIDE * sizeof(uint64_t));
            void* d = NULL;
            if (cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                c->gpu_ts_h = (uint64_t*)h;
                c->dev_ctx_h->gpu_ts = (unsigned long long*)d;
                if (c->dev_ctx_vram) {
                    (void)cudaMemcpy((char*)c->dev_ctx_vram + offsetof(tp_dev_ctx, gpu_ts),
                                     &c->dev_ctx_h->gpu_ts, sizeof(c->dev_ctx_h->gpu_ts), cudaMemcpyHostToDevice);
                }
            } else {
                cudaFreeHost(h);
            }
        }
    }
}

uint64_t ipc_net_now_ns(void) { return ipc_now_ns(); }
uint64_t* ipc_net_cpu_ts(IpcCtx* c) { return c->cpu_ts; }
uint64_t* ipc_net_gpu_ts(IpcCtx* c) { return c->gpu_ts_h; }

void ipc_net_counters(IpcCtx* c, unsigned long long* posted, unsigned long long* retired,
                      unsigned long long* released, unsigned long long* tail_fires) {
    if (posted) *posted = c->posted_epochs;
    if (retired) *retired = c->retired_epochs;
    if (released) *released = c->released_epochs;
    if (tail_fires) *tail_fires = c->tail_fires;
}

void ipc_net_request_flush(IpcCtx* c, uint64_t target_epoch) {
    __atomic_store_n(&c->flush_req, target_epoch, __ATOMIC_RELEASE);
}

int ipc_net_flush(IpcCtx* c) {
    if (!c) return -1;
    uint64_t tgt = __atomic_load_n(iflagp(c, TP_F_GPU_READY), __ATOMIC_ACQUIRE);
    if (__atomic_load_n(&c->proxy_running, __ATOMIC_ACQUIRE)) {
        ipc_net_request_flush(c, tgt);
        const uint64_t t0 = ipc_now_ns();
        while (c->retired_epochs < tgt) {
            if (c->aborted || *iflagp(c, TP_F_ABORT)) return -2;
            uint64_t dt = ipc_now_ns() - t0;
            if (dt > IPC_WDOG_NS) { ipc_set_abort(c, 6); return -3; }
            ipc_host_backoff(dt);
        }
    }
    return 0;
}

static void ipc_proxy_sleep_check(uint64_t* idle_since, int* parked) {
    uint64_t now = ipc_now_ns();
    if (*idle_since == 0) { *idle_since = now; return; }
    if (g_ipc_proxy_idle_us > 0 && now - *idle_since >= g_ipc_proxy_idle_us * 1000ULL) {
        uint64_t p0 = ipc_now_ns();
        struct timespec d = { .tv_sec = 0, .tv_nsec = 50000 }; /* 50 us poll sleep while idle */
        nanosleep(&d, NULL);
        __atomic_fetch_add(&g_ipc_proxy_parks, 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_ipc_proxy_park_ns, ipc_now_ns() - p0, __ATOMIC_RELAXED);
        *parked = 1;
    } else {
        ipc_cpu_relax();
    }
}

static inline void ipc_publish_len_to_peer(const IpcCtx* c, void* peer_base, uint64_t e, uint64_t clean_tag) {
    (void)c;
    volatile uint64_t* lp = (volatile uint64_t*)((char*)peer_base + TP_LEN_PEER_OFF);
    __atomic_store_n(&lp[e & (TP_LEN_EPOCHS - 1)], clean_tag, __ATOMIC_RELEASE);
}

/* Phase 1B 16-byte commit mirror: [8..16) = clean_tag written before release-store of [0..8) = epoch. */
static inline void ipc_store_commit16(volatile uint64_t* pcf, uint64_t e, uint64_t clean_tag) {
    __atomic_store_n(&pcf[1], clean_tag, __ATOMIC_RELEASE);
    __atomic_store_n(&pcf[0], e, __ATOMIC_RELEASE);
}

static int ipc_resolve_len(IpcCtx* c, uint64_t e, int src_peer, volatile uint64_t* rxd, uint64_t* out_len) {
    volatile uint64_t* pcf = (c->world == 2)
        ? iflagp(c, TP_F_PEER_COMMITTED)
        : inway_flagp(c, src_peer, TP_NWAY_PEER_OFF);
    const size_t ring_off = c->oneshot_uniform ? TP_LEN_LOCAL_OFF : TP_LEN_PEER_OFF;
    volatile uint64_t* slot = (volatile uint64_t*)((char*)c->hbuf + ring_off) + (e & (TP_LEN_EPOCHS - 1));
    uint64_t tag = (src_peer >= 0) ? __atomic_load_n(&pcf[1], __ATOMIC_ACQUIRE) : 0;
    if (TP_LEN_TAG_EPOCH(tag) != e) {
        uint64_t rtag = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
        if (TP_LEN_TAG_EPOCH(rtag) == e) {
            tag = rtag;
        } else if (c->oneshot_uniform && src_peer >= 0 && __atomic_load_n(&pcf[0], __ATOMIC_ACQUIRE) > e) {
            return 0;
        } else {
            uint64_t t0 = ipc_now_ns();
            for (;;) {
                if (c->aborted || *iflagp(c, TP_F_ABORT)) return -1;
                if (rxd && __atomic_load_n(rxd, __ATOMIC_ACQUIRE) >= e) return 2;
                if (src_peer >= 0) {
                    tag = __atomic_load_n(&pcf[1], __ATOMIC_ACQUIRE);
                    if (TP_LEN_TAG_EPOCH(tag) == e) break;
                }
                rtag = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
                if (TP_LEN_TAG_EPOCH(rtag) == e) { tag = rtag; break; }
                if (c->oneshot_uniform && src_peer >= 0 && __atomic_load_n(&pcf[0], __ATOMIC_ACQUIRE) > e) return 0;
                if (src_peer >= 0 && !ipc_peer_alive(c, src_peer)) {
                    ILOGE("peer %d died while awaiting len_peer epoch %llu", src_peer, (unsigned long long)e);
                    ipc_set_abort(c, 10);
                    return -1;
                }
                uint64_t dt = ipc_now_ns() - t0;
                if (dt > IPC_TAIL_WAIT_NS) {
                    ILOGE("len-ring timeout epoch %llu (peer %d commit_tag=%016llx ring_tag=%016llx)",
                          (unsigned long long)e, src_peer, (unsigned long long)tag, (unsigned long long)rtag);
                    ipc_set_abort(c, 9);
                    return -1;
                }
                ipc_host_backoff(dt);
            }
            c->len_waits++;
        }
    }
    uint64_t len = TP_LEN_TAG_BYTES(tag);
    if (len == 0 || len > c->slot_stride - TP_TAIL_BYTES) {
        ILOGE("malformed len %llu for epoch %llu (peer %d, cap %u)",
              (unsigned long long)len, (unsigned long long)e, src_peer, c->slot_stride - TP_TAIL_BYTES);
        c->tail_fires++;
        ipc_set_abort(c, 2);
        return -1;
    }
    *out_len = len;
    return 1;
}

/* Pick a rank-distinct allowed CPU core so single-host TP proxies never contend on core 4. */
static int ipc_pick_proxy_core(const IpcCtx* c, int requested_core) {
    if (requested_core < 0) return -1;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 1) return requested_core;
    cpu_set_t avail;
    CPU_ZERO(&avail);
    if (pthread_getaffinity_np(pthread_self(), sizeof(avail), &avail) != 0) {
        return (requested_core + c->rank * 2 + (c->tcp_port & 1)) % (int)ncpu;
    }
    int allowed[1024];
    int n_allowed = 0;
    for (int i = 0; i < (int)ncpu && i < CPU_SETSIZE && n_allowed < 1024; i++) {
        if (CPU_ISSET(i, &avail)) allowed[n_allowed++] = i;
    }
    if (n_allowed <= 1) return requested_core;
    int stride = (n_allowed >= c->world * 4) ? 2 : 1;
    int idx = (requested_core + c->rank * stride + (c->tcp_port & 1)) % n_allowed;
    return allowed[idx];
}

static void ipc_proxy_loop_world2(IpcCtx* c, int core) {
    __atomic_store_n(&c->proxy_running, 1, __ATOMIC_RELEASE);
    int pin_core = ipc_pick_proxy_core(c, core);
    if (pin_core >= 0 && ipc_net_pin_thread(pin_core)) {
        ILOGE("warn: ipc proxy could not pin to core %d (continuing)", pin_core);
    } else if (pin_core >= 0) {
        ILOGE("ipc proxy rank %d/%d pinned to core %d (requested %d)", c->rank, c->world, pin_core, core);
    }
    int peer = 1 - c->rank;
    void* pbase = c->peer_hbuf[peer];
    uint64_t next_to_post = 1;
    uint64_t next_release = 1;
    uint64_t wdog_since = 0;
    uint64_t idle_since = 0;
    unsigned ticks = 0;
    int parked = 0;

    while (!__atomic_load_n(&c->aborted, __ATOMIC_RELAXED) &&
           !__atomic_load_n(iflagp(c, TP_F_ABORT), __ATOMIC_RELAXED)) {
        int did_work = 0;

        /* Watchdog + dead-peer check */
        uint64_t rx_done = c->recv_gpu ? __atomic_load_n(iflagp(c, TP_F_RX_DONE), __ATOMIC_RELAXED) : 0;
        uint64_t matched = c->recv_gpu
            ? (next_release > rx_done + 1 ? next_release : rx_done + 1)
            : (next_release > rx_done ? next_release : rx_done);
        if ((c->released_epochs > 0 || rx_done > 0) && next_to_post > matched) {
            if (wdog_since == 0) wdog_since = ipc_now_ns();
            else if (((ticks++) & 0x3FFu) == 0u) {
                if (!ipc_peer_alive(c, peer)) {
                    ILOGE("peer %d process gone — aborting (code 10)", peer);
                    ipc_set_abort(c, 10);
                    break;
                }
                if (ipc_now_ns() - wdog_since > IPC_WDOG_NS) {
                    ILOGE("WATCHDOG: peer %d stalled at epoch %llu", peer, (unsigned long long)(next_to_post - 1));
                    ipc_set_abort(c, 6);
                    break;
                }
            }
        } else {
            wdog_since = 0;
            if (((ticks++) & 0x3FFFu) == 0u && !ipc_peer_alive(c, peer)) {
                ILOGE("peer %d process gone — aborting (code 10)", peer);
                ipc_set_abort(c, 10);
                break;
            }
        }

        /* SEND: zero-copy! K1 already wrote payload + tail directly into peer.recv_ring[e%R]. */
        uint64_t w = __atomic_load_n(iflagp(c, TP_F_GPU_READY), __ATOMIC_ACQUIRE);
        if (w >= next_to_post) {
            if (c->p2p_active && w > next_to_post + TP_RING_SLOTS) next_to_post = w - TP_RING_SLOTS;
            volatile uint64_t* ll = (volatile uint64_t*)((char*)c->hbuf + TP_LEN_LOCAL_OFF);
            volatile uint64_t* pcf = iflagp_base(pbase, TP_F_PEER_COMMITTED);
            int ok = 1;
            for (uint64_t e = next_to_post; e <= w; e++) {
                uint64_t tag = __atomic_load_n(&ll[e & (TP_LEN_EPOCHS - 1)], __ATOMIC_ACQUIRE);
                if (c->p2p_active && TP_LEN_TAG_EPOCH(tag) != e) continue; /* epoch ran directly over BAR1 P2P */
                uint64_t len = TP_LEN_TAG_BYTES(tag);
                if (TP_LEN_TAG_EPOCH(tag) != e || len == 0 || len > c->slot_stride - TP_TAIL_BYTES) {
                    ILOGE("LEN-RING DESYNC (ipc w2) at epoch %llu: tag=%016llx (ep=%llu len=%llu cap=%u)",
                          (unsigned long long)e, (unsigned long long)tag,
                          (unsigned long long)TP_LEN_TAG_EPOCH(tag), (unsigned long long)len,
                          c->slot_stride - TP_TAIL_BYTES);
                    ipc_set_abort(c, 9);
                    ok = 0;
                    break;
                }
                uint64_t clean_tag = tag & ~TP_LEN_FLAGS_MASK;
                if (c->shm_own_only) {
                    const char* src = ipc_send_slot_of(c, c->hbuf, e);
                    char* dst = ipc_recv_slot_of(c, pbase, e);
                    memcpy(dst, src, (size_t)len + TP_TAIL_BYTES);
                    __atomic_thread_fence(__ATOMIC_RELEASE);
                }
                if (c->ts_on) ipc_stamp(c, e, 0, ipc_now_ns());
                if (!c->recv_gpu) ipc_publish_len_to_peer(c, pbase, e, clean_tag);
                ipc_store_commit16(pcf, e, clean_tag);
                if (c->ts_on) ipc_stamp(c, e, 1, ipc_now_ns());
            }
            if (!ok) break;
            c->posted_epochs = w;
            next_to_post = w + 1;
            did_work = 1;
        }

        /* RETIRE (I3 reuse credit): honor bench cq_hold if set; else immediate after publish. */
        if (c->posted_epochs > c->retired_epochs) {
            int hold = 0;
            if (c->cq_hold) {
                uint64_t unret = c->posted_epochs - c->retired_epochs;
                if (unret < (uint64_t)c->cq_hold) { hold = 1; c->hold_since = 0; }
                else if (c->cq_hold_ns) {
                    uint64_t t = ipc_now_ns();
                    if (!c->hold_since) c->hold_since = t;
                    if (t - c->hold_since < c->cq_hold_ns) hold = 1; else c->hold_since = 0;
                }
            }
            if (!hold) {
                __atomic_store_n(iflagp(c, TP_F_TX_RETIRED), c->posted_epochs, __ATOMIC_RELEASE);
                c->retired_epochs = c->posted_epochs;
                if (c->ts_on) ipc_stamp(c, c->retired_epochs, 2, ipc_now_ns());
                did_work = 1;
            }
        }

        /* Mixed BAR1 P2P + SHM epochs (e.g. Pipe all_gather after d41x BAR1 P2P):
         * BAR1 P2P kernels advance dev_ctx->epoch (mirrored to dev_ctx_h->epoch) without
         * using SHM send_ring or TP_F_GPU_READY. Once all SHM epochs <= w are retired,
         * every epoch <= (ep - 1) has completed on the GPU stream, so advance TP_F_TX_RETIRED
         * up to (ep - 1) so a subsequent legacy K1/K1m reuse gate never deadlocks on stale 0. */
        if (c->p2p_active && c->dev_ctx_h && !c->cq_hold) {
            uint64_t ep = __atomic_load_n(&c->dev_ctx_h->epoch, __ATOMIC_ACQUIRE);
            uint64_t w2 = __atomic_load_n(iflagp(c, TP_F_GPU_READY), __ATOMIC_ACQUIRE);
            if (w2 == w && ep > 1) {
                uint64_t safe_ret = ep - 1;
                if (safe_ret > c->retired_epochs && safe_ret >= c->posted_epochs) {
                    __atomic_store_n(iflagp(c, TP_F_TX_RETIRED), safe_ret, __ATOMIC_RELEASE);
                    c->retired_epochs = safe_ret;
                    did_work = 1;
                }
            }
        }

        /* AGREE: mirror AGREE_OUT -> peer.AGREE_IN directly in shm. */
        uint64_t ao = __atomic_load_n(iflagp(c, TP_F_AGREE_OUT), __ATOMIC_ACQUIRE);
        if (ao != c->agree_last) {
            __atomic_store_n(iflagp_base(pbase, TP_F_AGREE_IN), ao, __ATOMIC_RELEASE);
            c->agree_last = ao;
            did_work = 1;
        }

        /* Flush request */
        uint64_t fl = __atomic_load_n(&c->flush_req, __ATOMIC_ACQUIRE);
        if (fl && !c->cq_hold && c->retired_epochs >= fl) {
            __atomic_store_n(&c->flush_req, 0, __ATOMIC_RELEASE);
            did_work = 1;
        }

        /* RECV: visibility bounce (I5) when recv_gpu == 0. */
        if (!c->recv_gpu) {
            uint64_t pc = __atomic_load_n(iflagp(c, TP_F_PEER_COMMITTED), __ATOMIC_ACQUIRE);
            if (pc >= next_release) {
                if (c->p2p_active && pc > next_release + TP_RING_SLOTS) next_release = pc - TP_RING_SLOTS;
                if (c->ts_on) ipc_stamp(c, pc, 3, ipc_now_ns());
                volatile uint64_t* rxd = iflagp(c, TP_F_RX_DONE);
                volatile uint64_t* lpeer = (volatile uint64_t*)((char*)c->hbuf + TP_LEN_PEER_OFF);
                uint64_t validated = 0;
                int ok = 1;
                for (uint64_t e = next_release; e <= pc; e++) {
                    if (c->p2p_active && e < pc && TP_LEN_TAG_EPOCH(__atomic_load_n(&lpeer[e & (TP_LEN_EPOCHS - 1)], __ATOMIC_ACQUIRE)) != e) {
                        validated = e;
                        continue;
                    }
                    if (__atomic_load_n(rxd, __ATOMIC_ACQUIRE) >= e) {
                        c->gpu_rx_skips++;
                        validated = e;
                        continue;
                    }
                    uint64_t len = 0;
                    int lrc = ipc_resolve_len(c, e, peer, rxd, &len);
                    if (lrc < 0) { ok = 0; break; }
                    if (lrc == 2) { c->gpu_rx_skips++; validated = e; continue; }
                    volatile uint64_t* tailp = (volatile uint64_t*)(ipc_recv_slot_of(c, c->hbuf, e) + len);
                    if (__atomic_load_n(tailp, __ATOMIC_ACQUIRE) == e) { validated = e; continue; }
                    uint64_t t0 = ipc_now_ns();
                    int gpu_done = 0;
                    for (;;) {
                        if (__atomic_load_n(tailp, __ATOMIC_ACQUIRE) == e) break;
                        if (__atomic_load_n(rxd, __ATOMIC_ACQUIRE) >= e) { gpu_done = 1; break; }
                        if (c->aborted || *iflagp(c, TP_F_ABORT)) { ok = 0; break; }
                        uint64_t dt = ipc_now_ns() - t0;
                        if (dt > IPC_TAIL_WAIT_NS) {
                            ILOGE("TAIL-EPOCH GUARD FIRED slot %llu tail=%llu expected %llu",
                                  (unsigned long long)(e & (TP_RING_SLOTS - 1)),
                                  (unsigned long long)*tailp, (unsigned long long)e);
                            c->tail_fires++;
                            ipc_set_abort(c, 2);
                            ok = 0;
                            break;
                        }
                        ipc_host_backoff(dt);
                    }
                    if (!ok) break;
                    if (gpu_done) c->gpu_rx_skips++;
                    else c->tail_waits++;
                    validated = e;
                }
                if (!ok) break;
                if (validated) {
                    __atomic_thread_fence(__ATOMIC_SEQ_CST);
                    __atomic_store_n(iflagp(c, TP_F_CPU_DONE), validated, __ATOMIC_RELEASE);
                    c->released_epochs = validated;
                    if (c->ts_on) ipc_stamp(c, validated, 4, ipc_now_ns());
                    next_release = validated + 1;
                    did_work = 1;
                }
            }
        }

        if (c->peer_cpu_done_h) {
            uint64_t pcd = __atomic_load_n(iflagp_base(pbase, TP_F_CPU_DONE), __ATOMIC_ACQUIRE);
            if (pcd != c->peer_cpu_done_h[peer]) {
                __atomic_store_n(&c->peer_cpu_done_h[peer], pcd, __ATOMIC_RELEASE);
            }
        }

        if (did_work) { idle_since = 0; parked = 0; }
        else ipc_proxy_sleep_check(&idle_since, &parked);
    }
    __atomic_store_n(&c->proxy_running, 0, __ATOMIC_RELEASE);
}

static void ipc_proxy_loop_nway(IpcCtx* c, int core) {
    __atomic_store_n(&c->proxy_running, 1, __ATOMIC_RELEASE);
    int pin_core = ipc_pick_proxy_core(c, core);
    if (pin_core >= 0 && ipc_net_pin_thread(pin_core)) {
        ILOGE("warn: ipc nway proxy could not pin to core %d (continuing)", pin_core);
    } else if (pin_core >= 0) {
        ILOGE("ipc nway proxy rank %d/%d pinned to core %d (requested %d)", c->rank, c->world, pin_core, core);
    }
    uint64_t next_to_post = 1;
    uint64_t next_release = 1;
    uint64_t wdog_since = 0;
    uint64_t idle_since = 0;
    unsigned ticks = 0;
    int parked = 0;

    while (!__atomic_load_n(&c->aborted, __ATOMIC_RELAXED) &&
           !__atomic_load_n(iflagp(c, TP_F_ABORT), __ATOMIC_RELAXED)) {
        int did_work = 0;

        /* Watchdog + dead-peer abort fan-out */
        uint64_t rx_done = c->recv_gpu ? __atomic_load_n(iflagp(c, TP_F_RX_DONE), __ATOMIC_RELAXED) : 0;
        uint64_t matched = c->recv_gpu
            ? (next_release > rx_done + 1 ? next_release : rx_done + 1)
            : (next_release > rx_done ? next_release : rx_done);
        if ((c->released_epochs > 0 || rx_done > 0) && next_to_post > matched) {
            if (wdog_since == 0) wdog_since = ipc_now_ns();
            else if (((ticks++) & 0x3FFu) == 0u) {
                for (int p = 0; p < c->world; p++) {
                    if (p != c->rank && !ipc_peer_alive(c, p)) {
                        ILOGE("peer %d process gone — aborting (code 10)", p);
                        ipc_set_abort(c, 10);
                        goto out;
                    }
                }
                if (ipc_now_ns() - wdog_since > IPC_WDOG_NS) {
                    ILOGE("WATCHDOG: nway stalled at epoch %llu", (unsigned long long)(next_to_post - 1));
                    ipc_set_abort(c, 6);
                    goto out;
                }
            }
        } else {
            wdog_since = 0;
        }
        if (!did_work && ((ticks++ & 0x3Fu) == 0u)) {
            for (int p = 0; p < c->world; p++) {
                if (p == c->rank) continue;
                uint64_t v = __atomic_load_n(inway_flagp(c, p, TP_NWAY_ABORT_OFF), __ATOMIC_RELAXED);
                if (v) { ipc_set_abort(c, v | (1ULL << 62)); goto out; }
            }
        }

        /* SEND: copy payload + tail into partner(e)'s nway_recv or all peers' oneshot_recv. */
        uint64_t w = __atomic_load_n(iflagp(c, TP_F_GPU_READY), __ATOMIC_ACQUIRE);
        if (w >= next_to_post) {
            if (c->p2p_active && w > next_to_post + TP_RING_SLOTS) next_to_post = w - TP_RING_SLOTS;
            volatile uint64_t* ll = (volatile uint64_t*)((char*)c->hbuf + TP_LEN_LOCAL_OFF);
            for (uint64_t e = next_to_post; e <= w; e++) {
                uint64_t tag = __atomic_load_n(&ll[e & (TP_LEN_EPOCHS - 1)], __ATOMIC_ACQUIRE);
                if (c->p2p_active && TP_LEN_TAG_EPOCH(tag) != e) continue; /* epoch ran directly over BAR1 P2P */
                uint64_t wl = TP_LEN_TAG_BYTES(tag);
                const int is_a2a = TP_LEN_TAG_IS_A2A(tag);
                const int is_hier1 = TP_LEN_TAG_IS_HIER1(tag);
                const int is_hier2 = TP_LEN_TAG_IS_HIER2(tag);
                const uint64_t a2a_stride = (wl + TP_TAIL_BYTES + TP_CL - 1u) & ~(uint64_t)(TP_CL - 1u);
                const int len_bad = is_a2a
                    ? (wl == 0 || (uint64_t)c->world * a2a_stride > c->slot_stride)
                    : (wl == 0 || wl > c->slot_stride - TP_TAIL_BYTES);
                if (TP_LEN_TAG_EPOCH(tag) != e || len_bad) {
                    ILOGE("LEN-RING DESYNC (ipc nway%s) at epoch %llu: tag=%016llx (ep=%llu wl=%llu cap=%u)",
                          is_a2a ? "/a2a" : "", (unsigned long long)e, (unsigned long long)tag,
                          (unsigned long long)TP_LEN_TAG_EPOCH(tag), (unsigned long long)wl, c->slot_stride);
                    ipc_set_abort(c, 9);
                    goto out;
                }
                const uint64_t clean_tag = tag & ~TP_LEN_FLAGS_MASK;
                const char* slot_base = ipc_send_slot_of(c, c->hbuf, e);
                const size_t copy_n = (size_t)wl + TP_TAIL_BYTES;
                const int os = c->oneshot_uniform ? 1 : ipc_use_oneshot(c, wl);
                if (os) {
                    /* Collision-free cyclic shift order (mirrors post_range_oneshot in net_shim). */
                    for (int step = 1; step < c->world; step++) {
                        const int p = (c->rank + step) % c->world;
                        if (is_hier1 && c->world == 8 && p != (c->rank ^ 2)) continue;
                        if (is_hier2 && c->world == 8 && (p & 2) != (c->rank & 2)) continue;
                        const char* src = is_a2a ? (slot_base + (size_t)p * a2a_stride) : slot_base;
                        void* pb = c->peer_hbuf[p];
                        char* dst = ipc_oneshot_recv_slot_of(c, pb, c->rank, e);
                        memcpy(dst, src, copy_n);
                        ipc_record_diag(c, 1, e, p, src, copy_n);
                        if (!c->recv_gpu) ipc_publish_len_to_peer(c, pb, e, clean_tag);
                        ipc_store_commit16(inway_flagp_base(c, pb, c->rank, TP_NWAY_PEER_OFF), e, clean_tag);
                        __atomic_store_n(inway_flagp(c, p, TP_NWAY_TX_OFF), e, __ATOMIC_RELEASE);
                    }
                } else {
                    if (is_a2a) {
                        ILOGE("ipc nway: A2A flag set on non-oneshot epoch %llu (wl=%llu payload=%u)",
                              (unsigned long long)e, (unsigned long long)wl, c->payload_bytes);
                        ipc_set_abort(c, 9);
                        goto out;
                    }
                    int p = ipc_partner_of(c, e);
                    void* pb = c->peer_hbuf[p];
                    char* dst = ipc_nway_recv_slot_of(c, pb, e);
                    memcpy(dst, slot_base, copy_n);
                    ipc_record_diag(c, 1, e, p, slot_base, copy_n);
                    if (!c->recv_gpu) ipc_publish_len_to_peer(c, pb, e, clean_tag);
                    ipc_store_commit16(inway_flagp_base(c, pb, c->rank, TP_NWAY_PEER_OFF), e, clean_tag);
                    __atomic_store_n(inway_flagp(c, p, TP_NWAY_TX_OFF), e, __ATOMIC_RELEASE);
                }
                c->posted_epochs = e;
            }
            c->retired_epochs = c->posted_epochs;
            next_to_post = w + 1;
            did_work = 1;
        }

        /* Mixed BAR1 P2P + SHM epochs (world > 2): keep per-peer TP_NWAY_TX_OFF reuse
         * credits caught up to (dev_ctx_h->epoch - 1) so subsequent legacy K1/K1m Pipe
         * epochs never deadlock on stale tx_retired after BAR1 P2P epochs. */
        if (c->p2p_active && c->dev_ctx_h && !c->cq_hold) {
            uint64_t ep = __atomic_load_n(&c->dev_ctx_h->epoch, __ATOMIC_ACQUIRE);
            uint64_t w2 = __atomic_load_n(iflagp(c, TP_F_GPU_READY), __ATOMIC_ACQUIRE);
            if (w2 == w && ep > 1) {
                uint64_t safe_ret = ep - 1;
                if (safe_ret > c->retired_epochs && safe_ret >= c->posted_epochs) {
                    for (int p = 0; p < c->world; p++) {
                        if (p == c->rank) continue;
                        volatile uint64_t* txp = inway_flagp(c, p, TP_NWAY_TX_OFF);
                        if (__atomic_load_n(txp, __ATOMIC_RELAXED) < safe_ret)
                            __atomic_store_n(txp, safe_ret, __ATOMIC_RELEASE);
                    }
                    c->retired_epochs = safe_ret;
                    did_work = 1;
                }
            }
        }

        uint64_t fl = __atomic_load_n(&c->flush_req, __ATOMIC_ACQUIRE);
        if (fl && c->retired_epochs >= fl) {
            __atomic_store_n(&c->flush_req, 0, __ATOMIC_RELEASE);
            did_work = 1;
        }

        /* RECV: visibility bounce (I5) per peer (oneshot) or per partner(e) (tree). */
        if (!c->recv_gpu) {
            volatile uint64_t* rxd = iflagp(c, TP_F_RX_DONE);
            if (c->oneshot_uniform) {
                uint64_t e = next_release;
                uint64_t advanced = 0;
                volatile uint64_t* ll_rx = (volatile uint64_t*)((char*)c->hbuf + TP_LEN_LOCAL_OFF);
                for (;;) {
                    uint64_t ltag = __atomic_load_n(&ll_rx[e & (TP_LEN_EPOCHS - 1)], __ATOMIC_ACQUIRE);
                    if (TP_LEN_TAG_EPOCH(ltag) != e) break;
                    const int r_h1 = (c->world == 8) && TP_LEN_TAG_IS_HIER1(ltag);
                    const int r_h2 = (c->world == 8) && TP_LEN_TAG_IS_HIER2(ltag);
                    int all_ready = 1;
                    for (int p = 0; p < c->world; p++) {
                        if (p == c->rank) continue;
                        if (r_h1 && p != (c->rank ^ 2)) continue;
                        if (r_h2 && (p & 2) != (c->rank & 2)) continue;
                        if (__atomic_load_n(inway_flagp(c, p, TP_NWAY_PEER_OFF), __ATOMIC_ACQUIRE) < e) {
                            all_ready = 0;
                            break;
                        }
                    }
                    if (!all_ready) break;
                    if (__atomic_load_n(rxd, __ATOMIC_ACQUIRE) < e) {
                        uint64_t len = TP_LEN_TAG_BYTES(ltag);
                        for (int p = 0; p < c->world; p++) {
                            if (p == c->rank) continue;
                            if (r_h1 && p != (c->rank ^ 2)) continue;
                            if (r_h2 && (p & 2) != (c->rank & 2)) continue;
                            uint64_t plen = len;
                            int lrc = ipc_resolve_len(c, e, p, rxd, &plen);
                            if (lrc < 0) goto out;
                            if (lrc == 0) { all_ready = 0; break; }
                            if (lrc == 2) continue;
                            char* slot = ipc_oneshot_recv_slot_of(c, c->hbuf, p, e);
                            volatile uint64_t* tailp = (volatile uint64_t*)(slot + plen);
                            uint64_t t0 = ipc_now_ns();
                            while (__atomic_load_n(tailp, __ATOMIC_ACQUIRE) != e) {
                                if (__atomic_load_n(rxd, __ATOMIC_ACQUIRE) >= e) break;
                                if (c->aborted || *iflagp(c, TP_F_ABORT)) goto out;
                                uint64_t dt = ipc_now_ns() - t0;
                                if (dt > IPC_TAIL_WAIT_NS) { c->tail_fires++; ipc_set_abort(c, 2); goto out; }
                                ipc_host_backoff(dt);
                            }
                            ipc_record_diag(c, 0, e, p, slot, (size_t)plen + TP_TAIL_BYTES);
                        }
                        if (!all_ready) break;
                    }
                    __atomic_thread_fence(__ATOMIC_SEQ_CST);
                    for (int p = 0; p < c->world; p++) {
                        if (p == c->rank) continue;
                        if (r_h1 && p != (c->rank ^ 2)) continue;
                        if (r_h2 && (p & 2) != (c->rank & 2)) continue;
                        __atomic_store_n(inway_flagp(c, p, TP_NWAY_CPU_OFF), e, __ATOMIC_RELEASE);
                    }
                    __atomic_store_n(iflagp(c, TP_F_CPU_DONE), e, __ATOMIC_RELEASE);
                    advanced = e;
                    e++;
                }
                if (advanced) {
                    c->released_epochs = advanced;
                    next_release = advanced + 1;
                    did_work = 1;
                }
            } else {
                uint64_t e = next_release;
                uint64_t advanced = 0;
                volatile uint64_t* ll_rx = (volatile uint64_t*)((char*)c->hbuf + TP_LEN_LOCAL_OFF);
                for (;;) {
                    uint64_t ltag = __atomic_load_n(&ll_rx[e & (TP_LEN_EPOCHS - 1)], __ATOMIC_ACQUIRE);
                    if (TP_LEN_TAG_EPOCH(ltag) != e) {
                        /* Fall back to checking if any peer already committed e (tree partner check). */
                        if (c->rounds == 0) break;
                        int p = ipc_partner_of(c, e);
                        if (__atomic_load_n(inway_flagp(c, p, TP_NWAY_PEER_OFF), __ATOMIC_ACQUIRE) < e) break;
                        uint64_t len = 0;
                        int lrc = ipc_resolve_len(c, e, p, rxd, &len);
                        if (lrc < 0) goto out;
                        if (lrc == 2) {
                            __atomic_store_n(inway_flagp(c, p, TP_NWAY_CPU_OFF), e, __ATOMIC_RELEASE);
                            advanced = e; e++; continue;
                        }
                        int os = ipc_use_oneshot(c, len);
                        if (os) break; /* wait for local K1 to confirm oneshot peer set */
                        char* slot = ipc_nway_recv_slot_of(c, c->hbuf, e);
                        volatile uint64_t* tailp = (volatile uint64_t*)(slot + len);
                        uint64_t t0 = ipc_now_ns();
                        while (__atomic_load_n(tailp, __ATOMIC_ACQUIRE) != e) {
                            if (__atomic_load_n(rxd, __ATOMIC_ACQUIRE) >= e) break;
                            if (c->aborted || *iflagp(c, TP_F_ABORT)) goto out;
                            uint64_t dt = ipc_now_ns() - t0;
                            if (dt > IPC_TAIL_WAIT_NS) { c->tail_fires++; ipc_set_abort(c, 2); goto out; }
                            ipc_host_backoff(dt);
                        }
                        ipc_record_diag(c, 0, e, p, slot, (size_t)len + TP_TAIL_BYTES);
                        __atomic_thread_fence(__ATOMIC_SEQ_CST);
                        __atomic_store_n(inway_flagp(c, p, TP_NWAY_CPU_OFF), e, __ATOMIC_RELEASE);
                        advanced = e; e++;
                        continue;
                    }
                    uint64_t wl = TP_LEN_TAG_BYTES(ltag);
                    int os = ipc_use_oneshot(c, wl);
                    if (os) {
                        int all_ready = 1;
                        for (int p = 0; p < c->world; p++) {
                            if (p == c->rank) continue;
                            if (__atomic_load_n(inway_flagp(c, p, TP_NWAY_PEER_OFF), __ATOMIC_ACQUIRE) < e) {
                                all_ready = 0; break;
                            }
                        }
                        if (!all_ready) break;
                        for (int p = 0; p < c->world; p++) {
                            if (p == c->rank) continue;
                            char* slot = ipc_oneshot_recv_slot_of(c, c->hbuf, p, e);
                            volatile uint64_t* tailp = (volatile uint64_t*)(slot + wl);
                            uint64_t t0 = ipc_now_ns();
                            while (__atomic_load_n(tailp, __ATOMIC_ACQUIRE) != e) {
                                if (__atomic_load_n(rxd, __ATOMIC_ACQUIRE) >= e) break;
                                if (c->aborted || *iflagp(c, TP_F_ABORT)) goto out;
                                uint64_t dt = ipc_now_ns() - t0;
                                if (dt > IPC_TAIL_WAIT_NS) { c->tail_fires++; ipc_set_abort(c, 2); goto out; }
                                ipc_host_backoff(dt);
                            }
                            ipc_record_diag(c, 0, e, p, slot, (size_t)wl + TP_TAIL_BYTES);
                        }
                        __atomic_thread_fence(__ATOMIC_SEQ_CST);
                        for (int p = 0; p < c->world; p++) {
                            if (p == c->rank) continue;
                            __atomic_store_n(inway_flagp(c, p, TP_NWAY_CPU_OFF), e, __ATOMIC_RELEASE);
                        }
                    } else {
                        int p = ipc_partner_of(c, e);
                        if (__atomic_load_n(inway_flagp(c, p, TP_NWAY_PEER_OFF), __ATOMIC_ACQUIRE) < e) break;
                        char* slot = ipc_nway_recv_slot_of(c, c->hbuf, e);
                        volatile uint64_t* tailp = (volatile uint64_t*)(slot + wl);
                        uint64_t t0 = ipc_now_ns();
                        while (__atomic_load_n(tailp, __ATOMIC_ACQUIRE) != e) {
                            if (__atomic_load_n(rxd, __ATOMIC_ACQUIRE) >= e) break;
                            if (c->aborted || *iflagp(c, TP_F_ABORT)) goto out;
                            uint64_t dt = ipc_now_ns() - t0;
                            if (dt > IPC_TAIL_WAIT_NS) { c->tail_fires++; ipc_set_abort(c, 2); goto out; }
                            ipc_host_backoff(dt);
                        }
                        ipc_record_diag(c, 0, e, p, slot, (size_t)wl + TP_TAIL_BYTES);
                        __atomic_thread_fence(__ATOMIC_SEQ_CST);
                        __atomic_store_n(inway_flagp(c, p, TP_NWAY_CPU_OFF), e, __ATOMIC_RELEASE);
                    }
                    advanced = e;
                    e++;
                }
                if (advanced) {
                    c->released_epochs = advanced;
                    next_release = advanced + 1;
                    did_work = 1;
                }
            }
        }

        if (c->peer_cpu_done_h) {
            for (int p = 0; p < c->world; p++) {
                if (p == c->rank) continue;
                uint64_t pcd = __atomic_load_n(inway_flagp_base(c, c->peer_hbuf[p], c->rank, TP_NWAY_CPU_OFF), __ATOMIC_ACQUIRE);
                if (pcd != c->peer_cpu_done_h[p]) {
                    __atomic_store_n(&c->peer_cpu_done_h[p], pcd, __ATOMIC_RELEASE);
                }
            }
        }

        if (did_work) { idle_since = 0; parked = 0; }
        else ipc_proxy_sleep_check(&idle_since, &parked);
    }
out:
    __atomic_store_n(&c->proxy_running, 0, __ATOMIC_RELEASE);
}

void ipc_net_proxy_loop(IpcCtx* c, int core) {
    if (!c) return;
    if (c->world == 2) ipc_proxy_loop_world2(c, core);
    else ipc_proxy_loop_nway(c, core);
}

/* ---- Control-plane exchange & agree (pure shared memory, tail-tagged) ---- */

static int ipc_exchange_impl(IpcCtx* c, int peer_rank, int nbytes, uint64_t deadline_ns, int is_w2) {
    if (!c || nbytes < 16 || (size_t)nbytes > c->slot_stride - TP_TAIL_BYTES) return -1;
    if (peer_rank < 0 || peer_rank >= c->world || peer_rank == c->rank) return -1;
    uint64_t g = is_w2 ? (++c->gen) : (++c->xchg_gen[peer_rank]);
    uint64_t tag = is_w2 ? g : ((g << 8) | (uint64_t)c->rank);
    uint64_t expect = is_w2 ? g : ((g << 8) | (uint64_t)peer_rank);

    char* send = ipc_ctrl_send_slot(c);
    char* peer_dst = ipc_ctrl_recv_slot(c, c->peer_hbuf[peer_rank], c->rank, g);
    memcpy(peer_dst, send, (size_t)(nbytes - TP_TAIL_BYTES));
    __atomic_store_n((volatile uint64_t*)(peer_dst + nbytes - TP_TAIL_BYTES), tag, __ATOMIC_RELEASE);

    char* my_slot = ipc_ctrl_recv_slot(c, c->hbuf, peer_rank, g);
    volatile uint64_t* tailp = (volatile uint64_t*)(my_slot + nbytes - TP_TAIL_BYTES);
    uint64_t t0 = ipc_now_ns();
    for (;;) {
        if (__atomic_load_n(tailp, __ATOMIC_ACQUIRE) == expect) break;
        if (c->aborted || *iflagp(c, TP_F_ABORT)) return -2;
        uint64_t dt = ipc_now_ns() - t0;
        if (deadline_ns && dt >= deadline_ns) { ipc_set_abort(c, 12); return -4; }
        if (dt >= 5000000000ULL && !ipc_peer_alive(c, peer_rank)) {
            ILOGE("exchange: peer %d process gone — aborting (code 10)", peer_rank);
            ipc_set_abort(c, 10);
            return -3;
        }
        ipc_host_backoff(dt);
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    memcpy(ipc_ctrl_last_slot(c, peer_rank), my_slot, (size_t)(nbytes - TP_TAIL_BYTES));
    memset(my_slot, 0, (size_t)nbytes);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (is_w2) c->last_xchg_gen = g;
    return 0;
}

int ipc_net_exchange(IpcCtx* c, int nbytes) {
    return ipc_exchange_impl(c, 1 - c->rank, nbytes, 0, 1);
}
int ipc_net_exchange_one(IpcCtx* c, int peer_rank, int nbytes) {
    return ipc_exchange_impl(c, peer_rank, nbytes, 0, 0);
}
int ipc_net_exchange_one_dl(IpcCtx* c, int peer_rank, int nbytes, uint64_t deadline_ns) {
    return ipc_exchange_impl(c, peer_rank, nbytes, deadline_ns, 0);
}

int ipc_net_exchange_all_peers(IpcCtx* c, int nbytes, uint64_t deadline_ns) {
    if (!c || c->world <= 2 || c->rank != 0) return -1;
    if (nbytes < 16 || (size_t)nbytes > c->slot_stride - TP_TAIL_BYTES) return -1;
    uint64_t gens[TP_NWAY_MAX_WORLD];
    const char* send = ipc_ctrl_send_slot(c);
    for (int r = 1; r < c->world; r++) {
        uint64_t g = ++c->xchg_gen[r];
        gens[r] = g;
        uint64_t tag = (g << 8) | (uint64_t)c->rank;
        char* peer_dst = ipc_ctrl_recv_slot(c, c->peer_hbuf[r], c->rank, g);
        memcpy(peer_dst, send, (size_t)(nbytes - TP_TAIL_BYTES));
        __atomic_store_n((volatile uint64_t*)(peer_dst + nbytes - TP_TAIL_BYTES), tag, __ATOMIC_RELEASE);
    }
    uint64_t t0 = ipc_now_ns();
    for (int r = 1; r < c->world; r++) {
        uint64_t g = gens[r];
        uint64_t expect = (g << 8) | (uint64_t)r;
        char* my_slot = ipc_ctrl_recv_slot(c, c->hbuf, r, g);
        volatile uint64_t* tailp = (volatile uint64_t*)(my_slot + nbytes - TP_TAIL_BYTES);
        for (;;) {
            if (__atomic_load_n(tailp, __ATOMIC_ACQUIRE) == expect) break;
            if (c->aborted || *iflagp(c, TP_F_ABORT)) return -2;
            uint64_t dt = ipc_now_ns() - t0;
            if (deadline_ns && dt >= deadline_ns) { ipc_set_abort(c, 12); return -4; }
            if (dt >= 5000000000ULL && !ipc_peer_alive(c, r)) { ipc_set_abort(c, 10); return -3; }
            ipc_host_backoff(dt);
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        memcpy(ipc_ctrl_last_slot(c, r), my_slot, (size_t)(nbytes - TP_TAIL_BYTES));
        memset(my_slot, 0, (size_t)nbytes);
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
    return 0;
}

uint64_t ipc_net_agree_dl(IpcCtx* c, uint64_t val, uint64_t step_mask, uint64_t step_val,
                          uint64_t deadline_ns) {
    if (!c) return 0;
    __atomic_store_n(iflagp(c, TP_F_AGREE_OUT), val, __ATOMIC_RELEASE);
    /* Direct shm mirror avoids waiting for proxy wake when world == 2. */
    if (c->world == 2 && c->peer_hbuf[1 - c->rank]) {
        __atomic_store_n(iflagp_base(c->peer_hbuf[1 - c->rank], TP_F_AGREE_IN), val, __ATOMIC_RELEASE);
    }
    uint64_t t0 = ipc_now_ns();
    for (;;) {
        uint64_t in = __atomic_load_n(iflagp(c, TP_F_AGREE_IN), __ATOMIC_ACQUIRE);
        if (in != 0 && (in & step_mask) == step_val) return in;
        if (c->aborted || *iflagp(c, TP_F_ABORT)) return 0;
        uint64_t dt = ipc_now_ns() - t0;
        if (dt >= deadline_ns) {
            ILOGE("ipc_net_agree: peer token timeout (%llus)", (unsigned long long)(deadline_ns / 1000000000ULL));
            ipc_set_abort(c, 7);
            return 0;
        }
        if (dt >= 5000000000ULL && c->world == 2 && !ipc_peer_alive(c, 1 - c->rank)) {
            ipc_set_abort(c, 10);
            return 0;
        }
        ipc_host_backoff(dt);
    }
}

uint64_t ipc_net_agree(IpcCtx* c, uint64_t val, uint64_t step_mask, uint64_t step_val) {
    return ipc_net_agree_dl(c, val, step_mask, step_val, IPC_WDOG_NS);
}

void ipc_net_abort(IpcCtx* c) { if (c) ipc_set_abort(c, 1); }

void ipc_net_shutdown(IpcCtx* c) {
    if (!c) return;
    __atomic_store_n(&c->aborted, 1, __ATOMIC_RELEASE);
    if (c->p2p_active) {
        if (c->p2p_h) c->p2p_h->flags = 0u;
        for (int p = 0; p < c->world; p++) {
            if (p != c->rank && c->p2p_peer_vram[p]) {
                (void)cudaIpcCloseMemHandle(c->p2p_peer_vram[p]);
                c->p2p_peer_vram[p] = NULL;
            }
        }
        if (c->p2p_vram) { (void)cudaFree(c->p2p_vram); c->p2p_vram = NULL; }
        free(c->p2p_h); c->p2p_h = NULL; c->p2p_d = NULL; c->dev_ctx_vram = NULL;
        c->p2p_active = 0;
    }
    if (c->peer_cpu_done_h) { cudaFreeHost(c->peer_cpu_done_h); c->peer_cpu_done_h = NULL; c->peer_cpu_done_d = NULL; }
    if (c->qp_mask_dev) { cudaFree(c->qp_mask_dev); c->qp_mask_dev = NULL; }
    if (c->gpu_ts_h) { cudaFreeHost(c->gpu_ts_h); c->gpu_ts_h = NULL; }
    free(c->cpu_ts); c->cpu_ts = NULL;
    if (c->dev_ctx_h) { cudaFreeHost(c->dev_ctx_h); c->dev_ctx_h = NULL; }
    if (c->hdr) {
        uint32_t prev = __atomic_fetch_add(&c->hdr->shutdown_count, 1u, __ATOMIC_ACQ_REL);
        if (c->rank == 0 || prev + 1u >= (uint32_t)c->world) {
            shm_unlink(c->shm_name);
        }
    }
    if (c->cuda_registered && c->shm_base) {
        cudaHostUnregister(c->shm_own_only ? c->hbuf : c->shm_base);
        c->cuda_registered = 0;
    }
    if (c->shm_base && c->shm_base != MAP_FAILED) {
        (void)munlock(c->shm_own_only ? c->hbuf : c->shm_base, c->shm_own_only ? c->rank_stride : c->shm_total);
        munmap(c->shm_base, c->shm_total);
        c->shm_base = NULL;
    }
    if (c->shm_fd >= 0) { close(c->shm_fd); c->shm_fd = -1; }
    free(c);
}

uint64_t ipc_net_diag_send_xor(IpcCtx* c) {
    if (!c || !c->tp_diag) return 0;
    uint64_t* r = (uint64_t*)((char*)c->hbuf + c->diag_send);
    uint64_t n = (c->diag_send_idx < IPC_DIAG_EPOCHS) ? c->diag_send_idx : IPC_DIAG_EPOCHS;
    uint64_t x = 0;
    for (uint64_t i = 0; i < n; i++) x ^= r[i * 3 + 0] ^ (r[i * 3 + 1] << 17);
    return x;
}
uint64_t ipc_net_diag_recv_xor(IpcCtx* c) {
    if (!c || !c->tp_diag) return 0;
    uint64_t* r = (uint64_t*)((char*)c->hbuf + c->diag_recv);
    uint64_t n = (c->diag_recv_idx < IPC_DIAG_EPOCHS) ? c->diag_recv_idx : IPC_DIAG_EPOCHS;
    uint64_t x = 0;
    for (uint64_t i = 0; i < n; i++) x ^= r[i * 3 + 0] ^ (r[i * 3 + 1] << 17);
    return x;
}
void* ipc_net_diag_send_hptr(IpcCtx* c) { return (char*)c->hbuf + c->diag_send; }
void* ipc_net_diag_recv_hptr(IpcCtx* c) { return (char*)c->hbuf + c->diag_recv; }
uint64_t ipc_net_diag_send_idx(IpcCtx* c) { return c->diag_send_idx; }
uint64_t ipc_net_diag_recv_idx(IpcCtx* c) { return c->diag_recv_idx; }
void ipc_net_diag_folds(IpcCtx* c, uint64_t* send_fold, uint64_t* recv_fold) {
    if (send_fold) memcpy(send_fold, c->diag_send_fold, sizeof(c->diag_send_fold));
    if (recv_fold) memcpy(recv_fold, c->diag_recv_fold, sizeof(c->diag_recv_fold));
}
void ipc_net_diag_dump(IpcCtx* c, const char* path) {
    (void)c; (void)path;
}
