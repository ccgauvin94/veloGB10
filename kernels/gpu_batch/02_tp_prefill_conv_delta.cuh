// gpu_batch/02_tp_prefill_conv_delta.cuh: TP-F prefill transport pair, TP bench kernels, conv1d_b and delta_step kernels.
// Same protocol (I1-I9) as the single-block K1/K2.
// Section 2 of 15 of gpu_batch.cu: included in order by gpu_batch.cu, one translation unit; text is moved verbatim.
// ================= TP-F: the PREFILL transport pair (fp32 mode-2 payloads, any world) =================
// The single-block K1/K2 above move a 1 MiB prefill epoch at ~12 GB/s and run strictly K1(e) ->
// K2(e) -> K1(e+1): copy, wire and add never overlap (TP-E ledger §5: 590-630 ms of a 1.47 s chunk).
// These two kernels are the SAME protocol (I1-I9, same rings, same len/tail tags, same proxy, same
// wire bytes) with two changes:
//   1. MULTI-BLOCK bodies. K1m: every block waits the I3 reuse gate itself (plain loads, I6), copies
//      its grid-stride share of the payload (16 B vectors), then arrives on a device-memory counter;
//      the LAST block to arrive (fence.sc.sys on both sides of the arrive — the standard last-block
//      pattern) writes the tail epoch + len tag (+ the world>2 qp_mask entry), stores c->epoch and
//      RELEASES gpu_ready — exactly the single-block K1's publish sequence, after ALL blocks' payload
//      stores. K2m: every block acquires the receive gate itself and adds its share.
//   2. PIPELINED epochs. K2m consumes epoch c->epoch - lag, so the host may launch up to G K1m ahead
//      of the K2m that consumes the oldest (lag = a per-launch CONSTANT: capture-safe, the round-3
//      rule forbids only absolute epoch/slot args). Recv-slot safety (world 2): the peer can
//      overwrite our recv slot x%R only with epoch x+R, whose K1m follows its K2m(x+R-G), which needs
//      OUR K1m(x+R-G), which follows our K2m(x+R-2G) >= K2m(x) in stream order => R >= 2G. world>2
//      (recursive doubling, round = e % rounds): with G a multiple of rounds, round(x+R-G) = round(x)
//      so the peer's K2m(x+R-G) consumes from US and the same chain closes at one hop (host enforces
//      both; the world>2 arm is UNTESTED on hardware as of TP-F — see PLAN/notes_2026-09-28/TP-F.md).
// World-general exactly as K1/K2: world==2 uses the single QP's flags and the shared recv ring;
// world>2 gates on partner(e-R)'s per-QP tx_retired, partner(e)'s per-peer cpu_done + the slot's
// generation-tagged tail (R9), per-round recv rings, and the round-k canonical order (the partner
// whose bit k is 0 first) — so the fp32 result is rank-identical for any power-of-two world and
// bitwise equal to the single-block pair for any chunking/pipelining. One-shot (P3-1) is refused by
// the host. nbytes must be a 16 B multiple (the host falls back to the single-block pair otherwise).
// src_f16 (bit 0): `src` holds f16 values and K1m widens them to the fp32 wire payload while copying
// (exact; fuses the producer's f16 -> f32 conversion pass). Bit 2 (f16 WIRE, requires bit 0): the
// partial is ALREADY f16-exact (the row-parallel wide chain's f16 y_raw), so the wire carries the f16
// values themselves — half the bytes, and the peer widens them exactly: bitwise the same fp32 sum
// (lossless: no value is rounded that was not already f16). nbytes is the wire length either way.
extern "C" __global__ void tp_gate_copy_signal_mb(tp_dev_ctx* c, const void* src, unsigned nbytes,
                                                  unsigned* arrive, int src_f16) {
    // Every block reads the PRE-kernel counter (the last block stores it only after all arrived).
    const unsigned long long e = c->epoch + 1;
    const unsigned s = (unsigned)(e & (TP_RING_SLOTS - 1));
    __shared__ int s_ab;
    if (threadIdx.x == 0) {
        s_ab = 0;
        if (e > TP_RING_SLOTS) {
            const unsigned long long tgt = e - TP_RING_SLOTS;
            // world>2: the slot at e-R was shipped on partner(e-R)'s QP (tree, never one-shot here).
            const unsigned long long* ret = (c->world > 2)
                ? tp_nway_flagp(c, tp_partner_of(c, tgt), TP_NWAY_TX_OFF)
                : tp_flag(c, TP_F_TX_RETIRED);
            const unsigned long long* ab = tp_flag(c, TP_F_ABORT);
            if (blockIdx.x == 0 && tp_ld_relaxed(ret) < tgt) c->gate_waits += 1;
            unsigned long long deadline = tp_globaltimer() + K1_GATE_WAIT_NS;
            unsigned ns = 64, cap = 2048u;
            while (tp_ld_relaxed(ret) < tgt) {
                if (tp_ld_relaxed(ab)) { s_ab = 1; break; }
                if (tp_globaltimer() >= deadline) {
                    tp_st_release(tp_flag(c, TP_F_ABORT), 11);
                    if (blockIdx.x == 0)
                        printf("[K1m-gate-timeout] rank=%d epoch=%llu tgt=%llu txret=%llu\n",
                               c->rank, e, tgt, tp_ld_relaxed(ret));
                    s_ab = 1;
                    break;
                }
                __nanosleep(ns);
                if (ns < cap) ns <<= 1;
            }
            if (!s_ab) tp_fence_acquire();
        }
    }
    __syncthreads();
    unsigned char* slot = c->send_ring + (size_t)s * c->slot_stride;
    if (!s_ab) {
        const unsigned n16 = nbytes >> 4;
        if (src_f16 & 8) {                              // bf16 wire: fp32 src -> packed bf16 wire (2 B/elem, 8 elems / 16 B)
            uint4* dst = (uint4*)slot;
            const float4* sf = (const float4*)src;
            for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) {
                const float4 f0 = sf[2 * i + 0];
                const float4 f1 = sf[2 * i + 1];
                const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f0.x, f0.y));
                const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(f0.z, f0.w));
                const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(f1.x, f1.y));
                const __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(f1.z, f1.w));
                uint4 u;
                u.x = *reinterpret_cast<const unsigned*>(&b0);
                u.y = *reinterpret_cast<const unsigned*>(&b1);
                u.z = *reinterpret_cast<const unsigned*>(&b2);
                u.w = *reinterpret_cast<const unsigned*>(&b3);
                dst[i] = u;
            }
        } else if (src_f16 & 4) {                       // f16 wire: a plain byte copy
            uint4* dst = (uint4*)slot;
            const uint4* s4 = (const uint4*)src;
            for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x)
                dst[i] = s4[i];
        } else if (src_f16 & 1) {
            float4* dst = (float4*)slot;
            const uint2* sh = (const uint2*)src;         // 4 halves per 8 B
            for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) {
                const uint2 u = sh[i];
                const __half2 h01 = *reinterpret_cast<const __half2*>(&u.x);
                const __half2 h23 = *reinterpret_cast<const __half2*>(&u.y);
                const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
                dst[i] = make_float4(f01.x, f01.y, f23.x, f23.y);
            }
        } else {
            uint4* dst = (uint4*)slot;
            const uint4* s4 = (const uint4*)src;
            for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x)
                dst[i] = s4[i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();                         // this block's payload stores, system scope
        const unsigned prev = atomicAdd(arrive, 1u);    // device-memory counter (GPU-only line, I6-safe)
        if (prev == gridDim.x - 1) {
            __threadfence_system();                     // acquire side of the last-block pattern
            *arrive = 0u;                               // next launch is stream-ordered behind us
            tp_ctx_set_epoch(c, e);                     // advances even on abort, like K1 (I9 no-op)
            if (c->world > 2 && c->qp_mask)             // tree epoch: just partner(e)'s QP (as K1)
                c->qp_mask[e & (TP_QPMASK_SLOTS - 1)] = 1u << tp_partner_of(c, e);
            if (!tp_ld_relaxed(tp_flag(c, TP_F_ABORT))) {
                const unsigned wire = (nbytes + 7u) & ~7u;
                *(unsigned long long*)(slot + wire) = e;                 // tail epoch, written LAST
                c->len_local[e & (TP_LEN_EPOCHS - 1)] = TP_LEN_TAG(e, wire);
                tp_st_release(tp_flag(c, TP_F_GPU_READY), e);            // watermark (I1)
            }
        }
    }
}

// io bit 0: `local` holds f16 (widened exactly on read); io bit 1: `out` is f16, written as
// __float2half_rn(sum) — the same rounding as xq_cvt_f32_f16 (fuses the consumer's f32 -> f16 pass);
// io bit 2: the PEER's payload is f16 on the wire (K1m bit 2), widened exactly; n = elements.
// io 0 = the plain fp32 in-place reduce (out == local allowed in every mode: same-thread RAW).
extern "C" __global__ void tp_wait_add_mb(tp_dev_ctx* c, void* out, const void* local, int n,
                                          unsigned lag, int io) {
    const unsigned long long e = c->epoch - (unsigned long long)lag;
    // I5 gate: world==2 the single cpu_done; world>2 partner(e)'s per-peer cpu_done. Per block; I9.
    const unsigned long long* done = (c->world > 2)
        ? tp_nway_flagp(c, tp_partner_of(c, e), TP_NWAY_CPU_OFF)
        : tp_flag(c, TP_F_CPU_DONE);
    if (tp_spin_until_ge(c, done, e, 1)) return;
    const unsigned char* slot = tp_recv_slot_ptr(c, e);
    if (c->world > 2) {
        // R9: cpu_done is a per-partner WATERMARK — validate THIS epoch's slot tail by equality.
        const unsigned wire = ((unsigned)n * ((io & 12) ? 2u : 4u) + 7u) & ~7u;
        __shared__ int s_tail;
        if (threadIdx.x == 0) {
            s_tail = 0;
            const unsigned long long* tail = (const unsigned long long*)(slot + wire);
            const unsigned long long* ab = tp_flag(c, TP_F_ABORT);
            unsigned long long deadline = tp_globaltimer() + TP_TAIL_LONG_WAIT_NS;
            unsigned ns = 64, cap = 512u;
            while (tp_ld_relaxed(tail) != e) {
                if (tp_ld_relaxed(ab)) { s_tail = 1; break; }
                if (tp_globaltimer() >= deadline) {
                    tp_st_release(tp_flag(c, TP_F_ABORT), 11);
                    if (blockIdx.x == 0) printf("[K2m-tail-timeout] rank=%d epoch=%llu wire=%u\n", c->rank, e, wire);
                    s_tail = 1;
                    break;
                }
                __nanosleep(ns);
                if (ns < cap) ns <<= 1;
            }
            if (!s_tail) tp_fence_acquire();
        }
        __syncthreads();
        if (s_tail) return;
    }
    const float4* pe = (const float4*)slot;
    // canonical order (tp_reduce_body mode 2): world 2 rank0 + rank1; world>2 round k the partner
    // whose bit k is 0 first — both partners compute the same sum in the same order.
    const int lower = (c->world > 2) ? ((c->rank & (1 << tp_round_of(c, e))) == 0) : (c->rank == 0);
    const int n4 = n >> 2;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        float4 l4;
        if (io & 1) {
            const uint2 u = ((const uint2*)local)[i];
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            l4 = make_float4(f01.x, f01.y, f23.x, f23.y);
        } else {
            l4 = ((const float4*)local)[i];
        }
        float4 p4;
        if (io & 8) {
            const uint2 u = ((const uint2*)slot)[i];
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            p4 = make_float4(f01.x, f01.y, f23.x, f23.y);
        } else if (io & 4) {
            const uint2 u = ((const uint2*)slot)[i];
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            p4 = make_float4(f01.x, f01.y, f23.x, f23.y);
        } else {
            p4 = pe[i];
        }
        const float4 a = lower ? l4 : p4;
        const float4 b = lower ? p4 : l4;
        float4 r;
        r.x = a.x + b.x; r.y = a.y + b.y; r.z = a.z + b.z; r.w = a.w + b.w;
        if (io & 2) {
            __half2 h01 = __floats2half2_rn(r.x, r.y), h23 = __floats2half2_rn(r.z, r.w);
            uint2 u;
            u.x = *reinterpret_cast<unsigned*>(&h01);
            u.y = *reinterpret_cast<unsigned*>(&h23);
            ((uint2*)out)[i] = u;
        } else {
            ((float4*)out)[i] = r;
        }
    }
}

// TP-SP (sequence-parallel prefill, src/tp_xport.rs all_gather_rows): the ALL-GATHER's receive side.
// The same per-block receive gate as tp_wait_add_mb (world 2: the single cpu_done >= e; world > 2:
// partner(e)'s per-peer cpu_done + the slot's generation-tagged tail by equality, R9; abort = no-op,
// I9), then a plain grid-stride 16 B copy of the peer's `nbytes` payload into `out`. NO arithmetic:
// the peer's bits land unchanged (a K2m add with a zero local partial would turn -0.0 into +0.0).
// Epoch e = c->epoch - lag, exactly as K2m (lag a per-launch constant; capture-safe).
extern "C" __global__ void tp_wait_copy_mb(tp_dev_ctx* c, void* out, unsigned nbytes, unsigned lag) {
    const unsigned long long e = c->epoch - (unsigned long long)lag;
    const unsigned long long* done = (c->world > 2)
        ? tp_nway_flagp(c, tp_partner_of(c, e), TP_NWAY_CPU_OFF)
        : tp_flag(c, TP_F_CPU_DONE);
    if (tp_spin_until_ge(c, done, e, 1)) return;
    const unsigned char* slot = tp_recv_slot_ptr(c, e);
    if (c->world > 2) {
        const unsigned wire = (nbytes + 7u) & ~7u;
        __shared__ int s_tail;
        if (threadIdx.x == 0) {
            s_tail = 0;
            const unsigned long long* tail = (const unsigned long long*)(slot + wire);
            const unsigned long long* ab = tp_flag(c, TP_F_ABORT);
            unsigned long long deadline = tp_globaltimer() + TP_TAIL_LONG_WAIT_NS;
            unsigned ns = 64, cap = 512u;
            while (tp_ld_relaxed(tail) != e) {
                if (tp_ld_relaxed(ab)) { s_tail = 1; break; }
                if (tp_globaltimer() >= deadline) {
                    // device status 11 (I9): the host's next flag poll reports the abort loudly (no printf
                    // here: its argument buffer would cost this kernel a stack frame)
                    tp_st_release(tp_flag(c, TP_F_ABORT), 11);
                    s_tail = 1;
                    break;
                }
                __nanosleep(ns);
                if (ns < cap) ns <<= 1;
            }
            if (!s_tail) tp_fence_acquire();
        }
        __syncthreads();
        if (s_tail) return;
    }
    const uint4* s4 = (const uint4*)slot;
    uint4* d4 = (uint4*)out;
    const unsigned n16 = nbytes >> 4;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x)
        d4[i] = s4[i];
}

// K2'' — AR landing 2: fused reduce + residual-add + rmsnorm (EXPERT_GPU_ALLREDUCE §5, §9).
// Replaces the K2' (or K2) + fused_res_rmsnorm_b / fused_res_rmsnorm_q_b two-launch chain at the
// mixer/FFN epilogue sites. Same GPU-direct two-stage gate as tp_wait_add_g (stage A = the
// peer_committed hint, stage B = the slot tail with the TP_TAIL_WAIT_NS deadline -> device status
// 11), then per element the K2 rounding feeds the fused_res_rmsnorm_b body VERBATIM, so the
// rounding placement of the current two-kernel chain is replicated exactly (§4 — the trap):
//   r1 = f2b(a + b)            — the K2 round (mode 0: bf16 partials, mode 1: fp32 partials),
//                                materialized nowhere, rounded at exactly the same point
//   v  = b2f(residual) + b2f(r1); residual = f2b(v)
//   flavor 0 (S, mixer site):  sum_sq += v*v            — sum_sq from the UNROUNDED fp32 add
//   flavor 1 (Q, FFN site):    sum_sq += b2f(f2b(v))²   — sum_sq from the ROUNDED residual
// Both flavors then run the identical halving tree and pass 2 (re-reads the ROUNDED residual).
//
// Multi-block (one block per batch column, like fused_res_rmsnorm_b): each block spins its own
// thread 0 on the SAME two lines (read-only polls, I6 — no RMW), then reduces its column against
// the shared recv slot. `local` is the K1-published LOCAL partial (bf16 mode 0 / fp32 mode 1) and
// `peer` the recv-ring slot — the same operands tp_reduce_body reads, in the same canonical
// rank0+rank1 order (cross-rank bit-identity by IEEE commutativity, round-3 R3c).
//
// The length is DERIVED (n x elem_bytes, align8), never read from len_peer — the same SPMD
// derivation tp_wait_add_g uses; K1 at these sites ships exactly n*elem_bytes, so the derived
// wire offset matches the sender's tail by construction.
//
// Launched PLAIN (blaunch!) — K1 -> this kernel is a hard stream edge (§5 rule 2: it reads
// c->epoch). Its own launch_dependents edge releases the downstream PSS dependents (the pdl
// GEMM's weight prefetch) during the wait, exactly as K2/tp_wait_add_g. Grid (batch,1,1) x 1024
// threads x 4096 B smem. rx_done published from block 0 after a final __syncthreads() — the
// watchdog's v2 receive watermark (it covers block 0's consumption; the watchdog's 10 s debt
// tolerance absorbs the other blocks' skew).
extern "C" __global__ void tp_reduce_resnorm_b(tp_dev_ctx* c, __nv_bfloat16* out, __nv_bfloat16* residual,
                                               const void* local, const float* w, int n, int B,
                                               float eps, int fp32_mode, int flavor) {
    const unsigned long long e = c->epoch;
    const unsigned slot = (unsigned)(e & (TP_RING_SLOTS - 1));
    tp_stamp(c, e, TP_GTS_K2_IN);

    // E9 edge BEFORE the spins, exactly as tp_wait_add_g (C8 — the fused successor keeps it).
    asm volatile("griddepcontrol.launch_dependents;");

    // Stage A: the peer's inline commit hint (non-trusted, arms the deadline; no deadline of its
    // own — a slow peer is legitimate, the 10 s watchdog bounds it).
    if (tp_spin_until_ge(c, tp_peer_committed_ptr(c, e), e, 1)) return;

    // Stage B: the payload tail — the actual placement proof. Deadline-armed from stage-A
    // completion: the payload was posted before the commit on a reliable QP, so a tail lagging
    // the commit past TP_TAIL_WAIT_NS is lost, not slow -> cooperative status 11 (I9), the
    // host re-inits (I8). Body verbatim from tp_wait_add_g.
    // mode 3 (R9) ships BF16 (2 B/elem, like mode 0); modes 1/2 ship fp32 (4 B/elem).
    const unsigned len = n * ((fp32_mode == 1 || fp32_mode == 2) ? 4u : 2u);   // (mode 2 never reaches a norm site)
    const unsigned wire = (len + 7u) & ~7u;
    const unsigned char* peer = tp_recv_slot_ptr(c, e);
    // N-way receive-side clean (world>2 only), same discipline as tp_wait_add_g: erase a PREVIOUS
    // generation's tail before the stage-B wait, but never a fresh one (guarded != e).
    if (c->world > 2 && threadIdx.x == 0) {
        volatile unsigned long long* tw = (volatile unsigned long long*)(peer + wire);
        if (tp_ld_relaxed((const unsigned long long*)tw) != e) *tw = 0ull;
    }
    __syncthreads();
    __shared__ int s_timeout;
    if (threadIdx.x == 0) {
        s_timeout = 0;
        const unsigned long long* ab = tp_flag(c, TP_F_ABORT);
        const unsigned long long* tail = (const unsigned long long*)(peer + wire);
        // B8 §1.5-3: adaptive stage-B deadline — wide (slot-filling) epochs get the 5 s bound,
        // decode-width keep the 1 ms fast path. Numerics-neutral (wait bound only).
        unsigned long long deadline = tp_globaltimer()
            + (wire > c->payload_bytes ? TP_TAIL_LONG_WAIT_NS : TP_TAIL_WAIT_NS);
        unsigned ns = 64, cap = 512u;
        while (tp_ld_relaxed(tail) != e) {
            if (tp_ld_relaxed(ab)) { s_timeout = 1; break; }   // someone else aborted — no-op
            if (tp_globaltimer() >= deadline) {
                tp_st_release(tp_flag(c, TP_F_ABORT), 11);
                printf("[K2-resnorm-stageB-timeout] rank=%d epoch=%llu wire=%u fp32_mode=%d\n",
                       c->rank, e, wire, fp32_mode);
                s_timeout = 1;
                break;
            }
            __nanosleep(ns);
            if (ns < cap) ns <<= 1;
        }
        if (!s_timeout) tp_fence_acquire();
    }
    __syncthreads();
    if (s_timeout) return;                     // I9: no-op through the stream
    tp_stamp(c, e, TP_GTS_K2_GO);

    int b = blockIdx.x;
    if (b >= B) return;
    extern __shared__ float s[];
    int tid = threadIdx.x;
    int bs = blockDim.x;
    long long off = (long long)b * n;
    // Canonical lower+upper order, identical to tp_reduce_body: world==2 -> rank0 first; world>2 ->
    // the rank whose bit `round(e)` is 0 is the lower half. The bare `rank == 0` was the pre-N-way
    // world==2-only rule and is WRONG at world>2 (it broke rank-identity for ranks 1 and 3).
    const int r0 = (c->world > 2) ? ((c->rank & (1 << tp_round_of(c, e))) == 0) : (c->rank == 0);
    const float* lo_f = (const float*)local + off;
    const float* pe_f = (const float*)peer + off;
    const __nv_bfloat16* lo_b = (const __nv_bfloat16*)local + off;
    const __nv_bfloat16* pe_b = (const __nv_bfloat16*)peer + off;

    // Pass 1: the K2 rounding fused into the residual add (fused_res_rmsnorm_b body verbatim).
    float sum_sq = 0.0f;
    for (int i = tid; i < n; i += bs) {
        float a, bb;
        if (fp32_mode) { a = r0 ? lo_f[i] : pe_f[i]; bb = r0 ? pe_f[i] : lo_f[i]; }
        else           { a = b2f(r0 ? lo_b[i] : pe_b[i]); bb = b2f(r0 ? pe_b[i] : lo_b[i]); }
        __nv_bfloat16 r1 = f2b(a + bb);          // the K2 round — rounded at exactly the same point
        float v = b2f(residual[off + i]) + b2f(r1);
        if (flavor) {                            // Q (FFN site): sum_sq from the ROUNDED residual
            __nv_bfloat16 r = f2b(v);
            residual[off + i] = r;
            float vr = b2f(r);
            sum_sq += vr * vr;
        } else {                                 // S (mixer site): sum_sq from the UNROUNDED fp32 add
            residual[off + i] = f2b(v);
            sum_sq += v * v;
        }
    }
    s[tid] = sum_sq;
    __syncthreads();
    for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1) { if (tid < s2) s[tid] += s[tid + s2]; __syncthreads(); }
    float inv = rsqrtf(s[0] / (float)n + eps);
    // Pass 2 re-reads the ROUNDED residual (both flavors — the pass-1 store is the shared state).
    for (int i = tid; i < n; i += bs) {
        float v = b2f(residual[off + i]);
        out[off + i] = f2b(v * inv * (1.0f + w[i]));
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) tp_st_release(tp_flag(c, TP_F_RX_DONE), e);
}

// ---- bench-only kernels (--tp-barrier-bench). Kept OUT of K1/K2 so the production path the gate
// proves is byte-for-byte the production path that ships. All derive the epoch from c->epoch. ----

// Self-describing payload: word0 = epoch, interior = LFSR keyed on the epoch, last word = XOR checksum.
// Detects stale slot reuse, epoch skew, and partially-visible DMA in one check.
__device__ __forceinline__ unsigned tp_bench_word(unsigned long long e, unsigned i) {
    unsigned x = (unsigned)e * 2654435761u + i * 2246822519u;
    x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    return x;
}
extern "C" __global__ void tp_bench_fill(tp_dev_ctx* c, unsigned int* src) {
    const unsigned long long e = c->epoch + 1;      // K1 has not incremented yet — fill for the NEXT epoch
    const unsigned nw = c->payload_bytes >> 2;
    unsigned chk = 0;
    for (unsigned i = threadIdx.x; i < nw - 1; i += blockDim.x) {
        unsigned v = (i == 0) ? (unsigned)e : tp_bench_word(e, i);
        src[i] = v;
        chk ^= v;
    }
    // block-wide XOR reduction into the final word
    __shared__ unsigned s_chk[512];
    s_chk[threadIdx.x] = chk;
    __syncthreads();
    for (unsigned st = blockDim.x >> 1; st; st >>= 1) {
        if (threadIdx.x < st) s_chk[threadIdx.x] ^= s_chk[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) src[nw - 1] = s_chk[0];
}

// Validate the peer's slot for this epoch, then POISON it so any later stale read is unmistakable.
// err[0] = error count, err[1] = first bad epoch, err[2] = first bad word index, err[3] = observed word.
extern "C" __global__ void tp_bench_validate(tp_dev_ctx* c, unsigned long long* err, int poison) {
    const unsigned long long e = c->epoch;
    // P3-1: in one-shot mode the peers' payloads land in the SENDER-indexed block (sender p's
    // epoch-e payload at oneshot_recv + p*R + e%R), not the round-keyed recv ring. Every rank
    // fills the SAME deterministic payload (tp_bench_word is rank-independent), so each sender
    // ring must independently hold the expected bytes. Validate ALL world-1 sender rings.
    const unsigned char* slot0;
    unsigned nrings;
    if (c->oneshot && c->oneshot_recv) {
        slot0 = c->oneshot_recv;
        nrings = c->world;                 // validate every sender's ring except our own
    } else {
        slot0 = tp_recv_slot_ptr(c, e);
        nrings = 1;
    }
    const unsigned nw = c->payload_bytes >> 2;

    for (unsigned r = 0; r < nrings; r++) {
        if (nrings > 1 && (int)r == (int)c->rank) continue;   // our own ring: we are the sender
        unsigned int* slot = (unsigned int*)(slot0
            + ((unsigned long long)r * (unsigned long long)TP_RING_SLOTS
               + (nrings > 1 ? (e & (TP_RING_SLOTS - 1)) : 0ull))
              * (unsigned long long)c->slot_stride);
        unsigned chk = 0;
        for (unsigned i = threadIdx.x; i < nw - 1; i += blockDim.x) {
            unsigned want = (i == 0) ? (unsigned)e : tp_bench_word(e, i);
            unsigned got  = slot[i];
            chk ^= got;
            if (got != want) {
                if (atomicAdd(err, 1ull) == 0) { err[1] = e; err[2] = i; err[3] = got; }
            }
        }
        __shared__ unsigned s_chk[512];
        s_chk[threadIdx.x] = chk;
        __syncthreads();
        for (unsigned st = blockDim.x >> 1; st; st >>= 1) {
            if (threadIdx.x < st) s_chk[threadIdx.x] ^= s_chk[threadIdx.x + st];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            if (s_chk[0] != slot[nw - 1] && atomicAdd(err, 1ull) == 0) {
                err[1] = e; err[2] = 0xFFFFFFFFu; err[3] = slot[nw - 1];
            }
            // the tail guard the receive proxy also checks — verify it GPU-side too
            unsigned long long tail = *(unsigned long long*)((char*)slot + c->payload_bytes);
            if (tail != e && atomicAdd(err, 1ull) == 0) { err[1] = e; err[2] = 0xFFFFFFFEu; err[3] = tail; }
        }
        __syncthreads();
        if (poison) {
            for (unsigned i = threadIdx.x; i < nw; i += blockDim.x) slot[i] = 0xDEADBEEFu;
            if (threadIdx.x == 0) *(unsigned long long*)((char*)slot + c->payload_bytes) = 0xDEADBEEFDEADBEEFull;
        }
        __syncthreads();
    }
}

// Drive the system to ring-full so the reuse gate and the S<=R invariant are exercised deliberately.
// Nothing else in the bench reaches ring depth, so without this the gate would ship untested.
// Sample the GPU's %globaltimer so the host can estimate the GPU<->CPU clock offset (the two domains
// have different epochs, so any cross-domain stage timing is meaningless without it).
extern "C" __global__ void tp_bench_now(unsigned long long* out) {
    if (threadIdx.x == 0) *out = tp_globaltimer();
}

extern "C" __global__ void tp_bench_stall(tp_dev_ctx* c, unsigned int every, unsigned long long ns) {
    if (threadIdx.x != 0 || !every) return;
    if ((c->epoch % every) != 0) return;
    unsigned long long until = tp_globaltimer() + ns;
    while (tp_globaltimer() < until) __nanosleep(1000);
}

// ---- TP=2 masked-replicated FFN (Stage 3 Proof v0) ----
// Both ranks compute the FULL intermediate; each then ZEROS the rows it does not own so the (replicated)
// down-proj becomes this rank's partial sum over its half of the intermediate, and a cross-rank
// all-reduce of the down-proj output reconstructs the full FFN. The buffer is token-major [batch, im]
// (each token's im-vector is contiguous — see gemm_mma_fp4_b's X indexing X[col*K+k]), so an element's
// intermediate-row index is (i % im). Zeros every element whose row is outside [lo, hi).
extern "C" __global__ void tp_mask_rows(__nv_bfloat16* buf, int im, int total, int lo, int hi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int row = i % im;
    if (row < lo || row >= hi) buf[i] = f2b(0.0f);
}

// ---- batched per-head RMSNorm: x is [nh*hd, B]; one block per (seq, head) ----
extern "C" __global__ void rmsnorm_perhead_b(__nv_bfloat16* out, const __nv_bfloat16* x, const float* w, int nh, int hd, int B, float eps) {
    int blk = blockIdx.x;
    int b = blk / nh;
    int head = blk % nh;
    extern __shared__ float s[];
    int tid = threadIdx.x;
    long long base = (long long)b * (nh * hd) + (long long)head * hd;
    float v = (tid < hd) ? b2f(x[base + tid]) : 0.0f;
    s[tid] = v * v;
    __syncthreads();
    for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1) { if (tid < s2) s[tid] += s[tid + s2]; __syncthreads(); }
    float inv = rsqrtf(s[0] / (float)hd + eps);
    if (tid < hd) out[base + tid] = f2b(v * inv * (1.0f + w[tid]));
}

// ---- batched gated RMSNorm (linear attn): core,z are [nh*vd, B]; one block per (seq,head) ----
// F0: z_off_z_stride packs the z row geometry — (z_off<<15)|z_stride — (0, nh*vd) packed, or
// (conv_dim, mtot) for the z VIEW inside the fused GDN output [qkv|z|b|a].
extern "C" __global__ void rmsnorm_gated_b(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* z, const float* w, int vd, int nh, int B, float eps, int z_off_z_stride) {
    int blk = blockIdx.x;
    int b = blk / nh;
    int head = blk % nh;
    extern __shared__ float s[];
    int tid = threadIdx.x;
    const int z_off = z_off_z_stride & 0x7FFF;
    const int z_stride = (unsigned)z_off_z_stride >> 15;
    long long base = (long long)b * (nh * vd) + (long long)head * vd;
    float v = (tid < vd) ? b2f(x[base + tid]) : 0.0f;
    s[tid] = v * v;
    __syncthreads();
    for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1) { if (tid < s2) s[tid] += s[tid + s2]; __syncthreads(); }
    float inv = rsqrtf(s[0] / (float)vd + eps);
    if (tid < vd) out[base + tid] = f2b(v * inv * w[tid] * silu_f(b2f(z[z_off + (long long)b * z_stride + (long long)head * vd + tid])));
}

// ---- batched rotate_half RoPE with per-seq cos/sin tables [B, rdim] ----
extern "C" __global__ void rope_b(__nv_bfloat16* x, const float* cos, const float* sin, int nh, int hd, int rdim, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = rdim / 2;
    int per_seq = nh * half;
    int total = B * per_seq;
    if (idx >= total) return;
    int b = idx / per_seq;
    int rem = idx % per_seq;
    int head = rem / half;
    int pair = rem % half;
    long long base = (long long)b * (nh * hd) + (long long)head * hd;
    long long cb = (long long)b * rdim + pair;
    float x1 = b2f(x[base + pair]);
    float x2 = b2f(x[base + pair + half]);
    float c = cos[cb], s = sin[cb];
    x[base + pair] = f2b(x1 * c - x2 * s);
    x[base + pair + half] = f2b(x2 * c + x1 * s);
}

// ---- batched split q proj output [nh*hd*2, B] into q[nh*hd,B] and gate[nh*hd,B] ----
// F0: `qg_stride` is the qg row pitch (nh*hd*2 packed, or the fused qkv mtot for an offset view).
extern "C" __global__ void split_qgate_b(__nv_bfloat16* q, __nv_bfloat16* gate, const __nv_bfloat16* qg, int nh, int hd, int B, int qg_stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * nh * hd;
    if (idx >= total) return;
    int b = idx / (nh * hd);
    int rem = idx % (nh * hd);
    int head = rem / hd;
    int d = rem % hd;
    long long qg_base = (long long)b * qg_stride + (long long)head * (hd * 2);
    q[idx] = qg[qg_base + d];
    gate[idx] = qg[qg_base + hd + d];
}

// ---- batched depthwise causal conv1d step ----
// x: [conv_dim, B] bf16 (in/out); state: [B, conv_dim, k] f32; w: [conv_dim, k] f32
// F0: `row_stride` is the x row pitch (conv_dim packed, or the fused GDN mtot for a qkv view).
extern "C" __global__ void conv1d_b(__nv_bfloat16* x, float* state, const float* w, int conv_dim, int k, int B, const int* slot_ids, int row_stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * conv_dim;
    if (idx >= total) return;
    int b = idx / conv_dim;
    int c = idx % conv_dim;
    int slot = slot_ids[b];
    float* st = state + ((long long)slot * conv_dim + c) * k;
    for (int j = 1; j < k; j++) st[j - 1] = st[j];
    st[k - 1] = b2f(x[(long long)b * row_stride + c]);
    float acc = 0.0f;
    for (int j = 0; j < k; j++) acc += w[c * k + j] * st[j];
    x[(long long)b * row_stride + c] = f2b(silu_f(acc));
}

// ---- batched gated-delta-rule recurrent step ----
// qkv: [conv_dim, B] bf16; state: [B, nh, kd, vd] f32; core out: [nh*vd, B] bf16
// b_in,a_in: [nh, B] bf16; a_log,dt_bias: [nh] f32
// ===================== GATED DELTA-NET: the recurrent scan =====================
//
// The delta rule touches its recurrent state S six times per token: decay it, dot it with k, rank-1
// update it, dot it with q. Done through GLOBAL memory (as this kernel used to) that is 6 x |S| of
// traffic per token — 288 MB per token across 9B's 24 GDN layers, which measured at 20% of ALL GPU
// time and, worse, was the ENTIRE per-column cost of a speculative verify. The GEMM is flat in N now;
// this was what still scaled.
//
// So: load S into SHARED memory once, run the whole token loop there, store it back once. Global
// traffic drops from 6|S| per token to 2|S| per FORWARD, regardless of N.
//
// Blocked over `vd` (the value dim) because every column of S is independent — the two dot products
// are per-column, delta is per-column, and the rank-1 update is per-(row,column). Only the q/k norms
// reduce over the key dim, and those are cheap enough to recompute in each block. Chunking is what
// gets us from 32 blocks (nh) to 128, i.e. from two thirds of the SMs idle to a full wave.
//
// THE ARITHMETIC BELOW IS BIT-FOR-BIT WHAT THE GLOBAL-MEMORY VERSION DID, and that is load-bearing,
// not cosmetic: decode (`delta_step_b`) and verify (`delta_step_prefill`) both call this, and if they
// disagree by one ulp then column 0 of a verify stops matching a decode and greedy MTP is silently no
// longer lossless. Hence: same halving tree-reduce for the norms, and the same ASCENDING sequential
// sum over `aa` for both dot products. Do not "improve" either into a parallel reduction without
// changing both paths together and re-running --probe-binv and --bench-mtp.

#define GDN_C 32          // default vd columns of S per block. 128/32 = 4 blocks per head.
#define GDN_SP (GDN_C+1)  // padded row stride: kills the 32-way bank conflict on the row passes.

/// One delta-rule step, entirely inside the shared-memory tile `S_sh` [kd][C+1].
/// `blockDim.x == kd`; `bb0` is this block's first vd column. Bit-identical for every C | vd
/// (every V-column is independent; norms reduce over `kd` identically).
template <int C>
__device__ __forceinline__ void gdn_token_c(
    float* S_sh, int kd, int bb0,
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    __nv_bfloat16* coreb, int key_head, float beta, float gt,
    float* Srow, float* kv_mem, float* vbuf, float* delta, float* qrow, float* krow)
{
    constexpr int SP = C + 1;
    const int a = threadIdx.x;

    float qv = b2f(q_in[key_head * kd + a]);
    float kv = b2f(k_in[key_head * kd + a]);
    Srow[a] = qv * qv; __syncthreads();
    for (int s2 = kd / 2; s2 > 0; s2 >>= 1) { if (a < s2) Srow[a] += Srow[a + s2]; __syncthreads(); }
    float qn = rsqrtf(Srow[0] + 1e-6f); __syncthreads();
    qv *= qn;
    Srow[a] = kv * kv; __syncthreads();
    for (int s2 = kd / 2; s2 > 0; s2 >>= 1) { if (a < s2) Srow[a] += Srow[a + s2]; __syncthreads(); }
    float kn = rsqrtf(Srow[0] + 1e-6f); __syncthreads();
    kv *= kn;
    float scale = 1.0f / sqrtf((float)kd);
    qv *= scale; qrow[a] = qv; krow[a] = kv; __syncthreads();

    // decay — thread a owns ROW a of the tile
    #pragma unroll
    for (int c = 0; c < C; c++) S_sh[a * SP + c] *= gt;
    __syncthreads();

    // thread a owns COLUMN a of the tile (only the first C threads have one)
    if (a < C) {
        float km = 0.0f;
        for (int aa = 0; aa < kd; aa++) km += S_sh[aa * SP + a] * krow[aa];   // ASCENDING — fixed
        kv_mem[a] = km;
        vbuf[a]   = b2f(v_in[bb0 + a]);
    }
    __syncthreads();
    if (a < C) delta[a] = (vbuf[a] - kv_mem[a]) * beta;
    __syncthreads();

    // rank-1 update — thread a owns ROW a again
    const float kk = krow[a];
    #pragma unroll
    for (int c = 0; c < C; c++) S_sh[a * SP + c] += kk * delta[c];
    __syncthreads();

    if (a < C) {
        float o = 0.0f;
        for (int aa = 0; aa < kd; aa++) o += S_sh[aa * SP + a] * qrow[aa];    // ASCENDING — fixed
        coreb[bb0 + a] = f2b(o);
    }
    __syncthreads();
}

/// State-only delta-rule step (Wave 7 replay commit): bit-identical S_sh update to `gdn_token_c`,
/// skipping the q-norm and S^T q output dot product (2x less ALU, 0-ULP identical S_sh!).
template <int C>
__device__ __forceinline__ void gdn_token_state_only_c(
    float* S_sh, int kd, int bb0,
    const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    int key_head, float beta, float gt,
    float* Srow, float* kv_mem, float* vbuf, float* delta, float* krow)
{
    constexpr int SP = C + 1;
    const int a = threadIdx.x;

    float kv = b2f(k_in[key_head * kd + a]);
    Srow[a] = kv * kv; __syncthreads();
    for (int s2 = kd / 2; s2 > 0; s2 >>= 1) { if (a < s2) Srow[a] += Srow[a + s2]; __syncthreads(); }
    float kn = rsqrtf(Srow[0] + 1e-6f); __syncthreads();
    kv *= kn;
    krow[a] = kv; __syncthreads();

    #pragma unroll
    for (int c = 0; c < C; c++) S_sh[a * SP + c] *= gt;
    __syncthreads();

    if (a < C) {
        float km = 0.0f;
        for (int aa = 0; aa < kd; aa++) km += S_sh[aa * SP + a] * krow[aa];   // ASCENDING — fixed
        kv_mem[a] = km;
        vbuf[a]   = b2f(v_in[bb0 + a]);
    }
    __syncthreads();
    if (a < C) delta[a] = (vbuf[a] - kv_mem[a]) * beta;
    __syncthreads();

    const float kk = krow[a];
    #pragma unroll
    for (int c = 0; c < C; c++) S_sh[a * SP + c] += kk * delta[c];
    __syncthreads();
}

/// Register-resident 16-lane subwarp SIMT Reduce-Scatter GDN (kd == 128, C == 32):
/// 128 threads = 8 subwarps (`sw = tid >> 4` in 0..7, `l16 = tid & 15` in 0..15).
/// Each subwarp owns 4 contiguous V-columns (`bb0 + sw*4 .. +3`) across ALL 128 K-rows
/// (`k = l16 + r*16` for `r = 0..7`), keeping 32 FP32 registers/thread (`s_reg[r*4 + j]`).
///   - Coalesced 128-bit `float4` global load/store (8 LDG.128 / 8 STG.128; adjacent subwarp halves
///     `sw=2w` & `sw=2w+1` within every warp form exact 32-byte L1/L2 sectors -> 100% utilization!).
///   - Pure in-warp 16-lane `__shfl_xor_sync` (`off = 8,4,2,1`) eliminates `part_k`/`part_q` SMEM
///     and cuts `__syncthreads()` per token from 4 -> 2 (-50% barriers, 1,056 B SMEM vs 2,080 B!).
///   - 0-ULP bit-identical across delta_step_b == delta_step_prefill == delta_step_prefill_ro ==
///     delta_step_commit_forest_b == delta_step_tree_dfs_ro!
__device__ __forceinline__ void gdn_tile_load_reg128(
    float (&s_reg)[32], const float* __restrict__ S, int vd, int bb0)
{
    const int sw  = threadIdx.x >> 4;
    const int l16 = threadIdx.x & 15;
    const float* base = S + (long long)l16 * vd + bb0 + sw * 4;
    const long long step = (long long)16 * vd;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 v4 = *reinterpret_cast<const float4*>(base + (long long)r * step);
        s_reg[r * 4 + 0] = v4.x;
        s_reg[r * 4 + 1] = v4.y;
        s_reg[r * 4 + 2] = v4.z;
        s_reg[r * 4 + 3] = v4.w;
    }
}

__device__ __forceinline__ void gdn_tile_store_reg128(
    float* __restrict__ S, const float (&s_reg)[32], int vd, int bb0)
{
    const int sw  = threadIdx.x >> 4;
    const int l16 = threadIdx.x & 15;
    float* base = S + (long long)l16 * vd + bb0 + sw * 4;
    const long long step = (long long)16 * vd;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float4 v4;
        v4.x = s_reg[r * 4 + 0];
        v4.y = s_reg[r * 4 + 1];
        v4.z = s_reg[r * 4 + 2];
        v4.w = s_reg[r * 4 + 3];
        *reinterpret_cast<float4*>(base + (long long)r * step) = v4;
    }
}

template <bool WRITE_OUT, bool MUTATE_S>
__device__ __forceinline__ void gdn_token_reg128_core(
    float (&s_reg)[32], int bb0,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ coreb,
    int key_head, float beta, float gt, float* sh)
{
    // sh layout (264 floats = 1,056 B): wsum_q[4] | wsum_k[4] | qrow[128] | krow[128]
    float* wsum_q = sh;
    float* wsum_k = sh + 4;
    float* qrow   = sh + 8;
    float* krow   = sh + 136;

    const int a   = threadIdx.x;
    const int w   = a >> 5;
    const int c   = a & 31;
    const int sw  = a >> 4;
    const int l16 = a & 15;

    const float kv = b2f(k_in[key_head * 128 + a]);
    float ks = kv * kv;
    float qv = 0.0f, qs = 0.0f;
    if constexpr (WRITE_OUT) {
        qv = b2f(q_in[key_head * 128 + a]);
        qs = qv * qv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ks += __shfl_down_sync(0xffffffffu, ks, off);
        if constexpr (WRITE_OUT) qs += __shfl_down_sync(0xffffffffu, qs, off);
    }
    if (c == 0) {
        wsum_k[w] = ks;
        if constexpr (WRITE_OUT) wsum_q[w] = qs;
    }
    __syncthreads(); // #1: wait for wsum + ensure prior token finished reading qrow/krow

    const float ktot = (wsum_k[0] + wsum_k[1]) + (wsum_k[2] + wsum_k[3]);
    krow[a] = kv * rsqrtf(ktot + 1e-6f);
    if constexpr (WRITE_OUT) {
        const float qtot = (wsum_q[0] + wsum_q[1]) + (wsum_q[2] + wsum_q[3]);
        qrow[a] = qv * rsqrtf(qtot + 1e-6f) * 0.08838834764831845f; // 1 / sqrt(128)
    }
    __syncthreads(); // #2: qrow/krow visible; ZERO further barriers for the rest of the token!

    float kr[8];
    float km0 = 0.0f, km1 = 0.0f, km2 = 0.0f, km3 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float kk = krow[l16 + r * 16];
        kr[r] = kk;
        const float s0 = s_reg[r * 4 + 0] * gt;
        const float s1 = s_reg[r * 4 + 1] * gt;
        const float s2 = s_reg[r * 4 + 2] * gt;
        const float s3 = s_reg[r * 4 + 3] * gt;
        if constexpr (MUTATE_S) {
            s_reg[r * 4 + 0] = s0;
            s_reg[r * 4 + 1] = s1;
            s_reg[r * 4 + 2] = s2;
            s_reg[r * 4 + 3] = s3;
        }
        km0 = __fmaf_rn(s0, kk, km0);
        km1 = __fmaf_rn(s1, kk, km1);
        km2 = __fmaf_rn(s2, kk, km2);
        km3 = __fmaf_rn(s3, kk, km3);
    }
    // Pure 16-lane subwarp SIMT butterfly reduction (off = 8, 4, 2, 1 never crosses half-warp)
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        km0 += __shfl_xor_sync(0xffffffffu, km0, off);
        km1 += __shfl_xor_sync(0xffffffffu, km1, off);
        km2 += __shfl_xor_sync(0xffffffffu, km2, off);
        km3 += __shfl_xor_sync(0xffffffffu, km3, off);
    }

    const int v_off = bb0 + sw * 4;
    const float d0 = (b2f(v_in[v_off + 0]) - km0) * beta;
    const float d1 = (b2f(v_in[v_off + 1]) - km1) * beta;
    const float d2 = (b2f(v_in[v_off + 2]) - km2) * beta;
    const float d3 = (b2f(v_in[v_off + 3]) - km3) * beta;

    if constexpr (WRITE_OUT) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float kk = kr[r];
            const float qq = qrow[l16 + r * 16];
            float s0, s1, s2, s3;
            if constexpr (MUTATE_S) {
                s0 = __fmaf_rn(kk, d0, s_reg[r * 4 + 0]); s_reg[r * 4 + 0] = s0;
                s1 = __fmaf_rn(kk, d1, s_reg[r * 4 + 1]); s_reg[r * 4 + 1] = s1;
                s2 = __fmaf_rn(kk, d2, s_reg[r * 4 + 2]); s_reg[r * 4 + 2] = s2;
                s3 = __fmaf_rn(kk, d3, s_reg[r * 4 + 3]); s_reg[r * 4 + 3] = s3;
            } else {
                s0 = __fmaf_rn(kk, d0, s_reg[r * 4 + 0] * gt);
                s1 = __fmaf_rn(kk, d1, s_reg[r * 4 + 1] * gt);
                s2 = __fmaf_rn(kk, d2, s_reg[r * 4 + 2] * gt);
                s3 = __fmaf_rn(kk, d3, s_reg[r * 4 + 3] * gt);
            }
            o0 = __fmaf_rn(s0, qq, o0);
            o1 = __fmaf_rn(s1, qq, o1);
            o2 = __fmaf_rn(s2, qq, o2);
            o3 = __fmaf_rn(s3, qq, o3);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            o0 += __shfl_xor_sync(0xffffffffu, o0, off);
            o1 += __shfl_xor_sync(0xffffffffu, o1, off);
            o2 += __shfl_xor_sync(0xffffffffu, o2, off);
            o3 += __shfl_xor_sync(0xffffffffu, o3, off);
        }
        if (l16 == 0) {
            coreb[v_off + 0] = f2b(o0);
            coreb[v_off + 1] = f2b(o1);
            coreb[v_off + 2] = f2b(o2);
            coreb[v_off + 3] = f2b(o3);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float kk = kr[r];
            s_reg[r * 4 + 0] = __fmaf_rn(kk, d0, s_reg[r * 4 + 0]);
            s_reg[r * 4 + 1] = __fmaf_rn(kk, d1, s_reg[r * 4 + 1]);
            s_reg[r * 4 + 2] = __fmaf_rn(kk, d2, s_reg[r * 4 + 2]);
            s_reg[r * 4 + 3] = __fmaf_rn(kk, d3, s_reg[r * 4 + 3]);
        }
    }
}

__device__ __forceinline__ void gdn_token_reg128(
    float (&s_reg)[32], int bb0,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ coreb,
    int key_head, float beta, float gt, float* sh)
{
    gdn_token_reg128_core<true, true>(s_reg, bb0, q_in, k_in, v_in, coreb, key_head, beta, gt, sh);
}

__device__ __forceinline__ void gdn_token_leaf_reg128(
    float (&s_reg)[32], int bb0,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ coreb,
    int key_head, float beta, float gt, float* sh)
{
    gdn_token_reg128_core<true, false>(s_reg, bb0, q_in, k_in, v_in, coreb, key_head, beta, gt, sh);
}

__device__ __forceinline__ void gdn_token_state_only_reg128(
    float (&s_reg)[32], int bb0,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    int key_head, float beta, float gt, float* sh)
{
    gdn_token_reg128_core<false, true>(s_reg, bb0, nullptr, k_in, v_in, nullptr, key_head, beta, gt, sh);
}

__device__ __forceinline__ void gdn_token(
    float* S_sh, int kd, int bb0,
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    __nv_bfloat16* coreb, int key_head, float beta, float gt,
    float* Srow, float* kv_mem, float* vbuf, float* delta, float* qrow, float* krow)
{
    gdn_token_c<GDN_C>(S_sh, kd, bb0, q_in, k_in, v_in, coreb, key_head, beta, gt,
                       Srow, kv_mem, vbuf, delta, qrow, krow);
}

/// Cooperatively move this block's [kd][C] slice of S between global and shared.
template <int C>
__device__ __forceinline__ void gdn_tile_load_c(float* S_sh, const float* S, int kd, int vd, int bb0) {
    constexpr int SP = C + 1;
    for (int i = threadIdx.x; i < kd * C; i += blockDim.x) {
        int a = i / C, c = i - a * C;
        S_sh[a * SP + c] = S[(long long)a * vd + bb0 + c];
    }
    __syncthreads();
}
template <int C>
__device__ __forceinline__ void gdn_tile_store_c(float* S, const float* S_sh, int kd, int vd, int bb0) {
    constexpr int SP = C + 1;
    __syncthreads();
    for (int i = threadIdx.x; i < kd * C; i += blockDim.x) {
        int a = i / C, c = i - a * C;
        S[(long long)a * vd + bb0 + c] = S_sh[a * SP + c];
    }
}
__device__ __forceinline__ void gdn_tile_load(float* S_sh, const float* S, int kd, int vd, int bb0) {
    gdn_tile_load_c<GDN_C>(S_sh, S, kd, vd, bb0);
}
__device__ __forceinline__ void gdn_tile_store(float* S, const float* S_sh, int kd, int vd, int bb0) {
    gdn_tile_store_c<GDN_C>(S, S_sh, kd, vd, bb0);
}

/// DECODE: one token per sequence, `B` sequences in flight. grid = B * nh * (vd/GDN_C).
// `visits` (proof build only, else NULL): one counter per value head, incremented once per block-chunk.
// Catches the ALIASING failure the red zones cannot see — a grid oversized such that surplus blocks fold
// back onto valid local heads via `blk % nh`, which is redundant work with identical output and no
// out-of-range write. Checked == nchunk per head at end of run. ~24 atomics/layer/token: negligible, and
// it only exists under the proof flag.
extern "C" __global__ void delta_step_b(__nv_bfloat16* core, const __nv_bfloat16* qkv, float* state,
                                         const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
                                         int nh_packed, int kd_vd,
                                         const float* a_log, const float* dt_bias,
                                         const int* slot_ids, unsigned long long* visits,
                                         int qkv_ba_stride) {
    // nh_packed = n_value_heads | (n_key_heads << 16). cudarc caps kernel launches at 12 arguments and
    // the proof-build `visits` pointer took the last slot, so these two small counts share one.
    const int nh = nh_packed & 0xFFFF;
    const int n_k_heads = (nh_packed >> 16) & 0xFFFF;
    const int kd = kd_vd & 0xFFFF;
    const int vd = (unsigned)kd_vd >> 16;
    // F0: qkv_ba_stride = (qkv_stride<<15)|ba_stride — the qkv row pitch (conv_dim packed / fused
    // mtot) and the b/a row pitch (nh packed / fused mtot); the b/a base pointers are pre-offset
    // by the caller (segment offset + this rank's h0 head range) in the fused-view layout.
    const int qkv_stride = (unsigned)qkv_ba_stride >> 15;
    const int ba_stride = qkv_ba_stride & 0x7FFF;
    const int nchunk = vd / GDN_C;
    int blk = blockIdx.x;
    const int chunk = blk % nchunk;  blk /= nchunk;
    const int head  = blk % nh;      blk /= nh;
    const int b     = blk;
    if (visits && threadIdx.x == 0) atomicAdd(&visits[head], 1ull);
    const int key_head = head * n_k_heads / nh;   // map value head -> key head
    const int key_dim = n_k_heads * kd;
    const int bb0 = chunk * GDN_C;

    extern __shared__ float sh[];
    float* S_sh   = sh;                       // [kd][GDN_SP]
    float* Srow   = S_sh + kd * GDN_SP;       // [kd]
    float* kv_mem = Srow + kd;                // [GDN_C]
    float* vbuf   = kv_mem + GDN_C;
    float* delta  = vbuf + GDN_C;
    float* qrow   = delta + GDN_C;            // [kd]
    float* krow   = qrow + kd;                // [kd]

    const __nv_bfloat16* col = qkv + (long long)b * qkv_stride;
    float* S = state + ((long long)slot_ids[b] * nh + head) * kd * vd;

    float beta = 1.0f / (1.0f + __expf(-b2f(b_in[(long long)b * ba_stride + head])));
    float sp = b2f(a_in[(long long)b * ba_stride + head]) + dt_bias[head];
    sp = (sp > 20.0f) ? sp : __logf(1.0f + __expf(sp));
    float gt = __expf(-__expf(a_log[head]) * sp);

    if (kd == 128) {
        float s_reg[32];
        gdn_tile_load_reg128(s_reg, S, vd, bb0);
        gdn_token_reg128(s_reg, bb0, col, col + key_dim, col + 2 * key_dim + head * vd,
                         core + (long long)b * (nh * vd) + (long long)head * vd,
                         key_head, beta, gt, sh);
        gdn_tile_store_reg128(S, s_reg, vd, bb0);
        return;
    }

    gdn_tile_load(S_sh, S, kd, vd, bb0);
    gdn_token(S_sh, kd, bb0, col, col + key_dim, col + 2 * key_dim + head * vd,
              core + (long long)b * (nh * vd) + (long long)head * vd,
              key_head, beta, gt, Srow, kv_mem, vbuf, delta, qrow, krow);
    gdn_tile_store(S, S_sh, kd, vd, bb0);
}

/// PREFILL / VERIFY: N tokens of ONE sequence, scanned sequentially. grid = nh * (vd/GDN_C).
///
/// `mid_s` snapshots the state after each of the first N-1 tokens, so a speculative verify that
/// accepts `nacc < N` drafts can restore S_nacc without a second forward. It must be PER COLUMN:
/// snapshotting only after the first token silently corrupts the recurrent state at any depth > 2,
/// which is what made "acceptance collapses with depth" look like a property of the model.
// parent (tree drafting): parent[t] = the node whose recurrent state node t continues (its DFS parent).
// A CHAIN is parent[t] = t-1 (with parent[0] = -1), so the reload below never fires and the kernel is
// byte-identical to the pre-tree scan. Visited in DFS order, so the resident S_sh is usually already the
// parent's state; only a genuine branch (parent[t] != t-1) reloads it from that parent's checkpoint.
// nullptr => plain chain (the main prefill). kd,vd packed into one arg to fit the 12-arg launch cap.
#define GDN_J_CAP 24
#define GDN_J_MAX_SLOTS 32

template <int C, bool READ_ONLY = false>
__device__ __forceinline__ void delta_step_prefill_impl(__nv_bfloat16* core, const __nv_bfloat16* qkv,
    float* state, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int qkv_ba_stride, int kd_vd, const float* a_log, const float* dt_bias, int N_nkh, void* aux_ptr,
    const int* parent) {
    constexpr int SP = C + 1;
    const int kd = kd_vd & 0xFFFF;
    const int vd = kd_vd >> 16;
    const int qkv_stride = (unsigned)qkv_ba_stride >> 15;
    const int ba_stride = qkv_ba_stride & 0x7FFF;
    const int N = N_nkh & 0xFFFFFF;
    const int n_k_heads = (N_nkh >> 24) & 0xFF;
    const int nchunk = vd / C;
    const int chunk = blockIdx.x % nchunk;
    const int head  = blockIdx.x / nchunk;
    const int nh = (int)(gridDim.x / nchunk);
    const int key_head = head * n_k_heads / nh;
    const int key_dim = n_k_heads * kd;
    const int bb0 = chunk * C;

    float* mid_s = READ_ONLY ? nullptr : reinterpret_cast<float*>(aux_ptr);
    const unsigned long long* j_desc = READ_ONLY ? reinterpret_cast<const unsigned long long*>(aux_ptr) : nullptr;
    float* bg_out = (READ_ONLY && j_desc) ? reinterpret_cast<float*>(j_desc[0]) : nullptr;
    const __nv_bfloat16* j_qkv = (READ_ONLY && j_desc) ? reinterpret_cast<const __nv_bfloat16*>(j_desc[1]) : nullptr;
    const float* j_bg = (READ_ONLY && j_desc) ? reinterpret_cast<const float*>(j_desc[2]) : nullptr;
    const int* j_lens = (READ_ONLY && j_desc) ? reinterpret_cast<const int*>(j_desc[3]) : nullptr;

    extern __shared__ float sh[];
    float* S_sh   = sh;
    float* Srow   = S_sh + kd * SP;
    float* kv_mem = Srow + kd;
    float* vbuf   = kv_mem + C;
    float* delta  = vbuf + C;
    float* qrow   = delta + C;
    float* krow   = qrow + kd;

    const long long head_off = (long long)head * kd * vd;
    const long long slot_stride = (long long)nh * kd * vd;

    int t_start, t_end;
    if ((int)gridDim.y == N && N > 1 && parent != nullptr) {
        // Ragged-forest CUDA-graph-safe lane parallelism: one block-y per column; non-root
        // columns exit immediately while every lane root scans ONLY its own `[t_start, t_end)`.
        const int t0 = (int)blockIdx.y;
        const int p0 = (int)(short)((unsigned)parent[t0] & 0xFFFFu);
        if (p0 != -1) return;
        t_start = t0;
        t_end = t0 + 1;
        while (t_end < N && (int)(short)((unsigned)parent[t_end] & 0xFFFFu) != -1) t_end++;
    } else {
        const int lane_len = N / (int)gridDim.y;
        t_start = (int)blockIdx.y * lane_len;
        t_end   = t_start + lane_len;
    }

    if constexpr (C == 32) {
        if (kd == 128) {
            float s_reg[32];
            for (int t = t_start; t < t_end; t++) {
                const int slot_t = parent ? (int)((unsigned)parent[t] >> 16) : 0;
                const int p_t    = parent ? (int)(short)((unsigned)parent[t] & 0xFFFF) : (t - 1);
                if (p_t == -1) {
                    gdn_tile_load_reg128(s_reg, state + (long long)slot_t * slot_stride + head_off, vd, bb0);
                    if (READ_ONLY && j_lens && slot_t >= 0 && slot_t < GDN_J_MAX_SLOTS) {
                        const int jl = j_lens[slot_t];
                        for (int jj = 0; jj < jl; ++jj) {
                            const long long j_pos = (long long)slot_t * GDN_J_CAP + jj;
                            const __nv_bfloat16* jcol = j_qkv + j_pos * qkv_stride;
                            const long long jbg_i = (j_pos * nh + head) * 2LL;
                            gdn_token_state_only_reg128(
                                s_reg, bb0, jcol + key_dim, jcol + 2 * key_dim + head * vd,
                                key_head, j_bg[jbg_i], j_bg[jbg_i + 1], sh);
                        }
                    }
                } else if (!READ_ONLY && p_t != t - 1) {
                    gdn_tile_load_reg128(s_reg, mid_s + (long long)p_t * slot_stride + head_off, vd, bb0);
                }
                const __nv_bfloat16* col = qkv + (long long)t * qkv_stride;

                float beta = 1.0f / (1.0f + __expf(-b2f(b_in[(long long)t * ba_stride + head])));
                float sp = b2f(a_in[(long long)t * ba_stride + head]) + dt_bias[head];
                sp = (sp > 20.0f) ? sp : __logf(1.0f + __expf(sp));
                float gt = __expf(-__expf(a_log[head]) * sp);

                if (READ_ONLY) {
                    if (chunk == 0 && threadIdx.x == 0 && bg_out) {
                        long long bg_i = ((long long)t * nh + head) * 2LL;
                        bg_out[bg_i]     = beta;
                        bg_out[bg_i + 1] = gt;
                    }
                }

                gdn_token_reg128(s_reg, bb0, col, col + key_dim, col + 2 * key_dim + head * vd,
                                 core + (long long)t * (nh * vd) + (long long)head * vd,
                                 key_head, beta, gt, sh);

                if (!READ_ONLY) {
                    bool last_of_lane = (t == t_end - 1);
                    if (!last_of_lane && parent) {
                        const int next_p = (int)(short)((unsigned)parent[t + 1] & 0xFFFF);
                        last_of_lane = (next_p == -1);
                    }
                    if (!last_of_lane && mid_s) {
                        gdn_tile_store_reg128(mid_s + (long long)t * slot_stride + head_off, s_reg, vd, bb0);
                    }
                    if (last_of_lane) {
                        gdn_tile_store_reg128(state + (long long)slot_t * slot_stride + head_off, s_reg, vd, bb0);
                    }
                }
            }
            return;
        }
    }

    for (int t = t_start; t < t_end; t++) {
        const int slot_t = parent ? (int)((unsigned)parent[t] >> 16) : 0;
        const int p_t    = parent ? (int)(short)((unsigned)parent[t] & 0xFFFF) : (t - 1);
        if (p_t == -1) {
            if (t != t_start) __syncthreads();
            gdn_tile_load_c<C>(S_sh, state + (long long)slot_t * slot_stride + head_off, kd, vd, bb0);
            if (READ_ONLY && j_lens && slot_t >= 0 && slot_t < GDN_J_MAX_SLOTS) {
                const int jl = j_lens[slot_t];
                for (int jj = 0; jj < jl; ++jj) {
                    const long long j_pos = (long long)slot_t * GDN_J_CAP + jj;
                    const __nv_bfloat16* jcol = j_qkv + j_pos * qkv_stride;
                    const long long jbg_i = (j_pos * nh + head) * 2LL;
                    const float jbeta = j_bg[jbg_i];
                    const float jgt   = j_bg[jbg_i + 1];
                    gdn_token_state_only_c<C>(S_sh, kd, bb0, jcol + key_dim, jcol + 2 * key_dim + head * vd,
                                              key_head, jbeta, jgt, Srow, kv_mem, vbuf, delta, krow);
                }
            }
        } else if (!READ_ONLY && p_t != t - 1) {
            __syncthreads();
            gdn_tile_load_c<C>(S_sh, mid_s + (long long)p_t * slot_stride + head_off, kd, vd, bb0);
        }
        const __nv_bfloat16* col = qkv + (long long)t * qkv_stride;

        float beta = 1.0f / (1.0f + __expf(-b2f(b_in[(long long)t * ba_stride + head])));
        float sp = b2f(a_in[(long long)t * ba_stride + head]) + dt_bias[head];
        sp = (sp > 20.0f) ? sp : __logf(1.0f + __expf(sp));
        float gt = __expf(-__expf(a_log[head]) * sp);

        if (READ_ONLY) {
            // Stash (beta, gt) into `bg_out[t][head][2]` for deferred journal append / flush commit.
            if (chunk == 0 && threadIdx.x == 0 && bg_out) {
                long long bg_i = ((long long)t * nh + head) * 2LL;
                bg_out[bg_i]     = beta;
                bg_out[bg_i + 1] = gt;
            }
        }

        gdn_token_c<C>(S_sh, kd, bb0, col, col + key_dim, col + 2 * key_dim + head * vd,
                       core + (long long)t * (nh * vd) + (long long)head * vd,
                       key_head, beta, gt, Srow, kv_mem, vbuf, delta, qrow, krow);

        if (!READ_ONLY) {
            bool last_of_lane = (t == t_end - 1);
            if (!last_of_lane && parent) {
                const int next_p = (int)(short)((unsigned)parent[t + 1] & 0xFFFF);
                last_of_lane = (next_p == -1);
            }
            if (!last_of_lane && mid_s) {
                float* mid_S = mid_s + (long long)t * slot_stride + head_off;
                gdn_tile_store_c<C>(mid_S, S_sh, kd, vd, bb0);
                __syncthreads();
            }
            if (last_of_lane) {
                gdn_tile_store_c<C>(state + (long long)slot_t * slot_stride + head_off, S_sh, kd, vd, bb0);
            }
        }
    }
}

extern "C" __global__ void delta_step_prefill(__nv_bfloat16* core, const __nv_bfloat16* qkv,
    float* state, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int qkv_ba_stride, int kd_vd, const float* a_log, const float* dt_bias, int N_nkh, float* mid_s,
    const int* parent) {
    delta_step_prefill_impl<GDN_C, false>(core, qkv, state, b_in, a_in, qkv_ba_stride, kd_vd, a_log, dt_bias, N_nkh, mid_s, parent);
}

// Wave 7 + Wave 9B (ST-ATTN-068): Read-only GDN verify with Multi-Round Deferred Rank-1 Journal.
// Dedicated kd==128 register-resident kernel (0 SASS spills, 2,080 B SMEM, 4-warp parallel dot).
// `j_desc` = device u64[4] { bg_out_ptr, j_qkv_layer_ptr, j_bg_layer_ptr, j_lens_ptr } (CUDA-graph safe!).
extern "C" __global__ void delta_step_prefill_ro(__nv_bfloat16* core, const __nv_bfloat16* qkv,
    float* state, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int qkv_ba_stride, int kd_vd, const float* a_log, const float* dt_bias, int N_nkh,
    const unsigned long long* j_desc, const int* parent)
{
    constexpr int C = GDN_C;
    const int kd = 128;
    const int vd = kd_vd >> 16;
    const int qkv_stride = (unsigned)qkv_ba_stride >> 15;
    const int ba_stride = qkv_ba_stride & 0x7FFF;
    const int N = N_nkh & 0xFFFFFF;
    const int n_k_heads = (N_nkh >> 24) & 0xFF;
    const int nchunk = vd / C;
    const int chunk = blockIdx.x % nchunk;
    const int head  = blockIdx.x / nchunk;
    const int nh = (int)(gridDim.x / nchunk);
    const int key_head = head * n_k_heads / nh;
    const int key_dim = n_k_heads * kd;
    const int bb0 = chunk * C;

    float* bg_out = j_desc ? reinterpret_cast<float*>(j_desc[0]) : nullptr;
    const __nv_bfloat16* j_qkv = j_desc ? reinterpret_cast<const __nv_bfloat16*>(j_desc[1]) : nullptr;
    const float* j_bg = j_desc ? reinterpret_cast<const float*>(j_desc[2]) : nullptr;
    const int* j_lens = j_desc ? reinterpret_cast<const int*>(j_desc[3]) : nullptr;

    extern __shared__ float sh[];
    const long long head_off = (long long)head * kd * vd;
    const long long slot_stride = (long long)nh * kd * vd;

    int t_start, t_end;
    if ((int)gridDim.y == N && N > 1 && parent != nullptr) {
        // Ragged-forest CUDA-graph-safe lane parallelism: one block-y per column; non-root
        // columns exit immediately while every lane root scans ONLY its own `[t_start, t_end)`.
        const int t0 = (int)blockIdx.y;
        const int p0 = (int)(short)((unsigned)parent[t0] & 0xFFFFu);
        if (p0 != -1) return;
        t_start = t0;
        t_end = t0 + 1;
        while (t_end < N && (int)(short)((unsigned)parent[t_end] & 0xFFFFu) != -1) t_end++;
    } else {
        const int lane_len = N / (int)gridDim.y;
        t_start = (int)blockIdx.y * lane_len;
        t_end   = t_start + lane_len;
    }

    float s_reg[32];
    for (int t = t_start; t < t_end; t++) {
        const int slot_t = parent ? (int)((unsigned)parent[t] >> 16) : 0;
        const int p_t    = parent ? (int)(short)((unsigned)parent[t] & 0xFFFF) : (t - 1);
        if (p_t == -1) {
            gdn_tile_load_reg128(s_reg, state + (long long)slot_t * slot_stride + head_off, vd, bb0);
            if (j_lens && slot_t >= 0 && slot_t < GDN_J_MAX_SLOTS) {
                const int jl = j_lens[slot_t];
                for (int jj = 0; jj < jl; ++jj) {
                    const long long j_pos = (long long)slot_t * GDN_J_CAP + jj;
                    const __nv_bfloat16* jcol = j_qkv + j_pos * qkv_stride;
                    const long long jbg_i = (j_pos * nh + head) * 2LL;
                    gdn_token_state_only_reg128(
                        s_reg, bb0, jcol + key_dim, jcol + 2 * key_dim + head * vd,
                        key_head, j_bg[jbg_i], j_bg[jbg_i + 1], sh);
                }
            }
        }
        const __nv_bfloat16* col = qkv + (long long)t * qkv_stride;

        float beta = 1.0f / (1.0f + __expf(-b2f(b_in[(long long)t * ba_stride + head])));
        float sp = b2f(a_in[(long long)t * ba_stride + head]) + dt_bias[head];
        sp = (sp > 20.0f) ? sp : __logf(1.0f + __expf(sp));
        float gt = __expf(-__expf(a_log[head]) * sp);

        if (chunk == 0 && threadIdx.x == 0 && bg_out) {
            long long bg_i = ((long long)t * nh + head) * 2LL;
            bg_out[bg_i]     = beta;
            bg_out[bg_i + 1] = gt;
        }

        gdn_token_reg128(s_reg, bb0, col, col + key_dim, col + 2 * key_dim + head * vd,
                         core + (long long)t * (nh * vd) + (long long)head * vd,
                         key_head, beta, gt, sh);
    }
}

// Wave 11: Batched multi-lane GDN conv_state restore (replaces N serial gdn_rollback_b launches
// on partial-accept forest steps with ONE single launch across all rejected lanes x n_gdn layers!).
// grid = (n_gdn, n_pairs, 1), block = (256, 1, 1). `pairs` = int[n_pairs * 2] = {src, dst}.
extern "C" __global__ __launch_bounds__(256) void gdn_conv_restore_batch_b(
    const unsigned long long* __restrict__ ptr_table,
    const int* __restrict__ pairs,
    int n_gdn, unsigned long long conv_bytes)
{
    const int g = (int)blockIdx.x;
    const int p = (int)blockIdx.y;
    if (g >= n_gdn) return;
    const int src = pairs[p * 2 + 0];
    const int dst = pairs[p * 2 + 1];
    if (src == dst) return;
    const uint4* s4 = reinterpret_cast<const uint4*>(ptr_table[g] + (unsigned long long)src * conv_bytes);
    uint4* d4 = reinterpret_cast<uint4*>(ptr_table[g] + (unsigned long long)dst * conv_bytes);
    const unsigned long long n4 = conv_bytes >> 4;
    for (unsigned long long i = threadIdx.x; i < n4; i += 256) {
        d4[i] = s4[i];
    }
}

// Wave 9 (ST-ATTN-068): Multi-layer deferred GDN journal append — copies ONLY accepted `(qkv, beta, gt)`
// rows (~16 KB/tok/layer vs 4 MB/slot/layer of S read+write!) into per-slot journal slabs.
// grid = (num_lanes, n_gdn, 1), block = (256, 1, 1). Zero S reads/writes (~70 us at c=16)!
extern "C" __global__ __launch_bounds__(256) void gdn_journal_append_b(
    __nv_bfloat16* __restrict__ j_qkv_slab,
    float* __restrict__ j_bg_slab,
    const __nv_bfloat16* __restrict__ qkv_slab,
    const float* __restrict__ bg_slab,
    const int* __restrict__ append_meta,
    int qkv_stride, int qkv_layer_stride, int bg_layer_stride,
    int j_qkv_layer_stride, int j_bg_layer_stride, int nh)
{
    const int lane = (int)blockIdx.x;
    const int g    = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;

    const int slot_id = append_meta[lane * 4 + 0];
    const int j_old   = append_meta[lane * 4 + 1];
    const int t_start = append_meta[lane * 4 + 2];
    const int count   = append_meta[lane * 4 + 3];
    if (count <= 0) return;

    const __nv_bfloat16* src_qkv = qkv_slab + (long long)g * qkv_layer_stride + (long long)t_start * qkv_stride;
    __nv_bfloat16* dst_qkv = j_qkv_slab + (long long)g * j_qkv_layer_stride
        + ((long long)slot_id * GDN_J_CAP + j_old) * qkv_stride;
    const int total_qkv = count * qkv_stride;
    if ((qkv_stride & 7) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src_qkv);
        uint4* d4 = reinterpret_cast<uint4*>(dst_qkv);
        const int n4 = total_qkv >> 3;
        for (int i = tid; i < n4; i += 256) d4[i] = s4[i];
    } else {
        for (int i = tid; i < total_qkv; i += 256) dst_qkv[i] = src_qkv[i];
    }

    const int bg_row = nh * 2;
    const float* src_bg = bg_slab + (long long)g * bg_layer_stride + (long long)t_start * bg_row;
    float* dst_bg = j_bg_slab + (long long)g * j_bg_layer_stride
        + ((long long)slot_id * GDN_J_CAP + j_old) * bg_row;
    const int total_bg = count * bg_row;
    for (int i = tid; i < total_bg; i += 256) dst_bg[i] = src_bg[i];
}

// Wave 7 + Wave 9B (ST-ATTN-068): Fused multi-layer GDN flush+commit — single unified loop
// over `0..j_old + new_cnt` with register-resident 4-warp GDN (`0` SASS spills, `2,080 B` SMEM!).
// grid = (nh * nchunk, num_lanes, n_gdn), block = (128, 1, 1).
extern "C" __global__ void delta_step_commit_forest_b(
    const unsigned long long* __restrict__ s_ptrs,
    const __nv_bfloat16* __restrict__ qkv_slab,
    const float* __restrict__ bg_slab,
    const __nv_bfloat16* __restrict__ j_qkv_slab,
    const float* __restrict__ j_bg_slab,
    const int* __restrict__ commit_meta,
    int qkv_stride, int qkv_layer_stride, int bg_layer_stride,
    int j_qkv_layer_stride, int j_bg_layer_stride,
    int kd_vd_nkh)
{
    constexpr int C = GDN_C;
    const int kd        = 128;
    const int vd        = (kd_vd_nkh >> 12) & 0xFFF;
    const int n_k_heads = (kd_vd_nkh >> 24) & 0xFF;
    const int nchunk = vd / C;
    const int chunk = blockIdx.x % nchunk;
    const int head  = blockIdx.x / nchunk;
    const int nh = (int)(gridDim.x / nchunk);
    const int lane = (int)blockIdx.y;
    const int g    = (int)blockIdx.z;

    const int slot_id     = commit_meta[lane * 5 + 0];
    const int j_old       = commit_meta[lane * 5 + 1];
    const int t_start     = commit_meta[lane * 5 + 2];
    const int new_cnt     = commit_meta[lane * 5 + 3];
    const int ckpt_packed = commit_meta[lane * 5 + 4];
    const int total_steps = j_old + new_cnt;
    if (total_steps <= 0) return;

    const int key_head = head * n_k_heads / nh;
    const int key_dim = n_k_heads * kd;
    const int bb0 = chunk * C;

    extern __shared__ float sh[];
    const long long head_off = (long long)head * kd * vd;
    const long long slot_stride = (long long)nh * kd * vd;
    float* s_base = (float*)s_ptrs[g];
    float* S_dst  = s_base + (long long)slot_id * slot_stride + head_off;

    const __nv_bfloat16* jq_layer  = j_qkv_slab + (long long)g * j_qkv_layer_stride + (long long)slot_id * GDN_J_CAP * qkv_stride;
    const float*         jbg_layer = j_bg_slab  + (long long)g * j_bg_layer_stride  + (long long)slot_id * GDN_J_CAP * nh * 2LL;
    const __nv_bfloat16* qkv_layer = qkv_slab   + (long long)g * qkv_layer_stride;
    const float*         bg_layer  = bg_slab    + (long long)g * bg_layer_stride;
    const int ckpt_step = (ckpt_packed >= 0) ? ((new_cnt > 0 ? j_old : 0) + (ckpt_packed >> 16)) : -1;
    const int ckpt_slot = (ckpt_packed >= 0) ? (ckpt_packed & 0xFFFF) : 0;

    float s_reg[32];
    gdn_tile_load_reg128(s_reg, S_dst, vd, bb0);

    for (int step = 0; step < total_steps; ++step) {
        const __nv_bfloat16* col;
        float beta, gt;
        if (step < j_old) {
            col = jq_layer + (long long)step * qkv_stride;
            const long long bi = ((long long)step * nh + head) * 2LL;
            beta = jbg_layer[bi];
            gt   = jbg_layer[bi + 1];
        } else {
            const int t = t_start + (step - j_old);
            col = qkv_layer + (long long)t * qkv_stride;
            const long long bi = ((long long)t * nh + head) * 2LL;
            beta = bg_layer[bi];
            gt   = bg_layer[bi + 1];
        }
        gdn_token_state_only_reg128(
            s_reg, bb0, col + key_dim, col + 2 * key_dim + head * vd,
            key_head, beta, gt, sh);
        if (step == ckpt_step) {
            gdn_tile_store_reg128(s_base + (long long)ckpt_slot * slot_stride + head_off, s_reg, vd, bb0);
        }
    }
    gdn_tile_store_reg128(S_dst, s_reg, vd, bb0);
}

// =================================================================================================
// Light-First DFS + 16-lane SIMT Reduce-Scatter GDN Tree Verify (ZERO global `mid_s` DRAM traffic!)
// =================================================================================================
// Eliminates O(M) 60 MiB/tok `mid_s` checkpoint writes on Qwen4/Qwen3.8 branching tree verify
// (2-branch Pivot-Tree `tree2` and arbitrary branching trees up to M <= 32, both T == 0 and T > 0!).
// Uses `nslots` on-chip SMEM checkpoint slots (16 KiB/slot, conflict-free stride `r*128 + tid`):
//   - nslots = 1 (18 KiB SMEM): 0-recomp for ALL 2-branch Pivot-Trees (any M <= 32)
//   - nslots = 2 (34 KiB SMEM): 0-recomp for ALL arbitrary trees M <= 13
//   - nslots = 3 (50 KiB SMEM): 0-recomp for ALL arbitrary trees M <= 29 (+ exact RECOMP for 30..32)
// Calls the exact same `gdn_token_reg128` / `gdn_token_leaf_reg128` / `gdn_token_state_only_reg128`
// primitives -> 0-ULP bit-identical to sequential `delta_step_b` on every node of every tree!
#define GDN_DFS_MAX_M      32u
#define GDN_DFS_ROOT       32u
#define GDN_DFS_MAX_SLOTS  3u
#define GDN_DFS_MAX_OPS    128u
#define GDN_DFS_OP_ROOT    0u
#define GDN_DFS_OP_SAVE    1u
#define GDN_DFS_OP_RESTORE 2u
#define GDN_DFS_OP_STEP    3u
#define GDN_DFS_OP_EMIT    4u
#define GDN_DFS_OP_LEAF    5u
#define GDN_DFS_SLOT_NONE   255u
#define GDN_DFS_SLOT_ROOT   254u
#define GDN_DFS_SLOT_RECOMP 253u

struct GdnDfsMeta {
    float    beta[GDN_DFS_MAX_M];       // 128 B
    float    gt[GDN_DFS_MAX_M];         // 128 B
    int32_t  par[GDN_DFS_MAX_M];        // 128 B
    uint32_t kids[GDN_DFS_MAX_M + 1u];  // 132 B
    uint32_t rem[GDN_DFS_MAX_M + 1u];   // 132 B
    uint32_t n_ops;                     //   4 B
    uint8_t  size[GDN_DFS_MAX_M + 1u];  //  33 B
    uint8_t  node[GDN_DFS_MAX_M + 1u];  //  33 B
    uint8_t  slot[GDN_DFS_MAX_M + 1u];  //  33 B
    uint8_t  dirty[GDN_DFS_MAX_M + 1u]; //  33 B
    uint8_t  path[GDN_DFS_MAX_M + 1u];  //  33 B
    uint8_t  ops[GDN_DFS_MAX_OPS];      // 128 B (total = 945 B, fits in sh[264..512) = 992 B!)
};

__device__ __forceinline__ void gdn_dfs_push_op(GdnDfsMeta* m, uint32_t& n, uint32_t kind, uint32_t x) {
    if (n < GDN_DFS_MAX_OPS) m->ops[n] = (uint8_t)((kind << 5u) | (x & 31u));
    n++;
}

__device__ __forceinline__ uint32_t gdn_dfs_pick(uint32_t rem, const GdnDfsMeta* m) {
    uint32_t best = 0u, best_key = 0xFFFFFFFFu;
    for (uint32_t mask = rem; mask; mask &= mask - 1u) {
        const uint32_t c = (uint32_t)__ffs((int)mask) - 1u;
        const uint32_t key = m->kids[c] ? (uint32_t)m->size[c] : 0u;
        if (key < best_key) { best_key = key; best = c; }
    }
    return best;
}

__device__ __forceinline__ void gdn_dfs_restore_ops(GdnDfsMeta* m, uint32_t& n, uint32_t u, uint8_t slot) {
    if (slot == GDN_DFS_SLOT_ROOT)  { gdn_dfs_push_op(m, n, GDN_DFS_OP_ROOT, 0u); return; }
    if (slot < GDN_DFS_MAX_SLOTS)   { gdn_dfs_push_op(m, n, GDN_DFS_OP_RESTORE, slot); return; }
    uint32_t len = 0u;
    for (int32_t c = (int32_t)u; c >= 0; c = m->par[c]) m->path[len++] = (uint8_t)c;
    gdn_dfs_push_op(m, n, GDN_DFS_OP_ROOT, 0u);
    while (len) gdn_dfs_push_op(m, n, GDN_DFS_OP_STEP, m->path[--len]);
}

__device__ __forceinline__ void gdn_dfs_build_schedule(GdnDfsMeta* m, uint32_t M, uint32_t nslots) {
    for (uint32_t u = 0u; u <= GDN_DFS_ROOT; ++u) { m->kids[u] = 0u; m->size[u] = 1u; }
    for (uint32_t r = 0u; r < M; ++r) {
        const int32_t p = m->par[r];
        m->kids[p < 0 ? GDN_DFS_ROOT : (uint32_t)p] |= (1u << r);
    }
    for (uint32_t r = M; r-- > 0u;) {
        const int32_t p = m->par[r];
        m->size[p < 0 ? GDN_DFS_ROOT : (uint32_t)p] =
            (uint8_t)(m->size[p < 0 ? GDN_DFS_ROOT : (uint32_t)p] + m->size[r]);
    }
    uint32_t n = 0u, sp = 1u;
    const uint32_t cap_slots = (nslots < GDN_DFS_MAX_SLOTS) ? nslots : GDN_DFS_MAX_SLOTS;
    uint32_t free_slots = (cap_slots > 0u) ? ((1u << cap_slots) - 1u) : 0u;
    m->node[0]  = (uint8_t)GDN_DFS_ROOT;
    m->rem[0]   = m->kids[GDN_DFS_ROOT];
    m->slot[0]  = GDN_DFS_SLOT_NONE;
    m->dirty[0] = 0u;
    while (sp) {
        const uint32_t f = sp - 1u, u = m->node[f];
        if (!m->rem[f]) { sp--; continue; }
        const uint32_t c = gdn_dfs_pick(m->rem[f], m);
        m->rem[f] &= ~(1u << c);
        const bool last = (m->rem[f] == 0u);
        const bool leaf = (m->kids[c] == 0u);
        if (m->dirty[f]) {
            gdn_dfs_restore_ops(m, n, u, m->slot[f]);
            m->dirty[f] = 0u;
            if (last && m->slot[f] < GDN_DFS_MAX_SLOTS) {
                free_slots |= (1u << m->slot[f]);
                m->slot[f] = GDN_DFS_SLOT_NONE;
            }
        }
        if (leaf && !last) {
            gdn_dfs_push_op(m, n, GDN_DFS_OP_LEAF, c);
            continue;
        }
        if (!last) {
            if (m->slot[f] == GDN_DFS_SLOT_NONE) {
                if (u == GDN_DFS_ROOT) {
                    m->slot[f] = GDN_DFS_SLOT_ROOT;
                } else if (free_slots) {
                    const uint32_t s = (uint32_t)__ffs((int)free_slots) - 1u;
                    free_slots &= ~(1u << s);
                    m->slot[f] = (uint8_t)s;
                    gdn_dfs_push_op(m, n, GDN_DFS_OP_SAVE, s);
                } else {
                    m->slot[f] = GDN_DFS_SLOT_RECOMP;
                }
            }
            m->dirty[f] = 1u;
        }
        gdn_dfs_push_op(m, n, GDN_DFS_OP_EMIT, c);
        if (!leaf) {
            m->node[sp]  = (uint8_t)c;
            m->rem[sp]   = m->kids[c];
            m->slot[sp]  = GDN_DFS_SLOT_NONE;
            m->dirty[sp] = 0u;
            sp++;
        }
    }
    m->n_ops = (n < GDN_DFS_MAX_OPS) ? n : GDN_DFS_MAX_OPS;
}

// Read-only Light-First DFS GDN tree verify (`M <= 32`, `kd == 128`, `C == 32`).
// `N_nkh` = (N & 0xFFFF) | ((nslots & 0xFF) << 16) | ((n_k_heads & 0xFF) << 24).
// Dynamic SMEM = 2048 + nslots * 16384 B (`nslots` in 1..3).
// grid = (nh * (vd / 32), 1, 1), block = (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void delta_step_tree_dfs_ro(
    __nv_bfloat16* __restrict__ core,
    const __nv_bfloat16* __restrict__ qkv,
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_in,
    int qkv_ba_stride, int kd_vd,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    int N_nkh,
    const unsigned long long* __restrict__ j_desc,
    const int* __restrict__ parent)
{
    constexpr int C = GDN_C;
    const int kd = 128;
    const int vd = (unsigned)kd_vd >> 16;
    const int qkv_stride = (unsigned)qkv_ba_stride >> 15;
    const int ba_stride  = qkv_ba_stride & 0x7FFF;
    const uint32_t N         = (uint32_t)(N_nkh & 0xFFFF);
    const uint32_t nslots    = (uint32_t)((N_nkh >> 16) & 0xFF);
    const int      n_k_heads = (N_nkh >> 24) & 0xFF;
    if (N == 0u || N > GDN_DFS_MAX_M) return;

    const int nchunk   = vd / C;
    const int chunk    = (int)blockIdx.x % nchunk;
    const int head     = (int)blockIdx.x / nchunk;
    const int nh       = (int)(gridDim.x / nchunk);
    const int key_head = head * n_k_heads / nh;
    const int key_dim  = n_k_heads * kd;
    const int bb0      = chunk * C;
    const int tid      = (int)threadIdx.x;

    float* bg_out              = j_desc ? reinterpret_cast<float*>(j_desc[0]) : nullptr;
    const __nv_bfloat16* j_qkv = j_desc ? reinterpret_cast<const __nv_bfloat16*>(j_desc[1]) : nullptr;
    const float* j_bg          = j_desc ? reinterpret_cast<const float*>(j_desc[2]) : nullptr;
    const int* j_lens          = j_desc ? reinterpret_cast<const int*>(j_desc[3]) : nullptr;

    extern __shared__ float sh[];
    float* sh_tok    = sh;                                      // [264] = 1,056 B
    GdnDfsMeta* meta = reinterpret_cast<GdnDfsMeta*>(sh + 264); // 945 B (< 992 B)
    float* s_slots   = sh + 512;                                // offset 2,048 B: [nslots][4096]

    // 1. Pre-compute (beta, gt) for all M tree nodes in parallel + stash into `bg_out`
    if ((uint32_t)tid < N) {
        const float beta = 1.0f / (1.0f + __expf(-b2f(b_in[(long long)tid * ba_stride + head])));
        float sp = b2f(a_in[(long long)tid * ba_stride + head]) + dt_bias[head];
        sp = (sp > 20.0f) ? sp : __logf(1.0f + __expf(sp));
        const float gt = __expf(-__expf(a_log[head]) * sp);
        meta->beta[tid] = beta;
        meta->gt[tid]   = gt;
        meta->par[tid]  = parent ? (int32_t)(short)((unsigned)parent[tid] & 0xFFFFu) : (tid - 1);
        if (chunk == 0 && bg_out) {
            const long long bg_i = ((long long)tid * nh + head) * 2LL;
            bg_out[bg_i]     = beta;
            bg_out[bg_i + 1] = gt;
        }
    }
    __syncthreads();
    if (tid == 0) {
        gdn_dfs_build_schedule(meta, N, nslots);
    }
    __syncthreads();

    const int slot_0 = parent ? (int)((unsigned)parent[0] >> 16) : 0;
    const long long head_off    = (long long)head * kd * vd;
    const long long slot_stride = (long long)nh * kd * vd;
    const float* S_root = state + (long long)slot_0 * slot_stride + head_off;

    float s_reg[32];
    auto load_root_with_journal = [&]() {
        gdn_tile_load_reg128(s_reg, S_root, vd, bb0);
        if (j_lens && slot_0 >= 0 && slot_0 < GDN_J_MAX_SLOTS) {
            const int jl = j_lens[slot_0];
            for (int jj = 0; jj < jl; ++jj) {
                const long long j_pos = (long long)slot_0 * GDN_J_CAP + jj;
                const __nv_bfloat16* jcol = j_qkv + j_pos * qkv_stride;
                const long long jbg_i = (j_pos * nh + head) * 2LL;
                gdn_token_state_only_reg128(
                    s_reg, bb0, jcol + key_dim, jcol + 2 * key_dim + head * vd,
                    key_head, j_bg[jbg_i], j_bg[jbg_i + 1], sh_tok);
            }
        }
    };
    load_root_with_journal();

    const uint32_t n_ops = meta->n_ops;
    for (uint32_t op_i = 0u; op_i < n_ops; ++op_i) {
        const uint32_t code = (uint32_t)meta->ops[op_i];
        const uint32_t kind = code >> 5u;
        const uint32_t x    = code & 31u;
        if (kind == GDN_DFS_OP_ROOT) {
            load_root_with_journal();
        } else if (kind == GDN_DFS_OP_SAVE) {
            // Bank-conflict-free & barrier-free: thread `tid` owns column `tid` exclusively!
            float* sp = s_slots + (size_t)x * 4096u + (size_t)tid;
            #pragma unroll
            for (int r = 0; r < 32; ++r) sp[r * 128] = s_reg[r];
        } else if (kind == GDN_DFS_OP_RESTORE) {
            const float* sp = s_slots + (size_t)x * 4096u + (size_t)tid;
            #pragma unroll
            for (int r = 0; r < 32; ++r) s_reg[r] = sp[r * 128];
        } else {
            const __nv_bfloat16* col = qkv + (long long)x * qkv_stride;
            const float beta = meta->beta[x];
            const float gt   = meta->gt[x];
            if (kind == GDN_DFS_OP_STEP) {
                gdn_token_state_only_reg128(
                    s_reg, bb0, col + key_dim, col + 2 * key_dim + head * vd,
                    key_head, beta, gt, sh_tok);
            } else if (kind == GDN_DFS_OP_LEAF) {
                gdn_token_leaf_reg128(
                    s_reg, bb0, col, col + key_dim, col + 2 * key_dim + head * vd,
                    core + (long long)x * (nh * vd) + (long long)head * vd,
                    key_head, beta, gt, sh_tok);
            } else {
                gdn_token_reg128(
                    s_reg, bb0, col, col + key_dim, col + 2 * key_dim + head * vd,
                    core + (long long)x * (nh * vd) + (long long)head * vd,
                    key_head, beta, gt, sh_tok);
            }
        }
    }
}

// Path-indexed deferred GDN journal append for branching trees:
// Copies non-contiguous accepted columns `path_cols[0..count-1]` from `(qkv_slab, bg_slab)`
// into `(j_qkv_slab, j_bg_slab)` at `[slot_id, j_old .. j_old + count)` across all GDN layers.
// grid = (count, n_gdn, 1), block = (256, 1, 1). Zero S reads/writes!
extern "C" __global__ __launch_bounds__(256) void gdn_journal_append_path_b(
    __nv_bfloat16* __restrict__ j_qkv_slab,
    float* __restrict__ j_bg_slab,
    const __nv_bfloat16* __restrict__ qkv_slab,
    const float* __restrict__ bg_slab,
    const int* __restrict__ path_cols,
    int slot_jold_packed, int count_nh_packed,
    int qkv_stride, int qkv_layer_stride, int bg_layer_stride,
    int j_qkv_layer_stride, int j_bg_layer_stride)
{
    const int k   = (int)blockIdx.x;
    const int g   = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;

    const int slot_id = slot_jold_packed & 0xFFFF;
    const int j_old   = (int)((unsigned)slot_jold_packed >> 16);
    const int count   = count_nh_packed & 0xFFFF;
    const int nh      = (int)((unsigned)count_nh_packed >> 16);
    if (k >= count) return;

    const int col = path_cols[k];
    const __nv_bfloat16* src_qkv = qkv_slab + (long long)g * qkv_layer_stride + (long long)col * qkv_stride;
    __nv_bfloat16* dst_qkv = j_qkv_slab + (long long)g * j_qkv_layer_stride
        + ((long long)slot_id * GDN_J_CAP + j_old + k) * qkv_stride;
    if ((qkv_stride & 7) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src_qkv);
        uint4* d4 = reinterpret_cast<uint4*>(dst_qkv);
        const int n4 = qkv_stride >> 3;
        for (int i = tid; i < n4; i += 256) d4[i] = s4[i];
    } else {
        for (int i = tid; i < qkv_stride; i += 256) dst_qkv[i] = src_qkv[i];
    }

    const int bg_row = nh * 2;
    const float* src_bg = bg_slab + (long long)g * bg_layer_stride + (long long)col * bg_row;
    float* dst_bg = j_bg_slab + (long long)g * j_bg_layer_stride
        + ((long long)slot_id * GDN_J_CAP + j_old + k) * bg_row;
    for (int i = tid; i < bg_row; i += 256) dst_bg[i] = src_bg[i];
}

extern "C" __global__ void delta_step_prefill_c16(__nv_bfloat16* core, const __nv_bfloat16* qkv,
    float* state, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int qkv_ba_stride, int kd_vd, const float* a_log, const float* dt_bias, int N_nkh, float* mid_s,
    const int* parent) {
    delta_step_prefill_impl<16, false>(core, qkv, state, b_in, a_in, qkv_ba_stride, kd_vd, a_log, dt_bias, N_nkh, mid_s, parent);
}

extern "C" __global__ void delta_step_prefill_c8(__nv_bfloat16* core, const __nv_bfloat16* qkv,
    float* state, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int qkv_ba_stride, int kd_vd, const float* a_log, const float* dt_bias, int N_nkh, float* mid_s,
    const int* parent) {
    delta_step_prefill_impl<8, false>(core, qkv, state, b_in, a_in, qkv_ba_stride, kd_vd, a_log, dt_bias, N_nkh, mid_s, parent);
}

// ===========================================================================
// B-Tier #18: Flash-GDN2 (arXiv:2612.14177) Pure-SIMT LDG.256/STG.256 + TILED_T=16
// Mid-T (17..255) GDN Prefill Kernel (`delta_step_prefill_simt16_b`)
// ===========================================================================
// Replaces per-token 2-barrier `delta_step_prefill` for mid-length prefill / suffix /
// Copy-Span chunks (`17 <= N <= 255`, `kd == 128`, `vd % 32 == 0`, `mid_s == nullptr`):
//   1. Native Blackwell `LDG.256`/`STG.256` (`ld/st.global.v8.f32`, 32-byte aligned) loads
//      and stores all 4 K-rows x 8 V-cols (`s_reg[4][8]`) in 4 instructions (0 .local spills).
//   2. `TILED_T = 16` outer loop cooperatively stages 16 tokens of `(Q, K, V, beta, gt)` with
//      4-warp `uint2` coalesced loads + warp-only L2 norm -> 16x fewer `__syncthreads()`.
//   3. Inner pure-SIMT loop runs 16 tokens back-to-back from SMEM with zero global loads,
//      zero CTA barriers, and coalesced `uint4` (`STG.128`) bf16 output stores.
//   Grid: (nh * (vd / 32), 1, 1), Block: (128, 1, 1), Static SMEM: 18,560 B (5 CTAs/SM).
__device__ __forceinline__ void gdn_ldg256_f32(float (&dst)[8], const float* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
        : "l"(ptr)
    );
#else
    const float4 a = *reinterpret_cast<const float4*>(ptr);
    const float4 b = *reinterpret_cast<const float4*>(ptr + 4);
    dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
#endif
}

__device__ __forceinline__ void gdn_stg256_f32(float* __restrict__ ptr, const float (&src)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(ptr),
           "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),
           "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7])
        : "memory"
    );
#else
    *reinterpret_cast<float4*>(ptr)     = make_float4(src[0], src[1], src[2], src[3]);
    *reinterpret_cast<float4*>(ptr + 4) = make_float4(src[4], src[5], src[6], src[7]);
#endif
}

extern "C" __global__ void __launch_bounds__(128, 4) delta_step_prefill_simt16_b(
    __nv_bfloat16* __restrict__ core,
    const __nv_bfloat16* __restrict__ qkv,
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_in,
    int qkv_ba_stride,
    int kd_vd,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    int N_nkh
) {
    constexpr int TILED_T = 16;
    constexpr int KD = 128;
    const int vd = kd_vd >> 16;
    const int qkv_stride = (unsigned)qkv_ba_stride >> 15;
    const int ba_stride  = qkv_ba_stride & 0x7FFF;
    const int N          = N_nkh & 0xFFFFFF;
    const int n_k_heads  = (N_nkh >> 24) & 0xFF;
    const int nchunk     = vd >> 5;
    const int chunk      = blockIdx.x % nchunk;
    const int head       = blockIdx.x / nchunk;
    const int nh         = (int)(gridDim.x / nchunk);
    const int key_head   = head * n_k_heads / nh;
    const int key_dim    = n_k_heads * KD;
    const int bb0        = chunk * 32;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sw   = tid >> 4; // 8 subwarps x 4 V-columns = 32 V-columns
    const int l16  = tid & 15; // 16 lanes/subwarp x 8 K-rows = 128 K-dims

    // 16,384 B dual-purpose buffer: [128][32] LDG.256/STG.256 state staging at entry/exit,
    // aliased as Q_sh[16][128] + K_sh[16][128] during the TILED_T=16 scan!
    __shared__ __align__(32) float stage_qk[4096];
    __shared__ __align__(16) float V_sh[TILED_T][32];
    __shared__ float beta_sh[TILED_T];
    __shared__ float gt_sh[TILED_T];
    float (*Q_sh)[KD] = reinterpret_cast<float (*)[KD]>(stage_qk);
    float (*K_sh)[KD] = reinterpret_cast<float (*)[KD]>(stage_qk + TILED_T * KD);

    const float neg_a = -__expf(__ldg(a_log + head));
    const float dtb   = __ldg(dt_bias + head);
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    float* S_head = state + (long long)head * KD * vd + bb0;
    const long long row32_step = (long long)32 * vd;

    // ---- Entry: 4 native Blackwell LDG.256 (ld.global.v8.f32) -> SMEM -> s_reg[8][4] ----
    float s_reg[8][4];
    {
        const float* S_base = S_head + (long long)lane * vd + warp * 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float tmp8[8];
            gdn_ldg256_f32(tmp8, S_base + (long long)r * row32_step);
            float* dst = stage_qk + (lane + r * 32) * 32 + warp * 8;
            *reinterpret_cast<float4*>(dst + 0) = make_float4(tmp8[0], tmp8[1], tmp8[2], tmp8[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(tmp8[4], tmp8[5], tmp8[6], tmp8[7]);
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 v4 = *reinterpret_cast<const float4*>(stage_qk + (l16 + r * 16) * 32 + sw * 4);
            s_reg[r][0] = v4.x; s_reg[r][1] = v4.y; s_reg[r][2] = v4.z; s_reg[r][3] = v4.w;
        }
        __syncthreads();
    }

    for (int t0 = 0; t0 < N; t0 += TILED_T) {
        const int m = min(TILED_T, N - t0);

        // ---- Phase 0: 4-warp coalesced stage of m <= 16 tokens (zero barriers inside norm!) ----
        for (int tt = warp; tt < m; tt += 4) {
            const int g_t = t0 + tt;
            const __nv_bfloat16* col = qkv + (long long)g_t * qkv_stride;
            const uint2 q_u2 = *reinterpret_cast<const uint2*>(col + key_head * KD + lane * 4);
            const uint2 k_u2 = *reinterpret_cast<const uint2*>(col + key_dim + key_head * KD + lane * 4);
            const float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_u2.x));
            const float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_u2.y));
            const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_u2.x));
            const float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_u2.y));

            float sq = qa.x * qa.x + qa.y * qa.y + qb.x * qb.x + qb.y * qb.y;
            float sk = ka.x * ka.x + ka.y * ka.y + kb.x * kb.x + kb.y * kb.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
                sk += __shfl_xor_sync(0xFFFFFFFFu, sk, off);
            }
            const float qn = rsqrtf(sq + 1e-6f) * INV_SQRT128;
            const float kn = rsqrtf(sk + 1e-6f);
            *reinterpret_cast<float4*>(&Q_sh[tt][lane * 4]) =
                make_float4(qa.x * qn, qa.y * qn, qb.x * qn, qb.y * qn);
            *reinterpret_cast<float4*>(&K_sh[tt][lane * 4]) =
                make_float4(ka.x * kn, ka.y * kn, kb.x * kn, kb.y * kn);
            V_sh[tt][lane] = b2f(col[2 * key_dim + head * vd + bb0 + lane]);
            if (lane == 0) {
                beta_sh[tt] = 1.0f / (1.0f + __expf(-b2f(b_in[(long long)g_t * ba_stride + head])));
                float sp = b2f(a_in[(long long)g_t * ba_stride + head]) + dtb;
                sp = (sp > 20.0f) ? sp : __logf(1.0f + __expf(sp));
                gt_sh[tt] = __expf(neg_a * sp);
            }
        }
        __syncthreads();

        // ---- Phase 1: Pure-SIMT 16-lane subwarp scan (0 global loads/stores, 0 barriers, 32 SHFL/tok!) ----
        for (int tt = 0; tt < m; ++tt) {
            const float gt   = gt_sh[tt];
            const float beta = beta_sh[tt];
            const float* kt  = K_sh[tt];
            const float* qt  = Q_sh[tt];

            float kk[8];
            float km0 = 0.0f, km1 = 0.0f, km2 = 0.0f, km3 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float kvr = kt[l16 + r * 16];
                kk[r] = kvr;
                const float s0 = s_reg[r][0] * gt; s_reg[r][0] = s0;
                const float s1 = s_reg[r][1] * gt; s_reg[r][1] = s1;
                const float s2 = s_reg[r][2] * gt; s_reg[r][2] = s2;
                const float s3 = s_reg[r][3] * gt; s_reg[r][3] = s3;
                km0 = __fmaf_rn(s0, kvr, km0);
                km1 = __fmaf_rn(s1, kvr, km1);
                km2 = __fmaf_rn(s2, kvr, km2);
                km3 = __fmaf_rn(s3, kvr, km3);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                km0 += __shfl_xor_sync(0xFFFFFFFFu, km0, off);
                km1 += __shfl_xor_sync(0xFFFFFFFFu, km1, off);
                km2 += __shfl_xor_sync(0xFFFFFFFFu, km2, off);
                km3 += __shfl_xor_sync(0xFFFFFFFFu, km3, off);
            }

            const float4 v4 = *reinterpret_cast<const float4*>(&V_sh[tt][sw * 4]);
            const float d0 = (v4.x - km0) * beta;
            const float d1 = (v4.y - km1) * beta;
            const float d2 = (v4.z - km2) * beta;
            const float d3 = (v4.w - km3) * beta;

            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float kvr = kk[r];
                const float qvr = qt[l16 + r * 16];
                const float s0 = __fmaf_rn(kvr, d0, s_reg[r][0]); s_reg[r][0] = s0;
                const float s1 = __fmaf_rn(kvr, d1, s_reg[r][1]); s_reg[r][1] = s1;
                const float s2 = __fmaf_rn(kvr, d2, s_reg[r][2]); s_reg[r][2] = s2;
                const float s3 = __fmaf_rn(kvr, d3, s_reg[r][3]); s_reg[r][3] = s3;
                o0 = __fmaf_rn(s0, qvr, o0);
                o1 = __fmaf_rn(s1, qvr, o1);
                o2 = __fmaf_rn(s2, qvr, o2);
                o3 = __fmaf_rn(s3, qvr, o3);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                o0 += __shfl_xor_sync(0xFFFFFFFFu, o0, off);
                o1 += __shfl_xor_sync(0xFFFFFFFFu, o1, off);
                o2 += __shfl_xor_sync(0xFFFFFFFFu, o2, off);
                o3 += __shfl_xor_sync(0xFFFFFFFFu, o3, off);
            }
            // Write directly into V_sh[tt] (now dead for tt!) -> flushed coalesced once per 16 tokens.
            if (l16 == 0) {
                *reinterpret_cast<float4*>(&V_sh[tt][sw * 4]) = make_float4(o0, o1, o2, o3);
            }
        }
        __syncthreads();

        // ---- Phase 2: Coalesced 4-warp burst store of all m x 32 bf16 outputs ----
        for (int tt = warp; tt < m; tt += 4) {
            core[(long long)(t0 + tt) * (nh * vd) + (long long)head * vd + bb0 + lane] = f2b(V_sh[tt][lane]);
        }
        __syncthreads();
    }

    // ---- Exit: s_reg[8][4] -> SMEM -> 4 native Blackwell STG.256 (st.global.v8.f32) ----
    {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            *reinterpret_cast<float4*>(stage_qk + (l16 + r * 16) * 32 + sw * 4) =
                make_float4(s_reg[r][0], s_reg[r][1], s_reg[r][2], s_reg[r][3]);
        }
        __syncthreads();
        float* S_base = S_head + (long long)lane * vd + warp * 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float* src = stage_qk + (lane + r * 32) * 32 + warp * 8;
            const float4 a = *reinterpret_cast<const float4*>(src + 0);
            const float4 b = *reinterpret_cast<const float4*>(src + 4);
            float tmp8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            gdn_stg256_f32(S_base + (long long)r * row32_step, tmp8);
        }
    }
}

// ===========================================================================
// Milestone 3 (Item #6): 8-bit Bilateral Ruiz & Error-Feedback GDN State
// (`--gdn-state ruiz|q8ef`, layers > 0; layer 0 always stays FP32).
//
// SMEM `S_sh[kd][GDN_C+1]` stays pure FP32 throughout `gdn_token_c<GDN_C>`
// (AGENTS.md §2.8). Quantization / dequantization happens strictly at the
// global DRAM load/store boundary per independent `[kd, GDN_C=32]` tile:
//   - ruiz (`WITH_EF=false`): [int8 q[kd*32] | float r_sc[kd] | float c_sc[32]]
//       = 4,736 B/tile at kd=128 (3.46x smaller than 16,384 B FP32, 128B aligned).
//   - q8ef (`WITH_EF=true`):  [int8 q[kd*32] | int8 ef[kd*32] | float r_sc[kd] | float c_sc[32]]
//       = 8,832 B/tile at kd=128 (1.86x smaller than FP32, ~15-bit effective mantissa).
// Zero extra dynamic SMEM (reuses `Srow[kd]` and `kv_mem[32]` outside `gdn_token_c`),
// zero cross-CTA sync, and 0.0000000 binv at every speculative depth `0..15`!
// ===========================================================================
__device__ __forceinline__ long long gdn_q8_tile_bytes(int kd, bool with_ef) {
    return (long long)kd * (with_ef ? 64LL : 32LL) + (long long)kd * 4LL + 32LL * 4LL;
}

template <bool WITH_EF>
__device__ __forceinline__ void gdn_tile_load_q8(
    float* S_sh, const unsigned char* tile, int kd, float* r_sh, float* c_sh)
{
    constexpr int SP = GDN_C + 1;
    const int a = threadIdx.x;
    const unsigned char* q_src = tile;
    const unsigned char* ef_src = tile + (long long)kd * GDN_C;
    const float* r_src = reinterpret_cast<const float*>(tile + (long long)kd * (WITH_EF ? 64LL : 32LL));
    const float* c_src = r_src + kd;

    if (a < kd) r_sh[a] = r_src[a];
    if (a < GDN_C) c_sh[a] = c_src[a];
    __syncthreads();

    if (a < kd) {
        const float ra = r_sh[a];
        const int* q_row = reinterpret_cast<const int*>(q_src + (long long)a * GDN_C);
        const int* ef_row = WITH_EF ? reinterpret_cast<const int*>(ef_src + (long long)a * GDN_C) : nullptr;
        #pragma unroll
        for (int cg = 0; cg < GDN_C / 4; cg++) {
            const int q4 = q_row[cg];
            const int ef4 = WITH_EF ? ef_row[cg] : 0;
            const int c0 = cg * 4;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const float qf = (float)(signed char)((q4 >> (k * 8)) & 0xFF);
                const float ef = WITH_EF ? ((float)(signed char)((ef4 >> (k * 8)) & 0xFF) * (1.0f / 254.0f)) : 0.0f;
                S_sh[a * SP + c0 + k] = (qf + ef) * (ra * c_sh[c0 + k]);
            }
        }
    }
    __syncthreads();
}

template <bool WITH_EF>
__device__ __forceinline__ void gdn_tile_store_q8(
    unsigned char* tile, float* S_sh, int kd, float* r_sh, float* c_sh, bool reload_sh)
{
    constexpr int SP = GDN_C + 1;
    const int a = threadIdx.x;
    __syncthreads();

    // 2-pass Bilateral Ruiz equilibration (row + column scaling) entirely in SMEM.
    if (a < kd) {
        float rm = 0.0f;
        #pragma unroll
        for (int c = 0; c < GDN_C; c++) rm = fmaxf(rm, fabsf(S_sh[a * SP + c]));
        r_sh[a] = (rm > 1e-30f) ? sqrtf(rm) : 1.0f;
    }
    __syncthreads();

    if (a < GDN_C) {
        float cm = 0.0f;
        for (int aa = 0; aa < kd; aa++) cm = fmaxf(cm, fabsf(S_sh[aa * SP + a]) / r_sh[aa]);
        c_sh[a] = (cm > 1e-30f) ? sqrtf(cm) : 1.0f;
    }
    __syncthreads();

    if (a < kd) {
        const float ra = r_sh[a];
        float rm2 = 0.0f;
        #pragma unroll
        for (int c = 0; c < GDN_C; c++) rm2 = fmaxf(rm2, fabsf(S_sh[a * SP + c]) / (ra * c_sh[c]));
        if (rm2 > 1e-30f) r_sh[a] = ra * rm2;
    }
    __syncthreads();

    if (a < GDN_C) {
        const float ca = c_sh[a];
        float cm2 = 0.0f;
        for (int aa = 0; aa < kd; aa++) cm2 = fmaxf(cm2, fabsf(S_sh[aa * SP + a]) / (r_sh[aa] * ca));
        c_sh[a] = (cm2 > 1e-30f) ? (ca * cm2 * (1.0f / 127.0f)) : 0.0f;
    }
    __syncthreads();

    unsigned char* q_dst = tile;
    unsigned char* ef_dst = tile + (long long)kd * GDN_C;
    float* r_dst = reinterpret_cast<float*>(tile + (long long)kd * (WITH_EF ? 64LL : 32LL));
    float* c_dst = r_dst + kd;

    if (a < kd) r_dst[a] = r_sh[a];
    if (a < GDN_C) c_dst[a] = c_sh[a];

    if (a < kd) {
        const float ra = r_sh[a];
        int* q_row = reinterpret_cast<int*>(q_dst + (long long)a * GDN_C);
        int* ef_row = WITH_EF ? reinterpret_cast<int*>(ef_dst + (long long)a * GDN_C) : nullptr;
        #pragma unroll
        for (int cg = 0; cg < GDN_C / 4; cg++) {
            const int c0 = cg * 4;
            unsigned q4 = 0u;
            unsigned ef4 = 0u;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const float sc = ra * c_sh[c0 + k];
                const float x = S_sh[a * SP + c0 + k];
                float qf = 0.0f;
                float eff = 0.0f;
                if (sc > 0.0f) {
                    qf = rintf(fmaxf(-127.0f, fminf(127.0f, x / sc)));
                    if (WITH_EF) {
                        const float err = x - qf * sc;
                        eff = rintf(fmaxf(-127.0f, fminf(127.0f, err * (254.0f / sc))));
                    }
                }
                const int qi = (int)qf;
                q4 |= ((unsigned)(qi & 0xFF) << (k * 8));
                if (WITH_EF) {
                    const int efi = (int)eff;
                    ef4 |= ((unsigned)(efi & 0xFF) << (k * 8));
                }
                if (reload_sh) {
                    S_sh[a * SP + c0 + k] = (qf + (WITH_EF ? (eff * (1.0f / 254.0f)) : 0.0f)) * sc;
                }
            }
            q_row[cg] = (int)q4;
            if (WITH_EF) ef_row[cg] = (int)ef4;
        }
    }
}

template <bool WITH_EF>
__device__ __forceinline__ void delta_step_b_q8_impl(
    __nv_bfloat16* core, const __nv_bfloat16* qkv, unsigned char* state,
    const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int nh_packed, int kd_vd, const float* a_log, const float* dt_bias,
    const int* slot_ids, unsigned long long* visits, int qkv_ba_stride)
{
    const int nh = nh_packed & 0xFFFF;
    const int n_k_heads = (nh_packed >> 16) & 0xFFFF;
    const int kd = kd_vd & 0xFFFF;
    const int vd = (unsigned)kd_vd >> 16;
    const int qkv_stride = (unsigned)qkv_ba_stride >> 15;
    const int ba_stride = qkv_ba_stride & 0x7FFF;
    const int nchunk = vd / GDN_C;
    int blk = blockIdx.x;
    const int chunk = blk % nchunk;  blk /= nchunk;
    const int head  = blk % nh;      blk /= nh;
    const int b     = blk;
    if (visits && threadIdx.x == 0) atomicAdd(&visits[head], 1ull);
    const int key_head = head * n_k_heads / nh;
    const int key_dim = n_k_heads * kd;
    const int bb0 = chunk * GDN_C;

    extern __shared__ float sh[];
    float* S_sh   = sh;
    float* Srow   = S_sh + kd * GDN_SP;
    float* kv_mem = Srow + kd;
    float* vbuf   = kv_mem + GDN_C;
    float* delta  = vbuf + GDN_C;
    float* qrow   = delta + GDN_C;
    float* krow   = qrow + kd;

    const __nv_bfloat16* col = qkv + (long long)b * qkv_stride;
    const long long tbytes = gdn_q8_tile_bytes(kd, WITH_EF);
    unsigned char* tile = state + (((long long)slot_ids[b] * nh + head) * nchunk + chunk) * tbytes;

    float beta = 1.0f / (1.0f + __expf(-b2f(b_in[(long long)b * ba_stride + head])));
    float sp = b2f(a_in[(long long)b * ba_stride + head]) + dt_bias[head];
    sp = (sp > 20.0f) ? sp : __logf(1.0f + __expf(sp));
    float gt = __expf(-__expf(a_log[head]) * sp);

    gdn_tile_load_q8<WITH_EF>(S_sh, tile, kd, Srow, kv_mem);
    gdn_token(S_sh, kd, bb0, col, col + key_dim, col + 2 * key_dim + head * vd,
              core + (long long)b * (nh * vd) + (long long)head * vd,
              key_head, beta, gt, Srow, kv_mem, vbuf, delta, qrow, krow);
    gdn_tile_store_q8<WITH_EF>(tile, S_sh, kd, Srow, kv_mem, false);
}

extern "C" __global__ void delta_step_b_ruiz(
    __nv_bfloat16* core, const __nv_bfloat16* qkv, unsigned char* state,
    const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int nh_packed, int kd_vd, const float* a_log, const float* dt_bias,
    const int* slot_ids, unsigned long long* visits, int qkv_ba_stride) {
    delta_step_b_q8_impl<false>(core, qkv, state, b_in, a_in, nh_packed, kd_vd, a_log, dt_bias, slot_ids, visits, qkv_ba_stride);
}

extern "C" __global__ void delta_step_b_q8ef(
    __nv_bfloat16* core, const __nv_bfloat16* qkv, unsigned char* state,
    const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int nh_packed, int kd_vd, const float* a_log, const float* dt_bias,
    const int* slot_ids, unsigned long long* visits, int qkv_ba_stride) {
    delta_step_b_q8_impl<true>(core, qkv, state, b_in, a_in, nh_packed, kd_vd, a_log, dt_bias, slot_ids, visits, qkv_ba_stride);
}

template <bool WITH_EF>
__device__ __forceinline__ void delta_step_prefill_q8_impl(
    __nv_bfloat16* core, const __nv_bfloat16* qkv, unsigned char* state,
    const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int qkv_ba_stride, int kd_vd, const float* a_log, const float* dt_bias,
    int N_nkh, unsigned char* mid_s, const int* parent)
{
    const int kd = kd_vd & 0xFFFF;
    const int vd = kd_vd >> 16;
    const int qkv_stride = (unsigned)qkv_ba_stride >> 15;
    const int ba_stride = qkv_ba_stride & 0x7FFF;
    const int N = N_nkh & 0xFFFFFF;
    const int n_k_heads = (N_nkh >> 24) & 0xFF;
    const int nchunk = vd / GDN_C;
    const int chunk = blockIdx.x % nchunk;
    const int head  = blockIdx.x / nchunk;
    const int nh = (int)(gridDim.x / nchunk);
    const int key_head = head * n_k_heads / nh;
    const int key_dim = n_k_heads * kd;
    const int bb0 = chunk * GDN_C;

    extern __shared__ float sh[];
    float* S_sh   = sh;
    float* Srow   = S_sh + kd * GDN_SP;
    float* kv_mem = Srow + kd;
    float* vbuf   = kv_mem + GDN_C;
    float* delta  = vbuf + GDN_C;
    float* qrow   = delta + GDN_C;
    float* krow   = qrow + kd;

    const long long tbytes = gdn_q8_tile_bytes(kd, WITH_EF);
    const long long tile_off = ((long long)head * nchunk + chunk) * tbytes;
    const long long slot_stride = (long long)nh * nchunk * tbytes;

    int t_start, t_end;
    if ((int)gridDim.y == N && N > 1 && parent != nullptr) {
        // Ragged-forest CUDA-graph-safe lane parallelism: one block-y per column; non-root
        // columns exit immediately while every lane root scans ONLY its own `[t_start, t_end)`.
        const int t0 = (int)blockIdx.y;
        const int p0 = (int)(short)((unsigned)parent[t0] & 0xFFFFu);
        if (p0 != -1) return;
        t_start = t0;
        t_end = t0 + 1;
        while (t_end < N && (int)(short)((unsigned)parent[t_end] & 0xFFFFu) != -1) t_end++;
    } else {
        const int lane_len = N / (int)gridDim.y;
        t_start = (int)blockIdx.y * lane_len;
        t_end   = t_start + lane_len;
    }

    for (int t = t_start; t < t_end; t++) {
        const int slot_t = parent ? (int)((unsigned)parent[t] >> 16) : 0;
        const int p_t    = parent ? (int)(short)((unsigned)parent[t] & 0xFFFF) : (t - 1);
        if (p_t == -1) {
            if (t != t_start) __syncthreads();
            gdn_tile_load_q8<WITH_EF>(S_sh, state + (long long)slot_t * slot_stride + tile_off, kd, Srow, kv_mem);
        } else if (p_t != t - 1) {
            __syncthreads();
            gdn_tile_load_q8<WITH_EF>(S_sh, mid_s + (long long)p_t * slot_stride + tile_off, kd, Srow, kv_mem);
        }
        const __nv_bfloat16* col = qkv + (long long)t * qkv_stride;
        float beta = 1.0f / (1.0f + __expf(-b2f(b_in[(long long)t * ba_stride + head])));
        float sp = b2f(a_in[(long long)t * ba_stride + head]) + dt_bias[head];
        sp = (sp > 20.0f) ? sp : __logf(1.0f + __expf(sp));
        float gt = __expf(-__expf(a_log[head]) * sp);

        gdn_token(S_sh, kd, bb0, col, col + key_dim, col + 2 * key_dim + head * vd,
                  core + (long long)t * (nh * vd) + (long long)head * vd,
                  key_head, beta, gt, Srow, kv_mem, vbuf, delta, qrow, krow);

        bool last_of_lane = (t == t_end - 1);
        if (!last_of_lane && parent) {
            const int next_p = (int)(short)((unsigned)parent[t + 1] & 0xFFFF);
            last_of_lane = (next_p == -1);
        }
        if (!last_of_lane && mid_s) {
            unsigned char* mid_tile = mid_s + (long long)t * slot_stride + tile_off;
            gdn_tile_store_q8<WITH_EF>(mid_tile, S_sh, kd, Srow, kv_mem, true);
            __syncthreads();
        }
        if (last_of_lane) {
            gdn_tile_store_q8<WITH_EF>(state + (long long)slot_t * slot_stride + tile_off, S_sh, kd, Srow, kv_mem, false);
        }
    }
}

extern "C" __global__ void delta_step_prefill_ruiz(
    __nv_bfloat16* core, const __nv_bfloat16* qkv, unsigned char* state,
    const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int qkv_ba_stride, int kd_vd, const float* a_log, const float* dt_bias,
    int N_nkh, unsigned char* mid_s, const int* parent) {
    delta_step_prefill_q8_impl<false>(core, qkv, state, b_in, a_in, qkv_ba_stride, kd_vd, a_log, dt_bias, N_nkh, mid_s, parent);
}

extern "C" __global__ void delta_step_prefill_q8ef(
    __nv_bfloat16* core, const __nv_bfloat16* qkv, unsigned char* state,
    const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    int qkv_ba_stride, int kd_vd, const float* a_log, const float* dt_bias,
    int N_nkh, unsigned char* mid_s, const int* parent) {
    delta_step_prefill_q8_impl<true>(core, qkv, state, b_in, a_in, qkv_ba_stride, kd_vd, a_log, dt_bias, N_nkh, mid_s, parent);
}

// Bridge kernels for chunked tensor-core GDN prefill (`n >= 256`): unpack one slot's packed
// Ruiz/Q8EF GDN state into a temporary FP32 `[nh, kd, vd]` buffer on entry, and pack back on exit.
// Grid: (nh * (vd / 32), 1, 1), Block: (kd, 1, 1), smem = (kd * 33 + kd + 32) * 4.
extern "C" __global__ void gdn_q8_unpack_slot_b(
    float* dst_fp32, const unsigned char* src_q8, int nh, int kd, int vd, int mode)
{
    const int nchunk = vd / GDN_C;
    const int blk = blockIdx.x;
    if (blk >= nh * nchunk) return;
    const int chunk = blk % nchunk;
    const int head = blk / nchunk;
    const int bb0 = chunk * GDN_C;
    const bool with_ef = (mode == 2);
    const long long tbytes = gdn_q8_tile_bytes(kd, with_ef);
    const unsigned char* tile = src_q8 + ((long long)head * nchunk + chunk) * tbytes;

    extern __shared__ float sh[];
    float* S_sh = sh;
    float* r_sh = S_sh + kd * GDN_SP;
    float* c_sh = r_sh + kd;

    if (with_ef) gdn_tile_load_q8<true>(S_sh, tile, kd, r_sh, c_sh);
    else         gdn_tile_load_q8<false>(S_sh, tile, kd, r_sh, c_sh);
    gdn_tile_store(dst_fp32 + (long long)head * kd * vd, S_sh, kd, vd, bb0);
}

extern "C" __global__ void gdn_q8_pack_slot_b(
    unsigned char* dst_q8, const float* src_fp32, int nh, int kd, int vd, int mode)
{
    const int nchunk = vd / GDN_C;
    const int blk = blockIdx.x;
    if (blk >= nh * nchunk) return;
    const int chunk = blk % nchunk;
    const int head = blk / nchunk;
    const int bb0 = chunk * GDN_C;
    const bool with_ef = (mode == 2);
    const long long tbytes = gdn_q8_tile_bytes(kd, with_ef);
    unsigned char* tile = dst_q8 + ((long long)head * nchunk + chunk) * tbytes;

    extern __shared__ float sh[];
    float* S_sh = sh;
    float* r_sh = S_sh + kd * GDN_SP;
    float* c_sh = r_sh + kd;

    gdn_tile_load(S_sh, src_fp32 + (long long)head * kd * vd, kd, vd, bb0);
    if (with_ef) gdn_tile_store_q8<true>(tile, S_sh, kd, r_sh, c_sh, false);
    else         gdn_tile_store_q8<false>(tile, S_sh, kd, r_sh, c_sh, false);
}

// ===========================================================================
// P4 B3 (2026-08-17): CHUNKED GDN prefill scan — WY/UT form, prefill-ONLY.
//
// Replaces the per-token serial loop for N >= GDN_CHUNK_MIN when the caller sets
// GB10_GDN_CHUNK. Decode/verify keep delta_step_prefill (bit-exact contract, §2.4/2.8);
// prefill sits OUTSIDE the batch-invariance contract (same rule as chunked prefill
// reassociation, batch.rs), so the chunked reassociation is acceptable — validated
// o/S rel-L2 ~7.6e-5 vs the sequential kernel on metal (tool_probe/b3_gdn_chunk.cu).
//
// Math (per head; C=32 tokens/chunk; gamma_t = prod_{r<=t} g_r within chunk, log-space):
//   A[t,s] = (gamma_t/gamma_s)(k_t.k_s)  strictly lower  [S-A3-w: was gamma_{t-1}; fixed in tc_b + prefill_b, split wuo_b parked (arm NaN)]
//   T = (I + diag(beta)A)^-1 diag(beta)   (fwd-substitution, f32)
//   U = T (V - Gamma K S_in),  Gamma_t = gamma_t   [gamma_t NOT gamma_{t-1} — validated]
//   S_out = gamma_C S_in + K_w^T U,  K_w[s] = (gamma_C/gamma_s) k_s
//   O = D U + Gamma (Q S_in),  D[t,s] = (gamma_t/gamma_s)(q_t.k_s), s<=t
// q/k are normalized + 1/sqrt(kd)-scaled IN KERNEL (same formula as gdn_token).
// Grid: nh * (vd/64); block 256; dynamic smem (see Rust dispatch for the size).
// ===========================================================================
#define GDN_CHUNK 32
#define GDN_VCB   64            // value columns per block (validated standalone config; needs smem opt-in)


