#pragma once
// gpu_glm53/09_l2_paced.cuh — Paced 230 GB/s L2 weight prefetcher for TP RDMA bubbles (sm_121a).
//
// Launches 1 CTA of 128 threads on `aux_stream` overlapped with TP RDMA AllReduce stalls.
// Walks up to 16 weight address ranges in 8 KiB chunks (1 MiB per wave of 128 threads),
// issuing `cp.async.bulk.prefetch.L2.global` paced via `%globaltimer` so DRAM queues stay
// unsaturated and latency-sensitive kernels experience minimal interference.
// Zero spills, 0 B stack frame, 100% PDL (`GLM53_PDL_ENTRY()`).

#define GLM53_PF_MAXR 16
#define GLM53_PF_THREADS 128
#define GLM53_PF_CHUNK 8192

struct Glm53L2PacedArgs {
    const unsigned char* ptr[GLM53_PF_MAXR];
    unsigned long long run[GLM53_PF_MAXR];    // bytes per contiguous run (floored to 16 B)
    unsigned long long stride[GLM53_PF_MAXR]; // byte stride between runs
    unsigned long long count[GLM53_PF_MAXR];  // number of runs (pre-capped to launch budget)
    int n;
    int pad_;
    unsigned long long delay_ns;
    unsigned long long wave_ns;
};

__device__ __forceinline__ unsigned long long glm53_gtimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

extern "C" __global__ __launch_bounds__(GLM53_PF_THREADS, 1) void glm53_l2_paced(
        const __grid_constant__ Glm53L2PacedArgs a) {
    GLM53_PDL_ENTRY();
    __shared__ unsigned long long s_t0;
    const int t = threadIdx.x;
    if (t == 0) {
        const unsigned long long ts = glm53_gtimer_ns();
        unsigned long long now = ts;
        while (now - ts < a.delay_ns) {
            __nanosleep(500);
            now = glm53_gtimer_ns();
        }
        s_t0 = now;
    }
    __syncthreads();
    const unsigned long long t0 = s_t0;

    unsigned long long total = 0;
    for (int r = 0; r < a.n; ++r) {
        const unsigned long long len = a.run[r] & ~15ull;
        if (len > 0 && a.count[r] > 0) {
            total += ((len + GLM53_PF_CHUNK - 1) / GLM53_PF_CHUNK) * a.count[r];
        }
    }
    for (unsigned long long w = 0; w * GLM53_PF_THREADS < total; ++w) {
        __syncthreads();
        if (t == 0) {
            while (glm53_gtimer_ns() - t0 < w * a.wave_ns) {
                __nanosleep(256);
            }
        }
        __syncthreads();
        unsigned long long c = w * GLM53_PF_THREADS + (unsigned long long)t;
        if (c >= total) continue;
        int r = 0;
        unsigned long long cpr = 1;
        for (; r < a.n; ++r) {
            const unsigned long long len = a.run[r] & ~15ull;
            cpr = (len > 0) ? ((len + GLM53_PF_CHUNK - 1) / GLM53_PF_CHUNK) : 0;
            const unsigned long long nc = cpr * a.count[r];
            if (c < nc) break;
            c -= nc;
        }
        if (r >= a.n || cpr == 0) continue;
        const unsigned long long k = c / cpr;
        const unsigned long long off = (c - k * cpr) * GLM53_PF_CHUNK;
        const unsigned long long len = a.run[r] & ~15ull;
        const unsigned sz = (unsigned)((len - off < GLM53_PF_CHUNK) ? (len - off) : GLM53_PF_CHUNK);
        const unsigned char* src = a.ptr[r] + k * a.stride[r] + off;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(sz) : "memory");
    }
}
