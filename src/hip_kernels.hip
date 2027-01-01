#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>

// UGPU v0.7 Native AMD HIP Kernels
// Targets: AMD Instinct MI300X (gfx942, wave64), MI250X (gfx90a, wave64),
//          Radeon RX 7900 XTX (gfx1100, wave32)

extern "C" __global__ void ugpu_vadd_f32(const float* __restrict__ a,
                                         const float* __restrict__ b,
                                         float* __restrict__ c,
                                         std::uint64_t n) {
    std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// Wavefront-aware butterfly reduction (wave64 on CDNA, wave32 on RDNA)
extern "C" __global__ void ugpu_reduce_sum_wave(const float* __restrict__ a,
                                                float* __restrict__ out,
                                                std::uint64_t n) {
    constexpr unsigned BLOCK = 256;
    __shared__ float smem[BLOCK / 32]; // Max 8 warps/waves (4 on wave64, 8 on wave32)
    unsigned tid = threadIdx.x;
    std::size_t gid = std::size_t(blockIdx.x) * (BLOCK * 2) + tid;

    float s = 0.0f;
    if (gid < n) s += a[gid];
    if (gid + BLOCK < n) s += a[gid + BLOCK];

    // Cross-lane shuffle within native wavefront (warpSize = 64 on MI300X/MI250X, 32 on RDNA)
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        s += __shfl_xor(s, offset, warpSize);
    }

    unsigned lane = tid % warpSize;
    unsigned wid  = tid / warpSize;
    if (lane == 0) smem[wid] = s;
    __syncthreads();

    if (wid == 0) {
        unsigned num_waves = BLOCK / warpSize;
        float ws = (lane < num_waves) ? smem[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            ws += __shfl_xor(ws, offset, warpSize);
        }
        if (lane == 0) out[blockIdx.x] = ws;
    }
}

// Register-tiled FP32 GEMM (BM128_BN64_BK16_TM8_TN4) with transposed padded LDS tile
// and optional fused Bias + ReLU epilogue. Matches UGPU v0.2 CUDA-PTX winner config.
template <bool FUSE_BIAS_RELU>
__device__ __forceinline__ void gemm_regtile_impl(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ bias,
    std::uint64_t M,
    std::uint64_t N,
    std::uint64_t K) {

    constexpr unsigned BM = 128;
    constexpr unsigned BN = 64;
    constexpr unsigned BK = 16;
    constexpr unsigned TM = 8;
    constexpr unsigned TN = 4;
    constexpr unsigned TX = BN / TN; // 16
    constexpr unsigned TY = BM / TM; // 16
    constexpr unsigned BLOCK = TX * TY; // 256
    constexpr unsigned A_STRIDE = BM + 1; // padded to reduce LDS bank conflicts

    __shared__ float As[BK * A_STRIDE];
    __shared__ float Bs[BK * BN];

    unsigned tx = threadIdx.x;
    unsigned ty = threadIdx.y;
    unsigned tid = ty * TX + tx;

    std::uint64_t block_row = std::uint64_t(blockIdx.y) * BM;
    std::uint64_t block_col = std::uint64_t(blockIdx.x) * BN;

    float acc[TM][TN];
    #pragma unroll
    for (unsigned i = 0; i < TM; ++i)
        #pragma unroll
        for (unsigned j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    for (std::uint64_t t = 0; t < K; t += BK) {
        // Cooperative load A -> As transposed
        for (unsigned idx = tid; idx < BM * BK; idx += BLOCK) {
            unsigned r = idx / BK;
            unsigned c = idx % BK;
            std::uint64_t gr = block_row + r;
            std::uint64_t gc = t + c;
            As[c * A_STRIDE + r] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        // Cooperative load B -> Bs
        for (unsigned idx = tid; idx < BK * BN; idx += BLOCK) {
            unsigned r = idx / BN;
            unsigned c = idx % BN;
            std::uint64_t gr = t + r;
            std::uint64_t gc = block_col + c;
            Bs[r * BN + c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();

        float regA[TM];
        float regB[TN];
        #pragma unroll
        for (unsigned kk = 0; kk < BK; ++kk) {
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i)
                regA[i] = As[kk * A_STRIDE + ty * TM + i];
            #pragma unroll
            for (unsigned j = 0; j < TN; ++j)
                regB[j] = Bs[kk * BN + tx * TN + j];
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i)
                #pragma unroll
                for (unsigned j = 0; j < TN; ++j)
                    acc[i][j] = __fmaf_rn(regA[i], regB[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned i = 0; i < TM; ++i) {
        std::uint64_t gr = block_row + ty * TM + i;
        if (gr < M) {
            #pragma unroll
            for (unsigned j = 0; j < TN; ++j) {
                std::uint64_t gc = block_col + tx * TN + j;
                if (gc < N) {
                    float v = acc[i][j];
                    if constexpr (FUSE_BIAS_RELU) {
                        v += bias[gc];
                        v = v > 0.0f ? v : 0.0f;
                    }
                    C[gr * N + gc] = v;
                }
            }
        }
    }
}

extern "C" __global__ void ugpu_gemm_f32(
    const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, const float* __restrict__ bias,
    std::uint64_t M, std::uint64_t N, std::uint64_t K) {
    (void)bias;
    gemm_regtile_impl<false>(A, B, C, nullptr, M, N, K);
}

extern "C" __global__ void ugpu_gemm_bias_relu_f32(
    const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, const float* __restrict__ bias,
    std::uint64_t M, std::uint64_t N, std::uint64_t K) {
    gemm_regtile_impl<true>(A, B, C, bias, M, N, K);
}
