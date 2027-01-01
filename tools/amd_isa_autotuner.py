#!/usr/bin/env python3
"""
UGPU v0.7 AMD ISA Analyzer & Compile-Time Gaussian Autotuner
Uses Compiler Explorer's public clang-rocm-7.2.1 API responsibly with local caching.
Measures REAL compiler ISA metrics (VGPR, SGPR, AGPR, spills, scratch, LDS, MFMA/WMMA/FMA/LDS/barrier).
Never fabricates runtime execution timings.
"""
import csv, hashlib, json, math, os, re, time, urllib.request

COMPILER = "clang-rocm-70201"
CACHE_DIR = "data/rocm_asm"
os.makedirs(CACHE_DIR, exist_ok=True)

def emit_hip_gemm(bm, bn, bk, tm, tn, unroll_k=True, pad_a=1):
    tx = bn // tn
    ty = bm // tm
    block = tx * ty
    a_stride = bm + pad_a
    unroll_pragma = "#pragma unroll" if unroll_k else "#pragma unroll 1"
    return f"""
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __device__ __attribute__((device))
#define __syncthreads() __builtin_amdgcn_s_barrier()
typedef unsigned long uint64_t;
static __device__ inline unsigned tid_x() {{ return __builtin_amdgcn_workitem_id_x(); }}
static __device__ inline unsigned tid_y() {{ return __builtin_amdgcn_workitem_id_y(); }}
static __device__ inline unsigned bid_x() {{ return __builtin_amdgcn_workgroup_id_x(); }}
static __device__ inline unsigned bid_y() {{ return __builtin_amdgcn_workgroup_id_y(); }}

extern "C" __global__ void ugpu_gemm_f32(
    const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, uint64_t M, uint64_t N, uint64_t K) {{
    constexpr unsigned BM = {bm}, BN = {bn}, BK = {bk}, TM = {tm}, TN = {tn};
    constexpr unsigned TX = {tx}, BLOCK = {block}, A_STRIDE = {a_stride};
    __shared__ float As[BK * A_STRIDE];
    __shared__ float Bs[BK * BN];
    unsigned tx = tid_x(), ty = tid_y(), tid = ty * TX + tx;
    uint64_t brow = uint64_t(bid_y()) * BM, bcol = uint64_t(bid_x()) * BN;
    float acc[TM][TN];
    #pragma unroll
    for (unsigned i = 0; i < TM; ++i)
        #pragma unroll
        for (unsigned j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    for (uint64_t t = 0; t < K; t += BK) {{
        for (unsigned idx = tid; idx < BM * BK; idx += BLOCK) {{
            unsigned r = idx / BK, c = idx % BK;
            uint64_t gr = brow + r, gc = t + c;
            As[c * A_STRIDE + r] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }}
        for (unsigned idx = tid; idx < BK * BN; idx += BLOCK) {{
            unsigned r = idx / BN, c = idx % BN;
            uint64_t gr = t + r, gc = bcol + c;
            Bs[r * BN + c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }}
        __syncthreads();
        float regA[TM], regB[TN];
        {unroll_pragma}
        for (unsigned kk = 0; kk < BK; ++kk) {{
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i) regA[i] = As[kk * A_STRIDE + ty * TM + i];
            #pragma unroll
            for (unsigned j = 0; j < TN; ++j) regB[j] = Bs[kk * BN + tx * TN + j];
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i)
                #pragma unroll
                for (unsigned j = 0; j < TN; ++j) acc[i][j] = __builtin_fmaf(regA[i], regB[j], acc[i][j]);
        }}
        __syncthreads();
    }}
    #pragma unroll
    for (unsigned i = 0; i < TM; ++i) {{
        uint64_t gr = brow + ty * TM + i;
        if (gr < M) {{
            #pragma unroll
            for (unsigned j = 0; j < TN; ++j) {{
                uint64_t gc = bcol + tx * TN + j;
                if (gc < N) C[gr * N + gc] = acc[i][j];
            }}
        }}
    }}
}}
"""

def compile_remote(source, arch, tag):
    h = hashlib.sha256((COMPILER + arch + source).encode()).hexdigest()[:12]
    cache_path = os.path.join(CACHE_DIR, f"{arch}_{tag}_{h}.s")
    if os.path.exists(cache_path):
        return 0, open(cache_path).read(), "", True
    payload = {
        "source": source,
        "options": {
            "userArguments": f"-O3 -x hip --offload-arch={arch} --offload-device-only -nogpuinc -nogpulib -S -std=c++20",
            "filters": {"commentOnly": False, "directives": False, "intel": False, "labels": False, "trim": False}
        }
    }
    req = urllib.request.Request(
        f"https://godbolt.org/api/compiler/{COMPILER}/compile",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST"
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                res = json.loads(resp.read().decode())
            code = res.get("code", -1)
            asm = "\n".join(line.get("text", "") for line in res.get("asm", []))
            stderr = "\n".join(line.get("text", "") for line in res.get("stderr", []))
            if code == 0:
                with open(cache_path, "w") as f:
                    f.write(asm)
            time.sleep(0.35) # conservative rate limit
            return code, asm, stderr, False
        except Exception as e:
            if attempt == 2:
                return -1, "", str(e), False
            time.sleep(1.5 * (attempt + 1))

def parse_isa(asm, kernel_prefix="ugpu_"):
    """Fixed AMDGPU ISA parser matching CDNA2/CDNA3/RDNA3/Vega encodings & suffixes."""
    m = re.search(rf"\.name:\s*({kernel_prefix}\S+)(.*?)(?=\.name:|\.\.\.)", asm, re.S)
    blk = m.group(2) if m else ""
    def grab(pat):
        mm = re.search(pat, blk)
        return int(mm.group(1)) if mm else 0
    # Strip YAML/comments for accurate instruction counting
    inst_lines = [ln.strip() for ln in asm.splitlines()
                  if ln.strip() and not ln.strip().startswith(('.', ';', '/')) and not ln.strip().endswith(':')]
    body = "\n".join(inst_lines)
    scalar_fma = len(re.findall(r"\bv_(?:fma|fmac|mad)_f32\w*\b", body))
    packed_fma = len(re.findall(r"\bv_pk_fma_f32\w*\b", body))
    return {
        "wave": grab(r"\.wavefront_size:\s*(\d+)"),
        "vgpr": grab(r"\.vgpr_count:\s*(\d+)"),
        "sgpr": grab(r"\.sgpr_count:\s*(\d+)"),
        "agpr": grab(r"\.agpr_count:\s*(\d+)"),
        "spills": grab(r"\.vgpr_spill_count:\s*(\d+)"),
        "scratch": grab(r"\.private_segment_fixed_size:\s*(\d+)"),
        "lds": grab(r"\.group_segment_fixed_size:\s*(\d+)"),
        "fma": scalar_fma + 2 * packed_fma,
        "pk_fma": packed_fma,
        "mfma": len(re.findall(r"\bv_mfma_\w+\b", body)),
        "wmma": len(re.findall(r"\bv_wmma_\w+\b", body)),
        "lds_ops": len(re.findall(r"\bds_(?:read|write|load|store)\w*\b", body)),
        "gmem_ops": len(re.findall(r"\b(?:global|buffer|flat)_(?:load|store)\w*\b", body)),
        "barriers": len(re.findall(r"\bs_barrier\b", body)),
        "waits": len(re.findall(r"\bs_waitcnt\w*\b", body)),
    }

def main():
    # 1. gfx90c spill elimination + architecture-specific sweep
    configs = [
        (128, 64, 16, 8, 4, True),  # v0.6 baseline (spills on gfx90c!)
        (64, 64, 16, 4, 4, True),
        (64, 64, 8,  4, 4, True),
        (64, 64, 16, 4, 4, False),
        (32, 64, 16, 2, 4, True),
        (64, 32, 16, 4, 2, True),
        (32, 32, 16, 2, 2, True),
    ]
    rows = []
    print("=== 1. PARAMETERIZED GEMM SWEEP: gfx90c (Cezanne) & gfx942 (MI300X) ===")
    for arch in ["gfx90c", "gfx942"]:
        for bm, bn, bk, tm, tn, unr in configs:
            tag = f"BM{bm}_BN{bn}_BK{bk}_TM{tm}_TN{tn}_U{int(unr)}"
            src = emit_hip_gemm(bm, bn, bk, tm, tn, unr)
            code, asm, err, cached = compile_remote(src, arch, tag)
            if code != 0:
                print(f"  {arch} {tag}: FAIL ({err[:80]})")
                continue
            st = parse_isa(asm)
            ai = (2.0 * tm * tn) / (4.0 * (tm + tn)) # FLOPs per byte of LDS micro-tile read
            print(f"  {arch} {tag:28s} VGPR={st['vgpr']:3d} SGPR={st['sgpr']:2d} "
                  f"spills={st['spills']} scratch={st['scratch']:2d}B "
                  f"FMA={st['fma']:4d} LDS_op={st['lds_ops']:3d} GMEM={st['gmem_ops']:2d} bar={st['barriers']}")
            rows.append({"arch": arch, "config": tag, "status": "OK", "ai_lds": f"{ai:.2f}", **st})

    # 2. Native MFMA (CDNA3 gfx942 / CDNA2 gfx90a) & WMMA (RDNA3 gfx1100) verification
    print("\n=== 2. NATIVE MATRIX ACCELERATION (MFMA / WMMA) VERIFICATION ===")
    mfma_f16_src = r"""
#define __global__ __attribute__((global))
typedef _Float16 half4 __attribute__((ext_vector_type(4)));
typedef float float4 __attribute__((ext_vector_type(4)));
extern "C" __global__ void ugpu_mfma_f16_16x16x16(const half4* a, const half4* b, float4* c) {
    unsigned tid = __builtin_amdgcn_workitem_id_x();
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    half4 va = a[tid];
    half4 vb = b[tid];
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(va, vb, acc, 0, 0, 0);
    c[tid] = acc;
}
"""
    mfma_f32_src = r"""
#define __global__ __attribute__((global))
typedef float float4 __attribute__((ext_vector_type(4)));
extern "C" __global__ void ugpu_mfma_f32_16x16x4(const float* a, const float* b, float4* c) {
    unsigned tid = __builtin_amdgcn_workitem_id_x();
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a[tid], b[tid], acc, 0, 0, 0);
    c[tid] = acc;
}
"""
    wmma_f16_src = r"""
#define __global__ __attribute__((global))
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
extern "C" __global__ void ugpu_wmma_f16_16x16x16(const half16* a, const half16* b, float8* c) {
    unsigned tid = __builtin_amdgcn_workitem_id_x();
    float8 acc = {0,0,0,0,0,0,0,0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[tid], b[tid], acc);
    c[tid] = acc;
}
"""
    for arch, tag, src in [
        ("gfx942", "mfma_f16_16x16x16", mfma_f16_src),
        ("gfx942", "mfma_f32_16x16x4", mfma_f32_src),
        ("gfx90a", "mfma_f16_16x16x16", mfma_f16_src),
        ("gfx1100", "wmma_f16_16x16x16", wmma_f16_src),
    ]:
        code, asm, err, _ = compile_remote(src, arch, tag)
        if code != 0:
            print(f"  {arch} {tag}: FAIL ({err[:160]})")
            rows.append({"arch": arch, "config": tag, "status": "FAIL"})
        else:
            st = parse_isa(asm)
            print(f"  {arch} {tag:22s} wave={st['wave']} VGPR={st['vgpr']:2d} AGPR={st['agpr']:2d} "
                  f"spills={st['spills']} MFMA={st['mfma']} WMMA={st['wmma']} GMEM={st['gmem_ops']}")
            rows.append({"arch": arch, "config": tag, "status": "OK", "ai_lds": "matrix", **st})

    fieldnames = ["arch", "config", "status", "ai_lds", "wave", "vgpr", "sgpr", "agpr",
                  "spills", "scratch", "lds", "fma", "pk_fma", "mfma", "wmma", "lds_ops", "gmem_ops", "barriers", "waits"]
    with open("data/rocm_v07_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\nSaved data/rocm_v07_sweep.csv")

if __name__ == "__main__":
    main()
