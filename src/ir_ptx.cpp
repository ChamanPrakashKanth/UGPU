#include "ugpu/ir.hpp"
#include <sstream>

namespace ugpu::ir {

namespace {

void emit_ptx_header(std::ostringstream& o, int sm_major, int sm_minor) {
    o << ".version 7.0\n"
      << ".target sm_" << sm_major << sm_minor << "\n"
      << ".address_size 64\n\n";
}

void emit_vadd_ptx(std::ostringstream& o) {
    o << R"(
.visible .entry vadd_f32(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c,
    .param .u64 p_n
) {
    .reg .pred %p0;
    .reg .b32 %r0, %r1, %r2;
    .reg .b64 %rd_a, %rd_b, %rd_c, %rd_n, %rd_i, %rd_off, %rd_pa, %rd_pb, %rd_pc;
    .reg .f32 %f0, %f1, %f2;

    ld.param.u64 %rd_a, [p_a];
    ld.param.u64 %rd_b, [p_b];
    ld.param.u64 %rd_c, [p_c];
    ld.param.u64 %rd_n, [p_n];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r0, %r0, %r1, %r2;
    cvt.u64.u32 %rd_i, %r0;
    setp.ge.u64 %p0, %rd_i, %rd_n;
    @%p0 bra VADD_EXIT;

    shl.b64 %rd_off, %rd_i, 2;
    add.u64 %rd_pa, %rd_a, %rd_off;
    add.u64 %rd_pb, %rd_b, %rd_off;
    add.u64 %rd_pc, %rd_c, %rd_off;

    ld.global.f32 %f0, [%rd_pa];
    ld.global.f32 %f1, [%rd_pb];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd_pc], %f2;

VADD_EXIT:
    ret;
}
)";
}

void emit_bias_relu_ptx(std::ostringstream& o) {
    o << R"(
.visible .entry bias_relu_f32(
    .param .u64 p_x,
    .param .u64 p_bias,
    .param .u64 p_y,
    .param .u64 p_m,
    .param .u64 p_n
) {
    .reg .pred %p0, %p1;
    .reg .b32 %rx, %ry, %rt;
    .reg .b64 %rd_x, %rd_bias, %rd_y, %rd_m, %rd_n, %rd_col, %rd_row, %rd_idx, %rd_off, %rd_p;
    .reg .f32 %fv, %fb;

    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_bias, [p_bias];
    ld.param.u64 %rd_y, [p_y];
    ld.param.u64 %rd_m, [p_m];
    ld.param.u64 %rd_n, [p_n];

    mov.u32 %rx, %ctaid.x;
    mov.u32 %rt, %ntid.x;
    mul.lo.u32 %rx, %rx, %rt;
    mov.u32 %rt, %tid.x;
    add.u32 %rx, %rx, %rt;
    cvt.u64.u32 %rd_col, %rx;

    mov.u32 %ry, %ctaid.y;
    mov.u32 %rt, %ntid.y;
    mul.lo.u32 %ry, %ry, %rt;
    mov.u32 %rt, %tid.y;
    add.u32 %ry, %ry, %rt;
    cvt.u64.u32 %rd_row, %ry;

    setp.ge.u64 %p0, %rd_row, %rd_m;
    setp.ge.u64 %p1, %rd_col, %rd_n;
    or.pred %p0, %p0, %p1;
    @%p0 bra BR_EXIT;

    mad.lo.u64 %rd_idx, %rd_row, %rd_n, %rd_col;
    shl.b64 %rd_off, %rd_idx, 2;
    add.u64 %rd_p, %rd_x, %rd_off;
    ld.global.f32 %fv, [%rd_p];

    shl.b64 %rd_off, %rd_col, 2;
    add.u64 %rd_p, %rd_bias, %rd_off;
    ld.global.f32 %fb, [%rd_p];

    add.f32 %fv, %fv, %fb;
    max.f32 %fv, %fv, 0f00000000;

    shl.b64 %rd_off, %rd_idx, 2;
    add.u64 %rd_p, %rd_y, %rd_off;
    st.global.f32 [%rd_p], %fv;

BR_EXIT:
    ret;
}
)";
}

void emit_reduce_warp_ptx(std::ostringstream& o) {
    // 256 threads/block (8 warps), 2 elements/thread = 512 elements/block.
    // Intra-warp reduction uses shfl.sync.bfly.b32 (zero shared memory traffic within warp!).
    o << R"(
.visible .entry reduce_sum_warp(
    .param .u64 p_a,
    .param .u64 p_out,
    .param .u64 p_n
) {
    .shared .align 4 .b8 smem_warps[32];
    .reg .pred %p0, %p1;
    .reg .b32 %t_id, %bid, %lane, %wid, %off32;
    .reg .b64 %rd_a, %rd_out, %rd_n, %rd_gid, %rd_gid2, %rd_off, %rd_p, %rd_s;
    .reg .f32 %fs, %ft;

    ld.param.u64 %rd_a, [p_a];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u64 %rd_n, [p_n];

    mov.u32 %t_id, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mad.lo.u32 %off32, %bid, 512, %t_id;
    cvt.u64.u32 %rd_gid, %off32;

    mov.f32 %fs, 0f00000000;
    setp.lt.u64 %p0, %rd_gid, %rd_n;
    @!%p0 bra RED_L2;
    shl.b64 %rd_off, %rd_gid, 2;
    add.u64 %rd_p, %rd_a, %rd_off;
    ld.global.f32 %ft, [%rd_p];
    add.f32 %fs, %fs, %ft;

RED_L2:
    add.u64 %rd_gid2, %rd_gid, 256;
    setp.lt.u64 %p0, %rd_gid2, %rd_n;
    @!%p0 bra RED_SHFL;
    shl.b64 %rd_off, %rd_gid2, 2;
    add.u64 %rd_p, %rd_a, %rd_off;
    ld.global.f32 %ft, [%rd_p];
    add.f32 %fs, %fs, %ft;

RED_SHFL:
    shfl.sync.bfly.b32 %ft, %fs, 16, 31, 0xffffffff;
    add.f32 %fs, %fs, %ft;
    shfl.sync.bfly.b32 %ft, %fs, 8, 31, 0xffffffff;
    add.f32 %fs, %fs, %ft;
    shfl.sync.bfly.b32 %ft, %fs, 4, 31, 0xffffffff;
    add.f32 %fs, %fs, %ft;
    shfl.sync.bfly.b32 %ft, %fs, 2, 31, 0xffffffff;
    add.f32 %fs, %fs, %ft;
    shfl.sync.bfly.b32 %ft, %fs, 1, 31, 0xffffffff;
    add.f32 %fs, %fs, %ft;

    and.b32 %lane, %t_id, 31;
    shr.u32 %wid, %t_id, 5;
    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra RED_SYNC;
    shl.b32 %off32, %wid, 2;
    mov.u64 %rd_s, smem_warps;
    cvt.u64.u32 %rd_off, %off32;
    add.u64 %rd_s, %rd_s, %rd_off;
    st.shared.f32 [%rd_s], %fs;

RED_SYNC:
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0;
    @!%p0 bra RED_EXIT;

    // First warp reduces the 8 warp sums
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %fs, 0f00000000;
    @!%p1 bra RED_WSHFL;
    shl.b32 %off32, %lane, 2;
    mov.u64 %rd_s, smem_warps;
    cvt.u64.u32 %rd_off, %off32;
    add.u64 %rd_s, %rd_s, %rd_off;
    ld.shared.f32 %fs, [%rd_s];

RED_WSHFL:
    shfl.sync.bfly.b32 %ft, %fs, 4, 31, 0xffffffff;
    add.f32 %fs, %fs, %ft;
    shfl.sync.bfly.b32 %ft, %fs, 2, 31, 0xffffffff;
    add.f32 %fs, %fs, %ft;
    shfl.sync.bfly.b32 %ft, %fs, 1, 31, 0xffffffff;
    add.f32 %fs, %fs, %ft;

    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra RED_EXIT;
    cvt.u64.u32 %rd_off, %bid;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_p, %rd_out, %rd_off;
    st.global.f32 [%rd_p], %fs;

RED_EXIT:
    ret;
}
)";
}

void emit_matmul_ptx(std::ostringstream& o, const GemmConfig& cfg,
                     const char* kname, bool fuse_bias_relu) {
    const uint32_t BM = cfg.bm;
    const uint32_t BN = cfg.bn;
    const uint32_t BK = cfg.bk;
    const uint32_t TM = cfg.tm;
    const uint32_t TN = cfg.tn;
    const uint32_t TX = cfg.threads_x();
    const uint32_t TY = cfg.threads_y();
    const uint32_t BLOCK = TX * TY;
    const uint32_t A_STRIDE = cfg.transpose_a ? (BM + 1) : BK;
    const uint32_t A_STAGE_ELEMS = BK * A_STRIDE;
    const uint32_t B_STAGE_ELEMS = BK * BN;
    const uint32_t A_STAGE_BYTES = A_STAGE_ELEMS * 4;
    const uint32_t B_STAGE_BYTES = B_STAGE_ELEMS * 4;
    const uint32_t A_TOTAL = BM * BK;
    const uint32_t B_TOTAL = BK * BN;

    o << "\n.visible .entry " << kname << "(\n"
      << "    .param .u64 p_a,\n"
      << "    .param .u64 p_b,\n"
      << "    .param .u64 p_c,\n"
      << "    .param .u64 p_bias,\n"
      << "    .param .u64 p_m,\n"
      << "    .param .u64 p_n,\n"
      << "    .param .u64 p_k\n"
      << ") {\n"
      << "    .shared .align 16 .b8 smem_a[" << A_STAGE_BYTES << "];\n"
      << "    .shared .align 16 .b8 smem_b[" << B_STAGE_BYTES << "];\n"
      << "    .reg .pred %p_loop, %p_r, %p_c, %p_in;\n"
      << "    .reg .b32 %tx, %ty, %t_id, %idx, %rr, %cc, %s_off, %kk;\n"
      << "    .reg .b64 %rd_a, %rd_b, %rd_c, %rd_bias, %rd_m, %rd_n, %rd_k;\n"
      << "    .reg .b64 %rd_brow, %rd_bcol, %rd_t, %rd_gr, %rd_gc, %rd_gidx, %rd_p;\n"
      << "    .reg .b64 %rd_sa, %rd_sb, %rd_sbase, %rd_off;\n"
      << "    .reg .f32 %fv, %fb;\n";

    // Explicit register arrays for A, B micro-tiles and TMxTN accumulators
    for (uint32_t i = 0; i < TM; ++i)
        o << "    .reg .f32 %fa" << i << ";\n";
    for (uint32_t j = 0; j < TN; ++j)
        o << "    .reg .f32 %fb" << j << ";\n";
    for (uint32_t i = 0; i < TM; ++i)
        for (uint32_t j = 0; j < TN; ++j)
            o << "    .reg .f32 %fc_" << i << "_" << j << ";\n";

    o << "\n    ld.param.u64 %rd_a, [p_a];\n"
      << "    ld.param.u64 %rd_b, [p_b];\n"
      << "    ld.param.u64 %rd_c, [p_c];\n"
      << "    ld.param.u64 %rd_bias, [p_bias];\n"
      << "    ld.param.u64 %rd_m, [p_m];\n"
      << "    ld.param.u64 %rd_n, [p_n];\n"
      << "    ld.param.u64 %rd_k, [p_k];\n\n";

    o << "    mov.u32 %tx, %tid.x;\n"
      << "    mov.u32 %ty, %tid.y;\n"
      << "    mad.lo.u32 %t_id, %ty, " << TX << ", %tx;\n\n";

    // block_row = ctaid.y * BM, block_col = ctaid.x * BN
    o << "    mov.u32 %rr, %ctaid.y;\n"
      << "    mul.lo.u32 %rr, %rr, " << BM << ";\n"
      << "    cvt.u64.u32 %rd_brow, %rr;\n"
      << "    mov.u32 %cc, %ctaid.x;\n"
      << "    mul.lo.u32 %cc, %cc, " << BN << ";\n"
      << "    cvt.u64.u32 %rd_bcol, %cc;\n\n";

    // Zero accumulators
    for (uint32_t i = 0; i < TM; ++i)
        for (uint32_t j = 0; j < TN; ++j)
            o << "    mov.f32 %fc_" << i << "_" << j << ", 0f00000000;\n";

    o << "\n    mov.u64 %rd_t, 0;\n"
      << "    mov.u64 %rd_sa, smem_a;\n"
      << "    mov.u64 %rd_sb, smem_b;\n\n";

    std::string pfx = std::string(kname) + "_";
    o << pfx << "KLOOP:\n"
      << "    setp.ge.u64 %p_loop, %rd_t, %rd_k;\n"
      << "    @%p_loop bra " << pfx << "KDONE;\n\n";

    // Cooperative load A -> smem_a (transposed if cfg.transpose_a)
    o << "    mov.u32 %idx, %t_id;\n"
      << pfx << "LOADA:\n"
      << "    setp.ge.u32 %p_loop, %idx, " << A_TOTAL << ";\n"
      << "    @%p_loop bra " << pfx << "LOADB_INIT;\n"
      << "    div.u32 %rr, %idx, " << BK << ";\n"
      << "    rem.u32 %cc, %idx, " << BK << ";\n"
      << "    cvt.u64.u32 %rd_gr, %rr;\n"
      << "    add.u64 %rd_gr, %rd_gr, %rd_brow;\n"
      << "    cvt.u64.u32 %rd_gc, %cc;\n"
      << "    add.u64 %rd_gc, %rd_gc, %rd_t;\n"
      << "    setp.lt.u64 %p_r, %rd_gr, %rd_m;\n"
      << "    setp.lt.u64 %p_c, %rd_gc, %rd_k;\n"
      << "    and.pred %p_in, %p_r, %p_c;\n"
      << "    mov.f32 %fv, 0f00000000;\n"
      << "    @!%p_in bra " << pfx << "SA_STORE;\n"
      << "    mad.lo.u64 %rd_gidx, %rd_gr, %rd_k, %rd_gc;\n"
      << "    shl.b64 %rd_off, %rd_gidx, 2;\n"
      << "    add.u64 %rd_p, %rd_a, %rd_off;\n"
      << "    ld.global.f32 %fv, [%rd_p];\n"
      << pfx << "SA_STORE:\n";
    if (cfg.transpose_a) {
        o << "    mad.lo.u32 %s_off, %cc, " << A_STRIDE << ", %rr;\n";
    } else {
        o << "    mad.lo.u32 %s_off, %rr, " << A_STRIDE << ", %cc;\n";
    }
    o << "    shl.b32 %s_off, %s_off, 2;\n"
      << "    cvt.u64.u32 %rd_off, %s_off;\n"
      << "    add.u64 %rd_sbase, %rd_sa, %rd_off;\n"
      << "    st.shared.f32 [%rd_sbase], %fv;\n"
      << "    add.u32 %idx, %idx, " << BLOCK << ";\n"
      << "    bra " << pfx << "LOADA;\n\n";

    // Cooperative load B -> smem_b
    o << pfx << "LOADB_INIT:\n"
      << "    mov.u32 %idx, %t_id;\n"
      << pfx << "LOADB:\n"
      << "    setp.ge.u32 %p_loop, %idx, " << B_TOTAL << ";\n"
      << "    @%p_loop bra " << pfx << "BAR1;\n"
      << "    div.u32 %rr, %idx, " << BN << ";\n"
      << "    rem.u32 %cc, %idx, " << BN << ";\n"
      << "    cvt.u64.u32 %rd_gr, %rr;\n"
      << "    add.u64 %rd_gr, %rd_gr, %rd_t;\n"
      << "    cvt.u64.u32 %rd_gc, %cc;\n"
      << "    add.u64 %rd_gc, %rd_gc, %rd_bcol;\n"
      << "    setp.lt.u64 %p_r, %rd_gr, %rd_k;\n"
      << "    setp.lt.u64 %p_c, %rd_gc, %rd_n;\n"
      << "    and.pred %p_in, %p_r, %p_c;\n"
      << "    mov.f32 %fv, 0f00000000;\n"
      << "    @!%p_in bra " << pfx << "SB_STORE;\n"
      << "    mad.lo.u64 %rd_gidx, %rd_gr, %rd_n, %rd_gc;\n"
      << "    shl.b64 %rd_off, %rd_gidx, 2;\n"
      << "    add.u64 %rd_p, %rd_b, %rd_off;\n"
      << "    ld.global.f32 %fv, [%rd_p];\n"
      << pfx << "SB_STORE:\n"
      << "    mad.lo.u32 %s_off, %rr, " << BN << ", %cc;\n"
      << "    shl.b32 %s_off, %s_off, 2;\n"
      << "    cvt.u64.u32 %rd_off, %s_off;\n"
      << "    add.u64 %rd_sbase, %rd_sb, %rd_off;\n"
      << "    st.shared.f32 [%rd_sbase], %fv;\n"
      << "    add.u32 %idx, %idx, " << BLOCK << ";\n"
      << "    bra " << pfx << "LOADB;\n\n";

    // Barrier 1 + inner compute loop (unrolled over TMxTN per kk)
    o << pfx << "BAR1:\n"
      << "    bar.sync 0;\n"
      << "    mov.u32 %kk, 0;\n"
      << pfx << "INNER:\n"
      << "    setp.ge.u32 %p_loop, %kk, " << BK << ";\n"
      << "    @%p_loop bra " << pfx << "BAR2;\n";

    // Load regA[0..TM-1]
    for (uint32_t i = 0; i < TM; ++i) {
        if (cfg.transpose_a) {
            o << "    mul.lo.u32 %rr, %ty, " << TM << ";\n"
              << "    add.u32 %rr, %rr, " << i << ";\n"
              << "    mad.lo.u32 %s_off, %kk, " << A_STRIDE << ", %rr;\n";
        } else {
            o << "    mul.lo.u32 %rr, %ty, " << TM << ";\n"
              << "    add.u32 %rr, %rr, " << i << ";\n"
              << "    mad.lo.u32 %s_off, %rr, " << A_STRIDE << ", %kk;\n";
        }
        o << "    shl.b32 %s_off, %s_off, 2;\n"
          << "    cvt.u64.u32 %rd_off, %s_off;\n"
          << "    add.u64 %rd_sbase, %rd_sa, %rd_off;\n"
          << "    ld.shared.f32 %fa" << i << ", [%rd_sbase];\n";
    }

    // Load regB[0..TN-1]
    for (uint32_t j = 0; j < TN; ++j) {
        o << "    mul.lo.u32 %cc, %tx, " << TN << ";\n"
          << "    add.u32 %cc, %cc, " << j << ";\n"
          << "    mad.lo.u32 %s_off, %kk, " << BN << ", %cc;\n"
          << "    shl.b32 %s_off, %s_off, 2;\n"
          << "    cvt.u64.u32 %rd_off, %s_off;\n"
          << "    add.u64 %rd_sbase, %rd_sb, %rd_off;\n"
          << "    ld.shared.f32 %fb" << j << ", [%rd_sbase];\n";
    }

    // Outer product FMAs (kept purely in hardware registers!)
    for (uint32_t i = 0; i < TM; ++i)
        for (uint32_t j = 0; j < TN; ++j)
            o << "    fma.rn.f32 %fc_" << i << "_" << j << ", %fa" << i
              << ", %fb" << j << ", %fc_" << i << "_" << j << ";\n";

    o << "    add.u32 %kk, %kk, 1;\n"
      << "    bra " << pfx << "INNER;\n\n"
      << pfx << "BAR2:\n"
      << "    bar.sync 0;\n"
      << "    add.u64 %rd_t, %rd_t, " << BK << ";\n"
      << "    bra " << pfx << "KLOOP;\n\n"
      << pfx << "KDONE:\n";

    // Store TM x TN results with bounds check and optional fused Bias+ReLU
    for (uint32_t i = 0; i < TM; ++i) {
        o << "    mul.lo.u32 %rr, %ty, " << TM << ";\n"
          << "    add.u32 %rr, %rr, " << i << ";\n"
          << "    cvt.u64.u32 %rd_gr, %rr;\n"
          << "    add.u64 %rd_gr, %rd_gr, %rd_brow;\n"
          << "    setp.lt.u64 %p_r, %rd_gr, %rd_m;\n"
          << "    @!%p_r bra " << pfx << "ROW_DONE_" << i << ";\n";
        for (uint32_t j = 0; j < TN; ++j) {
            o << "    mul.lo.u32 %cc, %tx, " << TN << ";\n"
              << "    add.u32 %cc, %cc, " << j << ";\n"
              << "    cvt.u64.u32 %rd_gc, %cc;\n"
              << "    add.u64 %rd_gc, %rd_gc, %rd_bcol;\n"
              << "    setp.lt.u64 %p_c, %rd_gc, %rd_n;\n"
              << "    @!%p_c bra " << pfx << "COL_DONE_" << i << "_" << j << ";\n";
            if (fuse_bias_relu) {
                o << "    shl.b64 %rd_off, %rd_gc, 2;\n"
                  << "    add.u64 %rd_p, %rd_bias, %rd_off;\n"
                  << "    ld.global.f32 %fb, [%rd_p];\n"
                  << "    add.f32 %fc_" << i << "_" << j << ", %fc_" << i << "_" << j << ", %fb;\n"
                  << "    max.f32 %fc_" << i << "_" << j << ", %fc_" << i << "_" << j << ", 0f00000000;\n";
            }
            o << "    mad.lo.u64 %rd_gidx, %rd_gr, %rd_n, %rd_gc;\n"
              << "    shl.b64 %rd_off, %rd_gidx, 2;\n"
              << "    add.u64 %rd_p, %rd_c, %rd_off;\n"
              << "    st.global.f32 [%rd_p], %fc_" << i << "_" << j << ";\n"
              << pfx << "COL_DONE_" << i << "_" << j << ":\n";
        }
        o << pfx << "ROW_DONE_" << i << ":\n";
    }
    o << "    ret;\n}\n";
}

void emit_matmul_f16_ptx(std::ostringstream& o) {
    // 16x16 tiled FP16 inputs -> FP32 accumulation (cvt.f32.f16 + fma.rn.f32)
    // Halves global memory bandwidth for A and B on GTX 1650 while preserving FP32 accuracy.
    o << R"(
.visible .entry matmul_f16_f32acc(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c,
    .param .u64 p_m,
    .param .u64 p_n,
    .param .u64 p_k
) {
    .shared .align 16 .b8 smem_a[1024];
    .shared .align 16 .b8 smem_b[1024];
    .reg .pred %p_loop, %p_r, %p_c, %p_in;
    .reg .b16 %h0;
    .reg .b32 %tx, %ty, %rr, %cc, %s_off, %kk;
    .reg .b64 %rd_a, %rd_b, %rd_c, %rd_m, %rd_n, %rd_k;
    .reg .b64 %rd_row, %rd_col, %rd_t, %rd_gc, %rd_gr, %rd_gidx, %rd_off, %rd_p;
    .reg .b64 %rd_sa, %rd_sb, %rd_sbase;
    .reg .f32 %fa, %fb, %fs;

    ld.param.u64 %rd_a, [p_a];
    ld.param.u64 %rd_b, [p_b];
    ld.param.u64 %rd_c, [p_c];
    ld.param.u64 %rd_m, [p_m];
    ld.param.u64 %rd_n, [p_n];
    ld.param.u64 %rd_k, [p_k];

    mov.u32 %tx, %tid.x;
    mov.u32 %ty, %tid.y;
    mov.u32 %cc, %ctaid.x;
    mad.lo.u32 %cc, %cc, 16, %tx;
    cvt.u64.u32 %rd_col, %cc;
    mov.u32 %rr, %ctaid.y;
    mad.lo.u32 %rr, %rr, 16, %ty;
    cvt.u64.u32 %rd_row, %rr;

    mov.f32 %fs, 0f00000000;
    mov.u64 %rd_t, 0;
    mov.u64 %rd_sa, smem_a;
    mov.u64 %rd_sb, smem_b;

F16_KLOOP:
    setp.ge.u64 %p_loop, %rd_t, %rd_k;
    @%p_loop bra F16_DONE;

    // Load A[row, t + tx] as f16 -> convert to f32 -> smem_a[ty][tx]
    cvt.u64.u32 %rd_gc, %tx;
    add.u64 %rd_gc, %rd_gc, %rd_t;
    setp.lt.u64 %p_r, %rd_row, %rd_m;
    setp.lt.u64 %p_c, %rd_gc, %rd_k;
    and.pred %p_in, %p_r, %p_c;
    mov.f32 %fa, 0f00000000;
    @!%p_in bra F16_SA;
    mad.lo.u64 %rd_gidx, %rd_row, %rd_k, %rd_gc;
    shl.b64 %rd_off, %rd_gidx, 1;
    add.u64 %rd_p, %rd_a, %rd_off;
    ld.global.b16 %h0, [%rd_p];
    cvt.f32.f16 %fa, %h0;
F16_SA:
    mad.lo.u32 %s_off, %ty, 16, %tx;
    shl.b32 %s_off, %s_off, 2;
    cvt.u64.u32 %rd_off, %s_off;
    add.u64 %rd_sbase, %rd_sa, %rd_off;
    st.shared.f32 [%rd_sbase], %fa;

    // Load B[t + ty, col] as f16 -> convert to f32 -> smem_b[ty][tx]
    cvt.u64.u32 %rd_gr, %ty;
    add.u64 %rd_gr, %rd_gr, %rd_t;
    setp.lt.u64 %p_r, %rd_gr, %rd_k;
    setp.lt.u64 %p_c, %rd_col, %rd_n;
    and.pred %p_in, %p_r, %p_c;
    mov.f32 %fb, 0f00000000;
    @!%p_in bra F16_SB;
    mad.lo.u64 %rd_gidx, %rd_gr, %rd_n, %rd_col;
    shl.b64 %rd_off, %rd_gidx, 1;
    add.u64 %rd_p, %rd_b, %rd_off;
    ld.global.b16 %h0, [%rd_p];
    cvt.f32.f16 %fb, %h0;
F16_SB:
    mad.lo.u32 %s_off, %ty, 16, %tx;
    shl.b32 %s_off, %s_off, 2;
    cvt.u64.u32 %rd_off, %s_off;
    add.u64 %rd_sbase, %rd_sb, %rd_off;
    st.shared.f32 [%rd_sbase], %fb;

    bar.sync 0;
    mov.u32 %kk, 0;
F16_INNER:
    setp.ge.u32 %p_loop, %kk, 16;
    @%p_loop bra F16_BAR2;
    mad.lo.u32 %s_off, %ty, 16, %kk;
    shl.b32 %s_off, %s_off, 2;
    cvt.u64.u32 %rd_off, %s_off;
    add.u64 %rd_sbase, %rd_sa, %rd_off;
    ld.shared.f32 %fa, [%rd_sbase];

    mad.lo.u32 %s_off, %kk, 16, %tx;
    shl.b32 %s_off, %s_off, 2;
    cvt.u64.u32 %rd_off, %s_off;
    add.u64 %rd_sbase, %rd_sb, %rd_off;
    ld.shared.f32 %fb, [%rd_sbase];

    fma.rn.f32 %fs, %fa, %fb, %fs;
    add.u32 %kk, %kk, 1;
    bra F16_INNER;

F16_BAR2:
    bar.sync 0;
    add.u64 %rd_t, %rd_t, 16;
    bra F16_KLOOP;

F16_DONE:
    setp.lt.u64 %p_r, %rd_row, %rd_m;
    setp.lt.u64 %p_c, %rd_col, %rd_n;
    and.pred %p_in, %p_r, %p_c;
    @!%p_in bra F16_EXIT;
    mad.lo.u64 %rd_gidx, %rd_row, %rd_n, %rd_col;
    shl.b64 %rd_off, %rd_gidx, 2;
    add.u64 %rd_p, %rd_c, %rd_off;
    st.global.f32 [%rd_p], %fs;
F16_EXIT:
    ret;
}
)";
}

} // namespace

std::string emit_ptx_kernels(const GemmConfig& cfg, int sm_major, int sm_minor) {
    std::ostringstream o;
    emit_ptx_header(o, sm_major, sm_minor);
    emit_vadd_ptx(o);
    emit_bias_relu_ptx(o);
    emit_reduce_warp_ptx(o);
    emit_matmul_ptx(o, cfg, "matmul_f32", cfg.epilogue == Epilogue::BiasReLU);
    emit_matmul_ptx(o, cfg, "matmul_bias_relu_f32", true);
    emit_matmul_f16_ptx(o);
    return o.str();
}

} // namespace ugpu::ir
