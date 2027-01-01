#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ugpu::spirv {

// Minimal, zero-dependency SPIR-V 1.0 binary assembler for UGPU compute kernels.
// Targets both AMD Mesa RADV (Cezanne iGPU) and NVIDIA Vulkan drivers.
class Module {
    std::vector<uint32_t> header_caps_;
    std::vector<uint32_t> entries_;
    std::vector<uint32_t> exec_modes_;
    std::vector<uint32_t> decors_;
    std::vector<uint32_t> types_;
    std::vector<uint32_t> funcs_;
    uint32_t next_id_ = 1;

    static void push_op(std::vector<uint32_t>& out, uint16_t opcode,
                        const std::vector<uint32_t>& operands) {
        uint32_t wc = uint32_t(operands.size() + 1);
        out.push_back((wc << 16) | uint32_t(opcode));
        for (uint32_t v : operands) out.push_back(v);
    }

    static std::vector<uint32_t> encode_str(const char* s) {
        size_t len = std::strlen(s) + 1;
        size_t words = (len + 3) / 4;
        std::vector<uint32_t> w(words, 0);
        std::memcpy(w.data(), s, len);
        return w;
    }

public:
    uint32_t id() { return next_id_++; }

    void cap(uint32_t c) { push_op(header_caps_, 17 /* OpCapability */, {c}); }
    void memory_model_glsl() {
        push_op(header_caps_, 14 /* OpMemoryModel */, {0 /* Logical */, 1 /* GLSL450 */});
    }
    void entry_compute(uint32_t fn, const char* name, uint32_t iface_var) {
        std::vector<uint32_t> ops = {5 /* GLCompute */, fn};
        auto sw = encode_str(name);
        ops.insert(ops.end(), sw.begin(), sw.end());
        ops.push_back(iface_var);
        push_op(entries_, 15 /* OpEntryPoint */, ops);
    }
    void local_size(uint32_t fn, uint32_t x, uint32_t y, uint32_t z) {
        push_op(exec_modes_, 16 /* OpExecutionMode */, {fn, 17 /* LocalSize */, x, y, z});
    }
    void decorate(uint32_t target, uint32_t dec, const std::vector<uint32_t>& extra = {}) {
        std::vector<uint32_t> ops = {target, dec};
        ops.insert(ops.end(), extra.begin(), extra.end());
        push_op(decors_, 71 /* OpDecorate */, ops);
    }
    void member_decorate(uint32_t target, uint32_t member, uint32_t dec, uint32_t val) {
        push_op(decors_, 72 /* OpMemberDecorate */, {target, member, dec, val});
    }

    uint32_t type_void() { uint32_t i = id(); push_op(types_, 19, {i}); return i; }
    uint32_t type_bool() { uint32_t i = id(); push_op(types_, 20, {i}); return i; }
    uint32_t type_u32()  { uint32_t i = id(); push_op(types_, 21, {i, 32, 0}); return i; }
    uint32_t type_f32()  { uint32_t i = id(); push_op(types_, 22, {i, 32}); return i; }
    uint32_t type_v3(uint32_t elem) { uint32_t i = id(); push_op(types_, 23, {i, elem, 3}); return i; }
    uint32_t type_rt_array(uint32_t elem) { uint32_t i = id(); push_op(types_, 29, {i, elem}); return i; }
    uint32_t type_struct(const std::vector<uint32_t>& members) {
        uint32_t i = id();
        std::vector<uint32_t> ops = {i};
        ops.insert(ops.end(), members.begin(), members.end());
        push_op(types_, 30, ops);
        return i;
    }
    uint32_t type_ptr(uint32_t sc, uint32_t ty) { uint32_t i = id(); push_op(types_, 32, {i, sc, ty}); return i; }
    uint32_t type_fn(uint32_t ret) { uint32_t i = id(); push_op(types_, 33, {i, ret}); return i; }
    uint32_t const_u32(uint32_t ty, uint32_t val) { uint32_t i = id(); push_op(types_, 43, {ty, i, val}); return i; }
    uint32_t const_f32(uint32_t ty, float val) {
        uint32_t bits = 0; std::memcpy(&bits, &val, 4);
        uint32_t i = id(); push_op(types_, 43, {ty, i, bits}); return i;
    }
    uint32_t var_global(uint32_t ptr_ty, uint32_t sc) {
        uint32_t i = id(); push_op(types_, 59, {ptr_ty, i, sc}); return i;
    }

    // Function body ops
    void fn_start(uint32_t ret_ty, uint32_t fn_id, uint32_t fn_ty) {
        push_op(funcs_, 54 /* OpFunction */, {ret_ty, fn_id, 0, fn_ty});
    }
    void fn_end() { push_op(funcs_, 56 /* OpFunctionEnd */, {}); }
    void label(uint32_t l) { push_op(funcs_, 248 /* OpLabel */, {l}); }
    uint32_t var_local(uint32_t ptr_ty) {
        uint32_t i = id(); push_op(funcs_, 59, {ptr_ty, i, 7 /* Function */}); return i;
    }
    void store(uint32_t ptr, uint32_t val) { push_op(funcs_, 62, {ptr, val}); }
    uint32_t load(uint32_t ty, uint32_t ptr) {
        uint32_t i = id(); push_op(funcs_, 61, {ty, i, ptr}); return i;
    }
    uint32_t access_chain(uint32_t ptr_ty, uint32_t base, const std::vector<uint32_t>& idx) {
        uint32_t i = id();
        std::vector<uint32_t> ops = {ptr_ty, i, base};
        ops.insert(ops.end(), idx.begin(), idx.end());
        push_op(funcs_, 65, ops);
        return i;
    }
    uint32_t comp_extract(uint32_t ty, uint32_t vec, uint32_t c) {
        uint32_t i = id(); push_op(funcs_, 81, {ty, i, vec, c}); return i;
    }
    uint32_t iadd(uint32_t ty, uint32_t a, uint32_t b) {
        uint32_t i = id(); push_op(funcs_, 128, {ty, i, a, b}); return i;
    }
    uint32_t imul(uint32_t ty, uint32_t a, uint32_t b) {
        uint32_t i = id(); push_op(funcs_, 132, {ty, i, a, b}); return i;
    }
    uint32_t fadd(uint32_t ty, uint32_t a, uint32_t b) {
        uint32_t i = id(); push_op(funcs_, 129, {ty, i, a, b}); return i;
    }
    uint32_t fmul(uint32_t ty, uint32_t a, uint32_t b) {
        uint32_t i = id(); push_op(funcs_, 133, {ty, i, a, b}); return i;
    }
    uint32_t uless(uint32_t bool_ty, uint32_t a, uint32_t b) {
        uint32_t i = id(); push_op(funcs_, 176 /* OpULessThan */, {bool_ty, i, a, b}); return i;
    }
    uint32_t logical_and(uint32_t bool_ty, uint32_t a, uint32_t b) {
        uint32_t i = id(); push_op(funcs_, 167 /* OpLogicalAnd */, {bool_ty, i, a, b}); return i;
    }
    void selection_merge(uint32_t merge_lbl) {
        push_op(funcs_, 247 /* OpSelectionMerge */, {merge_lbl, 0});
    }
    void loop_merge(uint32_t merge_lbl, uint32_t cont_lbl) {
        push_op(funcs_, 246 /* OpLoopMerge */, {merge_lbl, cont_lbl, 0});
    }
    void branch(uint32_t lbl) { push_op(funcs_, 249, {lbl}); }
    void branch_cond(uint32_t cond, uint32_t t_lbl, uint32_t f_lbl) {
        push_op(funcs_, 250, {cond, t_lbl, f_lbl});
    }
    void ret() { push_op(funcs_, 253, {}); }

    std::vector<uint32_t> build() const {
        std::vector<uint32_t> m;
        m.push_back(0x07230203u); // Magic
        m.push_back(0x00010000u); // SPIR-V 1.0
        m.push_back(0u);          // Generator
        m.push_back(next_id_);    // Bound
        m.push_back(0u);          // Schema
        m.insert(m.end(), header_caps_.begin(), header_caps_.end());
        m.insert(m.end(), entries_.begin(), entries_.end());
        m.insert(m.end(), exec_modes_.begin(), exec_modes_.end());
        m.insert(m.end(), decors_.begin(), decors_.end());
        m.insert(m.end(), types_.begin(), types_.end());
        m.insert(m.end(), funcs_.begin(), funcs_.end());
        return m;
    }
};

// c[i] = a[i] + b[i], bindings 0/1/2, push constant: uint32_t n
inline std::vector<uint32_t> emit_vadd() {
    Module m;
    m.cap(1 /* Shader */);
    m.memory_model_glsl();

    uint32_t t_void = m.type_void();
    uint32_t t_bool = m.type_bool();
    uint32_t t_u32  = m.type_u32();
    uint32_t t_f32  = m.type_f32();
    uint32_t t_v3u  = m.type_v3(t_u32);
    uint32_t t_arr  = m.type_rt_array(t_f32);
    uint32_t t_buf  = m.type_struct({t_arr});
    uint32_t t_pc   = m.type_struct({t_u32});
    uint32_t t_fn   = m.type_fn(t_void);

    uint32_t p_in_v3u  = m.type_ptr(1 /* Input */, t_v3u);
    uint32_t p_uni_buf = m.type_ptr(2 /* Uniform */, t_buf);
    uint32_t p_uni_f32 = m.type_ptr(2 /* Uniform */, t_f32);
    uint32_t p_pc_str  = m.type_ptr(9 /* PushConstant */, t_pc);
    uint32_t p_pc_u32  = m.type_ptr(9 /* PushConstant */, t_u32);

    uint32_t c0 = m.const_u32(t_u32, 0);

    uint32_t v_gid = m.var_global(p_in_v3u, 1 /* Input */);
    uint32_t v_a   = m.var_global(p_uni_buf, 2 /* Uniform */);
    uint32_t v_b   = m.var_global(p_uni_buf, 2 /* Uniform */);
    uint32_t v_c   = m.var_global(p_uni_buf, 2 /* Uniform */);
    uint32_t v_pc  = m.var_global(p_pc_str, 9 /* PushConstant */);

    m.decorate(v_gid, 11 /* BuiltIn */, {28 /* GlobalInvocationId */});
    m.decorate(t_arr, 6 /* ArrayStride */, {4});
    m.decorate(t_buf, 3 /* BufferBlock */);
    m.member_decorate(t_buf, 0, 35 /* Offset */, 0);
    m.decorate(t_pc, 2 /* Block */);
    m.member_decorate(t_pc, 0, 35 /* Offset */, 0);
    m.decorate(v_a, 34 /* DescriptorSet */, {0}); m.decorate(v_a, 33 /* Binding */, {0});
    m.decorate(v_b, 34 /* DescriptorSet */, {0}); m.decorate(v_b, 33 /* Binding */, {1});
    m.decorate(v_c, 34 /* DescriptorSet */, {0}); m.decorate(v_c, 33 /* Binding */, {2});

    uint32_t fn_main = m.id();
    m.entry_compute(fn_main, "main", v_gid);
    m.local_size(fn_main, 256, 1, 1);

    m.fn_start(t_void, fn_main, t_fn);
    uint32_t l_entry = m.id(), l_then = m.id(), l_end = m.id();
    m.label(l_entry);
    uint32_t gid = m.load(t_v3u, v_gid);
    uint32_t i = m.comp_extract(t_u32, gid, 0);
    uint32_t pn = m.access_chain(p_pc_u32, v_pc, {c0});
    uint32_t n = m.load(t_u32, pn);
    uint32_t cond = m.uless(t_bool, i, n);
    m.selection_merge(l_end);
    m.branch_cond(cond, l_then, l_end);

    m.label(l_then);
    uint32_t pa = m.access_chain(p_uni_f32, v_a, {c0, i});
    uint32_t pb = m.access_chain(p_uni_f32, v_b, {c0, i});
    uint32_t pc = m.access_chain(p_uni_f32, v_c, {c0, i});
    uint32_t fa = m.load(t_f32, pa);
    uint32_t fb = m.load(t_f32, pb);
    uint32_t fc = m.fadd(t_f32, fa, fb);
    m.store(pc, fc);
    m.branch(l_end);

    m.label(l_end);
    m.ret();
    m.fn_end();
    return m.build();
}

// C[row*N + col] = sum_{t=0..K-1} A[row*K + t] * B[t*N + col]
// bindings 0/1/2 = A/B/C, push constants: uint32_t M, N, K
inline std::vector<uint32_t> emit_matmul() {
    Module m;
    m.cap(1 /* Shader */);
    m.memory_model_glsl();

    uint32_t t_void = m.type_void();
    uint32_t t_bool = m.type_bool();
    uint32_t t_u32  = m.type_u32();
    uint32_t t_f32  = m.type_f32();
    uint32_t t_v3u  = m.type_v3(t_u32);
    uint32_t t_arr  = m.type_rt_array(t_f32);
    uint32_t t_buf  = m.type_struct({t_arr});
    uint32_t t_pc   = m.type_struct({t_u32, t_u32, t_u32});
    uint32_t t_fn   = m.type_fn(t_void);

    uint32_t p_in_v3u  = m.type_ptr(1 /* Input */, t_v3u);
    uint32_t p_uni_buf = m.type_ptr(2 /* Uniform */, t_buf);
    uint32_t p_uni_f32 = m.type_ptr(2 /* Uniform */, t_f32);
    uint32_t p_pc_str  = m.type_ptr(9 /* PushConstant */, t_pc);
    uint32_t p_pc_u32  = m.type_ptr(9 /* PushConstant */, t_u32);
    uint32_t p_fn_u32  = m.type_ptr(7 /* Function */, t_u32);
    uint32_t p_fn_f32  = m.type_ptr(7 /* Function */, t_f32);

    uint32_t c0 = m.const_u32(t_u32, 0);
    uint32_t c1 = m.const_u32(t_u32, 1);
    uint32_t c2 = m.const_u32(t_u32, 2);
    uint32_t cf0 = m.const_f32(t_f32, 0.0f);

    uint32_t v_gid = m.var_global(p_in_v3u, 1);
    uint32_t v_a   = m.var_global(p_uni_buf, 2);
    uint32_t v_b   = m.var_global(p_uni_buf, 2);
    uint32_t v_c   = m.var_global(p_uni_buf, 2);
    uint32_t v_pc  = m.var_global(p_pc_str, 9);

    m.decorate(v_gid, 11, {28});
    m.decorate(t_arr, 6, {4});
    m.decorate(t_buf, 3);
    m.member_decorate(t_buf, 0, 35, 0);
    m.decorate(t_pc, 2);
    m.member_decorate(t_pc, 0, 35, 0);
    m.member_decorate(t_pc, 1, 35, 4);
    m.member_decorate(t_pc, 2, 35, 8);
    m.decorate(v_a, 34, {0}); m.decorate(v_a, 33, {0});
    m.decorate(v_b, 34, {0}); m.decorate(v_b, 33, {1});
    m.decorate(v_c, 34, {0}); m.decorate(v_c, 33, {2});

    uint32_t fn_main = m.id();
    m.entry_compute(fn_main, "main", v_gid);
    m.local_size(fn_main, 16, 16, 1);

    m.fn_start(t_void, fn_main, t_fn);
    uint32_t l_entry = m.id(), l_then = m.id(), l_lhead = m.id(),
             l_lbody = m.id(), l_lcont = m.id(), l_lmerge = m.id(), l_end = m.id();
    m.label(l_entry);
    uint32_t vt = m.var_local(p_fn_u32);
    uint32_t vs = m.var_local(p_fn_f32);

    uint32_t gid = m.load(t_v3u, v_gid);
    uint32_t col = m.comp_extract(t_u32, gid, 0);
    uint32_t row = m.comp_extract(t_u32, gid, 1);

    uint32_t M = m.load(t_u32, m.access_chain(p_pc_u32, v_pc, {c0}));
    uint32_t N = m.load(t_u32, m.access_chain(p_pc_u32, v_pc, {c1}));
    uint32_t K = m.load(t_u32, m.access_chain(p_pc_u32, v_pc, {c2}));

    uint32_t ok_r = m.uless(t_bool, row, M);
    uint32_t ok_c = m.uless(t_bool, col, N);
    uint32_t in_b = m.logical_and(t_bool, ok_r, ok_c);
    m.selection_merge(l_end);
    m.branch_cond(in_b, l_then, l_end);

    m.label(l_then);
    m.store(vt, c0);
    m.store(vs, cf0);
    uint32_t rowK = m.imul(t_u32, row, K);
    m.branch(l_lhead);

    m.label(l_lhead);
    uint32_t t = m.load(t_u32, vt);
    uint32_t lcond = m.uless(t_bool, t, K);
    m.loop_merge(l_lmerge, l_lcont);
    m.branch_cond(lcond, l_lbody, l_lmerge);

    m.label(l_lbody);
    uint32_t idxA = m.iadd(t_u32, rowK, t);
    uint32_t tN   = m.imul(t_u32, t, N);
    uint32_t idxB = m.iadd(t_u32, tN, col);
    uint32_t fa = m.load(t_f32, m.access_chain(p_uni_f32, v_a, {c0, idxA}));
    uint32_t fb = m.load(t_f32, m.access_chain(p_uni_f32, v_b, {c0, idxB}));
    uint32_t prod = m.fmul(t_f32, fa, fb);
    uint32_t cur_s = m.load(t_f32, vs);
    m.store(vs, m.fadd(t_f32, cur_s, prod));
    m.branch(l_lcont);

    m.label(l_lcont);
    m.store(vt, m.iadd(t_u32, m.load(t_u32, vt), c1));
    m.branch(l_lhead);

    m.label(l_lmerge);
    uint32_t rowN = m.imul(t_u32, row, N);
    uint32_t idxC = m.iadd(t_u32, rowN, col);
    m.store(m.access_chain(p_uni_f32, v_c, {c0, idxC}), m.load(t_f32, vs));
    m.branch(l_end);

    m.label(l_end);
    m.ret();
    m.fn_end();
    return m.build();
}

} // namespace ugpu::spirv
