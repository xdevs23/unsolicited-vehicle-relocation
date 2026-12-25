// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_bvh_node::{BoxHitOrder, BvhNode};
use crate::lift_vop_ext::{emit_bin, emit_cmp, emit_sel};
use crate::lift_vop3_bit_and_cvt::unpack_f16x2_as_f32;

pub(crate) const INVALID_NODE_ID: u64 = 0xFFFF_FFFF;
const TRI_VERTEX_COUNT: usize = 5;
const TRI_VERTEX_STRIDE_BYTES: u32 = 12;
const TRI_ID_OFFSET_BYTES: u32 = 60;
const TRI_ID_BITS_PER_TRIANGLE: u64 = 8;
const TRI_BARYCENTRIC_SOURCE_BITS: u64 = 2;
const TRI_BARYCENTRIC_SOURCE_MASK: u64 = (1 << TRI_BARYCENTRIC_SOURCE_BITS) - 1;
const BOX_CHILDREN_BYTES: u32 = 16;
const BOX16_AABB_STRIDE_BYTES: u32 = 12;
const BOX32_AABB_STRIDE_BYTES: u32 = 24;

pub(crate) type Vec3 = [ValueId; 3];

pub(crate) struct RayInputs {
    pub(crate) node_ptr_lo: ValueId,
    pub(crate) node_ptr_hi: Option<ValueId>,
    pub(crate) extent: ValueId,
    pub(crate) origin: Vec3,
    pub(crate) dir: Vec3,
    pub(crate) inv_dir: Vec3,
}

pub(crate) struct BvhEmit<'a, 'b> {
    pub(crate) ctx: &'a mut LiftContext<'b>,
    pub(crate) block: BlockId,
    pub(crate) coherent: bool,
}

impl BvhEmit<'_, '_> {
    pub(crate) fn emit(&mut self, ty: IrType, op: IrOp) -> ValueId {
        self.ctx.ssa.emit(self.block, ty, op)
    }

    pub(crate) fn const_u32(&mut self, val: u64) -> ValueId {
        self.ctx.ssa.emit_const(ScalarType::U32, val)
    }

    fn const_f32(&mut self, val: f32) -> ValueId {
        self.ctx
            .ssa
            .emit_const(ScalarType::F32, u64::from(val.to_bits()))
    }

    fn fbin(&mut self, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        emit_bin(self.ctx, self.block, ScalarType::F32, op, lhs, rhs)
    }

    pub(crate) fn ubin(&mut self, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        emit_bin(self.ctx, self.block, ScalarType::U32, op, lhs, rhs)
    }

    pub(crate) fn cmp(&mut self, pred: ComparePredicate, lhs: ValueId, rhs: ValueId) -> ValueId {
        emit_cmp(self.ctx, self.block, pred, lhs, rhs)
    }

    pub(crate) fn sel(
        &mut self,
        scalar: ScalarType,
        cond: ValueId,
        t: ValueId,
        f: ValueId,
    ) -> ValueId {
        emit_sel(self.ctx, self.block, scalar, cond, t, f)
    }

    pub(crate) fn sel_u32x4(
        &mut self,
        cond: ValueId,
        t: [ValueId; 4],
        f: [ValueId; 4],
    ) -> [ValueId; 4] {
        [
            self.sel(ScalarType::U32, cond, t[0], f[0]),
            self.sel(ScalarType::U32, cond, t[1], f[1]),
            self.sel(ScalarType::U32, cond, t[2], f[2]),
            self.sel(ScalarType::U32, cond, t[3], f[3]),
        ]
    }

    fn and_all(&mut self, first: ValueId, rest: &[ValueId]) -> ValueId {
        let mut acc = first;
        for &cond in rest {
            acc = emit_bin(
                self.ctx,
                self.block,
                ScalarType::Bool,
                BinaryOp::BitAnd,
                acc,
                cond,
            );
        }
        acc
    }

    fn negate_if(&mut self, cond: ValueId, value: ValueId) -> ValueId {
        let neg = self.emit(
            IrType::Scalar(ScalarType::F32),
            IrOp::Unary {
                op: UnaryOp::Neg,
                value,
            },
        );
        self.sel(ScalarType::F32, cond, neg, value)
    }

    pub(crate) fn unpack_f16x2(&mut self, packed: ValueId) -> (ValueId, ValueId) {
        unpack_f16x2_as_f32(self.ctx, self.block, packed)
    }

    fn load_f32(&mut self, node: BvhNode, delta: u32) -> ValueId {
        let raw = self.load_node_u32(node, delta);
        self.ctx
            .emit_bitcast(self.block, IrType::Scalar(ScalarType::F32), raw)
    }

    fn load_vec3(&mut self, node: BvhNode, delta: u32) -> Vec3 {
        [
            self.load_f32(node, delta),
            self.load_f32(node, delta + 4),
            self.load_f32(node, delta + 8),
        ]
    }

    fn sel_vec3(&mut self, cond: ValueId, t: Vec3, f: Vec3) -> Vec3 {
        std::array::from_fn(|axis| self.sel(ScalarType::F32, cond, t[axis], f[axis]))
    }

    fn load_triangle_vertices(&mut self, node: BvhNode, node_type: ValueId) -> [Vec3; 3] {
        let mut offset = 0;
        let [v0, v1, v2, v3, v4]: [Vec3; TRI_VERTEX_COUNT] = std::array::from_fn(|_| {
            let vertex = self.load_vec3(node, offset);
            offset += TRI_VERTEX_STRIDE_BYTES;
            vertex
        });
        let [is_tri0, is_tri1, is_tri2] = [0u64, 1, 2].map(|kind| {
            let kind = self.const_u32(kind);
            self.cmp(ComparePredicate::Eq, node_type, kind)
        });
        let first_in_pair = self.sel_vec3(is_tri1, v1, v0);
        let in_first_pair = self.or(is_tri0, is_tri1);
        let second_of_tri3 = self.sel_vec3(is_tri2, v3, v4);
        let second_of_tri123 = self.sel_vec3(is_tri1, v3, second_of_tri3);
        let third_of_tri23 = self.sel_vec3(is_tri2, v4, v0);
        [
            self.sel_vec3(in_first_pair, first_in_pair, v2),
            self.sel_vec3(is_tri0, v1, second_of_tri123),
            self.sel_vec3(in_first_pair, v2, third_of_tri23),
        ]
    }

    fn or(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        emit_bin(
            self.ctx,
            self.block,
            ScalarType::Bool,
            BinaryOp::BitOr,
            lhs,
            rhs,
        )
    }

    fn select_barycentrics(
        &mut self,
        node: BvhNode,
        node_type: ValueId,
        numerators: Vec3,
    ) -> [ValueId; 2] {
        let id_word = self.load_node_u32(node, TRI_ID_OFFSET_BYTES);
        let bits_per_triangle = self.const_u32(TRI_ID_BITS_PER_TRIANGLE);
        let triangle_shift = self.ubin(BinaryOp::Mul, node_type, bits_per_triangle);
        let i_sources = self.ubin(BinaryOp::ShrLogical, id_word, triangle_shift);
        let source_bits = self.const_u32(TRI_BARYCENTRIC_SOURCE_BITS);
        let j_sources = self.ubin(BinaryOp::ShrLogical, i_sources, source_bits);
        [i_sources, j_sources].map(|sources| {
            let source_mask = self.const_u32(TRI_BARYCENTRIC_SOURCE_MASK);
            let source = self.ubin(BinaryOp::BitAnd, sources, source_mask);
            let [is_first, is_second] = [0u64, 1].map(|vertex| {
                let vertex = self.const_u32(vertex);
                self.cmp(ComparePredicate::Eq, source, vertex)
            });
            let second_or_third =
                self.sel(ScalarType::F32, is_second, numerators[1], numerators[2]);
            self.sel(ScalarType::F32, is_first, numerators[0], second_or_third)
        })
    }

    fn vec3_sub(&mut self, a: Vec3, b: Vec3) -> Vec3 {
        [
            self.fbin(BinaryOp::Sub, a[0], b[0]),
            self.fbin(BinaryOp::Sub, a[1], b[1]),
            self.fbin(BinaryOp::Sub, a[2], b[2]),
        ]
    }

    fn vec3_dot(&mut self, a: Vec3, b: Vec3) -> ValueId {
        let px = self.fbin(BinaryOp::Mul, a[0], b[0]);
        let py = self.fbin(BinaryOp::Mul, a[1], b[1]);
        let pz = self.fbin(BinaryOp::Mul, a[2], b[2]);
        let xy = self.fbin(BinaryOp::Add, px, py);
        self.fbin(BinaryOp::Add, xy, pz)
    }

    fn cross_axis(&mut self, a0: ValueId, b1: ValueId, a1: ValueId, b0: ValueId) -> ValueId {
        let p0 = self.fbin(BinaryOp::Mul, a0, b1);
        let p1 = self.fbin(BinaryOp::Mul, a1, b0);
        self.fbin(BinaryOp::Sub, p0, p1)
    }

    fn vec3_cross(&mut self, a: Vec3, b: Vec3) -> Vec3 {
        [
            self.cross_axis(a[1], b[2], a[2], b[1]),
            self.cross_axis(a[2], b[0], a[0], b[2]),
            self.cross_axis(a[0], b[1], a[1], b[0]),
        ]
    }

    pub(crate) fn intersect_triangle(
        &mut self,
        node: BvhNode,
        node_type: ValueId,
        ray: &RayInputs,
    ) -> [ValueId; 4] {
        let [v0, v1, v2] = self.load_triangle_vertices(node, node_type);

        let e1 = self.vec3_sub(v1, v0);
        let e2 = self.vec3_sub(v2, v0);
        let s = self.vec3_sub(ray.origin, v0);
        let p = self.vec3_cross(ray.dir, e2);
        let t_denom = self.vec3_dot(e1, p);
        let q = self.vec3_cross(s, e1);
        let t_num = self.vec3_dot(e2, q);
        let second_num = self.vec3_dot(s, p);
        let third_num = self.vec3_dot(ray.dir, q);

        let f0 = self.const_f32(0.0);
        let is_neg = self.cmp(ComparePredicate::OrderedLt, t_denom, f0);
        let is_nz = self.cmp(ComparePredicate::OrderedNe, t_denom, f0);
        let abs_denom = self.negate_if(is_neg, t_denom);
        let s_t = self.negate_if(is_neg, t_num);
        let s_second = self.negate_if(is_neg, second_num);
        let s_third = self.negate_if(is_neg, third_num);
        let s_sum = self.fbin(BinaryOp::Add, s_second, s_third);
        let max_t = self.fbin(BinaryOp::Mul, ray.extent, abs_denom);

        let checks = [
            self.cmp(ComparePredicate::OrderedGe, s_second, f0),
            self.cmp(ComparePredicate::OrderedGe, s_third, f0),
            self.cmp(ComparePredicate::OrderedLe, s_sum, abs_denom),
            self.cmp(ComparePredicate::OrderedGe, s_t, f0),
            self.cmp(ComparePredicate::OrderedLe, s_t, max_t),
        ];
        let hit = self.and_all(is_nz, &checks);

        let without_second = self.fbin(BinaryOp::Sub, t_denom, second_num);
        let first_num = self.fbin(BinaryOp::Sub, without_second, third_num);
        let [i_num, j_num] =
            self.select_barycentrics(node, node_type, [first_num, second_num, third_num]);

        let u32_ty = IrType::Scalar(ScalarType::U32);
        let hit_vals = [
            self.ctx.emit_bitcast(self.block, u32_ty, t_num),
            self.ctx.emit_bitcast(self.block, u32_ty, t_denom),
            self.ctx.emit_bitcast(self.block, u32_ty, i_num),
            self.ctx.emit_bitcast(self.block, u32_ty, j_num),
        ];
        let miss_vals = [
            self.const_u32(u64::from(f32::INFINITY.to_bits())),
            self.const_u32(u64::from(1.0_f32.to_bits())),
            self.const_u32(0),
            self.const_u32(0),
        ];
        self.sel_u32x4(hit, hit_vals, miss_vals)
    }

    fn test_box_slab(
        &mut self,
        child_ptr: ValueId,
        bmin: Vec3,
        bmax: Vec3,
        ray: &RayInputs,
    ) -> (ValueId, ValueId) {
        let slab: [(ValueId, ValueId); 3] = std::array::from_fn(|axis| {
            let d0 = self.fbin(BinaryOp::Sub, bmin[axis], ray.origin[axis]);
            let d1 = self.fbin(BinaryOp::Sub, bmax[axis], ray.origin[axis]);
            let t0 = self.fbin(BinaryOp::Mul, d0, ray.inv_dir[axis]);
            let t1 = self.fbin(BinaryOp::Mul, d1, ray.inv_dir[axis]);
            (
                self.fbin(BinaryOp::Min, t0, t1),
                self.fbin(BinaryOp::Max, t0, t1),
            )
        });
        let f0 = self.const_f32(0.0);
        let t_enter = self.fbin(BinaryOp::Max, slab[0].0, slab[1].0);
        let t_enter = self.fbin(BinaryOp::Max, t_enter, slab[2].0);
        let t_enter = self.fbin(BinaryOp::Max, t_enter, f0);
        let t_exit = self.fbin(BinaryOp::Min, slab[0].1, slab[1].1);
        let t_exit = self.fbin(BinaryOp::Min, t_exit, slab[2].1);
        let t_exit = self.fbin(BinaryOp::Min, t_exit, ray.extent);

        let invalid = self.const_u32(INVALID_NODE_ID);
        let ptr_ok = self.cmp(ComparePredicate::Ne, child_ptr, invalid);
        let checks = [
            self.cmp(ComparePredicate::OrderedLe, bmin[0], bmax[0]),
            self.cmp(ComparePredicate::OrderedLe, bmin[1], bmax[1]),
            self.cmp(ComparePredicate::OrderedLe, bmin[2], bmax[2]),
            self.cmp(ComparePredicate::OrderedLe, t_enter, t_exit),
        ];
        let hit = self.and_all(ptr_ok, &checks);

        let inf = self.const_f32(f32::INFINITY);
        let key = self.sel(ScalarType::F32, hit, t_enter, inf);
        let out_ptr = self.sel(ScalarType::U32, hit, child_ptr, invalid);
        (key, out_ptr)
    }

    fn order_box_hits(
        &mut self,
        order: BoxHitOrder,
        keys: [ValueId; 4],
        ptrs: [ValueId; 4],
    ) -> [ValueId; 4] {
        match order {
            BoxHitOrder::NearestFirst => self.sort_box_hits(keys, ptrs),
            BoxHitOrder::ChildSlots => ptrs,
            BoxHitOrder::NearestFirstIf(is_sorted) => {
                let sorted = self.sort_box_hits(keys, ptrs);
                self.sel_u32x4(is_sorted, sorted, ptrs)
            }
        }
    }

    fn sort_box_hits(&mut self, mut keys: [ValueId; 4], mut ptrs: [ValueId; 4]) -> [ValueId; 4] {
        for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
            let swap = self.cmp(ComparePredicate::OrderedGt, keys[a], keys[b]);
            let (ka, kb) = (
                self.sel(ScalarType::F32, swap, keys[b], keys[a]),
                self.sel(ScalarType::F32, swap, keys[a], keys[b]),
            );
            let (pa, pb) = (
                self.sel(ScalarType::U32, swap, ptrs[b], ptrs[a]),
                self.sel(ScalarType::U32, swap, ptrs[a], ptrs[b]),
            );
            (keys[a], keys[b], ptrs[a], ptrs[b]) = (ka, kb, pa, pb);
        }
        ptrs
    }

    fn intersect_box_children(
        &mut self,
        node: BvhNode,
        order: BoxHitOrder,
        ray: &RayInputs,
        stride: u32,
        mut load_aabb: impl FnMut(&mut Self, u32) -> (Vec3, Vec3),
    ) -> [ValueId; 4] {
        let hits: [(ValueId, ValueId); 4] = [0u32, 1, 2, 3].map(|child| {
            let ptr = self.load_node_u32(node, child * 4);
            let (bmin, bmax) = load_aabb(self, BOX_CHILDREN_BYTES + child * stride);
            self.test_box_slab(ptr, bmin, bmax, ray)
        });
        let keys = hits.map(|(key, _)| key);
        let ptrs = hits.map(|(_, ptr)| ptr);
        self.order_box_hits(order, keys, ptrs)
    }

    pub(crate) fn intersect_box16(
        &mut self,
        node: BvhNode,
        order: BoxHitOrder,
        ray: &RayInputs,
    ) -> [ValueId; 4] {
        self.intersect_box_children(node, order, ray, BOX16_AABB_STRIDE_BYTES, |e, off| {
            let w0 = e.load_node_u32(node, off);
            let w1 = e.load_node_u32(node, off + 4);
            let w2 = e.load_node_u32(node, off + 8);
            let (min_x, min_y) = e.unpack_f16x2(w0);
            let (min_z, max_x) = e.unpack_f16x2(w1);
            let (max_y, max_z) = e.unpack_f16x2(w2);
            ([min_x, min_y, min_z], [max_x, max_y, max_z])
        })
    }

    pub(crate) fn intersect_box32(
        &mut self,
        node: BvhNode,
        order: BoxHitOrder,
        ray: &RayInputs,
    ) -> [ValueId; 4] {
        self.intersect_box_children(node, order, ray, BOX32_AABB_STRIDE_BYTES, |e, off| {
            (e.load_vec3(node, off), e.load_vec3(node, off + 12))
        })
    }
}
