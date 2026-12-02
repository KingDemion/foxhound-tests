//! Raise the on-chip I/O of a merged ES/GS. The hardware passes the
//! primitive's vertex offsets in VGPRs and counts GS lanes in the merged
//! wave header. On the host a GS invocation already has its own primitive.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand, Valu};
use crate::ir::{self, EXEC, Exit, Inst, M0, Program, Reg, Value};
use crate::native::GeometryIo;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ring {
    pub ops: BTreeMap<usize, Op>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Op {
    Read { vertex: u8, words: Vec<u32> },
    Write(Vec<(u32, Value)>),
    Emit { cut: bool },
    Cut,
    Done,
}

fn unsupported(offset: usize, what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset, what }
}

/// Recognise the straight-line, single-stream on-chip ring ABI. Keep
/// ordinary instructions and resource references as SSA. Remove the
/// address and packet setup only after proving which I/O it serves.
pub(crate) fn raise(p: &mut Program, io: &GeometryIo) -> Result<(), ShaderError> {
    let [block] = p.blocks.as_slice() else {
        return Err(unsupported(0, "control flow in a native geometry shader"));
    };
    if block.exit != Exit::End || io.instances != 1 || !(1..=1024).contains(&io.max_vertices) {
        return Err(unsupported(0, "native geometry invocation settings"));
    }
    let stride = io.vertex_stride;
    if !(4..=128).contains(&stride) || !stride.is_multiple_of(4) {
        return Err(unsupported(0, "native geometry vertex stride"));
    }

    let mut analysis = Analysis {
        defs: block
            .insts
            .iter()
            .flat_map(|i| i.writes.iter().map(move |&(_, v)| (v, i)))
            .collect(),
        inputs: p.inputs.iter().map(|&(r, v)| (r, v)).collect(),
        setup: HashSet::new(),
    };
    let header = packet_prefix(&block.insts, p.wave64, &analysis);
    let mut ops = BTreeMap::new();
    let mut emit_count = 0;
    let mut output_base = None;
    let mut pending = false;
    for inst in &block.insts[header..] {
        let at = inst.machine.offset;
        if inst
            .writes
            .iter()
            .any(|&(r, _)| matches!(r, Reg::S(EXEC | 127)))
        {
            return Err(unsupported(
                at,
                "an EXEC change in a native geometry shader",
            ));
        }
        let op = match &inst.fields {
            Fields::Ds {
                addr,
                data,
                offset0,
                offset1,
                gds: false,
                ..
            } => {
                let address = addr
                    .and_then(|o| operand(inst, o))
                    .ok_or(unsupported(at, "a native geometry ring address"))?;
                let name = inst.name();
                let pair = [u32::from(*offset0), u32::from(*offset1)];
                let words = match name {
                    "ds_read_b32" | "ds_write_b32" => {
                        let offset = pair[0] | pair[1] << 8;
                        if !offset.is_multiple_of(4) {
                            return Err(unsupported(at, "an unaligned geometry ring access"));
                        }
                        vec![offset / 4]
                    }
                    "ds_read2_b32" | "ds_write2_b32" => pair.to_vec(),
                    _ => {
                        return Err(unsupported(
                            at,
                            "an LDS operation in a native geometry shader",
                        ));
                    }
                };
                match name {
                    "ds_read_b32" | "ds_read2_b32" => {
                        let vertex = analysis
                            .vertex(address)
                            .ok_or(unsupported(at, "a native geometry input address"))?;
                        Op::Read { vertex, words }
                    }
                    _ => {
                        if let Some(base) = output_base {
                            if base != address {
                                return Err(unsupported(at, "varying geometry output addresses"));
                            }
                        } else {
                            analysis
                                .output_base(address, 4 * stride * io.max_vertices, p.wave64)
                                .ok_or(unsupported(at, "a native geometry output address"))?;
                            output_base = Some(address);
                        }
                        let first = emit_count * stride;
                        let outputs = words
                            .into_iter()
                            .zip(data)
                            .map(|(word, o)| {
                                let value = operand(inst, *o)?;
                                (first..first + stride)
                                    .contains(&word)
                                    .then(|| (word - first, value))
                            })
                            .collect::<Option<_>>()
                            .ok_or(unsupported(
                                at,
                                "an output outside the next geometry vertex",
                            ))?;
                        pending = true;
                        Op::Write(outputs)
                    }
                }
            }
            Fields::Sopp { imm } if inst.name() == "s_sendmsg" => match imm {
                0x22 | 0x32 if emit_count < io.max_vertices => {
                    emit_count += 1;
                    pending = false;
                    Op::Emit { cut: *imm == 0x32 }
                }
                0x12 => Op::Cut,
                0x03 => Op::Done,
                _ => return Err(unsupported(at, "a native geometry message")),
            },
            Fields::Exp { .. } | Fields::Ds { .. } => {
                return Err(unsupported(at, "a native geometry export"));
            }
            _ if matches!(inst.name(), "s_barrier" | "s_sendmsghalt") => {
                return Err(unsupported(at, "a native geometry wave operation"));
            }
            _ => continue,
        };
        ops.insert(at, op);
    }
    if pending || emit_count == 0 {
        return Err(unsupported(
            0,
            "an incomplete native geometry output stream",
        ));
    }

    // M0 carries the GS packet's LDS bound. None of the raised messages
    // needs it, and a write of that bound has no other side effects.
    for inst in &block.insts {
        if inst.name() == "s_mov_b32" && inst.write(Reg::S(M0)).is_some() {
            analysis.setup.insert(inst.machine.offset);
            if let Some(source) = source(inst, 0).and_then(|o| operand(inst, o))
                && let Some(extract) = analysis.defs.get(&source)
                && matches!(extract.name(), "s_bfe_u32" | "s_bfe_i32")
            {
                analysis.setup.insert(extract.machine.offset);
            }
        }
    }
    let setup = analysis.setup;
    let real_reads: Vec<_> = block
        .insts
        .iter()
        .map(|i| ir::operand_reads(p, i))
        .collect();
    let block = &mut p.blocks[0];
    let prefix_values: Vec<_> = block.insts[..header]
        .iter()
        .flat_map(|i| &i.writes)
        .copied()
        .collect();
    if header != 0 {
        // The recognised prefix installs exactly the lanes with a GS
        // invocation. DXIL already starts with those invocations active.
        p.inputs.extend(
            block.insts[header - 1]
                .writes
                .iter()
                .filter(|(r, _)| matches!(r, Reg::S(EXEC | 127)))
                .copied(),
        );
    }
    let mut live = HashSet::new();
    for (inst, actual) in block.insts[header..]
        .iter_mut()
        .zip(&real_reads[header..])
        .rev()
    {
        let op = ops.get(&inst.machine.offset);
        let overwrite = full_vector_write(inst);
        inst.reads.retain(|&(reg, value)| {
            if overwrite && matches!(reg, Reg::V(_)) && !actual.contains(&reg) {
                return false;
            }
            match op {
                Some(Op::Read { .. }) => matches!(reg, Reg::S(EXEC | 127)),
                Some(Op::Write(words)) => {
                    matches!(reg, Reg::S(EXEC | 127)) || words.iter().any(|&(_, v)| v == value)
                }
                Some(_) => false,
                None => true,
            }
        });
        if !setup.contains(&inst.machine.offset) || inst.writes.iter().any(|w| live.contains(&w.1))
        {
            live.extend(inst.reads.iter().map(|r| r.1));
        }
    }
    if prefix_values
        .iter()
        .any(|&(r, v)| live.contains(&v) && !p.inputs.contains(&(r, v)))
    {
        return Err(unsupported(
            0,
            "a geometry packet value used outside its prologue",
        ));
    }
    block.insts.drain(..header);
    block.insts.retain(|inst| {
        !setup.contains(&inst.machine.offset) || inst.writes.iter().any(|w| live.contains(&w.1))
    });
    p.inputs.retain(|&(_, v)| live.contains(&v));
    if let Some(inst) = block.insts.iter().find(|inst| {
        let operands = match &inst.fields {
            Fields::Sop { src, .. } => src.as_slice(),
            Fields::Valu(v) if v.dpp.is_none() => v.src.as_slice(),
            Fields::Valu(_) => return true,
            _ => &[],
        };
        operands.iter().any(|o| {
            matches!(
                o,
                Operand::Scalar {
                    code: EXEC | 127,
                    ..
                }
            )
        }) || inst.name().starts_with("v_mbcnt_")
            || inst.name().starts_with("v_permlane")
            || matches!(
                inst.name(),
                "v_readfirstlane_b32" | "v_readlane_b32" | "v_writelane_b32"
            )
    }) {
        return Err(unsupported(
            inst.machine.offset,
            "a wave operation in a native geometry shader",
        ));
    }
    if p.inputs
        .iter()
        .any(|&(r, _)| matches!(r, Reg::V(_) | Reg::S(0..=3)))
    {
        return Err(unsupported(
            0,
            "a geometry packet input used as shader data",
        ));
    }
    p.geometry = Some(Ring { ops });
    Ok(())
}

/// These operations replace the whole destination with EXEC set. Other
/// vector operations can read the old dword for reasons besides EXEC,
/// including accumulating, writing one half, or indexed writes.
fn full_vector_write(inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    v.dpp.is_none()
        && v.sdwa
            .is_none_or(|sd| sd.dst_sel == 6 || sd.dst_unused != 2)
        && matches!(
            inst.name(),
            "v_and_b32"
                | "v_cndmask_b32"
                | "v_cvt_f32_u32"
                | "v_fma_f32"
                | "v_lshlrev_b32"
                | "v_lshrrev_b32"
                | "v_mad_u32_u24"
                | "v_mbcnt_lo_u32_b32"
                | "v_mbcnt_hi_u32_b32"
                | "v_med3_f32"
                | "v_mov_b32"
                | "v_mul_f32"
                | "v_mul_legacy_f32"
                | "v_rcp_iflag_f32"
                | "v_rsq_f32"
                | "v_sub_f32"
        )
}

fn source(inst: &Inst, index: usize) -> Option<Operand> {
    match &inst.fields {
        Fields::Sop { src, .. } => src.get(index).copied(),
        Fields::Valu(v) => v.src.get(index).copied(),
        _ => None,
    }
}

fn operand(inst: &Inst, o: Operand) -> Option<Value> {
    match o {
        Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

fn constant(o: Operand) -> Option<u32> {
    match o {
        Operand::Literal(k) => Some(k),
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some(0u32.wrapping_sub(u32::from(c - 192))),
        _ => None,
    }
}

fn packet_prefix(insts: &[Inst], wave64: bool, a: &Analysis<'_>) -> usize {
    let [extract, mask, compare, select, ..] = insts else {
        return 0;
    };
    let src = |i: &Inst, n| source(i, n).and_then(|o| operand(i, o));
    let k = |i: &Inst, n| source(i, n).and_then(constant);
    let count = src(mask, 0);
    let is_packet = wave64
        && matches!(extract.name(), "s_bfe_i32" | "s_bfe_u32")
        && a.is_input(src(extract, 0), Reg::S(3))
        && k(extract, 1) == Some(0x0008_0008)
        && mask.name() == "s_bfm_b64"
        && count.is_some_and(|v| {
            extract
                .writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && w == v)
        })
        && k(mask, 1) == Some(0)
        && compare.name() == "s_cmp_eq_u32"
        && src(compare, 0) == count
        && k(compare, 1) == Some(64)
        && select.name() == "s_cselect_b64"
        && k(select, 0) == Some(u32::MAX)
        && mask
            .write(Reg::S(EXEC))
            .is_some_and(|v| src(select, 1) == Some(v))
        && mask.write(Reg::S(127)).is_some()
        && select.write(Reg::S(EXEC)).is_some()
        && select.write(Reg::S(127)).is_some();
    if is_packet { 4 } else { 0 }
}

struct Analysis<'a> {
    defs: HashMap<Value, &'a Inst>,
    inputs: HashMap<Reg, Value>,
    setup: HashSet<usize>,
}

/// A projection of the packed offsets: shift one register and mask it.
struct PackedOffset {
    reg: u8,
    shift: i32,
    mask: u32,
}

impl PackedOffset {
    fn right(mut self, n: u32) -> Self {
        self.shift -= n as i32;
        self.mask >>= n;
        self
    }
}

impl<'a> Analysis<'a> {
    fn is_input(&self, value: Option<Value>, reg: Reg) -> bool {
        value.is_some_and(|v| self.inputs.get(&reg) == Some(&v))
    }

    fn take(&mut self, v: Value) -> Option<&'a Inst> {
        let inst = *self.defs.get(&v)?;
        self.setup.insert(inst.machine.offset);
        Some(inst)
    }

    fn number(&mut self, inst: &Inst, index: usize) -> Option<u32> {
        let o = source(inst, index)?;
        if let Some(k) = constant(o) {
            return Some(k);
        }
        let mov = self.take(operand(inst, o)?)?;
        (mov.name() == "s_mov_b32").then_some(())?;
        source(mov, 0).and_then(constant)
    }

    fn vertex(&mut self, v: Value) -> Option<u8> {
        let addr = self.packed_offset(v, 6)?;
        match (addr.reg, addr.shift, addr.mask) {
            (0, 2, 0x3fffc) => Some(0),
            (0, -14, 0x3fffc) => Some(1),
            (1, 2, 0x3fffc) => Some(2),
            _ => None,
        }
    }

    fn packed_offset(&mut self, v: Value, depth: u8) -> Option<PackedOffset> {
        if depth == 0 {
            return None;
        }
        for reg in [0, 1] {
            if self.is_input(Some(v), Reg::V(reg)) {
                return Some(PackedOffset {
                    reg,
                    shift: 0,
                    mask: u32::MAX,
                });
            }
        }
        let inst = self.take(v)?;
        let Fields::Valu(Valu {
            dpp: None,
            abs: 0,
            neg: 0,
            opsel: 0,
            clamp: false,
            omod: 0,
            sdwa,
            ..
        }) = &inst.fields
        else {
            return None;
        };
        let n = self.number(inst, 0)?;
        let mut addr = self.packed_offset(operand(inst, source(inst, 1)?)?, depth - 1)?;
        if let Some(sd) = sdwa {
            if sd.dst_sel != 6 || sd.src_sel[0] != 6 || sd.sext != 0 {
                return None;
            }
            match sd.src_sel[1] {
                4 => addr.mask &= 0xffff,
                5 => addr = addr.right(16),
                6 => {}
                _ => return None,
            }
        }
        match inst.name() {
            "v_and_b32" => addr.mask &= n,
            "v_lshrrev_b32" if n < 32 => addr = addr.right(n),
            "v_lshlrev_b32" if n < 32 => {
                addr.shift += n as i32;
                addr.mask <<= n;
            }
            _ => return None,
        }
        Some(addr)
    }

    fn output_base(&mut self, v: Value, bytes_per_lane: u32, wave64: bool) -> Option<()> {
        let mad = self.take(v)?;
        let arg = |i: &Inst, n| source(i, n).and_then(|o| operand(i, o));
        let k = |i: &Inst, n| source(i, n).and_then(constant);
        if mad.name() != "v_mad_u32_u24" || k(mad, 0) != Some(bytes_per_lane) {
            return None;
        }
        let mut count = self.take(arg(mad, 1)?)?;
        if wave64 {
            if count.name() != "v_mbcnt_hi_u32_b32" || k(count, 0) != Some(u32::MAX) {
                return None;
            }
            count = self.take(arg(count, 1)?)?;
        }
        if count.name() != "v_mbcnt_lo_u32_b32"
            || k(count, 0) != Some(u32::MAX)
            || k(count, 1) != Some(0)
        {
            return None;
        }
        let base = arg(mad, 2)?;
        if self.is_input(Some(base), Reg::S(2)) {
            return Some(());
        }
        let add = self.take(base)?;
        if add.name() != "s_add_i32" || !self.is_input(arg(add, 1), Reg::S(2)) {
            return None;
        }
        let shift = self.take(arg(add, 0)?)?;
        if shift.name() != "s_lshl_b32" || k(shift, 1) != Some(8) {
            return None;
        }
        let load = self.take(arg(shift, 0)?)?;
        // The console's internal table gives the base of the on-chip GS
        // output ring in 256-byte units.
        let Fields::Smem {
            base: Operand::Scalar { code, .. },
            offset: 0xb8,
            soffset: Operand::Scalar { code: NULL, .. },
            ..
        } = load.fields
        else {
            return None;
        };
        if load.name() != "s_load_dword" || !self.scalar_input(load.read(Reg::S(code))?, 8) {
            return None;
        }
        let high = self.take(load.read(Reg::S(code.checked_add(1)?))?)?;
        if high.name() != "s_and_b32" || k(high, 1) != Some(0xff) {
            return None;
        }
        self.scalar_input(arg(high, 0)?, 9).then_some(())
    }

    fn scalar_input(&mut self, value: Value, code: u8) -> bool {
        self.is_input(Some(value), Reg::S(code))
            || self.take(value).is_some_and(|i| {
                i.name() == "s_mov_b32"
                    && self.is_input(source(i, 0).and_then(|o| operand(i, o)), Reg::S(code))
            })
    }
}
