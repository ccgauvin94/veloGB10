//! `hy4::tp` — Tensor + Pipeline-linearised Expert + 128-aligned Vocabulary parallelism
//! (`TP = 1, 2, 3, 4, 6, 8`), Velo-Fabric RDMA transport (`Hy4Xport`), RoCEv2 shard planner (`ship`),
//! and lockstep coordinator (`launch`).

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::TcpStream;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Hy4TpOp {
    EnsureSlot { slot_idx: usize },
    Reset { slot_idx: usize },
    PrefillChunk {
        slot_idx: usize,
        tok_ids: Vec<u32>,
        history_tail: Vec<u32>,
        vis_pos_map: Option<Vec<i32>>,
        #[serde(skip)]
        vis_embeds_bf16: Option<Vec<u16>>,
        pos3_flat: Vec<i32>,
        #[serde(skip)]
        engram_raw: Vec<Vec<u16>>, // [4][T * 1536] sent as raw LE binary sidecar (0 JSON bloat!)
        #[serde(skip)]
        engram_ple: Vec<Vec<u8>>,  // [4][T] sent as raw binary sidecar
        compute_last_logits: bool,
    },
    DecodeOrVerify {
        slot_idx: usize,
        tok_ids: Vec<u32>,
        history_tail: Vec<u32>,
        #[serde(skip)]
        engram_raw: Vec<Vec<u16>>,
        #[serde(skip)]
        engram_ple: Vec<Vec<u8>>,
        record_h_prev: bool,
        use_graph: bool,
    },
    DecodeBatch {
        slot_indices: Vec<usize>,
        #[serde(default)]
        lane_counts: Vec<usize>,
        tok_ids: Vec<u32>,
        #[serde(skip)]
        engram_raw: Vec<Vec<u16>>,
        #[serde(skip)]
        engram_ple: Vec<Vec<u8>>,
        use_graph: bool,
    },
    VerifyTree {
        slot_idx: usize,
        tokens: Vec<u32>,
        parents: Vec<i32>,
        depths: Vec<i32>,
        anc_masks: Vec<u32>,
        pivot_slot: usize,
        #[serde(skip)]
        engram_raw: Vec<Vec<u16>>,
        #[serde(skip)]
        engram_ple: Vec<Vec<u8>>,
        use_graph: bool,
    },
    CommitTree {
        slot_idx: usize,
        base_pos: usize,
        path: Vec<usize>,
        committed_tokens: Vec<u32>,
    },
    Rollback { slot_idx: usize, keep_len: usize },
    DraftDfly {
        slot_idx: usize,
        anchor: u32,
        anchor_pos: usize,
        use_prev_hidden: bool,
        n_steps: usize,
        #[serde(default)]
        bsz_override: Option<usize>,
        temp: f32,
        top_p: f32,
        top_k: usize,
        min_p: f32,
        conf_threshold: f32,
        seed_base: u64,
        hist_tokens: Vec<i32>,
        rep_pen: f32,
        freq_pen: f32,
        pres_pen: f32,
    },
    DraftAltCont {
        slot_j: usize,
        prev_tok: u32,
        temp: f32,
        top_p: f32,
        top_k: usize,
        min_p: f32,
        verify_seed: u64,
        depth: usize,
    },
    GatherTopk { is_dfly: bool, rows: usize },
    LogSoftmaxStats { rows: usize, probe_ids: Vec<i32> },
    ApplySchemaMask { rows: usize, row_masks: Vec<Option<Vec<u32>>> },
    VmmBootAgree { digest: u64 },
    VmmPrepare { slot_idx: usize, keep: usize, want: usize, victims: Vec<usize> },
    VmmFork { src_slot: usize, dst_slot: usize, reuse: usize, want: usize, victims: Vec<usize> },
    PrefixCapture { slot_idx: usize, id: u64, keep_start: usize },
    PrefixRestore { slot_idx: usize, id: u64, keep_start: usize, target_len: usize },
    PrefixFork { src_slot: usize, dst_slot: usize, keep_len: usize },
    PrefixEvict { ids: Vec<u64> },
    Ping,
    Shutdown,
}

fn write_u16_slice_bin(w: &mut impl Write, s: &[u16]) -> Result<()> {
    let n = u32::try_from(s.len())?;
    w.write_all(&n.to_le_bytes())?;
    if !s.is_empty() {
        #[cfg(target_endian = "little")]
        {
            let bytes = unsafe {
                std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * std::mem::size_of::<u16>())
            };
            w.write_all(bytes)?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &v in s {
                w.write_all(&v.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

fn read_u16_vec_bin(r: &mut impl Read) -> Result<Vec<u16>> {
    let mut lb = [0u8; 4];
    r.read_exact(&mut lb)?;
    let n = u32::from_le_bytes(lb) as usize;
    ensure!(n <= 256 * 1024 * 1024, "hy4 tp binary u16 payload too large: {n}");
    let mut out = vec![0u16; n];
    if n > 0 {
        #[cfg(target_endian = "little")]
        {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * std::mem::size_of::<u16>())
            };
            r.read_exact(bytes)?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut b = [0u8; 2];
            for v in &mut out {
                r.read_exact(&mut b)?;
                *v = u16::from_le_bytes(b);
            }
        }
    }
    Ok(out)
}

fn write_u8_slice_bin(w: &mut impl Write, s: &[u8]) -> Result<()> {
    let n = u32::try_from(s.len())?;
    w.write_all(&n.to_le_bytes())?;
    if !s.is_empty() {
        w.write_all(s)?;
    }
    Ok(())
}

fn read_u8_vec_bin(r: &mut impl Read) -> Result<Vec<u8>> {
    let mut lb = [0u8; 4];
    r.read_exact(&mut lb)?;
    let n = u32::from_le_bytes(lb) as usize;
    ensure!(n <= 64 * 1024 * 1024, "hy4 tp binary u8 payload too large: {n}");
    let mut out = vec![0u8; n];
    if n > 0 {
        r.read_exact(&mut out)?;
    }
    Ok(out)
}

fn encode_sidecar(op: &Hy4TpOp) -> Result<Option<Vec<u8>>> {
    let (engram_raw, engram_ple, vis_opt) = match op {
        Hy4TpOp::PrefillChunk { engram_raw, engram_ple, vis_embeds_bf16, .. } => {
            (engram_raw.as_slice(), engram_ple.as_slice(), Some(vis_embeds_bf16.as_deref()))
        }
        Hy4TpOp::DecodeOrVerify { engram_raw, engram_ple, .. }
        | Hy4TpOp::DecodeBatch { engram_raw, engram_ple, .. }
        | Hy4TpOp::VerifyTree { engram_raw, engram_ple, .. } => {
            (engram_raw.as_slice(), engram_ple.as_slice(), None)
        }
        _ => return Ok(None),
    };
    let est = 16
        + engram_raw.iter().map(|v| 4 + v.len() * 2).sum::<usize>()
        + engram_ple.iter().map(|v| 4 + v.len()).sum::<usize>()
        + vis_opt.flatten().map_or(1, |v| 5 + v.len() * 2);
    let mut buf = Vec::with_capacity(est);
    buf.write_all(&u32::try_from(engram_raw.len())?.to_le_bytes())?;
    for v in engram_raw {
        write_u16_slice_bin(&mut buf, v)?;
    }
    buf.write_all(&u32::try_from(engram_ple.len())?.to_le_bytes())?;
    for v in engram_ple {
        write_u8_slice_bin(&mut buf, v)?;
    }
    if let Some(vis) = vis_opt {
        match vis {
            Some(v) => {
                buf.write_all(&[1u8])?;
                write_u16_slice_bin(&mut buf, v)?;
            }
            None => buf.write_all(&[0u8])?,
        }
    }
    Ok(Some(buf))
}

fn encode_hy4_frame(op: &Hy4TpOp) -> Result<Vec<u8>> {
    let json = serde_json::to_vec(op)?;
    let sidecar = encode_sidecar(op)?;
    let total = 4 + json.len() + sidecar.as_ref().map_or(0, Vec::len);
    let mut frame = Vec::with_capacity(total);
    frame.extend_from_slice(&(json.len() as u32).to_be_bytes());
    frame.extend_from_slice(&json);
    if let Some(sc) = sidecar {
        frame.extend_from_slice(&sc);
    }
    Ok(frame)
}

pub fn send_hy4_op(p: &mut TcpStream, op: &Hy4TpOp) -> Result<()> {
    let frame = encode_hy4_frame(op)?;
    p.write_all(&frame)?;
    Ok(())
}

pub fn recv_hy4_op(p: &mut TcpStream) -> Result<Hy4TpOp> {
    let mut op: Hy4TpOp = crate::cluster::recv_json(p)?;
    let has_vis_field = matches!(op, Hy4TpOp::PrefillChunk { .. });
    match &mut op {
        Hy4TpOp::PrefillChunk { engram_raw, engram_ple, vis_embeds_bf16, .. } => {
            let mut nb = [0u8; 4];
            p.read_exact(&mut nb)?;
            let nr = u32::from_le_bytes(nb) as usize;
            ensure!(nr <= 16, "hy4 tp engram_raw count {nr}");
            engram_raw.reserve(nr);
            for _ in 0..nr {
                engram_raw.push(read_u16_vec_bin(p)?);
            }
            p.read_exact(&mut nb)?;
            let np = u32::from_le_bytes(nb) as usize;
            ensure!(np <= 16, "hy4 tp engram_ple count {np}");
            engram_ple.reserve(np);
            for _ in 0..np {
                engram_ple.push(read_u8_vec_bin(p)?);
            }
            if has_vis_field {
                let mut hv = [0u8; 1];
                p.read_exact(&mut hv)?;
                *vis_embeds_bf16 = if hv[0] != 0 { Some(read_u16_vec_bin(p)?) } else { None };
            }
        }
        Hy4TpOp::DecodeOrVerify { engram_raw, engram_ple, .. }
        | Hy4TpOp::DecodeBatch { engram_raw, engram_ple, .. }
        | Hy4TpOp::VerifyTree { engram_raw, engram_ple, .. } => {
            let mut nb = [0u8; 4];
            p.read_exact(&mut nb)?;
            let nr = u32::from_le_bytes(nb) as usize;
            ensure!(nr <= 16, "hy4 tp engram_raw count {nr}");
            engram_raw.reserve(nr);
            for _ in 0..nr {
                engram_raw.push(read_u16_vec_bin(p)?);
            }
            p.read_exact(&mut nb)?;
            let np = u32::from_le_bytes(nb) as usize;
            ensure!(np <= 16, "hy4 tp engram_ple count {np}");
            engram_ple.reserve(np);
            for _ in 0..np {
                engram_ple.push(read_u8_vec_bin(p)?);
            }
        }
        _ => {}
    }
    Ok(op)
}

pub struct Hy4TpCoordinator {
    peers: Vec<TcpStream>,
}

impl Hy4TpCoordinator {
    pub fn new(peers: Vec<TcpStream>) -> Self {
        for p in &peers {
            let _ = p.set_nodelay(true);
        }
        Self { peers }
    }

    pub fn broadcast(&mut self, op: &Hy4TpOp) -> anyhow::Result<()> {
        let frame = encode_hy4_frame(op)?;
        for p in &mut self.peers {
            p.write_all(&frame)?;
        }
        Ok(())
    }

    pub fn shutdown(&mut self) {
        let _ = self.broadcast(&Hy4TpOp::Shutdown);
        self.peers.clear();
    }
}

impl Drop for Hy4TpCoordinator {
    fn drop(&mut self) {
        if !self.peers.is_empty() {
            self.shutdown();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn hy4_tp_binary_sidecar_roundtrips_large_prefill_and_vis() {
        let ln = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = ln.local_addr().unwrap();
        let h = std::thread::spawn(move || {
            let (mut s, _) = ln.accept().unwrap();
            let op1 = recv_hy4_op(&mut s).unwrap();
            let op2 = recv_hy4_op(&mut s).unwrap();
            (op1, op2)
        });
        let mut c = TcpStream::connect(addr).unwrap();
        let raw_big: Vec<Vec<u16>> = (0..4)
            .map(|e| (0..2048 * 1536).map(|i| ((e * 31 + i) & 0xFFFF) as u16).collect())
            .collect();
        let ple_big: Vec<Vec<u8>> = (0..4).map(|e| vec![(e & 1) as u8; 2048]).collect();
        let vis_big: Vec<u16> = (0..1056 * 3072).map(|i| (i & 0xFFFF) as u16).collect();
        let op_pf = Hy4TpOp::PrefillChunk {
            slot_idx: 2,
            tok_ids: vec![1, 2, 3],
            history_tail: vec![9],
            vis_pos_map: Some(vec![0, 1, -1]),
            vis_embeds_bf16: Some(vis_big.clone()),
            pos3_flat: vec![0, 0, 0],
            engram_raw: raw_big.clone(),
            engram_ple: ple_big.clone(),
            compute_last_logits: true,
        };
        let op_db = Hy4TpOp::DecodeBatch {
            slot_indices: vec![0, 3],
            lane_counts: vec![1, 1],
            tok_ids: vec![42, 99],
            engram_raw: vec![vec![7u16; 3072]; 4],
            engram_ple: vec![vec![1u8, 0u8]; 4],
            use_graph: true,
        };
        send_hy4_op(&mut c, &op_pf).unwrap();
        send_hy4_op(&mut c, &op_db).unwrap();
        let (r1, r2) = h.join().unwrap();
        match r1 {
            Hy4TpOp::PrefillChunk { engram_raw, engram_ple, vis_embeds_bf16, slot_idx, .. } => {
                assert_eq!(slot_idx, 2);
                assert_eq!(engram_raw.len(), 4);
                assert_eq!(engram_raw[0].len(), 2048 * 1536);
                assert_eq!(engram_raw[3][12345], raw_big[3][12345]);
                assert_eq!(engram_ple, ple_big);
                assert_eq!(vis_embeds_bf16.as_ref().unwrap().len(), vis_big.len());
                assert_eq!(vis_embeds_bf16.as_ref().unwrap()[999], vis_big[999]);
            }
            _ => panic!("expected PrefillChunk"),
        }
        match r2 {
            Hy4TpOp::DecodeBatch { slot_indices, tok_ids, engram_raw, engram_ple, .. } => {
                assert_eq!(slot_indices, vec![0, 3]);
                assert_eq!(tok_ids, vec![42, 99]);
                assert_eq!(engram_raw[0].len(), 3072);
                assert_eq!(engram_ple[0], vec![1, 0]);
            }
            _ => panic!("expected DecodeBatch"),
        }
    }
}
