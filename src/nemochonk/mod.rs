//! `nemochonk` — Native `veloGB10` runtime family for Mistral 5 NemoChonk
//! (`NemoChonk-Nano-95B-A7B-Preview` & `NemoChonk-Flash-422B-A24B-Preview`).
//!
//! Supports BOTH stock upstream OCP `MXFP4` (`4.25 bpw`, Quality tier) AND `VeloQ1`
//! 2-matrix clamped-`ReLU²` `TFP5` v5 (`pw_v5_tables.bin` + `moe_L*.tffp5` + `moe_mtp.tffp5`,
//! Speed/Size tier), with lossless `bf12` dense auto-packing, `GDP-J3` linear attention,
//! `DSA` NoPE MQA with `FP8`/`BF12`/`BF16`/`NVFP4` KV-VMM (`PlanePool`), bundled `MTP`
//! (`depth = 3`) lossless `T >= 0` speculation, `Velo-Fabric` RDMA `TP=1/2/3/4/6/8`,
//! universal `crate::reasoning_opts`, and 30-layer Pixtral Vision.

pub mod chat;
pub mod config;
pub mod dflash2;
pub mod gpu;
pub mod model;
pub mod pack;
pub mod pp;
pub mod serve;
pub mod tfq5;
pub mod tp;
pub mod vision;
