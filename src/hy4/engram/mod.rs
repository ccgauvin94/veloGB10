//! `hy4::engram` — Exact n-gram hashing + zero-conversion `O_DIRECT` `io_uring` + CLOCK RAM cache
//! for external `engram_source/model-0000{1..4}-of-00148.safetensors`.

pub mod hash;
pub mod io;

pub use hash::Hy4EngramLayerHash;
pub use io::Hy4EngramRuntime;
