//! Re-export of the neutral cross-family `io_uring` + `AlignedBuf` implementation promoted to
//! [`crate::tier_io::uring`] in Phase 1 (keeps all existing `dsv41::engram` callers and tests
//! 100% source-compatible).

pub use crate::tier_io::uring::{
    ioprio_value, AlignedBuf, Ring, IOPRIO_CLASS_BE, IOPRIO_CLASS_RT,
};
