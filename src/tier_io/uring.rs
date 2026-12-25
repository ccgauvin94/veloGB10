//! Minimal zero-dependency Linux `io_uring` wrapper with `IORING_REGISTER_FILES`
//! (`IOSQE_FIXED_FILE`), `IORING_REGISTER_BUFFERS` (`IORING_OP_READ_FIXED`), `IOPRIO` class tags,
//! and 4 KiB / 2 MiB THP-aligned buffers for `O_DIRECT` storage streaming.
//!
//! Promoted from `src/dsv41/engram/uring.rs` into neutral `crate::tier_io::uring` while preserving
//! 100% API compatibility for all existing callers (`dsv41::engram`, `hy4::engram`, `load_pf`,
//! `exl3`).

use std::io;
use std::sync::atomic::{AtomicU32, Ordering};

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct SqOff {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct CqOff {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Params {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: SqOff,
    cq_off: CqOff,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Sqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    pad: u64,
}
const _: () = assert!(std::mem::size_of::<Sqe>() == 64);

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Cqe {
    user_data: u64,
    res: i32,
    flags: u32,
}
const _: () = assert!(std::mem::size_of::<Cqe>() == 16);

const OFF_SQ_RING: i64 = 0;
const OFF_CQ_RING: i64 = 0x8000000;
const OFF_SQES: i64 = 0x10000000;
const FEAT_SINGLE_MMAP: u32 = 1;

const OP_READ_FIXED: u8 = 4;
const OP_READ: u8 = 22;

const IOSQE_FIXED_FILE: u8 = 1 << 0;

const IORING_REGISTER_BUFFERS: u32 = 0;
const IORING_UNREGISTER_BUFFERS: u32 = 1;
const IORING_REGISTER_FILES: u32 = 2;
const IORING_UNREGISTER_FILES: u32 = 3;

const ENTER_GETEVENTS: u32 = 1;

/// Linux `IOPRIO_CLASS_RT` (real-time I/O scheduling class; may require `CAP_SYS_NICE`).
pub const IOPRIO_CLASS_RT: u16 = 1;
/// Linux `IOPRIO_CLASS_BE` (best-effort I/O scheduling class; level 0 = highest, 7 = lowest).
pub const IOPRIO_CLASS_BE: u16 = 2;

/// Encode a Linux `<linux/ioprio.h>` `ioprio` value (`(class << 13) | (data & 7)`).
#[inline]
pub const fn ioprio_value(class: u16, level: u16) -> u16 {
    (class << 13) | (level & 0x7)
}

pub struct Ring {
    fd: i32,
    sq_ptr: *mut u8,
    sq_len: usize,
    cq_ptr: *mut u8,
    cq_len: usize,
    sqes: *mut Sqe,
    sqes_len: usize,
    p: Params,
    sq_tail_local: u32,
    to_submit: u32,
    files_registered: bool,
    buffers_registered: bool,
}
unsafe impl Send for Ring {}

impl Ring {
    pub fn new(entries: u32) -> io::Result<Self> {
        let mut p = Params::default();
        let fd = unsafe {
            libc::syscall(
                libc::SYS_io_uring_setup,
                entries as libc::c_long,
                &mut p as *mut Params,
            )
        } as i32;
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let sq_len = p.sq_off.array as usize + p.sq_entries as usize * 4;
        let cq_len = p.cq_off.cqes as usize + p.cq_entries as usize * std::mem::size_of::<Cqe>();
        let single = p.features & FEAT_SINGLE_MMAP != 0;
        let (sq_len, cq_len) = if single {
            (sq_len.max(cq_len), sq_len.max(cq_len))
        } else {
            (sq_len, cq_len)
        };
        let map = |len: usize, off: i64| -> io::Result<*mut u8> {
            let m = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    fd,
                    off,
                )
            };
            if m == libc::MAP_FAILED {
                Err(io::Error::last_os_error())
            } else {
                Ok(m as *mut u8)
            }
        };
        let sq_ptr = match map(sq_len, OFF_SQ_RING) {
            Ok(ptr) => ptr,
            Err(e) => {
                unsafe {
                    libc::close(fd);
                }
                return Err(e);
            }
        };
        let cq_ptr = if single {
            sq_ptr
        } else {
            match map(cq_len, OFF_CQ_RING) {
                Ok(ptr) => ptr,
                Err(e) => {
                    unsafe {
                        libc::munmap(sq_ptr as *mut _, sq_len);
                        libc::close(fd);
                    }
                    return Err(e);
                }
            }
        };
        let sqes_len = p.sq_entries as usize * std::mem::size_of::<Sqe>();
        let sqes = match map(sqes_len, OFF_SQES) {
            Ok(ptr) => ptr as *mut Sqe,
            Err(e) => {
                unsafe {
                    if !single {
                        libc::munmap(cq_ptr as *mut _, cq_len);
                    }
                    libc::munmap(sq_ptr as *mut _, sq_len);
                    libc::close(fd);
                }
                return Err(e);
            }
        };
        let tail = unsafe {
            (*(sq_ptr.add(p.sq_off.tail as usize) as *const AtomicU32)).load(Ordering::Acquire)
        };
        Ok(Ring {
            fd,
            sq_ptr,
            sq_len,
            cq_ptr,
            cq_len,
            sqes,
            sqes_len,
            p,
            sq_tail_local: tail,
            to_submit: 0,
            files_registered: false,
            buffers_registered: false,
        })
    }

    #[inline]
    fn a(&self, base: *mut u8, off: u32) -> &AtomicU32 {
        unsafe { &*(base.add(off as usize) as *const AtomicU32) }
    }

    /// Register a fixed table of file descriptors (`IORING_REGISTER_FILES`), eliminating per-SQE
    /// kernel fd-table reference counting when submitting with `fixed_file = true`.
    pub fn register_files(&mut self, fds: &[i32]) -> io::Result<()> {
        if self.files_registered {
            let _ = self.unregister_files();
        }
        if fds.is_empty() {
            return Ok(());
        }
        let r = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                self.fd as libc::c_long,
                IORING_REGISTER_FILES as libc::c_long,
                fds.as_ptr() as libc::c_long,
                fds.len() as libc::c_long,
            )
        };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        self.files_registered = true;
        Ok(())
    }

    /// Unregister the fixed file descriptor table (`IORING_UNREGISTER_FILES`).
    pub fn unregister_files(&mut self) -> io::Result<()> {
        if !self.files_registered {
            return Ok(());
        }
        let r = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                self.fd as libc::c_long,
                IORING_UNREGISTER_FILES as libc::c_long,
                0usize,
                0usize,
            )
        };
        self.files_registered = false;
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Register fixed DMA staging buffers (`IORING_REGISTER_BUFFERS`) for `IORING_OP_READ_FIXED`,
    /// avoiding per-I/O `get_user_pages` / page-pinning overhead on every read.
    ///
    /// # Safety
    /// Every `iovec` memory region must remain valid and un-deallocated until
    /// `unregister_buffers()` is called or this `Ring` is dropped.
    pub unsafe fn register_buffers(&mut self, iovecs: &[libc::iovec]) -> io::Result<()> {
        if self.buffers_registered {
            let _ = self.unregister_buffers();
        }
        if iovecs.is_empty() {
            return Ok(());
        }
        let r = libc::syscall(
            libc::SYS_io_uring_register,
            self.fd as libc::c_long,
            IORING_REGISTER_BUFFERS as libc::c_long,
            iovecs.as_ptr() as libc::c_long,
            iovecs.len() as libc::c_long,
        );
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        self.buffers_registered = true;
        Ok(())
    }

    /// Unregister previously registered fixed buffers (`IORING_UNREGISTER_BUFFERS`).
    pub fn unregister_buffers(&mut self) -> io::Result<()> {
        if !self.buffers_registered {
            return Ok(());
        }
        let r = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                self.fd as libc::c_long,
                IORING_UNREGISTER_BUFFERS as libc::c_long,
                0usize,
                0usize,
            )
        };
        self.buffers_registered = false;
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    #[inline]
    pub fn has_registered_files(&self) -> bool {
        self.files_registered
    }

    #[inline]
    pub fn has_registered_buffers(&self) -> bool {
        self.buffers_registered
    }

    #[inline]
    fn push_sqe(&mut self, sqe: Sqe) -> bool {
        let head = self.a(self.sq_ptr, self.p.sq_off.head).load(Ordering::Acquire);
        if self.sq_tail_local.wrapping_sub(head) >= self.p.sq_entries {
            return false;
        }
        let mask = self.p.sq_entries - 1;
        let idx = self.sq_tail_local & mask;
        unsafe {
            *self.sqes.add(idx as usize) = sqe;
            *(self.sq_ptr.add(self.p.sq_off.array as usize) as *mut u32).add(idx as usize) = idx;
        }
        self.sq_tail_local = self.sq_tail_local.wrapping_add(1);
        self.a(self.sq_ptr, self.p.sq_off.tail)
            .store(self.sq_tail_local, Ordering::Release);
        self.to_submit += 1;
        true
    }

    /// Queue a standard `IORING_OP_READ` of `len` bytes at file offset `off` into `buf`.
    /// Returns `false` if the submission queue is full.
    pub fn push_read(&mut self, fd: i32, buf: *mut u8, len: u32, off: u64, user_data: u64) -> bool {
        self.push_read_ex(fd, buf, len, off, user_data, false, 0)
    }

    /// Queue an `IORING_OP_READ` with optional `IOSQE_FIXED_FILE` (`fd` is a registered file index)
    /// and Linux `ioprio` scheduling hint.
    #[allow(clippy::too_many_arguments)]
    pub fn push_read_ex(
        &mut self,
        fd: i32,
        buf: *mut u8,
        len: u32,
        off: u64,
        user_data: u64,
        fixed_file: bool,
        ioprio: u16,
    ) -> bool {
        let flags = if fixed_file { IOSQE_FIXED_FILE } else { 0 };
        self.push_sqe(Sqe {
            opcode: OP_READ,
            flags,
            ioprio,
            fd,
            off,
            addr: buf as u64,
            len,
            user_data,
            ..Default::default()
        })
    }

    /// Queue an `IORING_OP_READ_FIXED` into a sub-range of registered fixed buffer `buf_index`
    /// with optional `IOSQE_FIXED_FILE` and `ioprio`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_read_fixed(
        &mut self,
        fd: i32,
        buf: *mut u8,
        len: u32,
        off: u64,
        buf_index: u16,
        user_data: u64,
        fixed_file: bool,
        ioprio: u16,
    ) -> bool {
        debug_assert!(self.buffers_registered);
        let flags = if fixed_file { IOSQE_FIXED_FILE } else { 0 };
        self.push_sqe(Sqe {
            opcode: OP_READ_FIXED,
            flags,
            ioprio,
            fd,
            off,
            addr: buf as u64,
            len,
            user_data,
            buf_index,
            ..Default::default()
        })
    }

    /// Submit everything queued and wait for at least `min_complete` completions.
    pub fn submit_and_wait(&mut self, min_complete: u32) -> io::Result<()> {
        let flags = if min_complete > 0 { ENTER_GETEVENTS } else { 0 };
        let r = unsafe {
            libc::syscall(
                libc::SYS_io_uring_enter,
                self.fd as libc::c_long,
                self.to_submit as libc::c_long,
                min_complete as libc::c_long,
                flags as libc::c_long,
                0usize,
                0usize,
            )
        };
        if r < 0 {
            let e = io::Error::last_os_error();
            if e.raw_os_error() != Some(libc::EINTR) {
                return Err(e);
            }
            return Ok(());
        }
        self.to_submit -= (r as u32).min(self.to_submit);
        Ok(())
    }

    /// Run the ring's deferred completion work without waiting (`io_uring_enter` with `GETEVENTS`
    /// and `min_complete = 0`), also submitting any queued SQEs.
    pub fn flush_events(&mut self) -> io::Result<()> {
        let r = unsafe {
            libc::syscall(
                libc::SYS_io_uring_enter,
                self.fd as libc::c_long,
                self.to_submit as libc::c_long,
                0 as libc::c_long,
                ENTER_GETEVENTS as libc::c_long,
                0usize,
                0usize,
            )
        };
        if r < 0 {
            let e = io::Error::last_os_error();
            if e.raw_os_error() != Some(libc::EINTR)
                && e.raw_os_error() != Some(libc::EAGAIN)
                && e.raw_os_error() != Some(libc::EBUSY)
            {
                return Err(e);
            }
            return Ok(());
        }
        self.to_submit -= (r as u32).min(self.to_submit);
        Ok(())
    }

    /// Submission-queue entries (= the most reads that can be in flight).
    pub fn entries(&self) -> u32 {
        self.p.sq_entries
    }

    /// Pop one completion: `(user_data, res)`. `res < 0` is `-errno`.
    pub fn pop(&mut self) -> Option<(u64, i32)> {
        let head = self.a(self.cq_ptr, self.p.cq_off.head).load(Ordering::Relaxed);
        let tail = self.a(self.cq_ptr, self.p.cq_off.tail).load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let mask = self.p.cq_entries - 1;
        let cqe = unsafe {
            *(self.cq_ptr.add(self.p.cq_off.cqes as usize) as *const Cqe)
                .add((head & mask) as usize)
        };
        self.a(self.cq_ptr, self.p.cq_off.head)
            .store(head.wrapping_add(1), Ordering::Release);
        Some((cqe.user_data, cqe.res))
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        let _ = self.unregister_buffers();
        let _ = self.unregister_files();
        unsafe {
            libc::munmap(self.sqes as *mut _, self.sqes_len);
            if self.cq_ptr != self.sq_ptr {
                libc::munmap(self.cq_ptr as *mut _, self.cq_len);
            }
            libc::munmap(self.sq_ptr as *mut _, self.sq_len);
            libc::close(self.fd);
        }
    }
}

/// 4096-aligned (or 2 MiB THP-aligned for `>= 2 MiB`) heap buffer for `O_DIRECT` + `READ_FIXED`.
pub struct AlignedBuf {
    ptr: *mut u8,
    pub len: usize,
    align: usize,
}
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize) -> Self {
        assert!(len > 0, "AlignedBuf len must be > 0");
        let align = if len >= (2 << 20) { 2 << 20 } else { 4096 };
        let layout = std::alloc::Layout::from_size_align(len, align).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) };
        assert!(!ptr.is_null(), "AlignedBuf alloc failed ({len} bytes, align {align})");
        unsafe {
            if len >= (2 << 20) {
                libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_HUGEPAGE);
            }
            std::ptr::write_bytes(ptr, 0, len);
        }
        AlignedBuf { ptr, len, align }
    }

    #[inline]
    pub fn align(&self) -> usize {
        self.align
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Build a `libc::iovec` descriptor suitable for [`Ring::register_buffers`].
    #[inline]
    pub fn as_iovec(&self) -> libc::iovec {
        libc::iovec {
            iov_base: self.ptr as *mut libc::c_void,
            iov_len: self.len,
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe {
            std::alloc::dealloc(
                self.ptr,
                std::alloc::Layout::from_size_align(self.len, self.align).unwrap(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;

    #[test]
    fn uring_reads_a_file() {
        let p = std::env::temp_dir().join(format!("tier_io_uring_{}", std::process::id()));
        let data: Vec<u8> = (0..16384u32).map(|i| (i % 253) as u8).collect();
        std::fs::File::create(&p).unwrap().write_all(&data).unwrap();
        let f = std::fs::File::open(&p).unwrap();
        let mut ring = match Ring::new(8) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("io_uring unavailable here ({e}); skipping");
                std::fs::remove_file(&p).ok();
                return;
            }
        };
        let mut bufs: Vec<AlignedBuf> = (0..4).map(|_| AlignedBuf::new(4096)).collect();
        for (i, b) in bufs.iter_mut().enumerate() {
            assert!(ring.push_read(
                f.as_raw_fd(),
                b.as_mut_ptr(),
                4096,
                (i * 4096) as u64,
                i as u64
            ));
        }
        ring.submit_and_wait(4).unwrap();
        let mut n = 0;
        while let Some((ud, res)) = ring.pop() {
            assert_eq!(res, 4096);
            assert_eq!(
                bufs[ud as usize].as_slice(),
                &data[ud as usize * 4096..(ud as usize + 1) * 4096]
            );
            n += 1;
        }
        assert_eq!(n, 4);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn uring_fixed_file_and_read_fixed() {
        let p = std::env::temp_dir().join(format!("tier_io_fixed_{}", std::process::id()));
        let data: Vec<u8> = (0..32768u32).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        {
            let mut f = std::fs::File::create(&p).unwrap();
            f.write_all(&data).unwrap();
            f.sync_all().unwrap();
        }
        // Try O_DIRECT first; fall back to buffered only if tmpfs rejects O_DIRECT.
        let f = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(&p)
            .unwrap_or_else(|_| std::fs::File::open(&p).unwrap());

        let mut ring = match Ring::new(16) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("io_uring unavailable here ({e}); skipping");
                std::fs::remove_file(&p).ok();
                return;
            }
        };
        ring.register_files(&[f.as_raw_fd()]).unwrap();
        assert!(ring.has_registered_files());

        // Single 32 KiB slab registered as buf_index=0; read 8 disjoint 4 KiB sub-slices via READ_FIXED.
        let mut slab = AlignedBuf::new(32768);
        let iov = [slab.as_iovec()];
        let fixed_bufs = unsafe { ring.register_buffers(&iov) }.is_ok();
        for i in 0..8usize {
            let dst = unsafe { slab.as_mut_ptr().add(i * 4096) };
            let ok = if fixed_bufs {
                ring.push_read_fixed(0, dst, 4096, (i * 4096) as u64, 0, i as u64, true, 0)
            } else {
                ring.push_read_ex(0, dst, 4096, (i * 4096) as u64, i as u64, true, 0)
            };
            assert!(ok);
        }
        ring.submit_and_wait(8).unwrap();
        let mut seen = 0u32;
        while let Some((ud, res)) = ring.pop() {
            assert_eq!(res, 4096);
            seen |= 1u32 << ud;
        }
        assert_eq!(seen, 0xFF);
        assert_eq!(slab.as_slice(), data.as_slice());
        drop(ring);
        drop(slab);
        std::fs::remove_file(&p).ok();
    }
}
