//! Block device abstraction with crash-snapshot, fault-injection, and OS file backends.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Canonical filesystem block size (`4 KiB`).
pub const BLOCK_SIZE: usize = 4096;

/// Random-access block/byte storage device supporting atomic flush and TRIM/discard.
pub trait BlockDevice: Send + Sync + 'static {
    /// Total capacity of the device in bytes.
    fn capacity(&self) -> u64;
    /// Reads `buf.len()` bytes starting at byte offset `offset`.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()>;
    /// Writes `data` starting at byte offset `offset`.
    fn write_at(&self, offset: u64, data: &[u8]) -> io::Result<()>;
    /// Makes all prior writes durable across power loss.
    fn flush(&self) -> io::Result<()>;
    /// Hints that `offset..offset + len` is unused and may be deallocated / zeroed.
    fn trim(&self, offset: u64, len: u64) -> io::Result<()> {
        let _ = (offset, len);
        Ok(())
    }
    /// Resizes the underlying device if supported (used by `grow` / `shrink`).
    fn resize(&self, new_capacity: u64) -> io::Result<()> {
        let _ = new_capacity;
        Err(io::Error::new(io::ErrorKind::Unsupported, "device does not support resize"))
    }
}

struct MemInner {
    data: RwLock<Vec<u8>>,
    durable: RwLock<Vec<u8>>,
    failed: AtomicBool,
    writes: AtomicU64,
    reads: AtomicU64,
    flushes: AtomicU64,
    trims: AtomicU64,
}

/// In-memory block device with durable-vs-volatile crash simulation, bitrot
/// injection, failure injection, and live resize support.
#[derive(Clone)]
pub struct MemDevice(Arc<MemInner>);

impl MemDevice {
    /// Allocates a zero-initialized in-memory block device of `capacity` bytes.
    pub fn new(capacity: u64) -> Self {
        let cap = usize::try_from(capacity).expect("capacity fits usize");
        Self(Arc::new(MemInner {
            data: RwLock::new(vec![0u8; cap]),
            durable: RwLock::new(vec![0u8; cap]),
            failed: AtomicBool::new(false),
            writes: AtomicU64::new(0),
            reads: AtomicU64::new(0),
            flushes: AtomicU64::new(0),
            trims: AtomicU64::new(0),
        }))
    }

    /// Simulates a hard device failure when `failed` is `true`.
    pub fn set_failed(&self, failed: bool) {
        self.0.failed.store(failed, Ordering::Release);
    }

    /// Injects silent on-disk bitrot by flipping bits at `offset` without updating checksums.
    pub fn corrupt_byte(&self, offset: u64, mask: u8) {
        let mut g = self.0.data.write().unwrap_or_else(|e| e.into_inner());
        let mut d = self.0.durable.write().unwrap_or_else(|e| e.into_inner());
        let off = offset as usize;
        if off < g.len() {
            g[off] ^= mask;
        }
        if off < d.len() {
            d[off] ^= mask;
        }
    }

    /// Returns a cloned device containing only bytes flushed before a simulated power loss.
    pub fn crash_clone(&self) -> Self {
        let snap = self.0.durable.read().unwrap_or_else(|e| e.into_inner()).clone();
        Self(Arc::new(MemInner {
            data: RwLock::new(snap.clone()),
            durable: RwLock::new(snap),
            failed: AtomicBool::new(false),
            writes: AtomicU64::new(0),
            reads: AtomicU64::new(0),
            flushes: AtomicU64::new(0),
            trims: AtomicU64::new(0),
        }))
    }

    /// Returns a cloned device with a partial torn write: `durable` plus the first
    /// `prefix_bytes` of unflushed dirty bytes at `dirty_off..dirty_off + prefix_bytes`.
    pub fn torn_clone(&self, keep_volatile_before: usize) -> Self {
        let cur = self.0.data.read().unwrap_or_else(|e| e.into_inner());
        let dur = self.0.durable.read().unwrap_or_else(|e| e.into_inner());
        let mut img = dur.clone();
        let n = keep_volatile_before.min(cur.len()).min(img.len());
        img[..n].copy_from_slice(&cur[..n]);
        Self(Arc::new(MemInner {
            data: RwLock::new(img.clone()),
            durable: RwLock::new(img),
            failed: AtomicBool::new(false),
            writes: AtomicU64::new(0),
            reads: AtomicU64::new(0),
            flushes: AtomicU64::new(0),
            trims: AtomicU64::new(0),
        }))
    }

    pub fn write_count(&self) -> u64 {
        self.0.writes.load(Ordering::Relaxed)
    }

    pub fn read_count(&self) -> u64 {
        self.0.reads.load(Ordering::Relaxed)
    }

    pub fn flush_count(&self) -> u64 {
        self.0.flushes.load(Ordering::Relaxed)
    }

    pub fn trim_count(&self) -> u64 {
        self.0.trims.load(Ordering::Relaxed)
    }
}

impl BlockDevice for MemDevice {
    fn capacity(&self) -> u64 {
        self.0.data.read().unwrap_or_else(|e| e.into_inner()).len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        if self.0.failed.load(Ordering::Acquire) {
            return Err(io::Error::other("device failed"));
        }
        let g = self.0.data.read().unwrap_or_else(|e| e.into_inner());
        let off = usize::try_from(offset).map_err(|_| io::ErrorKind::UnexpectedEof)?;
        let end = off.checked_add(buf.len()).ok_or(io::ErrorKind::UnexpectedEof)?;
        if end > g.len() {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        buf.copy_from_slice(&g[off..end]);
        self.0.reads.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> io::Result<()> {
        if self.0.failed.load(Ordering::Acquire) {
            return Err(io::Error::other("device failed"));
        }
        let mut g = self.0.data.write().unwrap_or_else(|e| e.into_inner());
        let off = usize::try_from(offset).map_err(|_| io::ErrorKind::UnexpectedEof)?;
        let end = off.checked_add(data.len()).ok_or(io::ErrorKind::UnexpectedEof)?;
        if end > g.len() {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        g[off..end].copy_from_slice(data);
        self.0.writes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn flush(&self) -> io::Result<()> {
        if self.0.failed.load(Ordering::Acquire) {
            return Err(io::Error::other("device failed"));
        }
        let cur = self.0.data.read().unwrap_or_else(|e| e.into_inner());
        let mut dur = self.0.durable.write().unwrap_or_else(|e| e.into_inner());
        dur.resize(cur.len(), 0);
        dur.copy_from_slice(&cur);
        self.0.flushes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn trim(&self, offset: u64, len: u64) -> io::Result<()> {
        if self.0.failed.load(Ordering::Acquire) {
            return Err(io::Error::other("device failed"));
        }
        if len == 0 {
            return Ok(());
        }
        let mut g = self.0.data.write().unwrap_or_else(|e| e.into_inner());
        let off = usize::try_from(offset).map_err(|_| io::ErrorKind::UnexpectedEof)?;
        let n = usize::try_from(len).map_err(|_| io::ErrorKind::UnexpectedEof)?;
        let end = off.checked_add(n).ok_or(io::ErrorKind::UnexpectedEof)?;
        if end > g.len() {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        g[off..end].fill(0);
        self.0.trims.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn resize(&self, new_capacity: u64) -> io::Result<()> {
        if self.0.failed.load(Ordering::Acquire) {
            return Err(io::Error::other("device failed"));
        }
        let cap = usize::try_from(new_capacity).map_err(|_| io::ErrorKind::InvalidInput)?;
        let mut g = self.0.data.write().unwrap_or_else(|e| e.into_inner());
        let mut d = self.0.durable.write().unwrap_or_else(|e| e.into_inner());
        g.resize(cap, 0);
        d.resize(cap, 0);
        Ok(())
    }
}

/// OS file-backed block device using positioned `pread`/`pwrite` and `sync_data`.
#[cfg(unix)]
#[derive(Clone)]
pub struct FileDevice {
    file: Arc<File>,
    cap: Arc<AtomicU64>,
}

#[cfg(unix)]
impl FileDevice {
    /// Opens an existing image file as a block device.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let cap = file.metadata()?.len();
        Ok(Self { file: Arc::new(file), cap: Arc::new(AtomicU64::new(cap)) })
    }

    /// Creates or truncates a sparse image file of `capacity` bytes.
    pub fn create(path: impl AsRef<Path>, capacity: u64) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        file.set_len(capacity)?;
        file.sync_all()?;
        Ok(Self { file: Arc::new(file), cap: Arc::new(AtomicU64::new(capacity)) })
    }
}

#[cfg(unix)]
impl BlockDevice for FileDevice {
    fn capacity(&self) -> u64 {
        self.cap.load(Ordering::Acquire)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        let cap = self.capacity();
        let end = offset.checked_add(buf.len() as u64).ok_or(io::ErrorKind::UnexpectedEof)?;
        if end > cap {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.file.read_exact_at(buf, offset)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        let cap = self.capacity();
        let end = offset.checked_add(data.len() as u64).ok_or(io::ErrorKind::UnexpectedEof)?;
        if end > cap {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.file.write_all_at(data, offset)
    }

    fn flush(&self) -> io::Result<()> {
        self.file.sync_data()
    }

    fn trim(&self, offset: u64, len: u64) -> io::Result<()> {
        let cap = self.capacity();
        let end = offset.checked_add(len).ok_or(io::ErrorKind::UnexpectedEof)?;
        if end > cap {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(())
    }

    fn resize(&self, new_capacity: u64) -> io::Result<()> {
        self.file.set_len(new_capacity)?;
        self.file.sync_all()?;
        self.cap.store(new_capacity, Ordering::Release);
        Ok(())
    }
}

impl<D: BlockDevice> BlockDevice for Arc<D> {
    fn capacity(&self) -> u64 {
        (**self).capacity()
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        (**self).read_at(offset, buf)
    }
    fn write_at(&self, offset: u64, data: &[u8]) -> io::Result<()> {
        (**self).write_at(offset, data)
    }
    fn flush(&self) -> io::Result<()> {
        (**self).flush()
    }
    fn trim(&self, offset: u64, len: u64) -> io::Result<()> {
        (**self).trim(offset, len)
    }
    fn resize(&self, new_capacity: u64) -> io::Result<()> {
        (**self).resize(new_capacity)
    }
}
