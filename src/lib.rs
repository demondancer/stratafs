//! # StrataFS — A Next-Generation Successor to XFS
//!
//! **StrataFS** is a clean-slate, zero-dependency pure-Rust filesystem uniting
//! XFS's proven architectural strengths (parallel Allocation Groups with dual
//! `bno`+`cnt` free-space B-trees, reverse mapping `rmap`, CIL-style low-latency
//! WAL, extent-based storage, and subtree quotas) with every modern capability
//! XFS lacks natively:
//!
//! 1. **End-to-End 4 KiB Integrity & Merkle Trees**: Hardware CRC-32C per 4 KiB
//!    leaf block + RFC 7693 BLAKE2s-256 content digests + persistent 16-way CoW
//!    [`merkle::MerkleMap`] authenticating the entire filesystem state.
//! 2. **Native Zero-Write-Hole Storage Pool**: Single, N-way Mirror, and
//!    systematic Cauchy Reed-Solomon `GF(2^8) k+m` erasure coding with
//!    transparent bitrot self-healing on partial 4 KiB reads, full parity
//!    `scrub()`, and online `rebuild_device()`.
//! 3. **True Online Shrink & Online Grow**: First-class `rmap` backpointers
//!    evacuate live, snapshot, and checkpoint extents from tail Allocation Groups
//!    Copy-on-Write, TRIM vacated capacity, resize backing devices, and commit
//!    updated head+tail superblocks — **all online**.
//! 4. **RFC 8439 ChaCha20-Poly1305 AEAD Encryption-at-Rest & Online Key Rotation**:
//!    Per-extent unique nonces + volume/LBA/TXG-bound AAD, immediate mount-time
//!    key validation, and zero-downtime `rotate_key()`.
//! 5. **O(1) Instant Snapshots, Reflinks, O(Δ) Merkle Diffs & Incremental Send/Recv**:
//!    Instant rollback, O(Δ log N) snapshot diffing, and self-verifying
//!    incremental replication streams that prove bit-for-bit logical state
//!    equality across heterogeneous pools.
//! 6. **Hybrid Micro-WAL + Dual-Slot Atomic CoW Superblock Ring**:
//!    Single-write `fsync()` durability without wandering-tree amplification,
//!    backed by 4 mirrored superblock slots per device with automatic `txg - 1`
//!    fallback.

pub mod alloc;
pub mod checksum;
pub mod compress;
pub mod crypto;
pub mod device;
pub mod extent;
pub mod fs;
pub mod inode;
pub mod merkle;
pub mod raid;
pub mod stream;
pub mod superblock;
pub mod wal;

pub use checksum::{Blake2s, Hash256, ZERO_HASH, blake2s, crc32c};
pub use crypto::{Key256, Nonce96, Tag128};
pub use device::{BLOCK_SIZE, BlockDevice, FileDevice, MemDevice};
pub use extent::{ExtentEncoding, FileExtent, INLINE_LIMIT, MAX_EXTENT_BYTES, PhysicalExtent};
pub use fs::{
    FormatOptions, FsStats, ScrubReport, Snapshot, SnapshotDiff, SnapshotInfo, StrataFs,
    SyncStrataFs, VerifyReport,
};
pub use inode::{DirEntry, Inode, InodeKind, QuotaLimit, QuotaUsage, ROOT_INO, Stat};
pub use merkle::{DiffEntry, MerkleHash, MerkleMap};
pub use raid::{RaidProfile, RsCodec, StoragePool};
pub use stream::{SendOp, SendStream};
pub use superblock::Superblock;
