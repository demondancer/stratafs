//! Core [`StrataFs`] engine: CoW Merkle namespace, parallel AGs, Micro-WAL,
//! zero-write-hole RAID/RS self-healing, AEAD encryption + key rotation,
//! O(1) snapshots/clones, O(Δ) Merkle diffs, incremental send/recv, online
//! scrub/verify/defrag/grow, and true **online shrink**.

use crate::alloc::{RmapOwner, SpaceManager};
use crate::checksum::{Blake2s, Hash256, ZERO_HASH, blake2s, blake2s_4x, crc32c};
use crate::compress::is_zero;
use crate::crypto::{Key256, Tag128, derive_key, derive_nonce, open_in_place, seal_in_place};
use crate::device::{BLOCK_SIZE, BlockDevice};
use crate::extent::{ExtentEncoding, FileExtent, INLINE_LIMIT, MAX_EXTENT_BYTES, PhysicalExtent};
use crate::inode::{DirEntry, ExtentDelta, Inode, InodeKind, QuotaLimit, QuotaUsage, ROOT_INO, Stat};
use crate::merkle::{DiffEntry, MerkleMap};
use crate::raid::{RaidProfile, StoragePool};
use crate::stream::{SendOp, SendStream};
use crate::superblock::Superblock;
use crate::wal::{MicroWal, WalOp};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const CKPT_MAGIC: [u8; 8] = *b"STRCKP01";
const KEYCHK_PLAIN: [u8; 16] = *b"STRATAFS-KEYCHK1";
/// Usable payload bytes per 4 KiB checkpoint block (last 4 bytes hold per-block CRC-32C trailer).
const CKPT_BLOCK_PAYLOAD: usize = BLOCK_SIZE - 4;
const DEFAULT_WAL_BLOCKS: u32 = 64;

/// Configuration options when formatting a new StrataFS volume.
#[derive(Clone, Debug)]
pub struct FormatOptions {
    /// Number of parallel XFS-style Allocation Groups (`0` = auto-select based on pool size).
    pub ag_count: u32,
    /// Enable transparent LZ compression with early high-entropy bailout.
    pub compression: bool,
    /// Enable verified BLAKE2s-256 content-addressed deduplication.
    pub dedup: bool,
    /// Optional 256-bit master key for RFC 8439 ChaCha20-Poly1305 encryption-at-rest.
    pub encryption_key: Option<Key256>,
    /// Micro-WAL ring size in logical 4 KiB blocks (rounded up to stripe width).
    pub wal_blocks: u32,
}

impl Default for FormatOptions {
    fn default() -> Self {
        Self {
            ag_count: 4,
            compression: true,
            dedup: false,
            encryption_key: None,
            wal_blocks: DEFAULT_WAL_BLOCKS,
        }
    }
}

/// Immutable O(1) point-in-time filesystem snapshot.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub id: u64,
    pub name: String,
    pub txg: u64,
    pub created_ns: u64,
    pub root_hash: Hash256,
    pub(crate) inodes: MerkleMap<u64, Inode>,
}

/// Summary metadata for a snapshot returned by [`StrataFs::list_snapshots`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotInfo {
    pub id: u64,
    pub name: String,
    pub txg: u64,
    pub created_ns: u64,
    pub root_hash: Hash256,
    pub inode_count: usize,
}

/// Structural diff between two snapshots computed in O(Δ log N) via Merkle pruning.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotDiff {
    pub added_inodes: Vec<u64>,
    pub removed_inodes: Vec<u64>,
    pub modified_inodes: Vec<u64>,
    pub added_paths: Vec<String>,
    pub removed_paths: Vec<String>,
    pub modified_paths: Vec<String>,
}

/// Result of an online [`StrataFs::scrub`] pass over all live data, snapshots, and parity shards.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScrubReport {
    pub extents_checked: u64,
    pub blocks_checked: u64,
    pub shards_healed: u64,
    pub errors: Vec<String>,
}

impl ScrubReport {
    pub fn is_clean(&self) -> bool {
        self.errors.is_empty()
    }
}

/// Result of an online [`StrataFs::verify`] metadata + Merkle + rmap + refcount + free-space audit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifyReport {
    pub ok: bool,
    pub inodes_checked: usize,
    pub snapshots_checked: usize,
    pub extents_checked: usize,
    pub errors: Vec<String>,
}

impl VerifyReport {
    pub fn is_clean(&self) -> bool {
        self.ok && self.errors.is_empty()
    }
}

/// Runtime capacity and telemetry summary returned by [`StrataFs::stats`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsStats {
    pub uuid: u128,
    pub txg: u64,
    pub raid_profile: RaidProfile,
    pub device_count: usize,
    pub ag_count: usize,
    pub total_blocks: u64,
    pub used_blocks: u64,
    pub free_blocks: u64,
    pub inode_count: usize,
    pub snapshot_count: usize,
    pub compression: bool,
    pub dedup: bool,
    pub encrypted: bool,
    pub active_key_id: u32,
    pub root_hash: Hash256,
    pub shards_healed: u64,
    pub wal_syncs: u64,
    pub checkpoints: u64,
    pub dedup_hits: u64,
    pub zero_elisions: u64,
    pub compressed_extents: u64,
}

/// The StrataFS filesystem engine over any [`StoragePool`].
pub struct StrataFs<D: BlockDevice> {
    pool: StoragePool<D>,
    uuid: u128,
    txg: u64,
    flags: u32,
    active_key_id: u32,
    master_key: Option<Key256>,
    /// Key-check ciphertext + Poly1305 tag stored in checkpoint for immediate mount key validation.
    key_check: Option<(u32, [u8; 16], Tag128)>,
    next_ino: u64,
    next_snap_id: u64,
    /// Currently mounted durable checkpoint location `(start_lba, blocks)`.
    active_checkpoint: (u64, u32),
    space: SpaceManager,
    wal: MicroWal,
    pending_wal: Vec<WalOp>,
    inodes: MerkleMap<u64, Inode>,
    snapshots: BTreeMap<String, Snapshot>,
    /// Content-addressed deduplication index: `(content_hash, logical_len) -> PhysicalExtent`.
    dedup_index: HashMap<(Hash256, u32), PhysicalExtent>,
    // Telemetry counters
    wal_syncs: u64,
    checkpoints: u64,
    dedup_hits: u64,
    zero_elisions: u64,
    compressed_extents: u64,
}

impl<D: BlockDevice> StrataFs<D> {
    // -----------------------------------------------------------------------
    // Lifecycle: format & mount
    // -----------------------------------------------------------------------

    /// Formats a brand-new StrataFS filesystem across `pool`.
    pub fn format(pool: StoragePool<D>, opts: FormatOptions) -> io::Result<Self> {
        let total_blocks = pool.logical_blocks();
        let align = pool.stripe_blocks();
        let wal_start = 0u64;
        let wal_blocks = (opts.wal_blocks.max(8) as u64).next_multiple_of(align) as u32;
        if wal_start + wal_blocks as u64 + align * 8 > total_blocks {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "storage pool too small for Micro-WAL and Allocation Groups",
            ));
        }
        let alloc_start = wal_start + wal_blocks as u64;
        let ag_count = if opts.ag_count == 0 { 4 } else { opts.ag_count };
        let uuid = generate_uuid();
        let mut flags = 0u32;
        if opts.compression {
            flags |= Superblock::FLAG_COMPRESSION;
        }
        if opts.dedup {
            flags |= Superblock::FLAG_DEDUP;
        }
        let (active_key_id, key_check) = if let Some(mk) = opts.encryption_key {
            flags |= Superblock::FLAG_ENCRYPTED;
            (1u32, Some(make_key_check(&mk, uuid, 1)))
        } else {
            (0u32, None)
        };

        let now = now_ns();
        let mut inodes = MerkleMap::new();
        inodes.insert(ROOT_INO, Inode::new_dir(ROOT_INO, 0o755, now));

        let space = SpaceManager::new(total_blocks, alloc_start, ag_count, align);
        let wal = MicroWal::new(wal_start, wal_blocks, align, uuid, 1);

        let mut fs = Self {
            pool,
            uuid,
            txg: 0,
            flags,
            active_key_id,
            master_key: opts.encryption_key,
            key_check,
            next_ino: ROOT_INO + 1,
            next_snap_id: 1,
            active_checkpoint: (0, 0),
            space,
            wal,
            pending_wal: Vec::new(),
            inodes,
            snapshots: BTreeMap::new(),
            dedup_index: HashMap::new(),
            wal_syncs: 0,
            checkpoints: 0,
            dedup_hits: 0,
            zero_elisions: 0,
            compressed_extents: 0,
        };
        // Commit initial TXG 1 atomically into the superblock ring.
        fs.commit_checkpoint_internal(None)?;
        Ok(fs)
    }

    /// Mounts an existing StrataFS volume from `pool`.
    ///
    /// Scans all 4 mirrored superblock slots across every device newest-TXG-first,
    /// verifies per-block CRC trailers and BLAKE2s-256 checkpoint integrity (healing
    /// bitrot from mirrors/parity automatically), falls back to `txg - 1` if the
    /// newest checkpoint suffered unrecoverable corruption, validates the encryption
    /// master key if encrypted, replays any durable Micro-WAL batches for `txg + 1`,
    /// and reconstructs AG free trees and deduplication indexes.
    pub fn mount(pool: StoragePool<D>, master_key: Option<Key256>) -> io::Result<Self> {
        let candidates = Superblock::scan_all(&pool)?;
        let mut last_err = io::Error::new(io::ErrorKind::InvalidData, "no mountable checkpoint");

        for sb in candidates {
            if sb.raid_profile != pool.profile() {
                last_err = io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "superblock RAID profile does not match supplied pool",
                );
                continue;
            }
            if sb.total_blocks > pool.logical_blocks() {
                last_err = io::Error::new(
                    io::ErrorKind::InvalidData,
                    "pool smaller than superblock total_blocks",
                );
                continue;
            }
            let payload = match read_checkpoint_bundle(&pool, &sb) {
                Ok(p) => p,
                Err(e) => {
                    last_err = e;
                    continue;
                }
            };
            let ckpt = match deserialize_checkpoint(&payload) {
                Ok(c) => c,
                Err(e) => {
                    last_err = e;
                    continue;
                }
            };
            if ckpt.txg != sb.txg {
                last_err = io::Error::new(io::ErrorKind::InvalidData, "checkpoint TXG mismatch");
                continue;
            }
            // Validate encryption key immediately if encrypted.
            let is_encrypted = (sb.flags & Superblock::FLAG_ENCRYPTED) != 0;
            if is_encrypted {
                let Some(mk) = master_key else {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "encrypted StrataFS volume requires master key",
                    ));
                };
                if let Some((kid, ct, tag)) = ckpt.key_check {
                    if !verify_key_check(&mk, sb.uuid, kid, &ct, &tag) {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "invalid encryption master key for StrataFS volume",
                        ));
                    }
                }
            }
            if ckpt.inodes.root_hash() != sb.root_hash {
                last_err = io::Error::new(
                    io::ErrorKind::InvalidData,
                    "superblock Merkle root hash does not match checkpoint tree",
                );
                continue;
            }

            let align = pool.stripe_blocks();
            let alloc_start = sb.wal_start_lba + sb.wal_blocks as u64;
            let space = SpaceManager::new(sb.total_blocks, alloc_start, sb.ag_count, align);
            let mut wal = MicroWal::new(sb.wal_start_lba, sb.wal_blocks, align, sb.uuid, sb.txg + 1);
            let wal_ops = wal.scan(&pool)?;

            let mut fs = Self {
                pool,
                uuid: sb.uuid,
                txg: sb.txg,
                flags: sb.flags,
                active_key_id: sb.active_key_id,
                master_key,
                key_check: ckpt.key_check,
                next_ino: sb.next_ino,
                next_snap_id: sb.next_snap_id,
                active_checkpoint: (sb.meta_start_lba, sb.meta_blocks),
                space,
                wal,
                pending_wal: Vec::new(),
                inodes: ckpt.inodes,
                snapshots: ckpt.snapshots,
                dedup_index: HashMap::new(),
                wal_syncs: 0,
                checkpoints: 0,
                dedup_hits: 0,
                zero_elisions: 0,
                compressed_extents: 0,
            };

            // Reconstruct space/refcounts from the mounted checkpoint BEFORE replaying WAL
            // so WAL releases accurately track checkpoint-referenced extents and deferred frees.
            fs.rebuild_space_and_dedup();
            // Replay all durable Micro-WAL ops from `txg + 1`.
            for op in wal_ops {
                fs.replay_wal_op(op)?;
            }
            fs.space.rebuild_free_trees();
            fs.rebuild_dedup_index();
            return Ok(fs);
        }

        Err(last_err)
    }

    /// Consumes the filesystem handle and returns the underlying [`StoragePool`].
    pub fn into_pool(self) -> StoragePool<D> {
        self.pool
    }

    /// Borrows the underlying [`StoragePool`] (for inspecting devices / simulating faults in tests).
    pub fn pool(&self) -> &StoragePool<D> {
        &self.pool
    }

    /// Mutably borrows the underlying [`StoragePool`].
    pub fn pool_mut(&mut self) -> &mut StoragePool<D> {
        &mut self.pool
    }

    // -----------------------------------------------------------------------
    // Metadata, stats, and cryptographic hashes
    // -----------------------------------------------------------------------

    /// Current Merkle B-tree root hash (O(1)).
    pub fn root_hash(&self) -> Hash256 {
        self.inodes.root_hash()
    }

    /// Canonical, layout/LBA/key-independent cryptographic BLAKE2s-256 digest of the
    /// entire logical filesystem state (metadata + exact logical bytes of every file).
    ///
    /// Preserved bit-for-bit across `shrink()`, `grow()`, `defrag_file()`, `rotate_key()`,
    /// and cross-volume `send_snapshot()` / `recv_snapshot()`!
    pub fn state_hash(&self) -> io::Result<Hash256> {
        self.compute_tree_state_hash(&self.inodes)
    }

    pub fn stats(&self) -> FsStats {
        FsStats {
            uuid: self.uuid,
            txg: self.txg,
            raid_profile: self.pool.profile(),
            device_count: self.pool.device_count(),
            ag_count: self.space.ags.len(),
            total_blocks: self.space.total_blocks,
            used_blocks: self.space.used_blocks(),
            free_blocks: self.space.free_blocks(),
            inode_count: self.inodes.len(),
            snapshot_count: self.snapshots.len(),
            compression: (self.flags & Superblock::FLAG_COMPRESSION) != 0,
            dedup: (self.flags & Superblock::FLAG_DEDUP) != 0,
            encrypted: (self.flags & Superblock::FLAG_ENCRYPTED) != 0,
            active_key_id: self.active_key_id,
            root_hash: self.inodes.root_hash(),
            shards_healed: self.pool.healed_shards(),
            wal_syncs: self.wal_syncs,
            checkpoints: self.checkpoints,
            dedup_hits: self.dedup_hits,
            zero_elisions: self.zero_elisions,
            compressed_extents: self.compressed_extents,
        }
    }

    // -----------------------------------------------------------------------
    // Durability: Micro-WAL fsync & CoW Merkle checkpoint
    // -----------------------------------------------------------------------

    /// Persists all pending mutations durably in one sequential Micro-WAL stripe write
    /// (avoiding CoW wandering-tree amplification). Automatically checkpoints when the
    /// Micro-WAL ring fills up.
    pub fn fsync(&mut self) -> io::Result<()> {
        if self.pending_wal.is_empty() {
            return Ok(());
        }
        // Data extents referenced by WAL ops must be durable before WAL commit record.
        self.pool.flush()?;
        if self.wal.append_batch(&self.pool, &self.pending_wal)? {
            self.pending_wal.clear();
            self.wal_syncs += 1;
            Ok(())
        } else {
            self.checkpoint()
        }
    }

    /// Commits a full Copy-on-Write Merkle checkpoint and atomically advances the
    /// dual-slot superblock ring to `txg + 1`, reclaiming prior deferred frees via TRIM.
    pub fn checkpoint(&mut self) -> io::Result<()> {
        self.commit_checkpoint_internal(None)
    }

    fn commit_checkpoint_internal(&mut self, max_end_lba: Option<u64>) -> io::Result<()> {
        let new_txg = self.txg + 1;
        let payload = serialize_checkpoint(
            new_txg,
            self.key_check,
            &self.inodes,
            &self.snapshots,
        );
        let meta_hash = blake2s(&payload);
        let meta_byte_len = payload.len() as u32;
        let align = self.pool.stripe_blocks();
        let packed = pack_checkpoint_blocks(&payload, align);
        let meta_blocks = (packed.len() / BLOCK_SIZE) as u32;

        // Allocate fresh CoW checkpoint blocks (never overwriting active checkpoint!).
        let meta_start_lba = match self.space.alloc_below(0, meta_blocks, max_end_lba) {
            Ok(lba) => lba,
            Err(_) => {
                // If deferred frees from `self.txg` are needed to fit, reclaim them first.
                let freed = self.space.drain_deferred_frees(self.txg);
                for (lba, len) in freed {
                    let _ = self.pool.trim_blocks(lba, len);
                }
                self.space.alloc_below(0, meta_blocks, max_end_lba)?
            }
        };

        if let Err(e) = self.pool.write_blocks(meta_start_lba, &packed) {
            self.space.return_uncommitted(meta_start_lba, meta_blocks);
            return Err(e);
        }
        // Single combined durability barrier: makes ALL newly written CoW data extents AND
        // this new CoW checkpoint bundle durable strictly before writing the superblock ring.
        if let Err(e) = self.pool.flush() {
            self.space.return_uncommitted(meta_start_lba, meta_blocks);
            return Err(e);
        }

        let sb = Superblock {
            uuid: self.uuid,
            txg: new_txg,
            total_blocks: self.space.total_blocks,
            ag_count: self.space.ags.len() as u32,
            ag_blocks: self.space.ags.first().map_or(0, |a| a.total_blocks()),
            raid_profile: self.pool.profile(),
            meta_start_lba,
            meta_blocks,
            meta_byte_len,
            root_hash: self.inodes.root_hash(),
            meta_hash,
            wal_start_lba: self.wal.start_lba,
            wal_blocks: self.wal.total_blocks,
            active_key_id: self.active_key_id,
            next_ino: self.next_ino,
            next_snap_id: self.next_snap_id,
            flags: self.flags,
        };

        if let Err(e) = sb.write_ring(&self.pool) {
            self.space.return_uncommitted(meta_start_lba, meta_blocks);
            return Err(e);
        }

        // Superblock for `new_txg` is now durable! Update checkpoint ownership.
        let prev_ckpt = self.active_checkpoint;
        let prev_txg = self.txg;
        self.space.retain(meta_start_lba, meta_blocks, RmapOwner::Checkpoint { txg: new_txg });
        if prev_ckpt.1 > 0 {
            self.space.release(prev_ckpt.0, &RmapOwner::Checkpoint { txg: prev_txg }, new_txg);
        }
        self.active_checkpoint = (meta_start_lba, meta_blocks);
        self.txg = new_txg;
        self.pending_wal.clear();
        self.wal.reset_for_txg(new_txg + 1);
        self.checkpoints += 1;

        // Keep `prev_txg` freed blocks intact for one epoch so the alternate superblock slot
        // (`txg - 1`) remains 100% mountable as an emergency fallback; reclaim anything older!
        let reclaimed = self.space.drain_deferred_frees(new_txg.saturating_sub(1));
        for (lba, len) in reclaimed {
            let _ = self.pool.trim_blocks(lba, len);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Path resolution & POSIX namespace operations
    // -----------------------------------------------------------------------

    /// Resolves a POSIX path (following symlinks up to 32 hops) to its inode number.
    pub fn lookup_path(&self, path: &str) -> io::Result<u64> {
        self.resolve_path(path, true, 0)
    }

    /// Resolves a POSIX path without following a trailing symlink (`lstat` semantics).
    pub fn lookup_path_nofollow(&self, path: &str) -> io::Result<u64> {
        self.resolve_path(path, false, 0)
    }

    fn resolve_path(&self, path: &str, follow_last: bool, depth: usize) -> io::Result<u64> {
        if depth > 32 {
            return Err(io::Error::other("too many levels of symbolic links"));
        }
        let comps = split_components(path);
        let mut cur = ROOT_INO;
        for (idx, comp) in comps.iter().enumerate() {
            let is_last = idx + 1 == comps.len();
            let dir = self.inodes.get(&cur).ok_or(io::ErrorKind::NotFound)?;
            if dir.kind != InodeKind::Dir {
                return Err(io::Error::new(io::ErrorKind::NotADirectory, "not a directory"));
            }
            let next = *dir.entries.get(*comp).ok_or(io::ErrorKind::NotFound)?;
            let next_ino = self.inodes.get(&next).ok_or(io::ErrorKind::NotFound)?;
            if next_ino.kind == InodeKind::Symlink && (!is_last || follow_last) {
                let target = next_ino.symlink_target.as_deref().unwrap_or("");
                let resolved_target = if target.starts_with('/') {
                    target.to_string()
                } else {
                    let prefix = comps[..idx].join("/");
                    if prefix.is_empty() {
                        format!("/{target}")
                    } else {
                        format!("/{prefix}/{target}")
                    }
                };
                cur = self.resolve_path(&resolved_target, true, depth + 1)?;
            } else {
                cur = next;
            }
        }
        Ok(cur)
    }

    fn resolve_parent(&self, path: &str) -> io::Result<(u64, String)> {
        let comps = split_components(path);
        let Some((last, rest)) = comps.split_last() else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "path refers to root"));
        };
        if last.is_empty() || *last == "." || *last == ".." {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid file name"));
        }
        let parent_path = if rest.is_empty() { "/".to_string() } else { format!("/{}", rest.join("/")) };
        let parent_ino = self.resolve_path(&parent_path, true, 0)?;
        let parent = self.inodes.get(&parent_ino).ok_or(io::ErrorKind::NotFound)?;
        if parent.kind != InodeKind::Dir {
            return Err(io::Error::new(io::ErrorKind::NotADirectory, "parent is not a directory"));
        }
        Ok((parent_ino, (*last).to_string()))
    }

    /// Creates a regular file at `path` (if it already exists as a file, returns its inode).
    pub fn create(&mut self, path: &str, mode: u32) -> io::Result<u64> {
        let (parent, name) = self.resolve_parent(path)?;
        if let Some(&existing) = self.inodes.get(&parent).and_then(|p| p.entries.get(&name)) {
            let e = self.inodes.get(&existing).ok_or(io::ErrorKind::NotFound)?;
            if e.kind == InodeKind::Dir {
                return Err(io::Error::new(io::ErrorKind::IsADirectory, "path is a directory"));
            }
            if e.kind == InodeKind::Symlink {
                let target_ino = self.lookup_path(path)?;
                let te = self.inodes.get(&target_ino).ok_or(io::ErrorKind::NotFound)?;
                if te.kind == InodeKind::Dir {
                    return Err(io::Error::new(io::ErrorKind::IsADirectory, "path is a directory"));
                }
                return Ok(target_ino);
            }
            return Ok(existing);
        }
        self.check_quotas_for_path(path, 0, 1)?;
        let ino = self.alloc_ino();
        let now = now_ns();
        let op = WalOp::CreateFile { parent, name, ino, mode: mode & 0o7777, now_ns: now };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(ino)
    }

    /// Creates a regular file exclusively (`O_EXCL`); fails with `AlreadyExists` if present.
    pub fn create_excl(&mut self, path: &str, mode: u32) -> io::Result<u64> {
        let (parent, name) = self.resolve_parent(path)?;
        if self.inodes.get(&parent).is_some_and(|p| p.entries.contains_key(&name)) {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "file already exists"));
        }
        self.check_quotas_for_path(path, 0, 1)?;
        let ino = self.alloc_ino();
        let now = now_ns();
        let op = WalOp::CreateFile { parent, name, ino, mode: mode & 0o7777, now_ns: now };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(ino)
    }

    /// Creates a directory at `path`.
    pub fn mkdir(&mut self, path: &str, mode: u32) -> io::Result<u64> {
        let (parent, name) = self.resolve_parent(path)?;
        if self.inodes.get(&parent).is_some_and(|p| p.entries.contains_key(&name)) {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "entry already exists"));
        }
        self.check_quotas_for_path(path, 0, 1)?;
        let ino = self.alloc_ino();
        let now = now_ns();
        let op = WalOp::CreateDir { parent, name, ino, mode: mode & 0o7777, now_ns: now };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(ino)
    }

    /// Recursively creates `path` and all missing parent directories (`mkdir -p`).
    pub fn mkdir_all(&mut self, path: &str, mode: u32) -> io::Result<u64> {
        let comps = split_components(path);
        let mut cur = ROOT_INO;
        let mut cur_path = String::new();
        for comp in comps {
            cur_path.push('/');
            cur_path.push_str(comp);
            let existing = self.inodes.get(&cur).and_then(|d| d.entries.get(comp).copied());
            if let Some(child) = existing {
                let c = self.inodes.get(&child).ok_or(io::ErrorKind::NotFound)?;
                if c.kind != InodeKind::Dir {
                    return Err(io::Error::new(io::ErrorKind::AlreadyExists, "non-directory in path"));
                }
                cur = child;
            } else {
                cur = self.mkdir(&cur_path, mode)?;
            }
        }
        Ok(cur)
    }

    /// Creates a POSIX symbolic link at `link_path` pointing to `target`.
    pub fn symlink(&mut self, target: &str, link_path: &str) -> io::Result<u64> {
        let (parent, name) = self.resolve_parent(link_path)?;
        if self.inodes.get(&parent).is_some_and(|p| p.entries.contains_key(&name)) {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "symlink target already exists"));
        }
        self.check_quotas_for_path(link_path, 0, 1)?;
        let ino = self.alloc_ino();
        let now = now_ns();
        let op = WalOp::CreateSymlink {
            parent,
            name,
            ino,
            target: target.to_string(),
            now_ns: now,
        };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(ino)
    }

    /// Reads the target string of a symbolic link without following it.
    pub fn readlink(&self, path: &str) -> io::Result<String> {
        let ino = self.lookup_path_nofollow(path)?;
        let node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        if node.kind != InodeKind::Symlink {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a symlink"));
        }
        Ok(node.symlink_target.clone().unwrap_or_default())
    }

    /// Creates a POSIX hard link `dst` referencing the same inode as `src`.
    pub fn link(&mut self, src: &str, dst: &str) -> io::Result<u64> {
        let src_ino = self.lookup_path_nofollow(src)?;
        let src_node = self.inodes.get(&src_ino).ok_or(io::ErrorKind::NotFound)?;
        if src_node.kind == InodeKind::Dir {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "cannot hard-link directory"));
        }
        let (dst_parent, dst_name) = self.resolve_parent(dst)?;
        if self.inodes.get(&dst_parent).is_some_and(|p| p.entries.contains_key(&dst_name)) {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "link destination exists"));
        }
        let now = now_ns();
        let op = WalOp::HardLink { src_ino, dst_parent, dst_name, now_ns: now };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(src_ino)
    }

    /// Unlinks a file or symlink at `path`, freeing its extents when `nlink` drops to 0.
    pub fn unlink(&mut self, path: &str) -> io::Result<()> {
        let (parent, name) = self.resolve_parent(path)?;
        let child_ino = *self
            .inodes
            .get(&parent)
            .and_then(|p| p.entries.get(&name))
            .ok_or(io::ErrorKind::NotFound)?;
        let child = self.inodes.get(&child_ino).ok_or(io::ErrorKind::NotFound)?;
        if child.kind == InodeKind::Dir {
            return Err(io::Error::new(io::ErrorKind::IsADirectory, "use rmdir for directories"));
        }
        let now = now_ns();
        let op = WalOp::Unlink { parent, name, now_ns: now };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    /// Removes an empty directory at `path`.
    pub fn rmdir(&mut self, path: &str) -> io::Result<()> {
        let (parent, name) = self.resolve_parent(path)?;
        let child_ino = *self
            .inodes
            .get(&parent)
            .and_then(|p| p.entries.get(&name))
            .ok_or(io::ErrorKind::NotFound)?;
        let child = self.inodes.get(&child_ino).ok_or(io::ErrorKind::NotFound)?;
        if child.kind != InodeKind::Dir {
            return Err(io::Error::new(io::ErrorKind::NotADirectory, "not a directory"));
        }
        if !child.entries.is_empty() {
            return Err(io::Error::new(io::ErrorKind::DirectoryNotEmpty, "directory not empty"));
        }
        let now = now_ns();
        let op = WalOp::Rmdir { parent, name, now_ns: now };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    /// Atomically renames `src` to `dst` following full POSIX semantics (including
    /// cross-directory moves and atomic overwrite of an existing destination file or empty dir).
    pub fn rename(&mut self, src: &str, dst: &str) -> io::Result<()> {
        let (src_parent, src_name) = self.resolve_parent(src)?;
        let (dst_parent, dst_name) = self.resolve_parent(dst)?;
        if src_parent == dst_parent && src_name == dst_name {
            return Ok(());
        }
        let src_ino = *self
            .inodes
            .get(&src_parent)
            .and_then(|p| p.entries.get(&src_name))
            .ok_or(io::ErrorKind::NotFound)?;
        let src_kind = self.inodes.get(&src_ino).ok_or(io::ErrorKind::NotFound)?.kind;

        // Prevent moving a directory inside its own subtree.
        if src_kind == InodeKind::Dir && self.is_descendant(src_ino, dst_parent) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot move directory into its own subtree",
            ));
        }
        if let Some(&dst_ino) = self.inodes.get(&dst_parent).and_then(|p| p.entries.get(&dst_name)) {
            if dst_ino == src_ino {
                // POSIX: renaming two hard links to the same inode is a no-op.
                return Ok(());
            }
            let dst_node = self.inodes.get(&dst_ino).ok_or(io::ErrorKind::NotFound)?;
            match (src_kind, dst_node.kind) {
                (InodeKind::Dir, InodeKind::Dir) => {
                    if !dst_node.entries.is_empty() {
                        return Err(io::Error::new(
                            io::ErrorKind::DirectoryNotEmpty,
                            "destination directory not empty",
                        ));
                    }
                }
                (InodeKind::Dir, _) => {
                    return Err(io::Error::new(
                        io::ErrorKind::NotADirectory,
                        "cannot overwrite non-directory with directory",
                    ));
                }
                (_, InodeKind::Dir) => {
                    return Err(io::Error::new(
                        io::ErrorKind::IsADirectory,
                        "cannot overwrite directory with non-directory",
                    ));
                }
                _ => {}
            }
        }
        let now = now_ns();
        let op = WalOp::Rename { src_parent, src_name, dst_parent, dst_name, now_ns: now };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    pub fn stat(&self, path: &str) -> io::Result<Stat> {
        let ino = self.lookup_path(path)?;
        Ok(self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?.stat())
    }

    pub fn lstat(&self, path: &str) -> io::Result<Stat> {
        let ino = self.lookup_path_nofollow(path)?;
        Ok(self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?.stat())
    }

    pub fn list_dir(&self, path: &str) -> io::Result<Vec<DirEntry>> {
        let ino = self.lookup_path(path)?;
        let dir = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        if dir.kind != InodeKind::Dir {
            return Err(io::Error::new(io::ErrorKind::NotADirectory, "not a directory"));
        }
        let mut out = Vec::with_capacity(dir.entries.len());
        for (name, &child_ino) in &dir.entries {
            if let Some(child) = self.inodes.get(&child_ino) {
                out.push(DirEntry { name: name.clone(), ino: child_ino, kind: child.kind });
            }
        }
        Ok(out)
    }

    /// Recursively walks all paths starting from `root_path` in lexicographical order.
    pub fn walk(&self, root_path: &str) -> io::Result<Vec<(String, Stat)>> {
        let start = self.lookup_path(root_path)?;
        let prefix = if root_path == "/" || root_path.is_empty() {
            String::new()
        } else {
            format!("/{}", split_components(root_path).join("/"))
        };
        let mut out = Vec::new();
        self.walk_rec(start, &prefix, &mut out);
        Ok(out)
    }

    fn walk_rec(&self, ino: u64, path: &str, out: &mut Vec<(String, Stat)>) {
        let Some(node) = self.inodes.get(&ino) else { return };
        let display = if path.is_empty() { "/".to_string() } else { path.to_string() };
        out.push((display, node.stat()));
        if node.kind == InodeKind::Dir {
            for (name, &child) in &node.entries {
                let next = if path.is_empty() {
                    format!("/{name}")
                } else {
                    format!("{path}/{name}")
                };
                self.walk_rec(child, &next, out);
            }
        }
    }

    // -----------------------------------------------------------------------
    // File Data I/O: inline packing, zero-elision, compression, AEAD, dedup,
    // and sub-extent 4 KiB CRC-verified self-healing reads
    // -----------------------------------------------------------------------

    /// Writes `data` at byte `offset` in file `path` (creating the file if absent).
    pub fn write(&mut self, path: &str, offset: u64, data: &[u8]) -> io::Result<usize> {
        let ino = match self.lookup_path(path) {
            Ok(i) => i,
            Err(e) if e.kind() == io::ErrorKind::NotFound => self.create(path, 0o644)?,
            Err(e) => return Err(e),
        };
        let cur_size = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?.size;
        let new_end = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow"))?;
        if new_end > cur_size {
            self.check_quotas_for_path(path, new_end - cur_size, 0)?;
        }
        self.write_inode(ino, offset, data)?;
        Ok(data.len())
    }

    /// Replaces the entire contents of `path` with `data` (create or truncate + write).
    pub fn write_all(&mut self, path: &str, data: &[u8]) -> io::Result<()> {
        let ino = match self.lookup_path(path) {
            Ok(i) => i,
            Err(e) if e.kind() == io::ErrorKind::NotFound => self.create(path, 0o644)?,
            Err(e) => return Err(e),
        };
        let node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        if node.kind != InodeKind::File {
            return Err(io::Error::new(io::ErrorKind::IsADirectory, "cannot write to non-file"));
        }
        let cur_size = node.size;
        if data.len() as u64 > cur_size {
            self.check_quotas_for_path(path, data.len() as u64 - cur_size, 0)?;
        }
        if cur_size > 0 {
            let op = WalOp::Truncate { ino, new_size: 0, now_ns: now_ns() };
            self.apply_wal_op(&op)?;
            self.pending_wal.push(op);
        }
        if !data.is_empty() {
            self.write_inode(ino, 0, data)?;
        }
        Ok(())
    }

    /// Reads up to `len` bytes from `path` starting at `offset`, performing end-to-end
    /// 4 KiB CRC-32C verification (and AEAD/BLAKE2s verification for encrypted/compressed
    /// extents) with transparent mirror/Reed-Solomon self-healing!
    pub fn read(&self, path: &str, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let ino = self.lookup_path(path)?;
        let node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        self.read_inode_range(node, offset, len)
    }

    /// Reads the entire file at `path`.
    pub fn read_all(&self, path: &str) -> io::Result<Vec<u8>> {
        let ino = self.lookup_path(path)?;
        let node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        self.read_inode_range(node, 0, node.size as usize)
    }

    /// Truncates or extends `path` to `new_size` bytes.
    pub fn truncate(&mut self, path: &str, new_size: u64) -> io::Result<()> {
        let ino = self.lookup_path(path)?;
        let node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        if node.kind != InodeKind::File {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "cannot truncate non-file"));
        }
        if new_size > node.size {
            self.check_quotas_for_path(path, new_size - node.size, 0)?;
        }
        let op = WalOp::Truncate { ino, new_size, now_ns: now_ns() };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    /// Punches a zero hole over `[offset .. offset + len)` in `path` (`fallocate(PUNCH_HOLE)`),
    /// releasing freed blocks CoW without changing file size.
    pub fn punch_hole(&mut self, path: &str, offset: u64, len: u64) -> io::Result<()> {
        let ino = self.lookup_path(path)?;
        let node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        if node.kind != InodeKind::File {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "cannot punch hole in non-file"));
        }
        let op = WalOp::PunchHole { ino, offset, len, now_ns: now_ns() };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    fn write_inode(&mut self, ino: u64, offset: u64, data: &[u8]) -> io::Result<()> {
        let mut node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?.clone();
        if node.kind != InodeKind::File {
            return Err(io::Error::new(io::ErrorKind::IsADirectory, "cannot write to non-file"));
        }
        if data.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "write offset overflow"))?;
        let now = now_ns();

        // Fast path 1: small files (<= 2 KiB) packed directly inside the inode (0 data seeks!).
        // Only if unencrypted or when staying inline (note: if encryption is enabled, keep
        // sensitive file payloads encrypted inside extents rather than plaintext inline!).
        let encrypted = (self.flags & Superblock::FLAG_ENCRYPTED) != 0;
        if !encrypted && node.extents.is_empty() && end <= INLINE_LIMIT as u64 {
            let op = WalOp::WriteInline { ino, offset, data: data.to_vec(), now_ns: now };
            self.apply_wal_op(&op)?;
            self.pending_wal.push(op);
            return Ok(());
        }

        // Batch all chunk mutations on a single `Inode` clone (O(E) instead of O(E^2)
        // cloning + Merkle rehashing!), and track newly allocated extents for atomic ENOSPC rollback.
        let mut batch_wal: Vec<WalOp> = Vec::new();
        let mut batch_deltas: Vec<ExtentDelta> = Vec::new();
        let mut newly_allocated: Vec<(u64, u32)> = Vec::new();

        // If promoting an existing non-empty inline file to extent-backed, flush inline prefix first.
        if !node.inline_data.is_empty() {
            let inline_bytes = std::mem::take(&mut node.inline_data);
            let (phys, is_new) = match self.store_physical_extent(ino, &inline_bytes) {
                Ok(r) => r,
                Err(e) => return Err(e),
            };
            if is_new {
                newly_allocated.push((phys.phys_lba, phys.phys_blocks));
            }
            let len = inline_bytes.len() as u64;
            let delta = node.apply_extent(FileExtent {
                file_off: 0,
                len,
                skip: 0,
                phys: Some(phys.clone()),
            });
            batch_deltas.push(delta);
            node.size = node.size.max(len);
            batch_wal.push(WalOp::WriteExtent {
                ino,
                file_off: 0,
                len,
                skip: 0,
                phys,
                now_ns: now,
            });
        }

        // Chunk large writes into MAX_EXTENT_BYTES (4 MiB) CoW extents.
        let nchunks = data.len().div_ceil(MAX_EXTENT_BYTES);
        if nchunks >= 4 {
            return self.write_inode_parallel(
                ino,
                node,
                offset,
                data,
                now,
                batch_wal,
                batch_deltas,
                newly_allocated,
            );
        }

        let mut chunks: Vec<(u64, &[u8], bool)> = Vec::with_capacity(nchunks);
        let mut cursor = 0usize;
        while cursor < data.len() {
            let chunk_len = (data.len() - cursor).min(MAX_EXTENT_BYTES);
            let chunk = &data[cursor..cursor + chunk_len];
            let file_off = offset + cursor as u64;
            let zero = is_zero(chunk);
            chunks.push((file_off, chunk, zero));
            cursor += chunk_len;
        }

        let mut hashes: Vec<Hash256> = vec![ZERO_HASH; chunks.len()];
        for (i, &(_, ch, zero)) in chunks.iter().enumerate() {
            if !zero {
                hashes[i] = blake2s(ch);
            }
        }

        for (i, &(file_off, chunk, zero)) in chunks.iter().enumerate() {
            let chunk_len = chunk.len();
            let chunk_end = file_off + chunk_len as u64;
            if zero {
                // Zero-elision: punch hole instead of consuming physical blocks!
                self.zero_elisions += 1;
                let delta = node.punch_hole_extents(file_off, chunk_len as u64);
                batch_deltas.push(delta);
                batch_wal.push(WalOp::PunchHole {
                    ino,
                    offset: file_off,
                    len: chunk_len as u64,
                    now_ns: now,
                });
                if chunk_end > node.size {
                    node.size = chunk_end;
                    batch_wal.push(WalOp::Truncate { ino, new_size: chunk_end, now_ns: now });
                }
            } else {
                let (phys, is_new) = match self.store_physical_extent_with_hash(ino, chunk, hashes[i]) {
                    Ok(r) => r,
                    Err(e) => {
                        for (lba, blks) in newly_allocated {
                            self.space.return_uncommitted(lba, blks);
                        }
                        self.rebuild_dedup_index();
                        return Err(e);
                    }
                };
                if is_new {
                    newly_allocated.push((phys.phys_lba, phys.phys_blocks));
                }
                let delta = node.apply_extent(FileExtent {
                    file_off,
                    len: chunk_len as u64,
                    skip: 0,
                    phys: Some(phys.clone()),
                });
                batch_deltas.push(delta);
                node.size = node.size.max(chunk_end);
                batch_wal.push(WalOp::WriteExtent {
                    ino,
                    file_off,
                    len: chunk_len as u64,
                    skip: 0,
                    phys,
                    now_ns: now,
                });
            }
        }

        // Commit all extent refcount deltas, single Merkle insert, and WAL records atomically.
        node.mtime_ns = now;
        node.ctime_ns = now;
        for delta in batch_deltas {
            self.apply_extent_delta(ino, delta);
        }
        self.inodes.insert(ino, node);
        self.pending_wal.extend(batch_wal);
        Ok(())
    }

    /// Multi-core parallel CoW extent write pipeline for large writes (`>= 4` extents):
    /// 1. Parallel `is_zero` + 4-way NEON `blake2s_4x` + optional compression + (if unencrypted) 4-lane `crc32c`.
    /// 2. Deterministic AG space allocation + dedup resolution with atomic ENOSPC rollback.
    /// 3. Parallel AEAD sealing (if encrypted) + concurrent `pool.write_blocks` across NVMe queues.
    /// 4. Single atomic `Inode` / `SpaceManager` / `MerkleMap` commit.
    #[allow(clippy::too_many_arguments)]
    fn write_inode_parallel(
        &mut self,
        ino: u64,
        mut node: Inode,
        offset: u64,
        data: &[u8],
        now: u64,
        mut batch_wal: Vec<WalOp>,
        mut batch_deltas: Vec<ExtentDelta>,
        mut newly_allocated: Vec<(u64, u32)>,
    ) -> io::Result<()> {
        use std::borrow::Cow;

        let nchunks = data.len().div_ceil(MAX_EXTENT_BYTES);
        let dedup = (self.flags & Superblock::FLAG_DEDUP) != 0;
        let compress = (self.flags & Superblock::FLAG_COMPRESSION) != 0;
        let enc_key = self.active_dek();
        let encrypted = enc_key.is_some();
        let align = self.pool.stripe_blocks();
        let next_txg = self.txg + 1;
        let fs_uuid = self.uuid;

        let chunk_specs: Vec<(u64, &[u8])> = (0..nchunks)
            .map(|i| {
                let start = i * MAX_EXTENT_BYTES;
                let end = (start + MAX_EXTENT_BYTES).min(data.len());
                (offset + start as u64, &data[start..end])
            })
            .collect();

        enum StagedChunk<'a> {
            Zero { file_off: u64, len: usize },
            Data {
                file_off: u64,
                logical_len: u32,
                content_hash: Hash256,
                encoding: ExtentEncoding,
                payload: Cow<'a, [u8]>,
                phys_blocks: u32,
                /// Precomputed per-4 KiB CRCs when unencrypted (still L2-hot right after hashing!).
                block_crcs: Option<Vec<u32>>,
            },
        }

        let workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(nchunks / 2)
            .max(1);

        // Fast overlapped zero-copy path when unencrypted and dedup is disabled:
        // Probe compressibility + zero-elision in <1 ms, pre-allocate contiguous AG LBAs,
        // then overlap 1 dedicated sequential coalesced `pwrite` thread (zero vnode lock
        // contention!) with all remaining cores running 4-way NEON `blake2s_4x` + 4-lane `crc32c`!
        let stripe_bytes = align as usize * BLOCK_SIZE;
        if !dedup && !encrypted {
            let mut flags_zero = vec![false; nchunks];
            let mut flags_try_comp = vec![false; nchunks];
            for (i, &(_, ch)) in chunk_specs.iter().enumerate() {
                if is_zero(ch) {
                    flags_zero[i] = true;
                } else if compress && crate::compress::likely_compressible(ch) {
                    flags_try_comp[i] = true;
                }
            }
            let any_comp = flags_try_comp.iter().any(|&b| b);
            if !any_comp {
                // Allocate LBAs up front for all non-zero chunks with atomic ENOSPC rollback.
                // For massive writes spanning > 1 AG, start at AG 0 so extents pack densely from
                // the start of the drive with zero mid-drive sparse gap!
                let total_est_blocks = (data.len().div_ceil(BLOCK_SIZE)) as u64;
                let single_ag_blocks = self.space.ags.first().map_or(0, |a| a.total_blocks());
                let preferred_ag = if total_est_blocks > single_ag_blocks {
                    0
                } else {
                    (ino as usize) % self.space.ags.len().max(1)
                };
                let mut lbas: Vec<Option<(u64, u32)>> = vec![None; nchunks];
                for (i, &(_, ch)) in chunk_specs.iter().enumerate() {
                    if flags_zero[i] {
                        continue;
                    }
                    let min_blks = ch.len().div_ceil(BLOCK_SIZE).max(1) as u64;
                    let pblks = min_blks.next_multiple_of(align) as u32;
                    let lba = match self.alloc_with_reclaim(preferred_ag, pblks) {
                        Ok(l) => l,
                        Err(e) => {
                            for (a_lba, a_blks) in newly_allocated {
                                self.space.return_uncommitted(a_lba, a_blks);
                            }
                            return Err(e);
                        }
                    };
                    newly_allocated.push((lba, pblks));
                    lbas[i] = Some((lba, pblks));
                }

                // Coalesce strictly contiguous aligned raw chunks into giant sequential write runs!
                // For Single/Mirror (zero-copy write_blocks), coalesce full AG runs (~280 MB each);
                // for Erasure, cap at 16 MiB to bound temporary parity buffer RAM.
                let max_run_bytes = match self.pool.profile() {
                    RaidProfile::Single | RaidProfile::Mirror => usize::MAX,
                    RaidProfile::Erasure { .. } => 16 * 1024 * 1024,
                };
                enum CoalescedWrite<'a> {
                    Borrowed { lba: u64, slice: &'a [u8] },
                    Padded { lba: u64, buf: Vec<u8> },
                }
                let mut io_runs: Vec<CoalescedWrite<'_>> = Vec::new();
                for (i, &(_, ch)) in chunk_specs.iter().enumerate() {
                    let Some((lba, pblks)) = lbas[i] else { continue };
                    let target_len = pblks as usize * BLOCK_SIZE;
                    if ch.len() == target_len && ch.len() % stripe_bytes == 0 {
                        let start_ptr = ch.as_ptr() as usize;
                        let can_merge = if let Some(CoalescedWrite::Borrowed {
                            lba: prev_lba,
                            slice: prev_slice,
                        }) = io_runs.last()
                        {
                            let prev_end_lba = *prev_lba + (prev_slice.len() / BLOCK_SIZE) as u64;
                            let prev_end_ptr = prev_slice.as_ptr() as usize + prev_slice.len();
                            prev_end_lba == lba
                                && prev_end_ptr == start_ptr
                                && prev_slice.len().saturating_add(ch.len()) <= max_run_bytes
                        } else {
                            false
                        };
                        if can_merge {
                            if let Some(CoalescedWrite::Borrowed { slice: prev_slice, .. }) =
                                io_runs.last_mut()
                            {
                                let base_off = prev_slice.as_ptr() as usize - data.as_ptr() as usize;
                                *prev_slice = &data[base_off..base_off + prev_slice.len() + ch.len()];
                            }
                        } else {
                            io_runs.push(CoalescedWrite::Borrowed { lba, slice: ch });
                        }
                    } else {
                        let mut buf = vec![0u8; target_len];
                        buf[..ch.len()].copy_from_slice(ch);
                        io_runs.push(CoalescedWrite::Padded { lba, buf });
                    }
                }

                // Sort coalesced I/O runs by ascending physical LBA so the backing device
                // receives a strictly monotonic sequential write stream (zero backward jumps!).
                io_runs.sort_unstable_by_key(|r| match r {
                    CoalescedWrite::Borrowed { lba, .. } | CoalescedWrite::Padded { lba, .. } => *lba,
                });

                // Overlap sequential I/O thread with dynamically load-balanced CPU SIMD workers
                // (lock-free AtomicUsize work-stealing eliminates P-core/E-core straggler tails!).
                let pool_ref = &self.pool;
                let cpu_workers = workers.saturating_sub(1).max(1);
                let mut hashes: Vec<Hash256> = vec![ZERO_HASH; nchunks];
                let mut crcs: Vec<Vec<u32>> = vec![Vec::new(); nchunks];

                // Group non-zero full-size chunks into 4-way NEON `blake2s_4x` batches and singletons.
                let mut groups4: Vec<[usize; 4]> = Vec::with_capacity(nchunks / 4);
                let mut singles: Vec<usize> = Vec::new();
                let mut pending4 = [0usize; 4];
                let mut p4_len = 0usize;
                for (i, &(_, ch)) in chunk_specs.iter().enumerate() {
                    if flags_zero[i] {
                        continue;
                    }
                    if ch.len() == MAX_EXTENT_BYTES {
                        pending4[p4_len] = i;
                        p4_len += 1;
                        if p4_len == 4 {
                            groups4.push(pending4);
                            p4_len = 0;
                        }
                    } else {
                        singles.push(i);
                    }
                }
                for &idx in &pending4[..p4_len] {
                    singles.push(idx);
                }

                let next_g4 = std::sync::atomic::AtomicUsize::new(0);
                let next_single = std::sync::atomic::AtomicUsize::new(0);
                let g4_ref = &groups4;
                let singles_ref = &singles;
                let specs_ref = &chunk_specs;
                let lbas_ref = &lbas;

                let io_res: io::Result<()> = {
                    // Dedicated sequential I/O writer runs on worker 0 (caller's warm P-core!),
                    // while persistent pool workers 1..=cpu_workers run 4-way NEON BLAKE2s + CRC-32C!
                    let total_tasks = cpu_workers + 1;
                    let io_err: std::sync::Mutex<Option<io::Error>> = std::sync::Mutex::new(None);
                    let cpu_results: Vec<std::sync::Mutex<Vec<(usize, Hash256, Vec<u32>)>>> =
                        (0..cpu_workers).map(|_| std::sync::Mutex::new(Vec::new())).collect();

                    run_parallel_pool(total_tasks, |wid| {
                        if wid == 0 {
                            for run in &io_runs {
                                let r = match run {
                                    CoalescedWrite::Borrowed { lba, slice } => {
                                        pool_ref.write_blocks(*lba, slice)
                                    }
                                    CoalescedWrite::Padded { lba, buf } => {
                                        pool_ref.write_blocks(*lba, buf)
                                    }
                                };
                                if let Err(e) = r {
                                    *io_err.lock().unwrap() = Some(e);
                                    return;
                                }
                            }
                            return;
                        }
                        let mut local = Vec::new();
                        loop {
                            let gi = next_g4.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if gi >= g4_ref.len() {
                                break;
                            }
                            let [i0, i1, i2, i3] = g4_ref[gi];
                            let h4 = blake2s_4x([
                                specs_ref[i0].1,
                                specs_ref[i1].1,
                                specs_ref[i2].1,
                                specs_ref[i3].1,
                            ]);
                            for (lane, &idx) in [i0, i1, i2, i3].iter().enumerate() {
                                let ch = specs_ref[idx].1;
                                let pblks = lbas_ref[idx].unwrap().1 as usize;
                                let b_crcs = if ch.len() == pblks * BLOCK_SIZE {
                                    PhysicalExtent::compute_block_crcs(ch)
                                } else {
                                    let mut v = PhysicalExtent::compute_block_crcs(ch);
                                    let zcrc = crc32c(&[0u8; BLOCK_SIZE]);
                                    v.resize(pblks, zcrc);
                                    v
                                };
                                local.push((idx, h4[lane], b_crcs));
                            }
                        }
                        loop {
                            let si = next_single.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if si >= singles_ref.len() {
                                break;
                            }
                            let idx = singles_ref[si];
                            let ch = specs_ref[idx].1;
                            let h = blake2s(ch);
                            let pblks = lbas_ref[idx].unwrap().1 as usize;
                            let mut b_crcs = Vec::with_capacity(pblks);
                            let full_blocks = ch.len() / BLOCK_SIZE;
                            for blk in ch[..full_blocks * BLOCK_SIZE].chunks_exact(BLOCK_SIZE) {
                                b_crcs.push(crc32c(blk));
                            }
                            let rem = ch.len() - full_blocks * BLOCK_SIZE;
                            if rem > 0 {
                                let mut pad = [0u8; BLOCK_SIZE];
                                pad[..rem].copy_from_slice(&ch[full_blocks * BLOCK_SIZE..]);
                                b_crcs.push(crc32c(&pad));
                            }
                            if b_crcs.len() < pblks {
                                let zcrc = crc32c(&[0u8; BLOCK_SIZE]);
                                b_crcs.resize(pblks, zcrc);
                            }
                            local.push((idx, h, b_crcs));
                        }
                        *cpu_results[wid - 1].lock().unwrap() = local;
                    });

                    for slot in cpu_results {
                        for (idx, h, c) in slot.into_inner().unwrap() {
                            hashes[idx] = h;
                            crcs[idx] = c;
                        }
                    }
                    match io_err.into_inner().unwrap() {
                        Some(e) => Err(e),
                        None => Ok(()),
                    }
                };

                if let Err(e) = io_res {
                    for (a_lba, a_blks) in newly_allocated {
                        self.space.return_uncommitted(a_lba, a_blks);
                    }
                    return Err(e);
                }

                // Commit metadata atomically in one pass.
                for (i, &(file_off, ch)) in chunk_specs.iter().enumerate() {
                    let chunk_end = file_off + ch.len() as u64;
                    if flags_zero[i] {
                        self.zero_elisions += 1;
                        let delta = node.punch_hole_extents(file_off, ch.len() as u64);
                        batch_deltas.push(delta);
                        batch_wal.push(WalOp::PunchHole {
                            ino,
                            offset: file_off,
                            len: ch.len() as u64,
                            now_ns: now,
                        });
                        if chunk_end > node.size {
                            node.size = chunk_end;
                            batch_wal.push(WalOp::Truncate {
                                ino,
                                new_size: chunk_end,
                                now_ns: now,
                            });
                        }
                    } else {
                        let (phys_lba, phys_blocks) = lbas[i].unwrap();
                        let phys = PhysicalExtent {
                            phys_lba,
                            phys_blocks,
                            logical_len: ch.len() as u32,
                            txg: next_txg,
                            encoding: ExtentEncoding::Raw,
                            key_id: 0,
                            auth_tag: [0u8; 16],
                            block_crcs: std::mem::take(&mut crcs[i]),
                            content_hash: hashes[i],
                        };
                        let delta = node.apply_extent(FileExtent {
                            file_off,
                            len: ch.len() as u64,
                            skip: 0,
                            phys: Some(phys.clone()),
                        });
                        batch_deltas.push(delta);
                        node.size = node.size.max(chunk_end);
                        batch_wal.push(WalOp::WriteExtent {
                            ino,
                            file_off,
                            len: ch.len() as u64,
                            skip: 0,
                            phys,
                            now_ns: now,
                        });
                    }
                }
                node.mtime_ns = now;
                node.ctime_ns = now;
                for delta in batch_deltas {
                    self.apply_extent_delta(ino, delta);
                }
                self.inodes.insert(ino, node);
                self.pending_wal.extend(batch_wal);
                return Ok(());
            }
        }

        // Stage 1: Parallel zero-check, 4-way NEON BLAKE2s-256, optional compression, and L2-hot CRC-32C.
        let per_worker = nchunks.div_ceil(workers);
        let mut staged: Vec<StagedChunk<'_>> = Vec::with_capacity(nchunks);
        let stage1_groups: Vec<Vec<StagedChunk<'_>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for slice in chunk_specs.chunks(per_worker) {
                handles.push(scope.spawn(move || {
                    let mut out: Vec<StagedChunk<'_>> = Vec::with_capacity(slice.len());
                    let mut zeros: Vec<bool> = Vec::with_capacity(slice.len());
                    let mut hashes: Vec<Hash256> = vec![ZERO_HASH; slice.len()];
                    let mut full_idxs: Vec<usize> = Vec::with_capacity(slice.len());

                    for (i, &(_, ch)) in slice.iter().enumerate() {
                        let z = is_zero(ch);
                        zeros.push(z);
                        if !z {
                            if ch.len() == MAX_EXTENT_BYTES {
                                full_idxs.push(i);
                            } else {
                                hashes[i] = blake2s(ch);
                            }
                        }
                    }

                    // Hash full-size chunks in 4-way transversal NEON SIMD batches!
                    let mut fi = 0usize;
                    while fi + 4 <= full_idxs.len() {
                        let (i0, i1, i2, i3) =
                            (full_idxs[fi], full_idxs[fi + 1], full_idxs[fi + 2], full_idxs[fi + 3]);
                        let h4 = blake2s_4x([slice[i0].1, slice[i1].1, slice[i2].1, slice[i3].1]);
                        hashes[i0] = h4[0];
                        hashes[i1] = h4[1];
                        hashes[i2] = h4[2];
                        hashes[i3] = h4[3];
                        fi += 4;
                    }
                    while fi < full_idxs.len() {
                        let idx = full_idxs[fi];
                        hashes[idx] = blake2s(slice[idx].1);
                        fi += 1;
                    }

                    for (i, &(file_off, ch)) in slice.iter().enumerate() {
                        if zeros[i] {
                            out.push(StagedChunk::Zero { file_off, len: ch.len() });
                        } else {
                            let (encoding, mut payload, phys_blocks) =
                                PhysicalExtent::stage_payload(ch, align, compress);
                            let block_crcs = if !encrypted {
                                let target_len = phys_blocks as usize * BLOCK_SIZE;
                                if payload.len() != target_len {
                                    let mut owned = payload.into_owned();
                                    owned.resize(target_len, 0);
                                    payload = Cow::Owned(owned);
                                }
                                Some(PhysicalExtent::compute_block_crcs(&payload))
                            } else {
                                None
                            };
                            out.push(StagedChunk::Data {
                                file_off,
                                logical_len: ch.len() as u32,
                                content_hash: hashes[i],
                                encoding,
                                payload,
                                phys_blocks,
                                block_crcs,
                            });
                        }
                    }
                    out
                }));
            }
            handles.into_iter().map(|h| h.join().expect("write stage1 worker panicked")).collect()
        });
        for grp in stage1_groups {
            staged.extend(grp);
        }

        // Stage 2: Deterministic AG space allocation & dedup resolution (with atomic ENOSPC rollback).
        enum WriteAction<'a> {
            Zero { file_off: u64, len: usize },
            DedupExisting { file_off: u64, len: usize, phys: PhysicalExtent },
            DedupInBatch { file_off: u64, len: usize, master_task: usize },
            WriteNew {
                file_off: u64,
                logical_len: u32,
                content_hash: Hash256,
                encoding: ExtentEncoding,
                payload: Cow<'a, [u8]>,
                phys_lba: u64,
                phys_blocks: u32,
                block_crcs: Option<Vec<u32>>,
            },
        }

        let preferred_ag = (ino as usize) % self.space.ags.len().max(1);
        let mut actions: Vec<WriteAction<'_>> = Vec::with_capacity(nchunks);
        let mut in_batch_dedup: HashMap<(Hash256, u32), usize> = HashMap::new();
        let mut write_task_indices: Vec<usize> = Vec::with_capacity(nchunks);

        for item in staged {
            match item {
                StagedChunk::Zero { file_off, len } => {
                    actions.push(WriteAction::Zero { file_off, len });
                }
                StagedChunk::Data {
                    file_off,
                    logical_len,
                    content_hash,
                    encoding,
                    payload,
                    phys_blocks,
                    block_crcs,
                } => {
                    if dedup {
                        if let Some(hit) = self.dedup_index.get(&(content_hash, logical_len)).cloned()
                            && self.space.refcounts.contains_key(&hit.phys_lba)
                        {
                            self.dedup_hits += 1;
                            actions.push(WriteAction::DedupExisting {
                                file_off,
                                len: logical_len as usize,
                                phys: hit,
                            });
                            continue;
                        }
                        if let Some(&master_task) = in_batch_dedup.get(&(content_hash, logical_len)) {
                            self.dedup_hits += 1;
                            actions.push(WriteAction::DedupInBatch {
                                file_off,
                                len: logical_len as usize,
                                master_task,
                            });
                            continue;
                        }
                    }
                    let phys_lba = match self.alloc_with_reclaim(preferred_ag, phys_blocks) {
                        Ok(lba) => lba,
                        Err(e) => {
                            for (lba, blks) in newly_allocated {
                                self.space.return_uncommitted(lba, blks);
                            }
                            self.rebuild_dedup_index();
                            return Err(e);
                        }
                    };
                    newly_allocated.push((phys_lba, phys_blocks));
                    let action_idx = actions.len();
                    let task_idx = write_task_indices.len();
                    write_task_indices.push(action_idx);
                    if dedup {
                        in_batch_dedup.insert((content_hash, logical_len), task_idx);
                    }
                    actions.push(WriteAction::WriteNew {
                        file_off,
                        logical_len,
                        content_hash,
                        encoding,
                        payload,
                        phys_lba,
                        phys_blocks,
                        block_crcs,
                    });
                }
            }
        }

        // Extract WriteNew tasks so Stage 3 workers can encrypt (if needed) and pwrite in parallel.
        struct NewWriteTask<'a> {
            logical_len: u32,
            content_hash: Hash256,
            encoding: ExtentEncoding,
            payload: Cow<'a, [u8]>,
            phys_lba: u64,
            phys_blocks: u32,
            block_crcs: Option<Vec<u32>>,
        }
        enum FinalAction {
            Zero { file_off: u64, len: usize },
            DedupExisting { file_off: u64, len: usize, phys: PhysicalExtent },
            DedupInBatch { file_off: u64, len: usize, master_task: usize },
            NewTask { file_off: u64, len: usize, task_idx: usize },
        }

        let mut tasks: Vec<NewWriteTask<'_>> = Vec::with_capacity(write_task_indices.len());
        let mut final_actions: Vec<FinalAction> = Vec::with_capacity(actions.len());
        for act in actions {
            match act {
                WriteAction::Zero { file_off, len } => {
                    final_actions.push(FinalAction::Zero { file_off, len });
                }
                WriteAction::DedupExisting { file_off, len, phys } => {
                    final_actions.push(FinalAction::DedupExisting { file_off, len, phys });
                }
                WriteAction::DedupInBatch { file_off, len, master_task } => {
                    final_actions.push(FinalAction::DedupInBatch { file_off, len, master_task });
                }
                WriteAction::WriteNew {
                    file_off,
                    logical_len,
                    content_hash,
                    encoding,
                    payload,
                    phys_lba,
                    phys_blocks,
                    block_crcs,
                } => {
                    let task_idx = tasks.len();
                    tasks.push(NewWriteTask {
                        logical_len,
                        content_hash,
                        encoding,
                        payload,
                        phys_lba,
                        phys_blocks,
                        block_crcs,
                    });
                    final_actions.push(FinalAction::NewTask {
                        file_off,
                        len: logical_len as usize,
                        task_idx,
                    });
                }
            }
        }

        // Stage 3: Parallel AEAD seal (if encrypted) + concurrent pool.write_blocks across NVMe queues!
        let mut completed: Vec<Option<PhysicalExtent>> = vec![None; tasks.len()];
        if !tasks.is_empty() {
            let io_workers = workers.min(tasks.len()).max(1);
            let per_io = tasks.len().div_ceil(io_workers);
            let pool_ref = &self.pool;
            let enc_ref = enc_key.as_ref();

            let io_res: io::Result<()> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(io_workers);
                let mut task_iter = tasks.into_iter();
                let mut out_rest = completed.as_mut_slice();
                while !out_rest.is_empty() {
                    let take = per_io.min(out_rest.len());
                    let (out_chunk, tail) = out_rest.split_at_mut(take);
                    out_rest = tail;
                    let sub_tasks: Vec<NewWriteTask<'_>> = task_iter.by_ref().take(take).collect();
                    handles.push(scope.spawn(move || -> io::Result<()> {
                        for (slot, t) in out_chunk.iter_mut().zip(sub_tasks) {
                            let (wire, phys) = if let Some(block_crcs) = t.block_crcs {
                                let meta = PhysicalExtent {
                                    phys_lba: t.phys_lba,
                                    phys_blocks: t.phys_blocks,
                                    logical_len: t.logical_len,
                                    txg: next_txg,
                                    encoding: t.encoding,
                                    key_id: 0,
                                    auth_tag: [0u8; 16],
                                    block_crcs,
                                    content_hash: t.content_hash,
                                };
                                (t.payload, meta)
                            } else {
                                PhysicalExtent::finalize_staged(
                                    t.encoding,
                                    t.payload,
                                    t.logical_len,
                                    t.phys_blocks,
                                    t.content_hash,
                                    t.phys_lba,
                                    next_txg,
                                    fs_uuid,
                                    enc_ref.map(|(id, k)| (*id, k)),
                                )
                            };
                            pool_ref.write_blocks(t.phys_lba, &wire)?;
                            *slot = Some(phys);
                        }
                        Ok(())
                    }));
                }
                let mut first_err = None;
                for h in handles {
                    if let Err(e) = h.join().expect("write stage3 worker panicked")
                        && first_err.is_none()
                    {
                        first_err = Some(e);
                    }
                }
                match first_err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            });

            if let Err(e) = io_res {
                for (lba, blks) in newly_allocated {
                    self.space.return_uncommitted(lba, blks);
                }
                self.rebuild_dedup_index();
                return Err(e);
            }
        }

        // Stage 4: Commit all metadata atomically into Inode, SpaceManager, dedup_index, MerkleMap, WAL.
        for phys_opt in &completed {
            if let Some(p) = phys_opt {
                if matches!(p.encoding, ExtentEncoding::Compressed { .. }) {
                    self.compressed_extents += 1;
                }
                if dedup {
                    self.dedup_index.insert((p.content_hash, p.logical_len), p.clone());
                }
            }
        }

        for act in final_actions {
            match act {
                FinalAction::Zero { file_off, len } => {
                    self.zero_elisions += 1;
                    let chunk_end = file_off + len as u64;
                    let delta = node.punch_hole_extents(file_off, len as u64);
                    batch_deltas.push(delta);
                    batch_wal.push(WalOp::PunchHole { ino, offset: file_off, len: len as u64, now_ns: now });
                    if chunk_end > node.size {
                        node.size = chunk_end;
                        batch_wal.push(WalOp::Truncate { ino, new_size: chunk_end, now_ns: now });
                    }
                }
                FinalAction::DedupExisting { file_off, len, phys } => {
                    let chunk_end = file_off + len as u64;
                    let delta = node.apply_extent(FileExtent {
                        file_off,
                        len: len as u64,
                        skip: 0,
                        phys: Some(phys.clone()),
                    });
                    batch_deltas.push(delta);
                    node.size = node.size.max(chunk_end);
                    batch_wal.push(WalOp::WriteExtent {
                        ino,
                        file_off,
                        len: len as u64,
                        skip: 0,
                        phys,
                        now_ns: now,
                    });
                }
                FinalAction::DedupInBatch { file_off, len, master_task }
                | FinalAction::NewTask { file_off, len, task_idx: master_task } => {
                    let phys = completed[master_task].as_ref().unwrap().clone();
                    let chunk_end = file_off + len as u64;
                    let delta = node.apply_extent(FileExtent {
                        file_off,
                        len: len as u64,
                        skip: 0,
                        phys: Some(phys.clone()),
                    });
                    batch_deltas.push(delta);
                    node.size = node.size.max(chunk_end);
                    batch_wal.push(WalOp::WriteExtent {
                        ino,
                        file_off,
                        len: len as u64,
                        skip: 0,
                        phys,
                        now_ns: now,
                    });
                }
            }
        }

        node.mtime_ns = now;
        node.ctime_ns = now;
        for delta in batch_deltas {
            self.apply_extent_delta(ino, delta);
        }
        self.inodes.insert(ino, node);
        self.pending_wal.extend(batch_wal);
        Ok(())
    }

    fn alloc_with_reclaim(&mut self, preferred_ag: usize, phys_blocks: u32) -> io::Result<u64> {
        match self.space.alloc(preferred_ag, phys_blocks) {
            Ok(lba) => Ok(lba),
            Err(e) => {
                let safe_txg = self.txg.saturating_sub(1);
                if self.space.has_reclaimable_deferred(safe_txg) {
                    let freed = self.space.drain_deferred_frees(safe_txg);
                    for (lba, len) in freed {
                        let _ = self.pool.trim_blocks(lba, len);
                    }
                    self.space.alloc(preferred_ag, phys_blocks)
                } else {
                    Err(e)
                }
            }
        }
    }

    fn store_physical_extent(
        &mut self,
        affinity_ino: u64,
        raw: &[u8],
    ) -> io::Result<(PhysicalExtent, bool)> {
        let content_hash = blake2s(raw);
        self.store_physical_extent_with_hash(affinity_ino, raw, content_hash)
    }

    fn store_physical_extent_with_hash(
        &mut self,
        affinity_ino: u64,
        raw: &[u8],
        content_hash: Hash256,
    ) -> io::Result<(PhysicalExtent, bool)> {
        let dedup = (self.flags & Superblock::FLAG_DEDUP) != 0;
        if dedup
            && let Some(hit) = self.dedup_index.get(&(content_hash, raw.len() as u32)).cloned()
            && self.space.refcounts.contains_key(&hit.phys_lba)
        {
            self.dedup_hits += 1;
            return Ok((hit, false));
        }

        let compress = (self.flags & Superblock::FLAG_COMPRESSION) != 0;
        let enc_key = self.active_dek();
        let align = self.pool.stripe_blocks();
        let next_txg = self.txg + 1;

        // Single-pass zero-copy staging: compress ONCE, allocate exact blocks, seal ONCE, CRC ONCE.
        let (encoding, payload, phys_blocks) =
            PhysicalExtent::stage_payload(raw, align, compress);
        let preferred_ag = (affinity_ino as usize) % self.space.ags.len().max(1);
        let phys_lba = self.alloc_with_reclaim(preferred_ag, phys_blocks)?;

        let (wire, phys) = PhysicalExtent::finalize_staged(
            encoding,
            payload,
            raw.len() as u32,
            phys_blocks,
            content_hash,
            phys_lba,
            next_txg,
            self.uuid,
            enc_key.as_ref().map(|(id, k)| (*id, k)),
        );
        debug_assert_eq!(phys.phys_blocks, phys_blocks);

        if let Err(e) = self.pool.write_blocks(phys_lba, &wire) {
            self.space.return_uncommitted(phys_lba, phys_blocks);
            return Err(e);
        }
        if matches!(phys.encoding, ExtentEncoding::Compressed { .. }) {
            self.compressed_extents += 1;
        }
        if dedup {
            self.dedup_index.insert((content_hash, raw.len() as u32), phys.clone());
        }
        Ok((phys, true))
    }

    fn read_inode_range(&self, node: &Inode, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        if node.kind != InodeKind::File {
            return Err(io::Error::new(io::ErrorKind::IsADirectory, "cannot read non-file"));
        }
        if offset >= node.size || len == 0 {
            return Ok(Vec::new());
        }
        let avail = (node.size - offset).min(len as u64) as usize;
        let mut out = vec![0u8; avail];

        if node.extents.is_empty() {
            let start = (offset as usize).min(node.inline_data.len());
            let end = (start + avail).min(node.inline_data.len());
            if start < end {
                out[..end - start].copy_from_slice(&node.inline_data[start..end]);
            }
            return Ok(out);
        }

        let req_end = offset + avail as u64;
        let scan_from = node
            .extents
            .range(..=offset)
            .next_back()
            .map(|(&k, _)| k)
            .unwrap_or(offset);

        struct ReadSpan<'a> {
            dst_off: usize,
            copy_len: usize,
            phys_byte_start: usize,
            phys: &'a PhysicalExtent,
        }

        let mut spans: Vec<ReadSpan<'_>> = Vec::new();
        for (_, ext) in node.extents.range(scan_from..req_end) {
            if ext.end() <= offset || ext.file_off >= req_end {
                continue;
            }
            let Some(phys) = &ext.phys else {
                continue; // sparse zero hole -> already zeroed in `out`
            };
            let ov_start = offset.max(ext.file_off);
            let ov_end = req_end.min(ext.end());
            spans.push(ReadSpan {
                dst_off: (ov_start - offset) as usize,
                copy_len: (ov_end - ov_start) as usize,
                phys_byte_start: (ext.skip + (ov_start - ext.file_off)) as usize,
                phys,
            });
        }

        let exec_span = |sp: &ReadSpan<'_>, dst: &mut [u8]| -> io::Result<()> {
            let phys = sp.phys;
            let phys_byte_start = sp.phys_byte_start;
            let phys_byte_end = phys_byte_start + sp.copy_len;
            if phys.key_id == 0 && matches!(phys.encoding, ExtentEncoding::Raw) {
                let first_blk = phys_byte_start / BLOCK_SIZE;
                let last_blk = (phys_byte_end - 1) / BLOCK_SIZE;
                let count = last_blk - first_blk + 1;
                if last_blk >= phys.block_crcs.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "extent block CRC table shorter than requested range",
                    ));
                }
                let in_blk_off = phys_byte_start - first_blk * BLOCK_SIZE;
                if in_blk_off == 0 && sp.copy_len == count * BLOCK_SIZE {
                    self.pool.read_blocks_verified_crcs_into(
                        phys.phys_lba + first_blk as u64,
                        dst,
                        &phys.block_crcs[first_blk..first_blk + count],
                        true,
                    )?;
                } else {
                    let blocks = self.pool.read_blocks_verified(
                        phys.phys_lba + first_blk as u64,
                        count,
                        true,
                        |i, blk| crc32c(blk) == phys.block_crcs[first_blk + i],
                    )?;
                    dst.copy_from_slice(&blocks[in_blk_off..in_blk_off + sp.copy_len]);
                }
            } else {
                let plain = self.read_physical_extent_full(phys, true)?;
                if phys_byte_end > plain.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "extent slice exceeds decoded payload length",
                    ));
                }
                dst.copy_from_slice(&plain[phys_byte_start..phys_byte_end]);
            }
            Ok(())
        };

        // Multi-core parallel verified read with dynamic lock-free work-stealing
        // (eliminates P-core/E-core straggler imbalance when reading >= 2 extents and >= 8 MiB!).
        if spans.len() >= 2 && avail >= 8 * 1024 * 1024 {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let nspans = spans.len();
            let workers = std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .min(nspans)
                .max(1);
            let out_base = out.as_mut_ptr() as usize;
            let spans_ref = &spans;
            let next_idx = AtomicUsize::new(0);
            let first_err: std::sync::Mutex<Option<io::Error>> = std::sync::Mutex::new(None);
            run_parallel_pool(workers, |_| {
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= nspans {
                        break;
                    }
                    let sp = &spans_ref[i];
                    // SAFETY: `spans` are derived from non-overlapping sorted BTreeMap
                    // extents within `0..avail`, and every `i` is claimed by at most one
                    // worker via atomic `fetch_add`, guaranteeing disjoint `&mut [u8]`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_base + sp.dst_off) as *mut u8,
                            sp.copy_len,
                        )
                    };
                    if let Err(e) = exec_span(sp, dst) {
                        let mut g = first_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        break;
                    }
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
        } else {
            for sp in &spans {
                exec_span(sp, &mut out[sp.dst_off..sp.dst_off + sp.copy_len])?;
            }
        }
        Ok(out)
    }

    fn read_physical_extent_full(&self, phys: &PhysicalExtent, allow_heal: bool) -> io::Result<Vec<u8>> {
        if phys.block_crcs.len() != phys.phys_blocks as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt block_crcs length in extent descriptor",
            ));
        }
        let raw_blocks = self.pool.read_blocks_verified(
            phys.phys_lba,
            phys.phys_blocks as usize,
            allow_heal,
            |i, blk| crc32c(blk) == phys.block_crcs[i],
        )?;
        phys.decode_full(raw_blocks, self.uuid, |kid| self.dek_for_id(kid))
    }

    // -----------------------------------------------------------------------
    // Attributes, Xattrs, and XFS-style Subtree Quotas
    // -----------------------------------------------------------------------

    pub fn chmod(&mut self, path: &str, mode: u32) -> io::Result<()> {
        let ino = self.lookup_path(path)?;
        let op = WalOp::SetAttr { ino, mode: Some(mode & 0o7777), uid: None, gid: None, mtime_ns: None };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    pub fn chown(&mut self, path: &str, uid: u32, gid: u32) -> io::Result<()> {
        let ino = self.lookup_path(path)?;
        let op = WalOp::SetAttr { ino, mode: None, uid: Some(uid), gid: Some(gid), mtime_ns: None };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    pub fn set_mtime(&mut self, path: &str, mtime_ns: u64) -> io::Result<()> {
        let ino = self.lookup_path(path)?;
        let op = WalOp::SetAttr { ino, mode: None, uid: None, gid: None, mtime_ns: Some(mtime_ns) };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    pub fn setxattr(&mut self, path: &str, key: &str, val: &[u8]) -> io::Result<()> {
        let ino = self.lookup_path(path)?;
        let op = WalOp::SetXattr { ino, key: key.to_string(), val: val.to_vec() };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    pub fn getxattr(&self, path: &str, key: &str) -> io::Result<Vec<u8>> {
        let ino = self.lookup_path(path)?;
        let node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        node.xattrs
            .get(key)
            .cloned()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "xattr not found"))
    }

    pub fn listxattr(&self, path: &str) -> io::Result<Vec<String>> {
        let ino = self.lookup_path(path)?;
        let node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        Ok(node.xattrs.keys().cloned().collect())
    }

    pub fn removexattr(&mut self, path: &str, key: &str) -> io::Result<()> {
        let ino = self.lookup_path(path)?;
        let node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        if !node.xattrs.contains_key(key) {
            return Err(io::Error::new(io::ErrorKind::NotFound, "xattr not found"));
        }
        let op = WalOp::RemoveXattr { ino, key: key.to_string() };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    /// Configures an XFS-style directory subtree quota (`0` means unlimited).
    pub fn set_quota(&mut self, dir_path: &str, limit: QuotaLimit) -> io::Result<()> {
        let dir_ino = self.lookup_path(dir_path)?;
        let node = self.inodes.get(&dir_ino).ok_or(io::ErrorKind::NotFound)?;
        if node.kind != InodeKind::Dir {
            return Err(io::Error::new(io::ErrorKind::NotADirectory, "quota requires a directory"));
        }
        let op = WalOp::SetQuota {
            dir_ino,
            max_bytes: limit.max_bytes,
            max_files: limit.max_files,
        };
        self.apply_wal_op(&op)?;
        self.pending_wal.push(op);
        Ok(())
    }

    /// Computes live subtree byte & file usage against the configured quota on `dir_path`.
    pub fn quota_usage(&self, dir_path: &str) -> io::Result<QuotaUsage> {
        let dir_ino = self.lookup_path(dir_path)?;
        let node = self.inodes.get(&dir_ino).ok_or(io::ErrorKind::NotFound)?;
        if node.kind != InodeKind::Dir {
            return Err(io::Error::new(io::ErrorKind::NotADirectory, "not a directory"));
        }
        let limit = node.project_quota.unwrap_or(QuotaLimit { max_bytes: 0, max_files: 0 });
        let (used_bytes, used_files) = self.subtree_usage(dir_ino);
        Ok(QuotaUsage { used_bytes, used_files, limit })
    }

    fn subtree_usage(&self, dir_ino: u64) -> (u64, u64) {
        let mut seen = BTreeSet::new();
        let mut bytes = 0u64;
        let mut files = 0u64;
        let mut stack = vec![dir_ino];
        while let Some(cur) = stack.pop() {
            let Some(node) = self.inodes.get(&cur) else { continue };
            for &child in node.entries.values() {
                if !seen.insert(child) {
                    continue;
                }
                if let Some(cnode) = self.inodes.get(&child) {
                    files += 1;
                    if cnode.kind == InodeKind::File {
                        bytes += cnode.size;
                    } else if cnode.kind == InodeKind::Dir {
                        stack.push(child);
                    }
                }
            }
        }
        (bytes, files)
    }

    fn check_quotas_for_path(&self, path: &str, add_bytes: u64, add_files: u64) -> io::Result<()> {
        let comps = split_components(path);
        let mut cur = ROOT_INO;
        // Check root quota + every existing ancestor directory along `path`.
        let mut ancestors = vec![ROOT_INO];
        for comp in comps.iter().take(comps.len().saturating_sub(1)) {
            if let Some(next) = self.inodes.get(&cur).and_then(|d| d.entries.get(*comp).copied()) {
                cur = next;
                ancestors.push(cur);
            } else {
                break;
            }
        }
        for anc in ancestors {
            if let Some(q) = self.inodes.get(&anc).and_then(|n| n.project_quota) {
                let (used_b, used_f) = self.subtree_usage(anc);
                if q.max_bytes > 0 && used_b.saturating_add(add_bytes) > q.max_bytes {
                    return Err(io::Error::new(
                        io::ErrorKind::StorageFull,
                        "subtree byte quota exceeded",
                    ));
                }
                if q.max_files > 0 && used_f.saturating_add(add_files) > q.max_files {
                    return Err(io::Error::new(
                        io::ErrorKind::StorageFull,
                        "subtree file-count quota exceeded",
                    ));
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // O(1) Copy-on-Write Reflinks (`clone_file`, `clone_range`)
    // -----------------------------------------------------------------------

    /// O(1) Copy-on-Write file reflink (`FICLONE`): creates `dst` sharing all physical
    /// extents of `src` with zero data copying; subsequent writes diverge CoW!
    pub fn clone_file(&mut self, src: &str, dst: &str) -> io::Result<u64> {
        let src_ino = self.lookup_path(src)?;
        let src_node = self.inodes.get(&src_ino).ok_or(io::ErrorKind::NotFound)?.clone();
        if src_node.kind != InodeKind::File {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "reflink requires a regular file"));
        }
        let dst_ino = self.create(dst, src_node.mode)?;
        if src_ino == dst_ino {
            return Ok(dst_ino);
        }
        self.check_quotas_for_path(dst, src_node.size, 0)?;
        let now = now_ns();
        let tr0 = WalOp::Truncate { ino: dst_ino, new_size: 0, now_ns: now };
        self.apply_wal_op(&tr0)?;
        self.pending_wal.push(tr0);

        if src_node.extents.is_empty() {
            if !src_node.inline_data.is_empty() {
                let op = WalOp::WriteInline {
                    ino: dst_ino,
                    offset: 0,
                    data: src_node.inline_data.clone(),
                    now_ns: now,
                };
                self.apply_wal_op(&op)?;
                self.pending_wal.push(op);
            }
        } else {
            for ext in src_node.extents.values() {
                if let Some(phys) = &ext.phys {
                    let op = WalOp::WriteExtent {
                        ino: dst_ino,
                        file_off: ext.file_off,
                        len: ext.len,
                        skip: ext.skip,
                        phys: phys.clone(),
                        now_ns: now,
                    };
                    self.apply_wal_op(&op)?;
                    self.pending_wal.push(op);
                }
            }
        }
        if self.inodes.get(&dst_ino).unwrap().size != src_node.size {
            let tr = WalOp::Truncate { ino: dst_ino, new_size: src_node.size, now_ns: now };
            self.apply_wal_op(&tr)?;
            self.pending_wal.push(tr);
        }
        Ok(dst_ino)
    }

    /// O(1) Copy-on-Write byte-range clone (`FICLONERANGE`) from `src[src_off..src_off+len]`
    /// into `dst[dst_off..dst_off+len]`, sharing underlying physical extents directly.
    pub fn clone_range(
        &mut self,
        src: &str,
        src_off: u64,
        dst: &str,
        dst_off: u64,
        len: u64,
    ) -> io::Result<()> {
        if len == 0 {
            return Ok(());
        }
        let src_ino = self.lookup_path(src)?;
        let src_node = self.inodes.get(&src_ino).ok_or(io::ErrorKind::NotFound)?.clone();
        if src_node.kind != InodeKind::File {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "clone_range requires files"));
        }
        if src_off.saturating_add(len) > src_node.size {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "clone_range past source EOF"));
        }
        let dst_ino = match self.lookup_path(dst) {
            Ok(i) => i,
            Err(e) if e.kind() == io::ErrorKind::NotFound => self.create(dst, src_node.mode)?,
            Err(e) => return Err(e),
        };
        let dst_node = self.inodes.get(&dst_ino).ok_or(io::ErrorKind::NotFound)?;
        if dst_node.kind != InodeKind::File {
            return Err(io::Error::new(io::ErrorKind::IsADirectory, "clone_range destination must be a file"));
        }
        let dst_end = dst_off
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "clone_range offset overflow"))?;
        if dst_end > dst_node.size {
            self.check_quotas_for_path(dst, dst_end - dst_node.size, 0)?;
        }
        let now = now_ns();
        let src_end = src_off + len;

        if src_node.extents.is_empty() {
            let mut slice = vec![0u8; len as usize];
            let s_start = (src_off as usize).min(src_node.inline_data.len());
            let s_end = (src_end as usize).min(src_node.inline_data.len());
            if s_start < s_end {
                slice[..s_end - s_start].copy_from_slice(&src_node.inline_data[s_start..s_end]);
            }
            return self.write_inode(dst_ino, dst_off, &slice);
        }

        // First promote destination if it currently holds inline data.
        let dst_inline = self.inodes.get(&dst_ino).unwrap().inline_data.clone();
        if !dst_inline.is_empty() {
            let (phys, _) = self.store_physical_extent(dst_ino, &dst_inline)?;
            let op = WalOp::WriteExtent {
                ino: dst_ino,
                file_off: 0,
                len: dst_inline.len() as u64,
                skip: 0,
                phys,
                now_ns: now,
            };
            self.apply_wal_op(&op)?;
            self.pending_wal.push(op);
        }

        // Clear target range first so holes in source stay holes in destination.
        let ph = WalOp::PunchHole { ino: dst_ino, offset: dst_off, len, now_ns: now };
        self.apply_wal_op(&ph)?;
        self.pending_wal.push(ph);

        for ext in src_node.extents.values() {
            if ext.end() <= src_off || ext.file_off >= src_end {
                continue;
            }
            let a = ext.file_off.max(src_off);
            let b = ext.end().min(src_end);
            let sub = ext.slice(a, b);
            if let Some(phys) = sub.phys {
                let op = WalOp::WriteExtent {
                    ino: dst_ino,
                    file_off: dst_off + (a - src_off),
                    len: b - a,
                    skip: sub.skip,
                    phys,
                    now_ns: now,
                };
                self.apply_wal_op(&op)?;
                self.pending_wal.push(op);
            }
        }
        let dst_end = dst_off + len;
        if self.inodes.get(&dst_ino).unwrap().size < dst_end {
            let tr = WalOp::Truncate { ino: dst_ino, new_size: dst_end, now_ns: now };
            self.apply_wal_op(&tr)?;
            self.pending_wal.push(tr);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // O(1) Snapshots, O(Δ) Merkle Diff, Rollback, and Incremental Send/Recv
    // -----------------------------------------------------------------------

    /// Creates an instant O(1) CoW snapshot named `name` and commits it atomically.
    pub fn create_snapshot(&mut self, name: &str) -> io::Result<SnapshotInfo> {
        if name.is_empty() || self.snapshots.contains_key(name) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "invalid or duplicate snapshot name",
            ));
        }
        let snap_id = self.next_snap_id;
        self.next_snap_id += 1;
        let now = now_ns();
        let tree = self.inodes.clone(); // O(1) Arc clone of MerkleMap root!
        let root_hash = tree.root_hash();
        let inode_count = tree.len();

        // Pin all physical extents owned by this snapshot in refcount + rmap!
        for (&ino, node) in tree.entries() {
            for (file_off, phys) in node.phys_refs() {
                self.space.retain(
                    phys.phys_lba,
                    phys.phys_blocks,
                    RmapOwner::SnapshotInode { snap_id, ino, file_off },
                );
            }
        }

        let snap = Snapshot {
            id: snap_id,
            name: name.to_string(),
            txg: self.txg + 1,
            created_ns: now,
            root_hash,
            inodes: tree,
        };
        self.snapshots.insert(name.to_string(), snap);
        self.checkpoint()?;
        Ok(SnapshotInfo { id: snap_id, name: name.to_string(), txg: self.txg, created_ns: now, root_hash, inode_count })
    }

    /// Deletes snapshot `name`, releasing any physical extents not shared with live files
    /// or other snapshots cleanly CoW.
    pub fn delete_snapshot(&mut self, name: &str) -> io::Result<()> {
        let snap = self
            .snapshots
            .remove(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "snapshot not found"))?;
        let next_txg = self.txg + 1;
        for (&ino, node) in snap.inodes.entries() {
            for (file_off, phys) in node.phys_refs() {
                self.space.release(
                    phys.phys_lba,
                    &RmapOwner::SnapshotInode { snap_id: snap.id, ino, file_off },
                    next_txg,
                );
            }
        }
        self.checkpoint()
    }

    pub fn list_snapshots(&self) -> Vec<SnapshotInfo> {
        self.snapshots
            .values()
            .map(|s| SnapshotInfo {
                id: s.id,
                name: s.name.clone(),
                txg: s.txg,
                created_ns: s.created_ns,
                root_hash: s.root_hash,
                inode_count: s.inodes.len(),
            })
            .collect()
    }

    /// Reads a file directly out of immutable snapshot `snap_name` without rolling back.
    pub fn read_snapshot_file(&self, snap_name: &str, path: &str) -> io::Result<Vec<u8>> {
        let snap = self
            .snapshots
            .get(snap_name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "snapshot not found"))?;
        let ino = resolve_path_in_tree(&snap.inodes, path)?;
        let node = snap.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
        self.read_inode_range(node, 0, node.size as usize)
    }

    /// Rolls the live volume atomically back to snapshot `snap_name` in O(1) CoW time!
    pub fn rollback_snapshot(&mut self, snap_name: &str) -> io::Result<()> {
        let target_tree = self
            .snapshots
            .get(snap_name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "snapshot not found"))?
            .inodes
            .clone();
        let old_tree = std::mem::replace(&mut self.inodes, target_tree.clone());
        let next_txg = self.txg + 1;
        // Retain all extents in target FIRST so shared extents never hit rc=0!
        for (&ino, node) in target_tree.entries() {
            for (file_off, phys) in node.phys_refs() {
                self.space.retain(
                    phys.phys_lba,
                    phys.phys_blocks,
                    RmapOwner::LiveInode { ino, file_off },
                );
            }
        }
        // Release all extents from old live tree.
        for (&ino, node) in old_tree.entries() {
            for (file_off, phys) in node.phys_refs() {
                self.space.release(
                    phys.phys_lba,
                    &RmapOwner::LiveInode { ino, file_off },
                    next_txg,
                );
            }
        }
        self.pending_wal.clear();
        self.rebuild_dedup_index();
        self.checkpoint()
    }

    /// Computes an O(Δ log N) structural Merkle diff between snapshot `from_snap` and
    /// `to_snap` (`None` means the live volume!).
    pub fn diff_snapshots(&self, from_snap: &str, to_snap: Option<&str>) -> io::Result<SnapshotDiff> {
        let a = &self
            .snapshots
            .get(from_snap)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "base snapshot not found"))?
            .inodes;
        let b = match to_snap {
            Some(name) => {
                &self
                    .snapshots
                    .get(name)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "target snapshot not found"))?
                    .inodes
            }
            None => &self.inodes,
        };
        let raw_diff = a.diff(b);
        let paths_a = build_path_index(a);
        let paths_b = build_path_index(b);
        let mut out = SnapshotDiff::default();
        for item in raw_diff {
            match item {
                DiffEntry::Added(ino, _) => {
                    out.added_inodes.push(ino);
                    if let Some(ps) = paths_b.get(&ino) {
                        out.added_paths.extend(ps.iter().cloned());
                    }
                }
                DiffEntry::Removed(ino, _) => {
                    out.removed_inodes.push(ino);
                    if let Some(ps) = paths_a.get(&ino) {
                        out.removed_paths.extend(ps.iter().cloned());
                    }
                }
                DiffEntry::Modified { key: ino, .. } => {
                    out.modified_inodes.push(ino);
                    if let Some(ps) = paths_b.get(&ino) {
                        out.modified_paths.extend(ps.iter().cloned());
                    }
                }
            }
        }
        out.added_paths.sort();
        out.removed_paths.sort();
        out.modified_paths.sort();
        Ok(out)
    }

    /// Emits a self-verifying full (`base_snap = None`) or incremental (`base_snap = Some(..)`)
    /// replication stream using O(Δ log N) Merkle tree diffing!
    pub fn send_snapshot(&self, base_snap: Option<&str>, target_snap: &str) -> io::Result<Vec<u8>> {
        let target = self
            .snapshots
            .get(target_snap)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "target snapshot not found"))?;
        let target_state_hash = self.compute_tree_state_hash(&target.inodes)?;
        let mut ops = Vec::new();

        let (is_incremental, base_state_hash) = if let Some(bname) = base_snap {
            let base = self
                .snapshots
                .get(bname)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "base snapshot not found"))?;
            let bh = self.compute_tree_state_hash(&base.inodes)?;
            for item in base.inodes.diff(&target.inodes) {
                match item {
                    DiffEntry::Removed(ino, _) => ops.push(SendOp::RemoveInode { ino }),
                    DiffEntry::Added(_, new_node) => {
                        ops.push(inode_meta_op(&new_node));
                        self.emit_full_file_ops(&new_node, &mut ops)?;
                    }
                    DiffEntry::Modified { old, new, .. } => {
                        ops.push(inode_meta_op(&new));
                        if new.kind == InodeKind::File {
                            self.emit_delta_file_ops(&old, &new, &mut ops)?;
                        }
                    }
                }
            }
            (true, bh)
        } else {
            for (_, node) in target.inodes.entries() {
                ops.push(inode_meta_op(node));
                if node.kind == InodeKind::File {
                    self.emit_full_file_ops(node, &mut ops)?;
                }
            }
            (false, ZERO_HASH)
        };

        let stream = SendStream { is_incremental, base_state_hash, target_state_hash, ops };
        Ok(stream.encode())
    }

    /// Applies a replication stream produced by [`StrataFs::send_snapshot`], verifies the
    /// BLAKE2s-256 stream digest AND verifies that the resulting canonical logical state
    /// hash matches the sender's `target_state_hash` bit-for-bit, then snapshots as `snap_name`!
    pub fn recv_snapshot(&mut self, stream_bytes: &[u8], snap_name: &str) -> io::Result<Hash256> {
        if snap_name.is_empty() || self.snapshots.contains_key(snap_name) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "invalid or duplicate snapshot name",
            ));
        }
        let stream = SendStream::decode(stream_bytes)?;
        if stream.is_incremental {
            let cur_hash = self.state_hash()?;
            if cur_hash != stream.base_state_hash {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "incremental receive base state hash mismatch",
                ));
            }
        } else {
            // Full receive resets live tree cleanly (retaining any existing snapshots untouched).
            let old = std::mem::replace(&mut self.inodes, MerkleMap::new());
            let next_txg = self.txg + 1;
            for (&ino, node) in old.entries() {
                for (file_off, phys) in node.phys_refs() {
                    self.space.release(phys.phys_lba, &RmapOwner::LiveInode { ino, file_off }, next_txg);
                }
            }
        }

        let next_txg = self.txg + 1;
        for op in stream.ops {
            match op {
                SendOp::RemoveInode { ino } => {
                    if let Some(old) = self.inodes.remove(&ino) {
                        for (file_off, phys) in old.phys_refs() {
                            self.space.release(phys.phys_lba, &RmapOwner::LiveInode { ino, file_off }, next_txg);
                        }
                    }
                }
                SendOp::PutInodeMeta {
                    ino,
                    kind,
                    mode,
                    uid,
                    gid,
                    nlink,
                    size,
                    generation,
                    ctime_ns,
                    mtime_ns,
                    btime_ns,
                    entries,
                    symlink_target,
                    xattrs,
                    project_quota,
                } => {
                    self.next_ino = self.next_ino.max(ino + 1);
                    let mut node = self.inodes.get(&ino).cloned().unwrap_or_else(|| Inode::new_file(ino, mode, btime_ns));
                    if node.kind != kind {
                        for (file_off, phys) in node.phys_refs() {
                            self.space.release(phys.phys_lba, &RmapOwner::LiveInode { ino, file_off }, next_txg);
                        }
                        node.inline_data.clear();
                        node.extents.clear();
                    }
                    node.kind = kind;
                    node.mode = mode;
                    node.uid = uid;
                    node.gid = gid;
                    node.nlink = nlink;
                    node.size = size;
                    node.generation = generation;
                    node.ctime_ns = ctime_ns;
                    node.mtime_ns = mtime_ns;
                    node.btime_ns = btime_ns;
                    node.entries = entries;
                    node.symlink_target = symlink_target;
                    node.xattrs = xattrs;
                    node.project_quota = project_quota;
                    self.inodes.insert(ino, node);
                }
                SendOp::WriteData { ino, offset, data } => {
                    // Save exact timestamps from PutInodeMeta so write doesn't alter received mtime/ctime.
                    let (saved_c, saved_m, saved_sz) = {
                        let n = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?;
                        (n.ctime_ns, n.mtime_ns, n.size)
                    };
                    self.write_inode(ino, offset, &data)?;
                    if let Some(mut n) = self.inodes.get(&ino).cloned() {
                        n.ctime_ns = saved_c;
                        n.mtime_ns = saved_m;
                        n.size = saved_sz.max(n.size);
                        self.inodes.insert(ino, n);
                    }
                }
                SendOp::PunchHole { ino, offset, len } => {
                    let mut n = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?.clone();
                    let delta = n.punch_hole_extents(offset, len);
                    self.apply_extent_delta(ino, delta);
                    self.inodes.insert(ino, n);
                }
                SendOp::Truncate { ino, new_size } => {
                    let mut n = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?.clone();
                    let delta = n.truncate_to(new_size);
                    self.apply_extent_delta(ino, delta);
                    self.inodes.insert(ino, n);
                }
            }
        }

        let actual_hash = self.state_hash()?;
        if actual_hash != stream.target_state_hash {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "received filesystem state hash does not match stream target digest",
            ));
        }
        self.pending_wal.clear();
        self.create_snapshot(snap_name)?;
        Ok(actual_hash)
    }

    fn emit_full_file_ops(&self, node: &Inode, ops: &mut Vec<SendOp>) -> io::Result<()> {
        if node.extents.is_empty() {
            if !node.inline_data.is_empty() {
                ops.push(SendOp::WriteData {
                    ino: node.ino,
                    offset: 0,
                    data: node.inline_data.clone(),
                });
            }
        } else {
            for ext in node.extents.values() {
                if ext.phys.is_some() {
                    let data = self.read_inode_range(node, ext.file_off, ext.len as usize)?;
                    ops.push(SendOp::WriteData { ino: node.ino, offset: ext.file_off, data });
                }
            }
        }
        Ok(())
    }

    fn emit_delta_file_ops(&self, old: &Inode, new: &Inode, ops: &mut Vec<SendOp>) -> io::Result<()> {
        if new.size < old.size {
            ops.push(SendOp::Truncate { ino: new.ino, new_size: new.size });
        }
        if new.extents.is_empty() {
            if old.extents.is_empty() && old.inline_data == new.inline_data {
                return Ok(());
            }
            if !old.extents.is_empty() {
                ops.push(SendOp::Truncate { ino: new.ino, new_size: 0 });
            }
            if !new.inline_data.is_empty() {
                ops.push(SendOp::WriteData {
                    ino: new.ino,
                    offset: 0,
                    data: new.inline_data.clone(),
                });
            }
            if new.inline_data.len() as u64 != new.size {
                ops.push(SendOp::Truncate { ino: new.ino, new_size: new.size });
            }
            return Ok(());
        }
        // If `old` held inline data and `new` switched to extents, clear stale inline prefix first.
        if old.extents.is_empty() && !old.inline_data.is_empty() {
            ops.push(SendOp::PunchHole {
                ino: new.ino,
                offset: 0,
                len: old.inline_data.len() as u64,
            });
        }
        // Clear any old ranges no longer backed by the identical extent, then send changed extents!
        for (off, old_ext) in &old.extents {
            if new.extents.get(off) != Some(old_ext) {
                let end = old_ext.end().min(new.size);
                if end > old_ext.file_off {
                    ops.push(SendOp::PunchHole {
                        ino: new.ino,
                        offset: old_ext.file_off,
                        len: end - old_ext.file_off,
                    });
                }
            }
        }
        for (off, new_ext) in &new.extents {
            if old.extents.get(off) == Some(new_ext) {
                continue; // Unchanged extent -> zero bytes transmitted!
            }
            if new_ext.phys.is_some() {
                let data = self.read_inode_range(new, new_ext.file_off, new_ext.len as usize)?;
                ops.push(SendOp::WriteData { ino: new.ino, offset: new_ext.file_off, data });
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Online Maintenance: Key Rotation, Defrag, Grow, **SHRINK**, Scrub,
    // Verify (online fsck), and Device Rebuild
    // -----------------------------------------------------------------------

    /// Online AEAD encryption key rotation (or enabling encryption on an existing plaintext
    /// volume!): re-encrypts every live & snapshot extent Copy-on-Write under `new_master_key`
    /// with fresh nonces/AAD, trims old ciphertext blocks, and commits atomically.
    pub fn rotate_key(&mut self, new_master_key: Key256) -> io::Result<u32> {
        self.checkpoint()?;
        let new_key_id = self.active_key_id + 1;
        let new_dek = derive_dek(&new_master_key, self.uuid, new_key_id);
        let compress = (self.flags & Superblock::FLAG_COMPRESSION) != 0;
        let align = self.pool.stripe_blocks();
        let next_txg = self.txg + 1;

        // Also promote any plaintext inline files into encrypted extents!
        let inline_inos: Vec<u64> = self
            .inodes
            .entries()
            .into_iter()
            .filter(|(_, n)| n.kind == InodeKind::File && !n.inline_data.is_empty())
            .map(|(&ino, _)| ino)
            .collect();
        for ino in inline_inos {
            let mut node = self.inodes.get(&ino).unwrap().clone();
            let raw = std::mem::take(&mut node.inline_data);
            let (_, probe) = PhysicalExtent::prepare_on_disk(
                &raw,
                0,
                align,
                next_txg,
                self.uuid,
                compress,
                Some((new_key_id, &new_dek)),
            );
            let new_lba = self.space.alloc((ino as usize) % self.space.ags.len().max(1), probe.phys_blocks)?;
            let (wire, new_phys) = PhysicalExtent::prepare_on_disk(
                &raw,
                new_lba,
                align,
                next_txg,
                self.uuid,
                compress,
                Some((new_key_id, &new_dek)),
            );
            self.pool.write_blocks(new_lba, &wire)?;
            let delta = node.apply_extent(FileExtent {
                file_off: 0,
                len: raw.len() as u64,
                skip: 0,
                phys: Some(new_phys),
            });
            self.apply_extent_delta(ino, delta);
            self.inodes.insert(ino, node);
        }

        // Re-encrypt every unique physical data extent across live inodes AND snapshots.
        let targets: Vec<(u64, Vec<RmapOwner>)> = self
            .space
            .rmap
            .iter()
            .filter(|(_, owners)| !owners.iter().any(|o| matches!(o, RmapOwner::Checkpoint { .. })))
            .map(|(&lba, owners)| (lba, owners.clone()))
            .collect();

        for (old_lba, owners) in targets {
            let Some(first_owner) = owners.first() else {
                continue;
            };
            let Some(old_phys) = self.find_phys_for_owner(first_owner, old_lba) else {
                continue;
            };
            if old_phys.key_id == new_key_id {
                continue;
            }
            let plain = self.read_physical_extent_full(&old_phys, true)?;
            let content_hash = old_phys.content_hash;
            let (encoding, payload, phys_blocks) =
                PhysicalExtent::stage_payload(&plain, align, compress);
            let pref_ag = match first_owner {
                RmapOwner::LiveInode { ino, .. } | RmapOwner::SnapshotInode { ino, .. } => {
                    (*ino as usize) % self.space.ags.len().max(1)
                }
                _ => 0,
            };
            let new_lba = self.space.alloc(pref_ag, phys_blocks)?;
            let (wire, new_phys) = PhysicalExtent::finalize_staged(
                encoding,
                payload,
                plain.len() as u32,
                phys_blocks,
                content_hash,
                new_lba,
                next_txg,
                self.uuid,
                Some((new_key_id, &new_dek)),
            );
            self.pool.write_blocks(new_lba, &wire)?;
            self.remap_owners(old_lba, &owners, new_phys, next_txg);
        }

        // Promote any inline data inside snapshots too so old plaintext doesn't linger.
        let snap_names: Vec<String> = self.snapshots.keys().cloned().collect();
        for sname in snap_names {
            let mut snap = self.snapshots.get(&sname).unwrap().clone();
            let mut changed = false;
            let s_inlines: Vec<u64> = snap
                .inodes
                .entries()
                .into_iter()
                .filter(|(_, n)| n.kind == InodeKind::File && !n.inline_data.is_empty())
                .map(|(&ino, _)| ino)
                .collect();
            for ino in s_inlines {
                let mut node = snap.inodes.get(&ino).unwrap().clone();
                let raw = std::mem::take(&mut node.inline_data);
                let (_, probe) = PhysicalExtent::prepare_on_disk(
                    &raw,
                    0,
                    align,
                    next_txg,
                    self.uuid,
                    compress,
                    Some((new_key_id, &new_dek)),
                );
                let pref_ag = (ino as usize) % self.space.ags.len().max(1);
                let new_lba = self.space.alloc(pref_ag, probe.phys_blocks)?;
                let (wire, new_phys) = PhysicalExtent::prepare_on_disk(
                    &raw,
                    new_lba,
                    align,
                    next_txg,
                    self.uuid,
                    compress,
                    Some((new_key_id, &new_dek)),
                );
                self.pool.write_blocks(new_lba, &wire)?;
                let phys_blocks = new_phys.phys_blocks;
                node.extents.insert(
                    0,
                    FileExtent { file_off: 0, len: raw.len() as u64, skip: 0, phys: Some(new_phys) },
                );
                self.space.retain(
                    new_lba,
                    phys_blocks,
                    RmapOwner::SnapshotInode { snap_id: snap.id, ino, file_off: 0 },
                );
                snap.inodes.insert(ino, node);
                changed = true;
            }
            if changed {
                snap.root_hash = snap.inodes.root_hash();
                self.snapshots.insert(sname, snap);
            }
        }

        self.master_key = Some(new_master_key);
        self.active_key_id = new_key_id;
        self.flags |= Superblock::FLAG_ENCRYPTED;
        self.key_check = Some(make_key_check(&new_master_key, self.uuid, new_key_id));
        self.rebuild_dedup_index();

        // Commit two clean epochs so old ciphertext blocks are drained and TRIMmed!
        self.checkpoint()?;
        self.checkpoint()?;
        Ok(new_key_id)
    }

    /// Online file defragmentation: coalesces a fragmented file's extents into contiguous
    /// 4 MiB CoW extents without blocking reads or breaking snapshots.
    pub fn defrag_file(&mut self, path: &str) -> io::Result<usize> {
        let ino = self.lookup_path(path)?;
        let node = self.inodes.get(&ino).ok_or(io::ErrorKind::NotFound)?.clone();
        if node.kind != InodeKind::File {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "defrag requires a regular file"));
        }
        if node.extents.len() <= 1 {
            return Ok(node.extents.len());
        }
        let full = self.read_inode_range(&node, 0, node.size as usize)?;
        let saved_c = node.ctime_ns;
        let saved_m = node.mtime_ns;
        let tr = WalOp::Truncate { ino, new_size: 0, now_ns: saved_m };
        self.apply_wal_op(&tr)?;
        self.pending_wal.push(tr);
        if !full.is_empty() {
            self.write_inode(ino, 0, &full)?;
        }
        if let Some(mut updated) = self.inodes.get(&ino).cloned() {
            updated.ctime_ns = saved_c;
            updated.mtime_ns = saved_m;
            let cnt = updated.extents.len();
            self.inodes.insert(ino, updated);
            Ok(cnt)
        } else {
            Ok(0)
        }
    }

    /// Online capacity growth (like `xfs_growfs`): expands all devices, extends the AG
    /// free-space trees, and commits an updated superblock ring without unmounting.
    pub fn grow(&mut self, new_logical_blocks: u64) -> io::Result<()> {
        let align = self.pool.stripe_blocks();
        let target = new_logical_blocks - (new_logical_blocks % align);
        if target <= self.space.total_blocks {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "grow target must exceed current logical block count",
            ));
        }
        self.checkpoint()?;
        self.pool.resize_logical(target)?;
        self.space.grow_to(target)?;
        self.checkpoint()?;
        Ok(())
    }

    /// **True online shrink** — the headline capability XFS cannot do!
    ///
    /// Uses StrataFS's first-class `rmap` backpointers to evacuate every live data extent,
    /// snapshot extent, and checkpoint bundle sitting at or above `new_logical_blocks` into
    /// lower Allocation Groups Copy-on-Write, verifies zero live references remain in the
    /// tail, TRIMs vacated extents, shrinks AG geometry, resizes all pool devices, and
    /// commits the updated superblock ring at the new head + tail positions.
    pub fn shrink(&mut self, new_logical_blocks: u64) -> io::Result<u64> {
        let align = self.pool.stripe_blocks();
        let target = new_logical_blocks - (new_logical_blocks % align);
        if target >= self.space.total_blocks {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shrink target must be smaller than current logical block count",
            ));
        }
        if target <= self.space.alloc_start_lba + align * 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shrink target too small for Micro-WAL and metadata",
            ));
        }

        // Flush WAL and reclaim all prior deferred frees so low-LBA space is maximized.
        self.checkpoint()?;
        let pre_reclaimed = self.space.drain_deferred_frees(self.txg);
        for (lba, len) in pre_reclaimed {
            let _ = self.pool.trim_blocks(lba, len);
        }

        // Evacuate every data/snapshot extent touching `>= target`.
        let tail = self.space.extents_at_or_above(target);
        let next_txg = self.txg + 1;
        let mut moved_blocks = 0u64;
        for (old_lba, phys_blocks, owners) in tail {
            if owners.iter().any(|o| matches!(o, RmapOwner::Checkpoint { .. })) {
                continue; // Checkpoint bundle is relocated cleanly in the commit step below.
            }
            let Some(first_owner) = owners.first() else {
                continue;
            };
            let Some(old_phys) = self.find_phys_for_owner(first_owner, old_lba) else {
                continue;
            };
            let new_lba = self.space.alloc_below(0, phys_blocks, Some(target))?;
            let (wire, new_phys) = if old_phys.key_id != 0 {
                // AEAD binds `phys_lba` into nonce & AAD -> decrypt and re-seal at `new_lba`!
                let plain = self.read_physical_extent_full(&old_phys, true)?;
                let dek = self.dek_for_id(old_phys.key_id).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::PermissionDenied, "missing key during shrink")
                })?;
                let compress = matches!(old_phys.encoding, ExtentEncoding::Compressed { .. });
                let (w, p) = PhysicalExtent::prepare_on_disk(
                    &plain,
                    new_lba,
                    align,
                    next_txg,
                    self.uuid,
                    compress,
                    Some((old_phys.key_id, &dek)),
                );
                if p.phys_blocks != phys_blocks {
                    self.space.return_uncommitted(new_lba, phys_blocks);
                    return Err(io::Error::other("unexpected block count change during shrink re-seal"));
                }
                (w, p)
            } else {
                // Plaintext/compressed extent: direct verified raw block relocation (zero decompress!).
                let raw_blocks = self.pool.read_blocks_verified(
                    old_lba,
                    phys_blocks as usize,
                    true,
                    |i, b| crc32c(b) == old_phys.block_crcs[i],
                )?;
                let mut p = old_phys.clone();
                p.phys_lba = new_lba;
                (raw_blocks, p)
            };

            if let Err(e) = self.pool.write_blocks(new_lba, &wire) {
                self.space.return_uncommitted(new_lba, phys_blocks);
                return Err(e);
            }
            self.remap_owners(old_lba, &owners, new_phys, next_txg);
            moved_blocks += phys_blocks as u64;
        }

        // Commit checkpoint strictly `< target` so even the checkpoint bundle sits below cutoff.
        self.commit_checkpoint_internal(Some(target))?;
        let drained = self.space.drain_deferred_frees(self.txg);
        for (lba, len) in drained {
            let _ = self.pool.trim_blocks(lba, len);
        }

        // Verify zero allocated extents remain `>= target`, shrink AGs, resize devices, and
        // commit two fresh checkpoints so BOTH alternating superblock slots at head+tail
        // record the new smaller `total_blocks = target`!
        self.space.shrink_to(target)?;
        self.pool.resize_logical(target)?;
        self.commit_checkpoint_internal(Some(target))?;
        self.commit_checkpoint_internal(Some(target))?;
        self.rebuild_dedup_index();
        Ok(moved_blocks)
    }

    /// Online end-to-end scrub: verifies every data extent, snapshot extent, checkpoint
    /// block, parity shard, AEAD tag, and Merkle hash, transparently healing silent bitrot!
    pub fn scrub(&self) -> io::Result<ScrubReport> {
        let mut report = ScrubReport::default();
        let align = self.pool.stripe_blocks();
        let mut seen_phys: BTreeMap<u64, PhysicalExtent> = BTreeMap::new();

        for (_, node) in self.inodes.entries() {
            for ext in node.extents.values() {
                if let Some(p) = &ext.phys {
                    seen_phys.entry(p.phys_lba).or_insert_with(|| p.clone());
                }
            }
        }
        for snap in self.snapshots.values() {
            for (_, node) in snap.inodes.entries() {
                for ext in node.extents.values() {
                    if let Some(p) = &ext.phys {
                        seen_phys.entry(p.phys_lba).or_insert_with(|| p.clone());
                    }
                }
            }
        }

        // Scrub every unique physical data extent stripe-by-stripe (heals data AND parity bitrot!).
        for (lba, phys) in &seen_phys {
            report.extents_checked += 1;
            let stripes = (phys.phys_blocks as u64).div_ceil(align);
            let mut extent_ok = true;
            for s in 0..stripes {
                let s_lba = lba + s * align;
                let base_idx = (s * align) as usize;
                match self.pool.scrub_stripe(s_lba, |c, blk| {
                    let idx = base_idx + c;
                    idx >= phys.block_crcs.len() || crc32c(blk) == phys.block_crcs[idx]
                }) {
                    Ok(healed) => {
                        report.shards_healed += healed;
                        report.blocks_checked += align;
                    }
                    Err(e) => {
                        extent_ok = false;
                        report.errors.push(format!("extent lba {lba} stripe {s}: {e}"));
                    }
                }
            }
            if extent_ok {
                if let Err(e) = self.read_physical_extent_full(phys, true) {
                    report.errors.push(format!("extent lba {lba} end-to-end decode failed: {e}"));
                }
            }
        }

        // Scrub active checkpoint metadata bundle blocks too!
        let (ck_lba, ck_blocks) = self.active_checkpoint;
        if ck_blocks > 0 {
            let stripes = (ck_blocks as u64).div_ceil(align);
            for s in 0..stripes {
                let s_lba = ck_lba + s * align;
                match self.pool.scrub_stripe(s_lba, |_, blk| verify_ckpt_block(blk)) {
                    Ok(healed) => {
                        report.shards_healed += healed;
                        report.blocks_checked += align;
                    }
                    Err(e) => report.errors.push(format!("checkpoint stripe {s_lba}: {e}")),
                }
            }
        }

        if !self.inodes.verify() {
            report.errors.push("live Merkle tree integrity check failed".to_string());
        }
        for (name, snap) in &self.snapshots {
            if !snap.inodes.verify() {
                report.errors.push(format!("snapshot '{name}' Merkle tree integrity check failed"));
            }
        }
        let _ = self.pool.flush();
        Ok(report)
    }

    /// Rebuilds replacement device `dev_idx` online across all live data, snapshot, and
    /// checkpoint stripes, then rewrites the superblock ring onto the restored device!
    pub fn rebuild_device(&mut self, dev_idx: usize) -> io::Result<u64> {
        let align = self.pool.stripe_blocks();
        // Build map of stripe_start_lba -> expected per-shard verifier metadata.
        enum StripeCheck {
            Data(Vec<u32>),
            Checkpoint,
        }
        let mut stripe_map: BTreeMap<u64, StripeCheck> = BTreeMap::new();
        let mut add_phys = |p: &PhysicalExtent| {
            let stripes = (p.phys_blocks as u64).div_ceil(align);
            for s in 0..stripes {
                let s_lba = p.phys_lba + s * align;
                let base = (s * align) as usize;
                let end = (base + align as usize).min(p.block_crcs.len());
                stripe_map.entry(s_lba).or_insert_with(|| StripeCheck::Data(p.block_crcs[base..end].to_vec()));
            }
        };
        for (_, node) in self.inodes.entries() {
            for ext in node.extents.values() {
                if let Some(p) = &ext.phys {
                    add_phys(p);
                }
            }
        }
        for snap in self.snapshots.values() {
            for (_, node) in snap.inodes.entries() {
                for ext in node.extents.values() {
                    if let Some(p) = &ext.phys {
                        add_phys(p);
                    }
                }
            }
        }
        let (ck_lba, ck_blocks) = self.active_checkpoint;
        for s in 0..(ck_blocks as u64).div_ceil(align) {
            stripe_map.insert(ck_lba + s * align, StripeCheck::Checkpoint);
        }

        let live_stripes: Vec<u64> = stripe_map.keys().copied().collect();
        let rebuilt = self.pool.rebuild_device(dev_idx, &live_stripes, |s_lba, shard, blk| {
            match stripe_map.get(&s_lba) {
                Some(StripeCheck::Data(crcs)) => shard >= crcs.len() || crc32c(blk) == crcs[shard],
                Some(StripeCheck::Checkpoint) => verify_ckpt_block(blk),
                None => true,
            }
        })?;
        // Rewrite superblock ring so the rebuilt device holds fresh primary + backup superblocks!
        self.checkpoint()?;
        Ok(rebuilt)
    }

    /// Full online consistency verifier (`fsck`) checking Merkle trees, POSIX directory graph,
    /// exact `nlink` counts, `refcount` vs `rmap` vs extent ownership, and AG free-space partition.
    pub fn verify(&self) -> VerifyReport {
        let mut errors = Vec::new();
        if !self.inodes.verify() {
            errors.push("live MerkleMap failed cryptographic node verification".to_string());
        }
        for (name, snap) in &self.snapshots {
            if !snap.inodes.verify() {
                errors.push(format!("snapshot '{name}' MerkleMap failed verification"));
            }
            if snap.inodes.root_hash() != snap.root_hash {
                errors.push(format!("snapshot '{name}' cached root_hash mismatch"));
            }
        }

        // Verify POSIX namespace reachability & nlink counts on live tree.
        let mut incoming_refs: HashMap<u64, u32> = HashMap::new();
        let mut dir_subdirs: HashMap<u64, u32> = HashMap::new();
        let mut visited_dirs = BTreeSet::new();
        if let Some(root) = self.inodes.get(&ROOT_INO) {
            if root.kind != InodeKind::Dir {
                errors.push("ROOT_INO is not a directory".to_string());
            }
            let mut stack = vec![ROOT_INO];
            visited_dirs.insert(ROOT_INO);
            while let Some(d_ino) = stack.pop() {
                if let Some(dir) = self.inodes.get(&d_ino) {
                    for (name, &child_ino) in &dir.entries {
                        match self.inodes.get(&child_ino) {
                            None => errors.push(format!("dangling dirent '{name}' -> ino {child_ino}")),
                            Some(child) => {
                                *incoming_refs.entry(child_ino).or_insert(0) += 1;
                                if child.kind == InodeKind::Dir {
                                    *dir_subdirs.entry(d_ino).or_insert(0) += 1;
                                    if !visited_dirs.insert(child_ino) {
                                        errors.push(format!("directory cycle detected at ino {child_ino}"));
                                    } else {
                                        stack.push(child_ino);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            errors.push("missing ROOT_INO".to_string());
        }

        for (&ino, node) in self.inodes.entries() {
            match node.kind {
                InodeKind::Dir => {
                    let expected_nlink = 2 + dir_subdirs.get(&ino).copied().unwrap_or(0);
                    if node.nlink != expected_nlink {
                        errors.push(format!(
                            "dir ino {ino} nlink={} != expected {}",
                            node.nlink, expected_nlink
                        ));
                    }
                    if !visited_dirs.contains(&ino) {
                        errors.push(format!("unreachable orphan directory ino {ino}"));
                    }
                }
                InodeKind::File | InodeKind::Symlink => {
                    let refs = incoming_refs.get(&ino).copied().unwrap_or(0);
                    if node.nlink != refs {
                        errors.push(format!("ino {ino} nlink={} != dir refs {refs}", node.nlink));
                    }
                    if refs == 0 {
                        errors.push(format!("unreachable orphan inode {ino}"));
                    }
                }
            }
            // Verify non-overlapping sorted extents inside file.
            let mut prev_end = 0u64;
            for (&off, ext) in &node.extents {
                if ext.file_off != off {
                    errors.push(format!("ino {ino} extent key {off} != file_off {}", ext.file_off));
                }
                if off < prev_end {
                    errors.push(format!("ino {ino} overlapping extents at {off} < {prev_end}"));
                }
                prev_end = ext.end();
            }
        }

        // Cross-check every live + snapshot + checkpoint extent against `space.refcounts` & `rmap`!
        let mut expected_owners: BTreeMap<u64, (u32, Vec<RmapOwner>)> = BTreeMap::new();
        for (&ino, node) in self.inodes.entries() {
            for (file_off, phys) in node.phys_refs() {
                let entry = expected_owners.entry(phys.phys_lba).or_insert((phys.phys_blocks, Vec::new()));
                if entry.0 != phys.phys_blocks {
                    errors.push(format!("conflicting phys_blocks at lba {}", phys.phys_lba));
                }
                entry.1.push(RmapOwner::LiveInode { ino, file_off });
            }
        }
        for snap in self.snapshots.values() {
            for (&ino, node) in snap.inodes.entries() {
                for (file_off, phys) in node.phys_refs() {
                    let entry = expected_owners.entry(phys.phys_lba).or_insert((phys.phys_blocks, Vec::new()));
                    entry.1.push(RmapOwner::SnapshotInode { snap_id: snap.id, ino, file_off });
                }
            }
        }
        if self.active_checkpoint.1 > 0 {
            expected_owners
                .entry(self.active_checkpoint.0)
                .or_insert((self.active_checkpoint.1, Vec::new()))
                .1
                .push(RmapOwner::Checkpoint { txg: self.txg });
        }

        if expected_owners.len() != self.space.refcounts.len() {
            errors.push(format!(
                "refcount table size {} != expected live extents {}",
                self.space.refcounts.len(),
                expected_owners.len()
            ));
        }
        for (lba, (blks, owners)) in &mut expected_owners {
            owners.sort();
            match self.space.refcounts.get(lba) {
                None => errors.push(format!("missing refcount entry for live lba {lba}")),
                Some(&(sb, rc)) => {
                    if sb != *blks || rc != owners.len() as u32 {
                        errors.push(format!(
                            "lba {lba} refcount ({sb}, {rc}) != expected ({blks}, {})",
                            owners.len()
                        ));
                    }
                }
            }
            let mut actual_owners = self.space.rmap.get(lba).cloned().unwrap_or_default();
            actual_owners.sort();
            if actual_owners != *owners {
                errors.push(format!("lba {lba} rmap owners mismatch"));
            }
        }

        errors.extend(self.space.verify_invariants());
        VerifyReport {
            ok: errors.is_empty(),
            inodes_checked: self.inodes.len(),
            snapshots_checked: self.snapshots.len(),
            extents_checked: expected_owners.len(),
            errors,
        }
    }

    // -----------------------------------------------------------------------
    // Internal deterministic WAL state transitions & helpers
    // -----------------------------------------------------------------------

    fn alloc_ino(&mut self) -> u64 {
        let ino = self.next_ino;
        self.next_ino += 1;
        ino
    }

    fn active_dek(&self) -> Option<(u32, Key256)> {
        if self.active_key_id == 0 {
            return None;
        }
        self.master_key.map(|mk| (self.active_key_id, derive_dek(&mk, self.uuid, self.active_key_id)))
    }

    fn dek_for_id(&self, key_id: u32) -> Option<Key256> {
        if key_id == 0 {
            return None;
        }
        self.master_key.map(|mk| derive_dek(&mk, self.uuid, key_id))
    }

    fn apply_extent_delta(&mut self, ino: u64, delta: ExtentDelta) {
        let next_txg = self.txg + 1;
        // CRITICAL: retain all added refs BEFORE releasing removed refs!
        for (file_off, phys) in delta.added {
            self.space.retain(
                phys.phys_lba,
                phys.phys_blocks,
                RmapOwner::LiveInode { ino, file_off },
            );
        }
        for (file_off, phys) in delta.removed {
            self.space.release(
                phys.phys_lba,
                &RmapOwner::LiveInode { ino, file_off },
                next_txg,
            );
        }
    }

    fn apply_wal_op(&mut self, op: &WalOp) -> io::Result<()> {
        match op {
            WalOp::CreateFile { parent, name, ino, mode, now_ns } => {
                let mut p = self.inodes.get(parent).ok_or(io::ErrorKind::NotFound)?.clone();
                p.entries.insert(name.clone(), *ino);
                p.mtime_ns = *now_ns;
                p.ctime_ns = *now_ns;
                self.inodes.insert(*parent, p);
                self.inodes.insert(*ino, Inode::new_file(*ino, *mode, *now_ns));
            }
            WalOp::CreateDir { parent, name, ino, mode, now_ns } => {
                let mut p = self.inodes.get(parent).ok_or(io::ErrorKind::NotFound)?.clone();
                p.entries.insert(name.clone(), *ino);
                p.nlink += 1;
                p.mtime_ns = *now_ns;
                p.ctime_ns = *now_ns;
                self.inodes.insert(*parent, p);
                self.inodes.insert(*ino, Inode::new_dir(*ino, *mode, *now_ns));
            }
            WalOp::CreateSymlink { parent, name, ino, target, now_ns } => {
                let mut p = self.inodes.get(parent).ok_or(io::ErrorKind::NotFound)?.clone();
                p.entries.insert(name.clone(), *ino);
                p.mtime_ns = *now_ns;
                p.ctime_ns = *now_ns;
                self.inodes.insert(*parent, p);
                self.inodes.insert(*ino, Inode::new_symlink(*ino, target.clone(), *now_ns));
            }
            WalOp::HardLink { src_ino, dst_parent, dst_name, now_ns } => {
                let mut target = self.inodes.get(src_ino).ok_or(io::ErrorKind::NotFound)?.clone();
                target.nlink += 1;
                target.ctime_ns = *now_ns;
                self.inodes.insert(*src_ino, target);
                let mut p = self.inodes.get(dst_parent).ok_or(io::ErrorKind::NotFound)?.clone();
                p.entries.insert(dst_name.clone(), *src_ino);
                p.mtime_ns = *now_ns;
                p.ctime_ns = *now_ns;
                self.inodes.insert(*dst_parent, p);
            }
            WalOp::Unlink { parent, name, now_ns } => {
                let mut p = self.inodes.get(parent).ok_or(io::ErrorKind::NotFound)?.clone();
                let child_ino = p.entries.remove(name).ok_or(io::ErrorKind::NotFound)?;
                p.mtime_ns = *now_ns;
                p.ctime_ns = *now_ns;
                self.inodes.insert(*parent, p);
                self.decrement_nlink_and_reap(child_ino, *now_ns);
            }
            WalOp::Rmdir { parent, name, now_ns } => {
                let mut p = self.inodes.get(parent).ok_or(io::ErrorKind::NotFound)?.clone();
                let child_ino = p.entries.remove(name).ok_or(io::ErrorKind::NotFound)?;
                p.nlink = p.nlink.saturating_sub(1);
                p.mtime_ns = *now_ns;
                p.ctime_ns = *now_ns;
                self.inodes.insert(*parent, p);
                self.inodes.remove(&child_ino);
            }
            WalOp::Rename { src_parent, src_name, dst_parent, dst_name, now_ns } => {
                let mut sp = self.inodes.get(src_parent).ok_or(io::ErrorKind::NotFound)?.clone();
                let moved_ino = sp.entries.remove(src_name).ok_or(io::ErrorKind::NotFound)?;
                let moved_is_dir = self.inodes.get(&moved_ino).is_some_and(|n| n.kind == InodeKind::Dir);
                sp.mtime_ns = *now_ns;
                sp.ctime_ns = *now_ns;
                if src_parent == dst_parent {
                    let replaced = sp.entries.insert(dst_name.clone(), moved_ino);
                    if let Some(rep_ino) = replaced {
                        if self.inodes.get(&rep_ino).is_some_and(|n| n.kind == InodeKind::Dir) {
                            sp.nlink = sp.nlink.saturating_sub(1);
                            self.inodes.remove(&rep_ino);
                        } else {
                            self.decrement_nlink_and_reap(rep_ino, *now_ns);
                        }
                    }
                    self.inodes.insert(*src_parent, sp);
                } else {
                    if moved_is_dir {
                        sp.nlink = sp.nlink.saturating_sub(1);
                    }
                    self.inodes.insert(*src_parent, sp);
                    let mut dp = self.inodes.get(dst_parent).ok_or(io::ErrorKind::NotFound)?.clone();
                    let replaced = dp.entries.insert(dst_name.clone(), moved_ino);
                    dp.mtime_ns = *now_ns;
                    dp.ctime_ns = *now_ns;
                    if let Some(rep_ino) = replaced {
                        let rep_is_dir = self.inodes.get(&rep_ino).is_some_and(|n| n.kind == InodeKind::Dir);
                        if rep_is_dir {
                            self.inodes.remove(&rep_ino);
                        } else {
                            self.decrement_nlink_and_reap(rep_ino, *now_ns);
                        }
                        if moved_is_dir && !rep_is_dir {
                            dp.nlink += 1;
                        }
                    } else if moved_is_dir {
                        dp.nlink += 1;
                    }
                    self.inodes.insert(*dst_parent, dp);
                }
                if let Some(mut m) = self.inodes.get(&moved_ino).cloned() {
                    m.ctime_ns = *now_ns;
                    self.inodes.insert(moved_ino, m);
                }
            }
            WalOp::WriteInline { ino, offset, data, now_ns } => {
                let mut node = self.inodes.get(ino).ok_or(io::ErrorKind::NotFound)?.clone();
                let off = usize::try_from(*offset)
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "inline offset overflow"))?;
                let end = off
                    .checked_add(data.len())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "inline length overflow"))?;
                if node.inline_data.len() < end {
                    node.inline_data.resize(end, 0);
                }
                node.inline_data[off..end].copy_from_slice(data);
                node.size = node.size.max(end as u64);
                node.mtime_ns = *now_ns;
                node.ctime_ns = *now_ns;
                self.inodes.insert(*ino, node);
            }
            WalOp::WriteExtent { ino, file_off, len, skip, phys, now_ns } => {
                let mut node = self.inodes.get(ino).ok_or(io::ErrorKind::NotFound)?.clone();
                node.inline_data.clear();
                let delta = node.apply_extent(FileExtent {
                    file_off: *file_off,
                    len: *len,
                    skip: *skip,
                    phys: Some(phys.clone()),
                });
                node.size = node.size.max(file_off.saturating_add(*len));
                node.mtime_ns = *now_ns;
                node.ctime_ns = *now_ns;
                self.apply_extent_delta(*ino, delta);
                self.inodes.insert(*ino, node);
            }
            WalOp::Truncate { ino, new_size, now_ns } => {
                let mut node = self.inodes.get(ino).ok_or(io::ErrorKind::NotFound)?.clone();
                let delta = node.truncate_to(*new_size);
                node.mtime_ns = *now_ns;
                node.ctime_ns = *now_ns;
                self.apply_extent_delta(*ino, delta);
                self.inodes.insert(*ino, node);
            }
            WalOp::PunchHole { ino, offset, len, now_ns } => {
                let mut node = self.inodes.get(ino).ok_or(io::ErrorKind::NotFound)?.clone();
                let delta = node.punch_hole_extents(*offset, *len);
                node.mtime_ns = *now_ns;
                node.ctime_ns = *now_ns;
                self.apply_extent_delta(*ino, delta);
                self.inodes.insert(*ino, node);
            }
            WalOp::SetAttr { ino, mode, uid, gid, mtime_ns } => {
                let mut node = self.inodes.get(ino).ok_or(io::ErrorKind::NotFound)?.clone();
                if let Some(m) = mode {
                    node.mode = *m & 0o7777;
                }
                if let Some(u) = uid {
                    node.uid = *u;
                }
                if let Some(g) = gid {
                    node.gid = *g;
                }
                if let Some(t) = mtime_ns {
                    node.mtime_ns = *t;
                }
                self.inodes.insert(*ino, node);
            }
            WalOp::SetXattr { ino, key, val } => {
                let mut node = self.inodes.get(ino).ok_or(io::ErrorKind::NotFound)?.clone();
                node.xattrs.insert(key.clone(), val.clone());
                self.inodes.insert(*ino, node);
            }
            WalOp::RemoveXattr { ino, key } => {
                let mut node = self.inodes.get(ino).ok_or(io::ErrorKind::NotFound)?.clone();
                node.xattrs.remove(key);
                self.inodes.insert(*ino, node);
            }
            WalOp::SetQuota { dir_ino, max_bytes, max_files } => {
                let mut node = self.inodes.get(dir_ino).ok_or(io::ErrorKind::NotFound)?.clone();
                node.project_quota = if *max_bytes == 0 && *max_files == 0 {
                    None
                } else {
                    Some(QuotaLimit { max_bytes: *max_bytes, max_files: *max_files })
                };
                self.inodes.insert(*dir_ino, node);
            }
        }
        Ok(())
    }

    fn replay_wal_op(&mut self, op: WalOp) -> io::Result<()> {
        match &op {
            WalOp::CreateFile { ino, .. }
            | WalOp::CreateDir { ino, .. }
            | WalOp::CreateSymlink { ino, .. } => {
                self.next_ino = self.next_ino.max(ino + 1);
            }
            _ => {}
        }
        self.apply_wal_op(&op)
    }

    fn decrement_nlink_and_reap(&mut self, ino: u64, now_ns: u64) {
        let Some(mut node) = self.inodes.get(&ino).cloned() else { return };
        node.nlink = node.nlink.saturating_sub(1);
        node.ctime_ns = now_ns;
        if node.nlink == 0 {
            let next_txg = self.txg + 1;
            for (file_off, phys) in node.phys_refs() {
                self.space.release(
                    phys.phys_lba,
                    &RmapOwner::LiveInode { ino, file_off },
                    next_txg,
                );
            }
            self.inodes.remove(&ino);
        } else {
            self.inodes.insert(ino, node);
        }
    }

    fn rebuild_space_and_dedup(&mut self) {
        self.space.refcounts.clear();
        self.space.rmap.clear();
        self.space.clear_deferred_frees();
        for (&ino, node) in self.inodes.entries() {
            for (file_off, phys) in node.phys_refs() {
                self.space.retain(
                    phys.phys_lba,
                    phys.phys_blocks,
                    RmapOwner::LiveInode { ino, file_off },
                );
            }
        }
        for snap in self.snapshots.values() {
            for (&ino, node) in snap.inodes.entries() {
                for (file_off, phys) in node.phys_refs() {
                    self.space.retain(
                        phys.phys_lba,
                        phys.phys_blocks,
                        RmapOwner::SnapshotInode { snap_id: snap.id, ino, file_off },
                    );
                }
            }
        }
        if self.active_checkpoint.1 > 0 {
            self.space.retain(
                self.active_checkpoint.0,
                self.active_checkpoint.1,
                RmapOwner::Checkpoint { txg: self.txg },
            );
        }
        self.space.rebuild_free_trees();
        self.rebuild_dedup_index();
    }

    fn rebuild_dedup_index(&mut self) {
        self.dedup_index.clear();
        if (self.flags & Superblock::FLAG_DEDUP) == 0 {
            return;
        }
        for (_, node) in self.inodes.entries() {
            for ext in node.extents.values() {
                if let Some(p) = &ext.phys {
                    self.dedup_index.entry((p.content_hash, p.logical_len)).or_insert_with(|| p.clone());
                }
            }
        }
    }

    fn find_phys_for_owner(&self, owner: &RmapOwner, lba: u64) -> Option<PhysicalExtent> {
        match owner {
            RmapOwner::LiveInode { ino, file_off } => self
                .inodes
                .get(ino)?
                .extents
                .get(file_off)?
                .phys
                .clone()
                .filter(|p| p.phys_lba == lba),
            RmapOwner::SnapshotInode { snap_id, ino, file_off } => self
                .snapshots
                .values()
                .find(|s| s.id == *snap_id)?
                .inodes
                .get(ino)?
                .extents
                .get(file_off)?
                .phys
                .clone()
                .filter(|p| p.phys_lba == lba),
            RmapOwner::Checkpoint { .. } => None,
        }
    }

    fn remap_owners(&mut self, old_lba: u64, owners: &[RmapOwner], new_phys: PhysicalExtent, txg: u64) {
        let new_lba = new_phys.phys_lba;
        let new_blocks = new_phys.phys_blocks;
        // Retain all new owners first, update trees, then release old owners.
        for owner in owners {
            match owner {
                RmapOwner::LiveInode { ino, file_off } => {
                    if let Some(mut node) = self.inodes.get(ino).cloned()
                        && node.remap_physical(*file_off, old_lba, new_phys.clone())
                    {
                        self.inodes.insert(*ino, node);
                        self.space.retain(new_lba, new_blocks, owner.clone());
                        self.space.release(old_lba, owner, txg);
                    }
                }
                RmapOwner::SnapshotInode { snap_id, ino, file_off } => {
                    let sname = self
                        .snapshots
                        .iter()
                        .find(|(_, s)| s.id == *snap_id)
                        .map(|(k, _)| k.clone());
                    if let Some(name) = sname
                        && let Some(snap) = self.snapshots.get_mut(&name)
                        && let Some(mut node) = snap.inodes.get(ino).cloned()
                        && node.remap_physical(*file_off, old_lba, new_phys.clone())
                    {
                        snap.inodes.insert(*ino, node);
                        snap.root_hash = snap.inodes.root_hash();
                        self.space.retain(new_lba, new_blocks, owner.clone());
                        self.space.release(old_lba, owner, txg);
                    }
                }
                RmapOwner::Checkpoint { .. } => {}
            }
        }
    }

    fn is_descendant(&self, ancestor: u64, candidate: u64) -> bool {
        if ancestor == candidate {
            return true;
        }
        let Some(node) = self.inodes.get(&ancestor) else { return false };
        if node.kind != InodeKind::Dir {
            return false;
        }
        for &child in node.entries.values() {
            if self.is_descendant(child, candidate) {
                return true;
            }
        }
        false
    }

    fn compute_tree_state_hash(&self, tree: &MerkleMap<u64, Inode>) -> io::Result<Hash256> {
        let mut h = Blake2s::new();
        h.update(b"stratafs-canonical-state-v1");
        let entries = tree.entries();
        h.update(&(entries.len() as u64).to_le_bytes());
        for (_, node) in entries {
            h.update(&node.ino.to_le_bytes());
            h.update(&[node.kind.tag()]);
            h.update(&node.mode.to_le_bytes());
            h.update(&node.uid.to_le_bytes());
            h.update(&node.gid.to_le_bytes());
            h.update(&node.nlink.to_le_bytes());
            h.update(&node.size.to_le_bytes());
            h.update(&node.generation.to_le_bytes());
            h.update(&node.ctime_ns.to_le_bytes());
            h.update(&node.mtime_ns.to_le_bytes());
            h.update(&node.btime_ns.to_le_bytes());
            h.update(&(node.entries.len() as u32).to_le_bytes());
            for (k, &v) in &node.entries {
                h.update(&(k.len() as u32).to_le_bytes());
                h.update(k.as_bytes());
                h.update(&v.to_le_bytes());
            }
            if let Some(t) = &node.symlink_target {
                h.update(&[1]);
                h.update(&(t.len() as u32).to_le_bytes());
                h.update(t.as_bytes());
            } else {
                h.update(&[0]);
            }
            h.update(&(node.xattrs.len() as u32).to_le_bytes());
            for (k, v) in &node.xattrs {
                h.update(&(k.len() as u32).to_le_bytes());
                h.update(k.as_bytes());
                h.update(&(v.len() as u32).to_le_bytes());
                h.update(v);
            }
            if let Some(q) = node.project_quota {
                h.update(&[1]);
                h.update(&q.max_bytes.to_le_bytes());
                h.update(&q.max_files.to_le_bytes());
            } else {
                h.update(&[0]);
            }
            if node.kind == InodeKind::File {
                // Hash the exact logical byte stream (layout, extent-boundary, & key independent!).
                let data = self.read_inode_range(node, 0, node.size as usize)?;
                h.update(&blake2s(&data));
            }
        }
        Ok(h.finalize())
    }
}

// ---------------------------------------------------------------------------
// Thread-safe concurrent wrapper (`SyncStrataFs`)
// ---------------------------------------------------------------------------

/// Thread-safe handle allowing concurrent readers and serialized writers over [`StrataFs`].
pub struct SyncStrataFs<D: BlockDevice> {
    inner: Arc<RwLock<StrataFs<D>>>,
}

impl<D: BlockDevice> Clone for SyncStrataFs<D> {
    fn clone(&self) -> Self {
        Self { inner: Arc::clone(&self.inner) }
    }
}

impl<D: BlockDevice> SyncStrataFs<D> {
    pub fn new(fs: StrataFs<D>) -> Self {
        Self { inner: Arc::new(RwLock::new(fs)) }
    }

    pub fn read_with<R>(&self, f: impl FnOnce(&StrataFs<D>) -> R) -> R {
        let g = self.inner.read().expect("StrataFS lock poisoned");
        f(&g)
    }

    pub fn write_with<R>(&self, f: impl FnOnce(&mut StrataFs<D>) -> R) -> R {
        let mut g = self.inner.write().expect("StrataFS lock poisoned");
        f(&mut g)
    }
}

// ---------------------------------------------------------------------------
// Checkpoint bundle packing / verification / serialization helpers
// ---------------------------------------------------------------------------

struct CheckpointData {
    txg: u64,
    key_check: Option<(u32, [u8; 16], Tag128)>,
    inodes: MerkleMap<u64, Inode>,
    snapshots: BTreeMap<String, Snapshot>,
}

fn pack_checkpoint_blocks(payload: &[u8], stripe_align: u64) -> Vec<u8> {
    let raw_blocks = payload.len().div_ceil(CKPT_BLOCK_PAYLOAD).max(1) as u64;
    let total_blocks = raw_blocks.next_multiple_of(stripe_align) as usize;
    let mut out = vec![0u8; total_blocks * BLOCK_SIZE];
    for i in 0..total_blocks {
        let start = i * CKPT_BLOCK_PAYLOAD;
        let blk = &mut out[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE];
        if start < payload.len() {
            let take = (payload.len() - start).min(CKPT_BLOCK_PAYLOAD);
            blk[..take].copy_from_slice(&payload[start..start + take]);
        }
        let crc = crc32c(&blk[..CKPT_BLOCK_PAYLOAD]);
        blk[CKPT_BLOCK_PAYLOAD..BLOCK_SIZE].copy_from_slice(&crc.to_le_bytes());
    }
    out
}

fn verify_ckpt_block(blk: &[u8; BLOCK_SIZE]) -> bool {
    let stored = u32::from_le_bytes(blk[CKPT_BLOCK_PAYLOAD..BLOCK_SIZE].try_into().unwrap());
    crc32c(&blk[..CKPT_BLOCK_PAYLOAD]) == stored
}

fn read_checkpoint_bundle<D: BlockDevice>(pool: &StoragePool<D>, sb: &Superblock) -> io::Result<Vec<u8>> {
    let blocks = pool.read_blocks_verified(
        sb.meta_start_lba,
        sb.meta_blocks as usize,
        true,
        |_, blk| verify_ckpt_block(blk),
    )?;
    let mut payload = Vec::with_capacity(sb.meta_byte_len as usize);
    for blk in blocks.chunks_exact(BLOCK_SIZE) {
        let remain = (sb.meta_byte_len as usize).saturating_sub(payload.len());
        if remain == 0 {
            break;
        }
        let take = remain.min(CKPT_BLOCK_PAYLOAD);
        payload.extend_from_slice(&blk[..take]);
    }
    if payload.len() != sb.meta_byte_len as usize {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated checkpoint bundle"));
    }
    if blake2s(&payload) != sb.meta_hash {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "checkpoint bundle BLAKE2s-256 hash mismatch",
        ));
    }
    Ok(payload)
}

fn serialize_checkpoint(
    txg: u64,
    key_check: Option<(u32, [u8; 16], Tag128)>,
    inodes: &MerkleMap<u64, Inode>,
    snapshots: &BTreeMap<String, Snapshot>,
) -> Vec<u8> {
    let live = inodes.entries();
    let mut est = 64 + live.len() * 128;
    for (_, node) in &live {
        est += node.inline_data.len();
        for ext in node.extents.values() {
            est += 128 + ext.phys.as_ref().map_or(0, |p| p.block_crcs.len() * 4);
        }
    }
    for snap in snapshots.values() {
        est += 128 + snap.inodes.len() * 128;
    }
    let mut out = Vec::with_capacity(est);
    out.extend_from_slice(&CKPT_MAGIC);
    out.extend_from_slice(&txg.to_le_bytes());
    match key_check {
        None => out.push(0),
        Some((kid, ct, tag)) => {
            out.push(1);
            out.extend_from_slice(&kid.to_le_bytes());
            out.extend_from_slice(&ct);
            out.extend_from_slice(&tag);
        }
    }
    out.extend_from_slice(&(live.len() as u32).to_le_bytes());
    for (_, node) in live {
        node.serialize(&mut out);
    }
    out.extend_from_slice(&(snapshots.len() as u32).to_le_bytes());
    for snap in snapshots.values() {
        out.extend_from_slice(&snap.id.to_le_bytes());
        out.extend_from_slice(&(snap.name.len() as u32).to_le_bytes());
        out.extend_from_slice(snap.name.as_bytes());
        out.extend_from_slice(&snap.txg.to_le_bytes());
        out.extend_from_slice(&snap.created_ns.to_le_bytes());
        out.extend_from_slice(&snap.root_hash);
        let s_entries = snap.inodes.entries();
        out.extend_from_slice(&(s_entries.len() as u32).to_le_bytes());
        for (_, node) in s_entries {
            node.serialize(&mut out);
        }
    }
    out
}

fn deserialize_checkpoint(src: &[u8]) -> io::Result<CheckpointData> {
    let mut pos = 0usize;
    let take = |n: usize, pos: &mut usize| -> io::Result<&[u8]> {
        let end = pos.checked_add(n).ok_or(io::ErrorKind::InvalidData)?;
        if end > src.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated checkpoint"));
        }
        let s = &src[*pos..end];
        *pos = end;
        Ok(s)
    };
    if take(8, &mut pos)? != CKPT_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad checkpoint magic"));
    }
    let txg = u64::from_le_bytes(take(8, &mut pos)?.try_into().unwrap());
    let key_check = match take(1, &mut pos)?[0] {
        0 => None,
        1 => {
            let kid = u32::from_le_bytes(take(4, &mut pos)?.try_into().unwrap());
            let ct: [u8; 16] = take(16, &mut pos)?.try_into().unwrap();
            let tag: Tag128 = take(16, &mut pos)?.try_into().unwrap();
            Some((kid, ct, tag))
        }
        _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad key_check flag")),
    };
    let nlive = u32::from_le_bytes(take(4, &mut pos)?.try_into().unwrap()) as usize;
    let mut inodes = MerkleMap::new();
    for _ in 0..nlive {
        let node = Inode::deserialize(src, &mut pos)?;
        inodes.insert(node.ino, node);
    }
    let nsnaps = u32::from_le_bytes(take(4, &mut pos)?.try_into().unwrap()) as usize;
    let mut snapshots = BTreeMap::new();
    for _ in 0..nsnaps {
        let id = u64::from_le_bytes(take(8, &mut pos)?.try_into().unwrap());
        let nlen = u32::from_le_bytes(take(4, &mut pos)?.try_into().unwrap()) as usize;
        let name = String::from_utf8(take(nlen, &mut pos)?.to_vec())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf8 snap name"))?;
        let stxg = u64::from_le_bytes(take(8, &mut pos)?.try_into().unwrap());
        let created_ns = u64::from_le_bytes(take(8, &mut pos)?.try_into().unwrap());
        let root_hash: Hash256 = take(32, &mut pos)?.try_into().unwrap();
        let scnt = u32::from_le_bytes(take(4, &mut pos)?.try_into().unwrap()) as usize;
        let mut s_tree = MerkleMap::new();
        for _ in 0..scnt {
            let node = Inode::deserialize(src, &mut pos)?;
            s_tree.insert(node.ino, node);
        }
        if s_tree.root_hash() != root_hash {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "snapshot Merkle root hash mismatch in checkpoint",
            ));
        }
        snapshots.insert(
            name.clone(),
            Snapshot { id, name, txg: stxg, created_ns, root_hash, inodes: s_tree },
        );
    }
    Ok(CheckpointData { txg, key_check, inodes, snapshots })
}

// ---------------------------------------------------------------------------
// Persistent Zero-Dependency Scoped Parallel Worker Pool
// ---------------------------------------------------------------------------

struct PoolJob {
    epoch: u64,
    active_workers: usize,
    /// Type-erased `&(dyn Fn(usize) + Sync)` valid strictly until `remaining == 0`.
    task_fn: Option<*const (dyn Fn(usize) + Sync + 'static)>,
}

// SAFETY: `task_fn` points to a `Sync` closure and is only dereferenced while the caller
// holds `dispatch_lock` and blocks until all workers finish the epoch.
unsafe impl Send for PoolJob {}

struct PersistentPool {
    dispatch_lock: std::sync::Mutex<()>,
    num_bg: usize,
    job: std::sync::Mutex<PoolJob>,
    wake_workers: std::sync::Condvar,
    remaining: std::sync::atomic::AtomicUsize,
    panicked: std::sync::atomic::AtomicBool,
    done_lock: std::sync::Mutex<()>,
    done_cvar: std::sync::Condvar,
}

impl PersistentPool {
    fn global() -> &'static Arc<Self> {
        static POOL: std::sync::OnceLock<Arc<PersistentPool>> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            let total = std::thread::available_parallelism().map_or(4, |n| n.get());
            let num_bg = total.saturating_sub(1);
            let pool = Arc::new(Self {
                dispatch_lock: std::sync::Mutex::new(()),
                num_bg,
                job: std::sync::Mutex::new(PoolJob { epoch: 0, active_workers: 0, task_fn: None }),
                wake_workers: std::sync::Condvar::new(),
                remaining: std::sync::atomic::AtomicUsize::new(0),
                panicked: std::sync::atomic::AtomicBool::new(false),
                done_lock: std::sync::Mutex::new(()),
                done_cvar: std::sync::Condvar::new(),
            });
            for wid in 1..=num_bg {
                let p = Arc::clone(&pool);
                std::thread::Builder::new()
                    .name(format!("stratafs-w{wid}"))
                    .spawn(move || p.worker_loop(wid))
                    .expect("failed to spawn StrataFS worker thread");
            }
            pool
        })
    }

    fn worker_loop(&self, wid: usize) {
        use std::sync::atomic::Ordering;
        let mut last_epoch = 0u64;
        loop {
            let task_ptr = {
                let mut g = self.job.lock().unwrap();
                while g.epoch == last_epoch || wid >= g.active_workers {
                    g = self.wake_workers.wait(g).unwrap();
                }
                last_epoch = g.epoch;
                g.task_fn
            };
            if let Some(ptr) = task_ptr {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // SAFETY: `ptr` remains live until `remaining` reaches 0.
                    let f: &(dyn Fn(usize) + Sync) = unsafe { &*ptr };
                    f(wid);
                }));
                if res.is_err() {
                    self.panicked.store(true, Ordering::Release);
                }
            }
            if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _g = self.done_lock.lock().unwrap();
                self.done_cvar.notify_one();
            }
        }
    }
}

/// Runs `f(worker_id)` across `workers` threads (with the caller executing `worker_id = 0`
/// on its already-warm core and `workers - 1` persistent threads executing `1..workers`),
/// falling back to `std::thread::scope` if the pool is already busy from a concurrent caller.
fn run_parallel_pool<F: Fn(usize) + Sync>(workers: usize, f: F) {
    use std::sync::atomic::Ordering;
    if workers <= 1 {
        f(0);
        return;
    }
    let pool = PersistentPool::global();
    let active = workers.min(pool.num_bg + 1);
    let Ok(_guard) = pool.dispatch_lock.try_lock() else {
        // Pool busy (concurrent caller) -> safe zero-contention scoped fallback.
        std::thread::scope(|scope| {
            let mut hs = Vec::with_capacity(workers - 1);
            for wid in 1..workers {
                let f_ref = &f;
                hs.push(scope.spawn(move || f_ref(wid)));
            }
            f(0);
            for h in hs {
                h.join().expect("scoped worker panicked");
            }
        });
        return;
    };

    let bg = active - 1;
    let trait_obj: &(dyn Fn(usize) + Sync) = &f;
    // SAFETY: pointer is only dereferenced while we wait for `remaining == 0` below.
    let erased: *const (dyn Fn(usize) + Sync + 'static) = unsafe {
        std::mem::transmute::<*const (dyn Fn(usize) + Sync), *const (dyn Fn(usize) + Sync + 'static)>(
            trait_obj as *const _,
        )
    };
    pool.panicked.store(false, Ordering::Relaxed);
    pool.remaining.store(bg, Ordering::Release);
    {
        let mut g = pool.job.lock().unwrap();
        g.task_fn = Some(erased);
        g.active_workers = active;
        g.epoch += 1;
        pool.wake_workers.notify_all();
    }

    // Caller runs worker 0 directly on its warm core!
    let caller_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0)));

    // Wait for all background workers before exiting scope (brief spin then condvar).
    let mut spins = 0u32;
    while pool.remaining.load(Ordering::Acquire) != 0 {
        if spins < 200 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            let mut g = pool.done_lock.lock().unwrap();
            while pool.remaining.load(Ordering::Acquire) != 0 {
                g = pool.done_cvar.wait(g).unwrap();
            }
        }
    }
    {
        let mut g = pool.job.lock().unwrap();
        g.task_fn = None;
        g.active_workers = 0;
    }
    if let Err(payload) = caller_res {
        std::panic::resume_unwind(payload);
    }
    if pool.panicked.load(Ordering::Acquire) {
        panic!("StrataFS worker thread panicked");
    }
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

fn derive_dek(master: &Key256, uuid: u128, key_id: u32) -> Key256 {
    let sub = derive_key(master, key_id);
    let mut h = Blake2s::new_keyed(&sub);
    h.update(b"stratafs-dek-v1:");
    h.update(&uuid.to_le_bytes());
    h.update(&key_id.to_le_bytes());
    h.finalize()
}

fn make_key_check(master: &Key256, uuid: u128, key_id: u32) -> (u32, [u8; 16], Tag128) {
    let dek = derive_dek(master, uuid, key_id);
    let nonce = derive_nonce(0, u64::MAX, key_id);
    let mut ct = KEYCHK_PLAIN;
    let tag = seal_in_place(&dek, &nonce, &uuid.to_le_bytes(), &mut ct);
    (key_id, ct, tag)
}

fn verify_key_check(master: &Key256, uuid: u128, key_id: u32, ct: &[u8; 16], tag: &Tag128) -> bool {
    let dek = derive_dek(master, uuid, key_id);
    let nonce = derive_nonce(0, u64::MAX, key_id);
    let mut plain = *ct;
    open_in_place(&dek, &nonce, &uuid.to_le_bytes(), &mut plain, tag) && plain == KEYCHK_PLAIN
}

fn split_components(path: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

fn resolve_path_in_tree(tree: &MerkleMap<u64, Inode>, path: &str) -> io::Result<u64> {
    let mut cur = ROOT_INO;
    for comp in split_components(path) {
        let dir = tree.get(&cur).ok_or(io::ErrorKind::NotFound)?;
        if dir.kind != InodeKind::Dir {
            return Err(io::Error::new(io::ErrorKind::NotADirectory, "not a directory"));
        }
        cur = *dir.entries.get(comp).ok_or(io::ErrorKind::NotFound)?;
    }
    Ok(cur)
}

fn build_path_index(tree: &MerkleMap<u64, Inode>) -> HashMap<u64, Vec<String>> {
    let mut map: HashMap<u64, Vec<String>> = HashMap::new();
    fn rec(tree: &MerkleMap<u64, Inode>, ino: u64, path: &str, map: &mut HashMap<u64, Vec<String>>) {
        let disp = if path.is_empty() { "/".to_string() } else { path.to_string() };
        map.entry(ino).or_default().push(disp);
        if let Some(node) = tree.get(&ino)
            && node.kind == InodeKind::Dir
        {
            for (name, &child) in &node.entries {
                let next = if path.is_empty() { format!("/{name}") } else { format!("{path}/{name}") };
                rec(tree, child, &next, map);
            }
        }
    }
    if tree.contains_key(&ROOT_INO) {
        rec(tree, ROOT_INO, "", &mut map);
    }
    map
}

fn inode_meta_op(node: &Inode) -> SendOp {
    SendOp::PutInodeMeta {
        ino: node.ino,
        kind: node.kind,
        mode: node.mode,
        uid: node.uid,
        gid: node.gid,
        nlink: node.nlink,
        size: node.size,
        generation: node.generation,
        ctime_ns: node.ctime_ns,
        mtime_ns: node.mtime_ns,
        btime_ns: node.btime_ns,
        entries: node.entries.clone(),
        symlink_target: node.symlink_target.clone(),
        xattrs: node.xattrs.clone(),
        project_quota: node.project_quota,
    }
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

fn generate_uuid() -> u128 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let mut h = Blake2s::new();
    h.update(b"stratafs-uuid-v1");
    h.update(&now_ns().to_le_bytes());
    h.update(&seq.to_le_bytes());
    h.update(&std::process::id().to_le_bytes());
    let digest = h.finalize();
    u128::from_le_bytes(digest[0..16].try_into().unwrap())
}

// ---------------------------------------------------------------------------
// Comprehensive Test Suite: POSIX, CoW, Snapshots, Merkle Diff/Send/Recv,
// 4+2 Reed-Solomon Self-Heal/Rebuild, AEAD + Key Rotation, Online Shrink,
// Crash Recovery (Power Loss + Torn Writes), Concurrency, and Fuzzing
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::MemDevice;
    use crate::raid::DATA_REGION_START;
    use std::thread;

    fn make_single_fs(bytes: u64, opts: FormatOptions) -> StrataFs<MemDevice> {
        let dev = MemDevice::new(bytes);
        let pool = StoragePool::new(vec![dev], RaidProfile::Single).unwrap();
        StrataFs::format(pool, opts).unwrap()
    }

    fn make_rs42_fs(per_dev_bytes: u64, opts: FormatOptions) -> (Vec<MemDevice>, StrataFs<MemDevice>) {
        let devs: Vec<MemDevice> = (0..6).map(|_| MemDevice::new(per_dev_bytes)).collect();
        let pool = StoragePool::new(devs.clone(), RaidProfile::Erasure { data: 4, parity: 2 }).unwrap();
        let fs = StrataFs::format(pool, opts).unwrap();
        (devs, fs)
    }

    #[test]
    fn posix_full_fidelity_hardlinks_rename_symlinks_xattrs_quotas() {
        let mut fs = make_single_fs(4 << 20, FormatOptions::default());
        fs.mkdir_all("/projects/alpha/sub", 0o755).unwrap();
        fs.set_quota("/projects/alpha", QuotaLimit { max_bytes: 16_384, max_files: 10 }).unwrap();

        // Inline small file (< 2 KiB) -> zero physical blocks allocated!
        fs.write_all("/projects/alpha/small.txt", b"hello stratafs").unwrap();
        let st_small = fs.stat("/projects/alpha/small.txt").unwrap();
        assert!(st_small.inline_stored);
        assert_eq!(st_small.allocated_blocks, 0);

        // Hard link shares exact inode + nlink == 2.
        fs.link("/projects/alpha/small.txt", "/projects/alpha/sub/hard.txt").unwrap();
        assert_eq!(fs.stat("/projects/alpha/small.txt").unwrap().nlink, 2);
        assert_eq!(
            fs.stat("/projects/alpha/small.txt").unwrap().ino,
            fs.stat("/projects/alpha/sub/hard.txt").unwrap().ino
        );

        // Unlinking original leaves hard link alive with nlink == 1.
        fs.unlink("/projects/alpha/small.txt").unwrap();
        assert_eq!(fs.read_all("/projects/alpha/sub/hard.txt").unwrap(), b"hello stratafs");
        assert_eq!(fs.stat("/projects/alpha/sub/hard.txt").unwrap().nlink, 1);

        // Symlink resolution + lstat + readlink.
        fs.symlink("/projects/alpha/sub/hard.txt", "/projects/link").unwrap();
        assert_eq!(fs.lstat("/projects/link").unwrap().kind, InodeKind::Symlink);
        assert_eq!(fs.readlink("/projects/link").unwrap(), "/projects/alpha/sub/hard.txt");
        assert_eq!(fs.read_all("/projects/link").unwrap(), b"hello stratafs");

        // Xattrs + chmod + chown.
        fs.setxattr("/projects/alpha/sub/hard.txt", "user.tier", b"hot-nvme").unwrap();
        assert_eq!(fs.getxattr("/projects/link", "user.tier").unwrap(), b"hot-nvme");
        assert_eq!(fs.listxattr("/projects/link").unwrap(), vec!["user.tier"]);
        fs.chmod("/projects/link", 0o600).unwrap();
        fs.chown("/projects/link", 1000, 1000).unwrap();
        let st = fs.stat("/projects/link").unwrap();
        assert_eq!((st.mode, st.uid, st.gid), (0o600, 1000, 1000));

        // Atomic cross-directory rename overwriting an existing target.
        fs.write_all("/projects/target.txt", b"old target").unwrap();
        fs.rename("/projects/alpha/sub/hard.txt", "/projects/target.txt").unwrap();
        assert_eq!(fs.read_all("/projects/target.txt").unwrap(), b"hello stratafs");

        // Subtree quota enforcement rejects exceeding max_bytes.
        let too_big = vec![0xAB; 20_000];
        let err = fs.write_all("/projects/alpha/huge.bin", &too_big).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);

        // Zero-elision & punch_hole.
        let sparse = vec![0u8; 32_768];
        fs.write_all("/projects/sparse.bin", &sparse).unwrap();
        assert_eq!(fs.stat("/projects/sparse.bin").unwrap().allocated_blocks, 0);
        assert_eq!(fs.read_all("/projects/sparse.bin").unwrap(), sparse);

        let payload: Vec<u8> = (0..16_384).map(|i| ((i * 19 + 3) & 0xFF) as u8).collect();
        fs.write_all("/projects/data.bin", &payload).unwrap();
        fs.punch_hole("/projects/data.bin", 4096, 4096).unwrap();
        let after = fs.read_all("/projects/data.bin").unwrap();
        assert_eq!(&after[..4096], &payload[..4096]);
        assert!(after[4096..8192].iter().all(|&b| b == 0));
        assert_eq!(&after[8192..], &payload[8192..]);

        fs.checkpoint().unwrap();
        assert!(fs.verify().is_clean(), "{:?}", fs.verify().errors);
    }

    #[test]
    fn reflink_dedup_snapshots_merkle_diff_and_incremental_send_recv() {
        let opts = FormatOptions { compression: true, dedup: true, ..Default::default() };
        let mut src = make_single_fs(8 << 20, opts);

        let blob: Vec<u8> = (0..65_536).map(|i| ((i * 73 + 11) & 0xFF) as u8).collect();
        src.mkdir_all("/data", 0o755).unwrap();
        src.write_all("/data/a.bin", &blob).unwrap();

        // Dedup reuses exact physical blocks on identical content write.
        let used_after_a = src.stats().used_blocks;
        src.write_all("/data/a_dup.bin", &blob).unwrap();
        assert_eq!(src.stats().used_blocks, used_after_a);
        assert!(src.stats().dedup_hits >= 1);

        // O(1) reflink shares blocks and diverges CoW on partial overwrite.
        src.clone_file("/data/a.bin", "/data/a_clone.bin").unwrap();
        assert_eq!(src.stats().used_blocks, used_after_a);
        src.write("/data/a_clone.bin", 8192, b"DIVERGED_COW_SLICE").unwrap();
        assert_eq!(src.read_all("/data/a.bin").unwrap(), blob);
        assert_eq!(&src.read("/data/a_clone.bin", 8192, 18).unwrap(), b"DIVERGED_COW_SLICE");

        // Snapshot s1.
        src.create_snapshot("s1").unwrap();

        // Mutate live volume: add, modify, delete.
        src.write_all("/data/new.txt", b"added in s2").unwrap();
        src.write("/data/a.bin", 0, b"PATCHED_HEAD").unwrap();
        src.unlink("/data/a_dup.bin").unwrap();
        src.create_snapshot("s2").unwrap();

        // Snapshot s1 still has untouched original `/data/a.bin` and `/data/a_dup.bin`!
        assert_eq!(src.read_snapshot_file("s1", "/data/a.bin").unwrap(), blob);
        assert_eq!(src.read_snapshot_file("s1", "/data/a_dup.bin").unwrap(), blob);

        // O(Δ) Merkle diff between s1 and s2.
        let diff = src.diff_snapshots("s1", Some("s2")).unwrap();
        assert!(diff.added_paths.contains(&"/data/new.txt".to_string()));
        assert!(diff.removed_paths.contains(&"/data/a_dup.bin".to_string()));
        assert!(diff.modified_paths.contains(&"/data/a.bin".to_string()));

        // Replicate s1 (full) then s1->s2 (incremental) to an ENCRYPTED 4+2 RS destination volume!
        let dst_opts = FormatOptions {
            encryption_key: Some([0x77; 32]),
            compression: true,
            dedup: false,
            ..Default::default()
        };
        let (_, mut dst) = make_rs42_fs(2 << 20, dst_opts);

        let full_stream = src.send_snapshot(None, "s1").unwrap();
        let recv_h1 = dst.recv_snapshot(&full_stream, "s1").unwrap();
        assert_eq!(dst.read_all("/data/a.bin").unwrap(), blob);

        let inc_stream = src.send_snapshot(Some("s1"), "s2").unwrap();
        // Incremental stream must be MUCH smaller than the full stream!
        assert!(inc_stream.len() < full_stream.len());
        let recv_h2 = dst.recv_snapshot(&inc_stream, "s2").unwrap();
        assert_ne!(recv_h1, recv_h2);
        assert_eq!(dst.state_hash().unwrap(), src.state_hash().unwrap());
        assert_eq!(dst.read_all("/data/new.txt").unwrap(), b"added in s2");
        assert!(dst.verify().is_clean(), "{:?}", dst.verify().errors);

        // Rollback src to s1 and verify original state returns instantly.
        src.rollback_snapshot("s1").unwrap();
        assert_eq!(src.read_all("/data/a.bin").unwrap(), blob);
        assert!(src.stat("/data/new.txt").is_err());
        assert!(src.verify().is_clean(), "{:?}", src.verify().errors);
    }

    #[test]
    fn rs42_sub_extent_bitrot_self_heal_scrub_and_full_device_rebuild() {
        let opts = FormatOptions { compression: false, ..Default::default() };
        let (devs, mut fs) = make_rs42_fs(1 << 20, opts);

        // Write a 64 KiB (16-block = 4 full 4+2 stripes) incompressible file.
        let payload: Vec<u8> = (0..65_536).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
        fs.write_all("/critical.db", &payload).unwrap();
        fs.checkpoint().unwrap();

        // Find physical LBA of `/critical.db` and silently corrupt data shard 1 AND parity shard 4!
        let ino = fs.lookup_path("/critical.db").unwrap();
        let phys_lba = fs.inodes.get(&ino).unwrap().extents.values().next().unwrap().phys.as_ref().unwrap().phys_lba;
        let stripe_row_off = DATA_REGION_START + (phys_lba / 4) * BLOCK_SIZE as u64;
        devs[1].corrupt_byte(stripe_row_off + 123, 0xFF);
        devs[4].corrupt_byte(stripe_row_off + 777, 0x55);

        // A single 4 KiB partial read hitting ONLY block 1 inside the 64 KiB extent must
        // verify its per-4 KiB CRC, reconstruct from RS(4+2), and self-heal BOTH bad shards!
        let slice = fs.read("/critical.db", 4096, 4096).unwrap();
        assert_eq!(slice, &payload[4096..8192]);
        assert!(fs.stats().shards_healed >= 2);

        // Now corrupt ONLY parity shard 5 (which reads never hit) -> scrub() must find & heal it!
        devs[5].corrupt_byte(stripe_row_off + 50, 0xCC);
        let scrub = fs.scrub().unwrap();
        assert!(scrub.is_clean(), "{:?}", scrub.errors);
        assert!(scrub.shards_healed >= 1);

        // Completely wipe device 2 (simulating disk replacement) and rebuild online!
        devs[2].corrupt_byte(stripe_row_off, 0xDE);
        devs[2].corrupt_byte(stripe_row_off + BLOCK_SIZE as u64, 0xAD);
        let rebuilt = fs.rebuild_device(2).unwrap();
        assert!(rebuilt >= 4);

        // Fail BOTH parity devices (4 and 5) -> data must still verify 100% cleanly using rebuilt dev 2!
        devs[4].set_failed(true);
        devs[5].set_failed(true);
        assert_eq!(fs.read_all("/critical.db").unwrap(), payload);
        assert!(fs.verify().is_clean());
    }

    #[test]
    fn aead_encryption_wrong_key_rejection_and_online_key_rotation() {
        let key_v1: Key256 = [0x11; 32];
        let key_v2: Key256 = [0x99; 32];
        let wrong_key: Key256 = [0xEE; 32];

        let opts = FormatOptions {
            encryption_key: Some(key_v1),
            compression: true,
            ..Default::default()
        };
        let mut fs = make_single_fs(4 << 20, opts);
        fs.mkdir_all("/vault", 0o755).unwrap();
        let secret = b"TOP SECRET LEDGER RECORD: 9876543210 -- CONFIDENTIAL!!".repeat(120);
        fs.write_all("/vault/ledger.dat", &secret).unwrap();
        fs.create_snapshot("v1_snap").unwrap();
        let hash_before = fs.state_hash().unwrap();

        // Confirm plaintext does NOT appear anywhere on the raw backing block device!
        let dev = fs.pool().devices()[0].clone();
        let mut raw_disk = vec![0u8; dev.capacity() as usize];
        dev.read_at(0, &mut raw_disk).unwrap();
        assert!(!raw_disk.windows(16).any(|w| w == b"TOP SECRET LEDGE"));

        // Rotate encryption key online from key_v1 -> key_v2!
        let new_kid = fs.rotate_key(key_v2).unwrap();
        assert_eq!(new_kid, 2);
        // Logical state hash is mathematically unchanged!
        assert_eq!(fs.state_hash().unwrap(), hash_before);
        assert_eq!(fs.read_all("/vault/ledger.dat").unwrap(), secret);
        assert_eq!(fs.read_snapshot_file("v1_snap", "/vault/ledger.dat").unwrap(), secret);
        assert!(fs.verify().is_clean(), "{:?}", fs.verify().errors);

        let pool = fs.into_pool();
        // Remounting with no key, wrong key, or OLD key_v1 must ALL fail with PermissionDenied!
        assert_eq!(
            StrataFs::mount(StoragePool::new(vec![dev.clone()], RaidProfile::Single).unwrap(), None)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            StrataFs::mount(StoragePool::new(vec![dev.clone()], RaidProfile::Single).unwrap(), Some(wrong_key))
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            StrataFs::mount(StoragePool::new(vec![dev.clone()], RaidProfile::Single).unwrap(), Some(key_v1))
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::PermissionDenied
        );

        // Remounting with new key_v2 succeeds and decrypts both live file AND v1_snap!
        let reopened = StrataFs::mount(pool, Some(key_v2)).unwrap();
        assert_eq!(reopened.read_all("/vault/ledger.dat").unwrap(), secret);
        assert_eq!(reopened.read_snapshot_file("v1_snap", "/vault/ledger.dat").unwrap(), secret);
        assert!(reopened.verify().is_clean());
    }

    #[test]
    fn online_grow_and_true_online_shrink_with_snapshots_and_encryption() {
        let key: Key256 = [0x42; 32];
        let opts = FormatOptions {
            ag_count: 4,
            compression: false,
            dedup: false,
            encryption_key: Some(key),
            wal_blocks: 32,
        };
        let (_, mut fs) = make_rs42_fs(512 * 1024, opts); // 4 * ~500 KiB = ~2 MiB logical (~500 blocks)
        let orig_blocks = fs.stats().total_blocks;

        // Spray files across ALL 4 Allocation Groups so extents definitely live in the upper tail!
        let mut expected: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for i in 0..24u32 {
            let path = format!("/file_{i:02}.bin");
            let data: Vec<u8> = (0..16_384).map(|j| ((j * 31 + i as usize * 17) & 0xFF) as u8).collect();
            fs.write_all(&path, &data).unwrap();
            expected.insert(path, data);
        }
        fs.create_snapshot("pre_shrink").unwrap();

        // Delete half the files in live tree (their extents remain pinned by `pre_shrink` in the tail!).
        for i in (0..24u32).step_by(2) {
            fs.unlink(&format!("/file_{i:02}.bin")).unwrap();
        }
        fs.checkpoint().unwrap();

        let state_before = fs.state_hash().unwrap();

        // Online GROW first (+128 logical blocks).
        fs.grow(orig_blocks + 128).unwrap();
        assert_eq!(fs.stats().total_blocks, orig_blocks + 128);
        assert!(fs.verify().is_clean());

        // Now perform TRUE ONLINE SHRINK down to 65% of original capacity!
        let target = ((orig_blocks * 65) / 100) & !3;
        let moved = fs.shrink(target).unwrap();
        assert!(moved > 0, "expected tail extents to be evacuated during shrink");
        assert_eq!(fs.stats().total_blocks, target);
        assert_eq!(fs.state_hash().unwrap(), state_before);
        assert!(fs.verify().is_clean(), "{:?}", fs.verify().errors);

        // Remount from the shrunk 6-device RS(4+2) pool and verify EVERY live file + snapshot!
        let pool = fs.into_pool();
        assert_eq!(pool.logical_blocks(), target);
        let reopened = StrataFs::mount(pool, Some(key)).unwrap();
        assert_eq!(reopened.stats().total_blocks, target);
        assert_eq!(reopened.state_hash().unwrap(), state_before);
        for (path, data) in &expected {
            assert_eq!(&reopened.read_snapshot_file("pre_shrink", path).unwrap(), data);
        }
        assert!(reopened.verify().is_clean(), "{:?}", reopened.verify().errors);
    }

    #[test]
    fn crash_recovery_micro_wal_fsync_and_torn_checkpoint_fallback() {
        let dev = MemDevice::new(4 << 20);
        let pool = StoragePool::new(vec![dev.clone()], RaidProfile::Single).unwrap();
        let mut fs = StrataFs::format(pool, FormatOptions::default()).unwrap();

        // Step 1: Write + checkpoint TXG 2.
        fs.write_all("/base.txt", b"durable-txg-2").unwrap();
        fs.checkpoint().unwrap();

        // Step 2: Mutate + fsync() (Micro-WAL ONLY — no checkpoint!), then write an UNSYNCED file!
        fs.write_all("/wal_synced.bin", &vec![0x5A; 12_000]).unwrap();
        fs.write_all("/wal_inline.txt", b"small-wal-durable").unwrap();
        fs.fsync().unwrap();
        let wal_sync_count = fs.stats().wal_syncs;
        assert_eq!(wal_sync_count, 1);

        // Unsynced write should vanish cleanly on crash without corrupting anything.
        fs.write_all("/unsynced_lost.txt", b"should-not-survive").unwrap();

        // Simulate instant power loss via durable-only crash_clone!
        let crashed_dev = dev.crash_clone();
        let recovered = StrataFs::mount(
            StoragePool::new(vec![crashed_dev], RaidProfile::Single).unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(recovered.read_all("/base.txt").unwrap(), b"durable-txg-2");
        assert_eq!(recovered.read_all("/wal_synced.bin").unwrap(), vec![0x5A; 12_000]);
        assert_eq!(recovered.read_all("/wal_inline.txt").unwrap(), b"small-wal-durable");
        assert!(recovered.stat("/unsynced_lost.txt").is_err());
        assert!(recovered.verify().is_clean(), "{:?}", recovered.verify().errors);

        // Step 3: Commit TXG 3, then catastrophically corrupt TXG 3's checkpoint bundle ->
        // mount() MUST automatically fall back to intact TXG 2 from the alternate superblock slot!
        fs.checkpoint().unwrap();
        let ck3_lba = fs.active_checkpoint.0;
        let corrupted = dev.crash_clone();
        corrupted.corrupt_byte(DATA_REGION_START + ck3_lba * BLOCK_SIZE as u64 + 16, 0xFF);
        let fallback = StrataFs::mount(
            StoragePool::new(vec![corrupted], RaidProfile::Single).unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(fallback.read_all("/base.txt").unwrap(), b"durable-txg-2");
        assert!(fallback.verify().is_clean(), "{:?}", fallback.verify().errors);

        // Step 4: Torn write simulation across volatile tail.
        fs.write_all("/torn_inflight.bin", &vec![0xCC; 32_768]).unwrap();
        let torn = dev.torn_clone((dev.capacity() as usize) / 2);
        let torn_rec = StrataFs::mount(
            StoragePool::new(vec![torn], RaidProfile::Single).unwrap(),
            None,
        )
        .unwrap();
        assert!(torn_rec.verify().is_clean(), "{:?}", torn_rec.verify().errors);
    }

    #[test]
    fn concurrent_threads_and_randomized_fuzz_invariants() {
        let fs = SyncStrataFs::new(make_single_fs(16 << 20, FormatOptions::default()));
        fs.write_with(|f| f.mkdir_all("/mt", 0o755)).unwrap();

        let mut handles = Vec::new();
        for tid in 0..4usize {
            let h = fs.clone();
            handles.push(thread::spawn(move || {
                for i in 0..25usize {
                    let p = format!("/mt/t{tid}_{i}.bin");
                    let payload = vec![(tid * 37 + i) as u8; (i + 1) * 512];
                    h.write_with(|f| f.write_all(&p, &payload)).unwrap();
                    let got = h.read_with(|f| f.read_all(&p)).unwrap();
                    assert_eq!(got, payload);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        fs.write_with(|f| f.checkpoint()).unwrap();
        let vr = fs.read_with(StrataFs::verify);
        assert!(vr.is_clean(), "{:?}", vr.errors);

        // Randomized 600-op differential fuzz model checking every byte + full verify()!
        let mut model: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut fuzz = make_single_fs(16 << 20, FormatOptions { dedup: true, ..Default::default() });
        fuzz.mkdir_all("/f", 0o755).unwrap();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..600u32 {
            let slot = (next_u64() % 16) as usize;
            let path = format!("/f/k{slot}.dat");
            match next_u64() % 8 {
                0..=2 => {
                    let off = (next_u64() % 12_000) as usize;
                    let len = (next_u64() % 6_000) as usize + 1;
                    let fill = (next_u64() & 0xFF) as u8;
                    let data: Vec<u8> = if next_u64().is_multiple_of(5) {
                        vec![0u8; len]
                    } else {
                        (0..len).map(|j| fill.wrapping_add((j % 29) as u8)).collect()
                    };
                    fuzz.write(&path, off as u64, &data).unwrap();
                    let entry = model.entry(path).or_default();
                    if entry.len() < off + len {
                        entry.resize(off + len, 0);
                    }
                    entry[off..off + len].copy_from_slice(&data);
                }
                3 => {
                    if let Some(entry) = model.get_mut(&path) {
                        let new_sz = (next_u64() % 14_000) as usize;
                        fuzz.truncate(&path, new_sz as u64).unwrap();
                        entry.resize(new_sz, 0);
                    }
                }
                4 => {
                    if let Some(entry) = model.get_mut(&path) {
                        let off = (next_u64() % 10_000) as usize;
                        let len = (next_u64() % 4_000) as usize;
                        fuzz.punch_hole(&path, off as u64, len as u64).unwrap();
                        let a = off.min(entry.len());
                        let b = (off + len).min(entry.len());
                        entry[a..b].fill(0);
                    }
                }
                5 => {
                    if model.contains_key(&path) {
                        let dst_slot = (next_u64() % 16) as usize;
                        let dst = format!("/f/k{dst_slot}.dat");
                        if dst != path {
                            fuzz.clone_file(&path, &dst).unwrap();
                            let bytes = model[&path].clone();
                            model.insert(dst, bytes);
                        }
                    }
                }
                6 => {
                    if model.remove(&path).is_some() {
                        fuzz.unlink(&path).unwrap();
                    }
                }
                _ => {
                    if step.is_multiple_of(2) {
                        fuzz.fsync().unwrap();
                    } else {
                        fuzz.checkpoint().unwrap();
                    }
                }
            }
            if step % 120 == 119 {
                let sname = format!("snap_{step}");
                fuzz.create_snapshot(&sname).unwrap();
                if step > 240 {
                    let old = format!("snap_{}", step - 240);
                    let _ = fuzz.delete_snapshot(&old);
                }
                assert!(fuzz.verify().is_clean(), "verify failed at step {step}: {:?}", fuzz.verify().errors);
            }
        }
        fuzz.checkpoint().unwrap();
        assert!(fuzz.verify().is_clean(), "{:?}", fuzz.verify().errors);
        for (p, exp) in &model {
            assert_eq!(&fuzz.read_all(p).unwrap(), exp, "mismatch on {p}");
        }
        // Remount from durable crash image and verify every file again!
        let dev = fuzz.pool().devices()[0].crash_clone();
        let remounted = StrataFs::mount(StoragePool::new(vec![dev], RaidProfile::Single).unwrap(), None).unwrap();
        assert!(remounted.verify().is_clean(), "{:?}", remounted.verify().errors);
        for (p, exp) in &model {
            assert_eq!(&remounted.read_all(p).unwrap(), exp, "remount mismatch on {p}");
        }
    }
}
