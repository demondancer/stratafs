# StrataFS — Architectural Design of a Successor to XFS

## 1. Why XFS Needs a Clean-Slate Successor

XFS (1993, Silicon Graphics) remains one of the greatest filesystems ever engineered. Its parallel **Allocation Groups (AGs)**, dual `bno`+`cnt` free-space B+trees, **Delayed Logging (CIL)**, extent-based allocation, and recent **reverse-mapping (`rmapbt`)** and **reflink (`refcountbt`)** extensions made it the gold standard for scalable, predictable throughput on Linux.

Yet after 30+ years of incremental retrofitting onto an in-place-overwrite foundation, XFS hits hard structural ceilings:

| Capability | XFS | ZFS | Btrfs | **StrataFS** |
| :--- | :---: | :---: | :---: | :---: |
| Parallel Allocation Groups (`bno` + `cnt` trees) | Yes | Partial (metaslabs) | Partial (block groups) | **Yes** |
| Low-latency single-write `fsync()` (no wandering-tree penalty) | Yes (CIL) | Partial (SLOG/ZIL) | Partial (log-tree) | **Yes (Micro-WAL)** |
| End-to-end 4 KiB **data** checksums (CRC-32C + BLAKE2s) | **No** (metadata only) | Yes | Yes | **Yes (per-4 KiB leaf CRCs)** |
| Cryptographic Merkle tree over entire volume state | **No** | Merkle-like checksum tree | **No** | **Yes (Canonical Merkle Treap)** |
| Native zero-write-hole RAID + Reed-Solomon `k+m` | **No** (needs mdraid/LVM) | Yes (RAID-Z) | RAID5/6 unstable | **Yes (Cauchy RS `GF(2^8) k+m`)** |
| Transparent silent bitrot self-healing on read & scrub | **No** | Yes | Yes (RAID1/10) | **Yes (Mirror & RS `k+m`)** |
| **True online filesystem shrink** | **No (impossible)** | **No** (vdev shrink limited) | Yes | **Yes (`rmap` evacuation + resize)** |
| Instant O(1) snapshots, rollback & O(Δ) structural diff | **No** (reflink cp only) | Yes | Yes | **Yes (`MerkleMap` O(Δ log N))** |
| Self-verifying incremental `send` / `recv` replication | **No** | Yes | Yes | **Yes (BLAKE2s state hash verified)** |
| Native AEAD encryption-at-rest + **online key rotation** | **No** (`fscrypt` partial) | Yes (AES-GCM) | **No** | **Yes (RFC 8439 ChaCha20-Poly1305)** |
| Inline small files + zero-elision + transparent compression + dedup | Inline/sparse only | Compression + dedup | Inline + compression | **All four built in** |
| Pure memory-safe Rust, zero external dependencies | C (kernel) | C (CDDL) | C (kernel) | **100% Safe-by-Design Rust** |

**StrataFS** keeps everything XFS got right — parallel AG scaling, dual `bno`+`cnt` best-fit allocation, `rmap`/`refcount` extent ownership, low-latency CIL-inspired logging, and subtree quotas — and re-architects the entire storage layer on **Copy-on-Write + Canonical Cryptographic Merkle Trees + Native Zero-Write-Hole Erasure Coding**.

---

## 2. Architecture Overview

```
+---------------------------------------------------------------------------+
|                         POSIX + Cloud-Native API                          |
|  create / mkdir / link / symlink / rename / read / write / truncate /     |
|  punch_hole / xattr / quotas / reflink / snapshot / diff / send / recv /  |
|  fsync / checkpoint / rotate_key / defrag / grow / SHRINK / scrub / fsck  |
+---------------------------------------------------------------------------+
|           Canonical Persistent Cryptographic Merkle Treap                 |
|  MerkleMap<u64, Inode> — O(1) snapshots, O(Δ log N) diff, history-indep.  |
+------------------------------+--------------------------------------------+
|   Micro-WAL Ring (CIL-like)  |   Parallel Allocation Groups (XFS bno+cnt) |
|   1-write atomic fsync()     |   rmap + refcount + CoW deferred frees     |
+------------------------------+--------------------------------------------+
|     Extent Pipeline: Inline (<=2 KiB) | Zero-Elision | LZ | Dedup |       |
|       RFC 8439 ChaCha20-Poly1305 AEAD | Per-4 KiB Leaf CRC-32C Table      |
+---------------------------------------------------------------------------+
|      Zero-Write-Hole StoragePool: Single | N-Way Mirror | Cauchy RS k+m   |
|  Self-healing 4 KiB reads • Full parity scrub • Online rebuild • TRIM     |
+---------------------------------------------------------------------------+
|       Dual-Slot Alternating Atomic Superblock Ring (4 copies / disk)      |
+---------------------------------------------------------------------------+
```

---

## 3. Core Innovations

### 3.1 Canonical Cryptographic Merkle Treap (`src/merkle.rs`)
Classic B-trees have **history-dependent** split boundaries: inserting keys `{1..1000}` forward vs backward yields different internal nodes and different root hashes. StrataFS stores the entire inode namespace inside a **Persistent CoW Cryptographic Merkle Treap** where every key's heap priority is deterministically derived from `BLAKE2s-256(key)`:
- **Unique canonical topology & root hash** independent of insertion, deletion, rollback, or serialization order.
- **O(1) zero-copy snapshots** (`Arc::clone` of root).
- **O(Δ log N) structural diff** (`diff_snapshots` and incremental `send_snapshot`) pruning every unchanged subtree in O(1) via hash/pointer equality.

### 3.2 Hybrid Micro-WAL + Dual-Slot CoW Superblock Ring (`src/wal.rs`, `src/superblock.rs`)
Pure CoW filesystems suffer severe write amplification on small `fsync()` calls (wandering-tree updates all the way to the root). StrataFS combines:
1. **Micro-WAL Ring**: `fsync()` flushes newly allocated CoW data extents, then appends one stripe-aligned, CRC-32C + UUID + TXG + LSN-bound batch to the Micro-WAL ring in a single sequential write.
2. **CoW Merkle Checkpoints**: Periodically (or on snapshot/key-rotation/WAL high-water), state folds into a fresh CoW checkpoint bundle whose every 4 KiB block carries an embedded 4-byte CRC-32C trailer (`[4092..4096]`), authenticated globally by `BLAKE2s-256` in the **Dual-Slot Alternating Superblock Ring** (4 copies per device: `[0, 4096, cap - 8192, cap - 4096]`).
3. **Automatic `txg - 1` Fallback**: Freed extents from `txg` are held in `deferred_frees` for one epoch so *both* alternating superblock slots remain 100% mountable even if the newest checkpoint suffers unrecoverable corruption.

### 3.3 Per-4 KiB Leaf Checksums + Zero-Write-Hole Cauchy Reed-Solomon (`src/extent.rs`, `src/raid.rs`)
Every physical extent (up to 4 MiB) carries:
- `block_crcs: Vec<u32>` — one hardware-accelerated CRC-32C (`aarch64 crc` / `x86_64 sse4.2` + slicing-by-8 fallback) per 4 KiB on-disk block.
- `content_hash: Hash256` — RFC 7693 BLAKE2s-256 over the logical payload.
- `auth_tag: Tag128` — RFC 8439 Poly1305 AEAD tag when encrypted.

Because every write goes to freshly allocated stripe-aligned CoW blocks *before* the superblock advances, **the RAID-5/6 write hole is structurally impossible**. Systematic Cauchy Reed-Solomon over `GF(2^8)` (with row 0 normalized to pure XOR parity) tolerates up to `m` simultaneous failed or silently corrupted shards per stripe, transparently healing corrupt shards on partial 4 KiB reads, full `scrub()`, and online `rebuild_device()`.

### 3.4 True Online Shrink via `rmap` Evacuation (`src/alloc.rs`, `src/fs.rs`)
XFS famously cannot shrink because relocating arbitrary extents requires knowing every owner. StrataFS treats `rmap` (`phys_lba -> Vec<RmapOwner>`) as a first-class invariant across live inodes, immutable snapshots, and checkpoints:
1. Checkpoint & reclaim deferred frees to maximize low-LBA capacity.
2. Query `space.extents_at_or_above(target_blocks)`.
3. For every tail extent, allocate a fresh stripe-aligned destination strictly `< target_blocks`, copy verified blocks (re-sealing AEAD with fresh LBA-bound nonce/AAD if encrypted), and atomically update every `LiveInode` and `SnapshotInode` backpointer.
4. Commit a checkpoint bundle strictly `< target_blocks`, drain and TRIM vacated blocks, shrink AG geometry (`space.shrink_to`), resize all pool devices (`pool.resize_logical`), and refresh both alternating superblock ring slots at the new head + tail offsets.

### 3.5 RFC 8439 ChaCha20-Poly1305 AEAD & Online Key Rotation (`src/crypto.rs`, `src/fs.rs`)
- Master key -> per-UUID, per-`key_id` data encryption key via keyed BLAKE2s-256.
- Per-extent unique 96-bit nonce derived from `(txg, phys_lba, key_id)` — never reused because CoW never rewrites `(txg, phys_lba)`.
- Associated data binds `(fs_uuid, key_id, txg, phys_lba, logical_len)`, preventing cross-volume, cross-block, or rollback substitution.
- Mount-time key-check token immediately rejects missing or wrong keys with `PermissionDenied`.
- `rotate_key(new_master_key)` re-encrypts every live and snapshot extent CoW under `key_id + 1` and TRIMs old ciphertext blocks online with zero logical state change.

---

## 4. Module Map

| File | Responsibility |
| :--- | :--- |
| `src/checksum.rs` | Hardware CRC-32C (`aarch64`/`x86_64` + slicing-by-8) & RFC 7693 BLAKE2s-256 |
| `src/crypto.rs` | Pure-Rust RFC 8439 ChaCha20-Poly1305 AEAD + key/nonce derivation |
| `src/compress.rs` | Zero-block detector + self-describing LZ compression with high-entropy bailout |
| `src/device.rs` | `BlockDevice` trait (`pread`/`pwrite`/`flush`/`trim`/`resize`), `MemDevice` (crash/torn injection), `FileDevice` |
| `src/raid.rs` | Systematic Cauchy Reed-Solomon `GF(2^8) k+m` & self-healing `StoragePool` |
| `src/superblock.rs` | Dual-slot alternating atomic Superblock Ring (4 mirrored copies/device) |
| `src/extent.rs` | `PhysicalExtent` (4 KiB leaf CRCs, compression, AEAD) & sliceable `FileExtent` |
| `src/alloc.rs` | Parallel XFS-style `AllocGroup` (`by_off` + `by_len`), `rmap`, `refcount`, deferred frees, online grow/shrink |
| `src/merkle.rs` | Canonical Persistent CoW Cryptographic Merkle Treap (`MerkleMap<K, V>`) |
| `src/wal.rs` | Stripe-aligned, CRC-bound XFS-CIL-inspired `MicroWal` |
| `src/inode.rs` | POSIX `Inode` (inline packing, extent maps, hard links, symlinks, xattrs, subtree quotas) |
| `src/stream.rs` | BLAKE2s-authenticated incremental `SendStream` replication format |
| `src/fs.rs` | Complete `StrataFs` engine + `SyncStrataFs` concurrent wrapper + full test/fuzz/crash suite |
| `src/bin/stratafs.rs` | Production CLI administration tool for single & multi-device file pools |
| `examples/showcase.rs` | End-to-end 7-pillar live demonstration & performance benchmark |

---

## 5. Quick Start

```bash
# Run the full unit, crash-recovery, bitrot self-heal, online-shrink, and fuzz test suite
cargo test --release

# Run the 7-pillar interactive showcase & microbenchmark
cargo run --release --example showcase

# Build and use the CLI on a 6-device 4+2 Reed-Solomon pool
cargo build --release --bin stratafs
./target/release/stratafs format d0.img,d1.img,d2.img,d3.img,p0.img,p1.img --raid rs:4+2 --size-mib 16 --dedup
./target/release/stratafs put d0.img,d1.img,d2.img,d3.img,p0.img,p1.img Cargo.toml /Cargo.toml
./target/release/stratafs snap d0.img,d1.img,d2.img,d3.img,p0.img,p1.img baseline
./target/release/stratafs shrink d0.img,d1.img,d2.img,d3.img,p0.img,p1.img 32
./target/release/stratafs scrub d0.img,d1.img,d2.img,d3.img,p0.img,p1.img
./target/release/stratafs verify d0.img,d1.img,d2.img,d3.img,p0.img,p1.img
```
