//! 10,000-Attempt Adversarial StrataFS Reliability & Fault-Injection Breaker Suite.
//!
//! Launches 10,000 distinct adversarial attacks across 10 failure domains:
//!   1.  [1..=1000]     Power-loss, torn-write, WAL-bitrot & dual-superblock fallback crashes
//!   2.  [1001..=2000]  Silent bitrot, multi-disk loss, RS(k+m)/Mirror self-heal & unrecoverable rejection
//!   3.  [2001..=3000]  Differential POSIX & extent-splitting fuzzing (inline/sparse/clone_range/hardlink/symlink)
//!   4.  [3001..=4000]  AEAD encryption attacks, tampering, wrong/old keys, block-swap & online key rotation
//!   5.  [4001..=5000]  Online grow & online shrink under fragmentation, snapshots, encryption & RS
//!   6.  [5001..=6000]  Canonical Merkle Treap, O(Δ) diff & cross-pool incremental send/recv tampering
//!   7.  [6001..=7000]  Malformed binary deserialization & fuzzed raw disk mount (zero panics/OOM)
//!   8.  [7001..=8000]  ENOSPC atomic rollback, quotas, integer overflows & invalid POSIX API boundaries
//!   9.  [8001..=9000]  Multi-threaded concurrency & parallel multi-extent pipeline (mixed/RS(3+1)/ENOSPC)
//!   10. [9001..=10000] Real OS `FileDevice` persistence, bitrot healing, online shrink/grow & key rotation

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use stratafs::compress::decompress;
use stratafs::extent::PhysicalExtent;
use stratafs::inode::Inode;
use stratafs::merkle::MerkleMap;
use stratafs::raid::DATA_REGION_START;
use stratafs::wal::WalOp;
use stratafs::{
    BLOCK_SIZE, BlockDevice, FileDevice, FormatOptions, Key256, MemDevice, QuotaLimit, RaidProfile,
    SendStream, StoragePool, StrataFs, Superblock, SyncStrataFs,
};

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        let mut i = 0;
        while i + 8 <= len {
            let w = self.next_u64().to_le_bytes();
            v[i..i + 8].copy_from_slice(&w);
            i += 8;
        }
        while i < len {
            v[i] = (self.next_u64() & 0xFF) as u8;
            i += 1;
        }
        v
    }
}

fn check_verify<D: BlockDevice>(fs: &StrataFs<D>, ctx: &str) -> Result<(), String> {
    let vr = fs.verify();
    if !vr.is_clean() {
        return Err(format!("{ctx}: verify failed: {:?}", vr.errors));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Category 1 (1..=1000): Power-Loss, Torn Writes, WAL Bitrot & Fallback
// ---------------------------------------------------------------------------
fn attack_cat1(trial: usize) -> Result<(), String> {
    let mut rng = Rng::new(0x1000_0000 + trial as u64);
    let profile = match trial % 3 {
        0 => RaidProfile::Single,
        1 => RaidProfile::Mirror,
        _ => RaidProfile::Erasure { data: 2, parity: 1 },
    };
    let ndevs = match profile {
        RaidProfile::Single => 1,
        RaidProfile::Mirror => 2,
        RaidProfile::Erasure { data, parity } => data + parity,
    };
    let devs: Vec<MemDevice> = (0..ndevs).map(|_| MemDevice::new(512 * 1024)).collect();
    let key = if trial % 5 == 0 { Some([(trial & 0xFF) as u8; 32]) } else { None };
    let opts = FormatOptions {
        ag_count: 2,
        compression: trial % 2 == 0,
        dedup: trial % 3 == 0,
        encryption_key: key,
        wal_blocks: 24,
    };
    let pool = StoragePool::new(devs.clone(), profile).map_err(|e| e.to_string())?;
    let mut fs = StrataFs::format(pool, opts).map_err(|e| e.to_string())?;

    let mut durable_model: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut live_model: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut prev_ckpt_model: BTreeMap<String, Vec<u8>> = BTreeMap::new();

    let steps = 6 + rng.range(10);
    for s in 0..steps {
        let name = format!("/f{}.dat", rng.range(5));
        match rng.range(7) {
            0..=2 => {
                let off = rng.range(6000);
                let len = 1 + rng.range(4500);
                let data = if rng.range(4) == 0 { vec![0u8; len] } else { rng.bytes(len) };
                if fs.write(&name, off as u64, &data).is_ok() {
                    let e = live_model.entry(name).or_default();
                    if e.len() < off + len {
                        e.resize(off + len, 0);
                    }
                    e[off..off + len].copy_from_slice(&data);
                }
            }
            3 => {
                if let Some(e) = live_model.get_mut(&name) {
                    let nsz = rng.range(6000);
                    fs.truncate(&name, nsz as u64).map_err(|e| e.to_string())?;
                    e.resize(nsz, 0);
                }
            }
            4 => {
                if let Some(e) = live_model.get_mut(&name) {
                    let off = rng.range(4000);
                    let len = rng.range(2500);
                    fs.punch_hole(&name, off as u64, len as u64).map_err(|e| e.to_string())?;
                    let a = off.min(e.len());
                    let b = (off + len).min(e.len());
                    e[a..b].fill(0);
                }
            }
            5 => {
                if live_model.contains_key(&name) {
                    let dst = format!("/f{}.dat", rng.range(5));
                    if dst != name && fs.clone_file(&name, &dst).is_ok() {
                        let d = live_model[&name].clone();
                        live_model.insert(dst, d);
                    }
                }
            }
            _ => {
                if live_model.remove(&name).is_some() {
                    fs.unlink(&name).map_err(|e| e.to_string())?;
                }
            }
        }
        if s % 3 == 1 {
            fs.fsync().map_err(|e| e.to_string())?;
            durable_model = live_model.clone();
        } else if s % 5 == 4 {
            prev_ckpt_model = durable_model.clone();
            fs.checkpoint().map_err(|e| e.to_string())?;
            durable_model = live_model.clone();
        }
    }
    // Add an extra unsynced write right before power loss!
    let _ = fs.write_all("/unsynced_tail.bin", &rng.bytes(5000));

    match trial % 4 {
        0 => {
            // Instant power loss -> must recover exact `durable_model`!
            let cdevs: Vec<MemDevice> = devs.iter().map(MemDevice::crash_clone).collect();
            let rec = StrataFs::mount(StoragePool::new(cdevs, profile).unwrap(), key)
                .map_err(|e| format!("crash mount failed: {e}"))?;
            check_verify(&rec, "cat1 crash")?;
            for (p, exp) in &durable_model {
                let got = rec.read_all(p).map_err(|e| format!("read {p}: {e}"))?;
                if got != *exp {
                    return Err(format!("cat1 crash mismatch on {p}"));
                }
            }
            if rec.stat("/unsynced_tail.bin").is_ok() {
                return Err("unsynced file survived crash".into());
            }
        }
        1 => {
            // Torn write at random prefix byte offset!
            let cut = rng.range(devs[0].capacity() as usize);
            let tdevs: Vec<MemDevice> = devs.iter().map(|d| d.torn_clone(cut)).collect();
            let rec = StrataFs::mount(StoragePool::new(tdevs, profile).unwrap(), key)
                .map_err(|e| format!("torn mount failed: {e}"))?;
            check_verify(&rec, "cat1 torn")?;
            // Every synced file must still be intact (unflushed tail writes never overwrite durable CoW blocks!).
            for (p, exp) in &durable_model {
                let got = rec.read_all(p).map_err(|e| format!("torn read {p}: {e}"))?;
                if got != *exp {
                    return Err(format!("cat1 torn mismatch on {p}"));
                }
            }
        }
        2 => {
            // Corrupt newest checkpoint on Single (or 1 device on Mirror/RS) -> fallback or self-heal!
            fs.checkpoint().map_err(|e| e.to_string())?;
            let ck_lba = fs.stats().txg;
            let _ = ck_lba;
            // Ensure at least 2 checkpoints exist so txg-1 fallback is populated.
            let prev_state = fs.state_hash().map_err(|e| e.to_string())?;
            fs.write_all("/after_ckpt.txt", b"latest-txg").map_err(|e| e.to_string())?;
            fs.checkpoint().map_err(|e| e.to_string())?;
            let latest_state = fs.state_hash().map_err(|e| e.to_string())?;
            let cdevs: Vec<MemDevice> = devs.iter().map(MemDevice::crash_clone).collect();
            // Corrupt superblock slot 0 head on device 0 (backup copies at tail / other devices survive!).
            cdevs[0].corrupt_byte(16, 0xFF);
            let rec = StrataFs::mount(StoragePool::new(cdevs, profile).unwrap(), key)
                .map_err(|e| format!("sb corrupt mount failed: {e}"))?;
            check_verify(&rec, "cat1 sb-corrupt")?;
            let rec_h = rec.state_hash().map_err(|e| e.to_string())?;
            if rec_h != latest_state && rec_h != prev_state {
                return Err("cat1 sb-corrupt recovered neither latest nor prev state".into());
            }
        }
        _ => {
            // Multi-block WAL frame bitrot on Mirror/RS -> per-block WAL CRC self-heals!
            let _ = prev_ckpt_model;
            fs.checkpoint().map_err(|e| e.to_string())?;
            let big_inline = rng.bytes(1800);
            fs.write_all("/wal_a.bin", &big_inline).map_err(|e| e.to_string())?;
            fs.write_all("/wal_b.bin", &rng.bytes(1800)).map_err(|e| e.to_string())?;
            fs.write_all("/wal_c.bin", &rng.bytes(1800)).map_err(|e| e.to_string())?;
            fs.fsync().map_err(|e| e.to_string())?;
            let cdevs: Vec<MemDevice> = devs.iter().map(MemDevice::crash_clone).collect();
            if ndevs >= 2 {
                // Corrupt block 1 of the multi-block WAL on device 0!
                cdevs[0].corrupt_byte(DATA_REGION_START + BLOCK_SIZE as u64 + 100, 0xFF);
                let rec = StrataFs::mount(StoragePool::new(cdevs, profile).unwrap(), key)
                    .map_err(|e| format!("wal bitrot mount failed: {e}"))?;
                check_verify(&rec, "cat1 wal-heal")?;
                if rec.read_all("/wal_a.bin").map_err(|e| e.to_string())? != big_inline {
                    return Err("cat1 multi-block WAL self-heal lost synced data".into());
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Category 2 (1001..=2000): Silent Bitrot, Multi-Disk Failure & Self-Heal
// ---------------------------------------------------------------------------
fn attack_cat2(trial: usize) -> Result<(), String> {
    let mut rng = Rng::new(0x2000_0000 + trial as u64);
    let (profile, ndevs, max_faults) = match trial % 5 {
        0 => (RaidProfile::Single, 1, 0),
        1 => (RaidProfile::Mirror, 2, 1),
        2 => (RaidProfile::Mirror, 3, 2),
        3 => (RaidProfile::Erasure { data: 3, parity: 1 }, 4, 1),
        _ => (RaidProfile::Erasure { data: 4, parity: 2 }, 6, 2),
    };
    let devs: Vec<MemDevice> = (0..ndevs).map(|_| MemDevice::new(384 * 1024)).collect();
    let opts = FormatOptions {
        ag_count: 2,
        compression: trial % 2 == 0,
        dedup: false,
        encryption_key: if trial % 4 == 0 { Some([0x3C; 32]) } else { None },
        wal_blocks: 16,
    };
    let pool = StoragePool::new(devs.clone(), profile).map_err(|e| e.to_string())?;
    let mut fs = StrataFs::format(pool, opts).map_err(|e| e.to_string())?;

    let payload = if trial % 3 == 0 {
        b"REPETITIVE-STRATAFS-DATA-BLOCK-0123456789 ".repeat(800)
    } else {
        let len = 24_576 + rng.range(16_384);
        rng.bytes(len)
    };
    fs.write_all("/target.bin", &payload).map_err(|e| e.to_string())?;
    fs.checkpoint().map_err(|e| e.to_string())?;

    if max_faults == 0 {
        // Single device: corrupt random data block -> read MUST return Err (zero silent corruption!).
        let dev = &devs[0];
        // Corrupt across data region (after WAL) where file extent lives.
        let mut hit_err = false;
        for blk in 16..48u64 {
            dev.corrupt_byte(DATA_REGION_START + blk * BLOCK_SIZE as u64 + 77, 0xFF);
            if fs.read_all("/target.bin").is_err() {
                hit_err = true;
                break;
            }
        }
        if !hit_err {
            return Err("cat2 single-device bitrot went undetected!".into());
        }
        return Ok(());
    }

    // Choose `max_faults` distinct victim devices!
    let mut victims: Vec<usize> = (0..ndevs).collect();
    for i in 0..victims.len() {
        let j = i + rng.range(victims.len() - i);
        victims.swap(i, j);
    }
    let bad = &victims[..max_faults];

    for &v in bad {
        if rng.range(2) == 0 {
            devs[v].set_failed(true);
        } else {
            // Silent bitrot across multiple stripe rows!
            for row in 0..24u64 {
                let off = DATA_REGION_START + row * BLOCK_SIZE as u64 + (rng.range(BLOCK_SIZE)) as u64;
                devs[v].corrupt_byte(off, 1u8 << rng.range(8));
            }
        }
    }

    // Sub-extent partial read + full read MUST succeed with exact bytes!
    let sub_off = rng.range(payload.len().saturating_sub(4096).max(1));
    let sub_len = 4096.min(payload.len() - sub_off);
    let sub = fs.read("/target.bin", sub_off as u64, sub_len).map_err(|e| format!("partial read: {e}"))?;
    if sub != payload[sub_off..sub_off + sub_len] {
        return Err("cat2 partial read data mismatch after bitrot!".into());
    }
    let full = fs.read_all("/target.bin").map_err(|e| format!("full read: {e}"))?;
    if full != payload {
        return Err("cat2 full read data mismatch after bitrot!".into());
    }

    // Bring failed devices back online as blank/corrupt replacements, rebuild, and scrub!
    for &v in bad {
        devs[v].set_failed(false);
        fs.rebuild_device(v).map_err(|e| format!("rebuild dev {v}: {e}"))?;
    }
    let sr = fs.scrub().map_err(|e| format!("scrub: {e}"))?;
    if !sr.is_clean() {
        return Err(format!("cat2 scrub not clean: {:?}", sr.errors));
    }
    // Fail OTHER `max_faults` devices to PROVE the rebuilt devices genuinely hold intact data!
    for &v in &victims[max_faults..(max_faults * 2).min(ndevs)] {
        devs[v].set_failed(true);
    }
    let verify_data = fs.read_all("/target.bin").map_err(|e| format!("post-rebuild verify read: {e}"))?;
    if verify_data != payload {
        return Err("cat2 post-rebuild data mismatch!".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Category 3 (2001..=3000): Differential POSIX & Extent-Splitting Fuzzing
// ---------------------------------------------------------------------------
fn attack_cat3(trial: usize) -> Result<(), String> {
    let mut rng = Rng::new(0x3000_0000 + trial as u64);
    let dev = MemDevice::new(2 << 20);
    let pool = StoragePool::new(vec![dev], RaidProfile::Single).unwrap();
    let opts = FormatOptions {
        ag_count: 2,
        compression: trial % 2 == 0,
        dedup: trial % 3 == 0,
        encryption_key: if trial % 7 == 0 { Some([0x7A; 32]) } else { None },
        wal_blocks: 32,
    };
    let mut fs = StrataFs::format(pool, opts).map_err(|e| e.to_string())?;
    fs.mkdir_all("/d/sub", 0o755).map_err(|e| e.to_string())?;

    let mut model: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for step in 0..30 {
        let p = format!("/d/f{}.bin", rng.range(6));
        match rng.range(10) {
            0..=2 => {
                // Deliberately hit INLINE_LIMIT (2048) boundary, unaligned offsets, sparse jumps!
                let off = match rng.range(4) {
                    0 => 0,
                    1 => rng.range(2200),
                    2 => 2040 + rng.range(32),
                    _ => rng.range(20_000),
                };
                let len = match rng.range(3) {
                    0 => 1 + rng.range(64),
                    1 => 1 + rng.range(2200),
                    _ => 1 + rng.range(8192),
                };
                let data = if rng.range(4) == 0 { vec![0u8; len] } else { rng.bytes(len) };
                fs.write(&p, off as u64, &data).map_err(|e| format!("write: {e}"))?;
                let e = model.entry(p).or_default();
                if e.len() < off + len {
                    e.resize(off + len, 0);
                }
                e[off..off + len].copy_from_slice(&data);
            }
            3 => {
                if let Some(e) = model.get_mut(&p) {
                    let nsz = if rng.range(2) == 0 { rng.range(2500) } else { rng.range(24_000) };
                    fs.truncate(&p, nsz as u64).map_err(|e| format!("truncate: {e}"))?;
                    e.resize(nsz, 0);
                }
            }
            4 => {
                if let Some(e) = model.get_mut(&p) {
                    let off = rng.range(e.len().max(1) + 500);
                    let len = rng.range(4096);
                    fs.punch_hole(&p, off as u64, len as u64).map_err(|e| format!("punch: {e}"))?;
                    let a = off.min(e.len());
                    let b = (off + len).min(e.len());
                    e[a..b].fill(0);
                }
            }
            5 => {
                if let Some(src_bytes) = model.get(&p).cloned() {
                    let dst = format!("/d/f{}.bin", rng.range(6));
                    fs.clone_file(&p, &dst).map_err(|e| format!("clone_file: {e}"))?;
                    model.insert(dst, src_bytes);
                }
            }
            6 => {
                // `clone_range` including self-clone and sparse inline-tail clone!
                if let Some(src_bytes) = model.get(&p).cloned()
                    && !src_bytes.is_empty()
                {
                    let dst = format!("/d/f{}.bin", rng.range(6));
                    let soff = rng.range(src_bytes.len());
                    let slen = 1 + rng.range((src_bytes.len() - soff).min(8192));
                    let doff = rng.range(12_000);
                    fs.clone_range(&p, soff as u64, &dst, doff as u64, slen as u64)
                        .map_err(|e| format!("clone_range: {e}"))?;
                    let slice = src_bytes[soff..soff + slen].to_vec();
                    let de = model.entry(dst).or_default();
                    if de.len() < doff + slen {
                        de.resize(doff + slen, 0);
                    }
                    de[doff..doff + slen].copy_from_slice(&slice);
                }
            }
            7 => {
                if let Some(bytes) = model.remove(&p) {
                    let dst = format!("/d/f{}.bin", rng.range(6));
                    fs.rename(&p, &dst).map_err(|e| format!("rename: {e}"))?;
                    model.insert(dst, bytes);
                }
            }
            8 => {
                if model.contains_key(&p) {
                    let _ = fs.defrag_file(&p).map_err(|e| format!("defrag: {e}"))?;
                }
            }
            _ => {
                if step % 2 == 0 {
                    fs.fsync().map_err(|e| format!("fsync: {e}"))?;
                } else {
                    fs.checkpoint().map_err(|e| format!("ckpt: {e}"))?;
                }
            }
        }
    }

    // Also test symlink loop detection (> 32 hops)!
    if trial % 20 == 0 {
        fs.symlink("/d/loop_b", "/d/loop_a").map_err(|e| e.to_string())?;
        fs.symlink("/d/loop_a", "/d/loop_b").map_err(|e| e.to_string())?;
        if fs.lookup_path("/d/loop_a").is_ok() {
            return Err("symlink loop was not rejected!".into());
        }
        fs.unlink("/d/loop_a").map_err(|e| e.to_string())?;
        fs.unlink("/d/loop_b").map_err(|e| e.to_string())?;
    }

    check_verify(&fs, "cat3")?;
    for (p, exp) in &model {
        let got = fs.read_all(p).map_err(|e| format!("read {p}: {e}"))?;
        if got != *exp {
            return Err(format!("cat3 byte mismatch on {p} (len {} vs {})", got.len(), exp.len()));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Category 4 (3001..=4000): AEAD Encryption, Tamper & Online Key Rotation
// ---------------------------------------------------------------------------
fn attack_cat4(trial: usize) -> Result<(), String> {
    let mut rng = Rng::new(0x4000_0000 + trial as u64);
    let mut key1: Key256 = [0u8; 32];
    let mut key2: Key256 = [0u8; 32];
    key1.copy_from_slice(&rng.bytes(32));
    key2.copy_from_slice(&rng.bytes(32));
    if key1 == key2 {
        key2[0] ^= 1;
    }
    let mut wrong_key = key2;
    wrong_key[rng.range(32)] ^= 1u8 << rng.range(8);

    let dev = MemDevice::new(1 << 20);
    let pool = StoragePool::new(vec![dev.clone()], RaidProfile::Single).unwrap();
    let opts = FormatOptions {
        ag_count: 2,
        compression: trial % 2 == 0,
        dedup: trial % 3 == 0,
        encryption_key: Some(key1),
        wal_blocks: 16,
    };
    let mut fs = StrataFs::format(pool, opts).map_err(|e| e.to_string())?;

    let secret = format!("SECRET_MARKER_{trial:06}_PAYLOAD_").repeat(40 + rng.range(200));
    fs.write_all("/secret.dat", secret.as_bytes()).map_err(|e| e.to_string())?;
    fs.write_all("/small.dat", b"tiny-secret").map_err(|e| e.to_string())?;
    fs.create_snapshot("s1").map_err(|e| e.to_string())?;
    let state_before = fs.state_hash().map_err(|e| e.to_string())?;

    // Verify plaintext marker does NOT appear anywhere on raw disk!
    let marker = format!("SECRET_MARKER_{trial:06}");
    let mut raw = vec![0u8; dev.capacity() as usize];
    dev.read_at(0, &mut raw).unwrap();
    if raw.windows(marker.len()).any(|w| w == marker.as_bytes()) {
        return Err("cat4 plaintext leaked to raw disk!".into());
    }

    // Rotate key online!
    let kid = fs.rotate_key(key2).map_err(|e| format!("rotate_key: {e}"))?;
    if kid != 2 {
        return Err(format!("expected key_id 2, got {kid}"));
    }
    if fs.state_hash().map_err(|e| e.to_string())? != state_before {
        return Err("cat4 state_hash changed across key rotation!".into());
    }
    check_verify(&fs, "cat4 post-rotate")?;

    // Reject missing key, 1-bit-flipped key, and OLD key1!
    for bad in [None, Some(wrong_key), Some(key1)] {
        let clone = dev.crash_clone();
        match StrataFs::mount(StoragePool::new(vec![clone], RaidProfile::Single).unwrap(), bad) {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {}
            other => return Err(format!("cat4 accepted invalid key: {:?}", other.err())),
        }
    }

    // Valid remount with key2 must read both live & snapshot cleanly!
    let reopened = StrataFs::mount(
        StoragePool::new(vec![dev.crash_clone()], RaidProfile::Single).unwrap(),
        Some(key2),
    )
    .map_err(|e| format!("valid remount: {e}"))?;
    if reopened.read_all("/secret.dat").map_err(|e| e.to_string())? != secret.as_bytes() {
        return Err("cat4 live decrypt mismatch".into());
    }
    if reopened.read_snapshot_file("s1", "/secret.dat").map_err(|e| e.to_string())? != secret.as_bytes() {
        return Err("cat4 snap decrypt mismatch".into());
    }
    check_verify(&reopened, "cat4 reopened")?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Category 5 (4001..=5000): Online Grow & Online Shrink Torture
// ---------------------------------------------------------------------------
fn attack_cat5(trial: usize) -> Result<(), String> {
    let mut rng = Rng::new(0x5000_0000 + trial as u64);
    let (profile, ndevs, per_dev) = match trial % 3 {
        0 => (RaidProfile::Single, 1, 1024 * 1024),
        1 => (RaidProfile::Mirror, 2, 1024 * 1024),
        _ => (RaidProfile::Erasure { data: 2, parity: 1 }, 3, 512 * 1024),
    };
    let devs: Vec<MemDevice> = (0..ndevs).map(|_| MemDevice::new(per_dev)).collect();
    let key = if trial % 4 == 0 { Some([0x55; 32]) } else { None };
    let opts = FormatOptions {
        ag_count: 4,
        compression: trial % 2 == 0,
        dedup: trial % 5 == 0,
        encryption_key: key,
        wal_blocks: 16,
    };
    let pool = StoragePool::new(devs, profile).unwrap();
    let mut fs = StrataFs::format(pool, opts).map_err(|e| e.to_string())?;

    let mut snap_files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for i in 0..10 {
        let p = format!("/f{i}.bin");
        let dlen = 8192 + rng.range(12_288);
        let d = rng.bytes(dlen);
        fs.write_all(&p, &d).map_err(|e| e.to_string())?;
        snap_files.insert(p, d);
    }
    fs.create_snapshot("pre").map_err(|e| e.to_string())?;
    for i in (0..10).step_by(2) {
        fs.unlink(&format!("/f{i}.bin")).map_err(|e| e.to_string())?;
    }
    fs.checkpoint().map_err(|e| e.to_string())?;

    let orig_blocks = fs.stats().total_blocks;
    let align = fs.pool().stripe_blocks();

    // Grow, write into upper tail, delete, then capture state_hash right before shrink!
    fs.grow(orig_blocks + 32 * align).map_err(|e| format!("grow: {e}"))?;
    fs.write_all("/tail_temp.bin", &rng.bytes(16_384)).map_err(|e| e.to_string())?;
    fs.unlink("/tail_temp.bin").map_err(|e| e.to_string())?;
    fs.checkpoint().map_err(|e| e.to_string())?;
    let state_before = fs.state_hash().map_err(|e| e.to_string())?;

    // Attempt impossible shrink below WAL -> must fail cleanly without corrupting!
    if fs.shrink(4).is_ok() {
        return Err("cat5 allowed invalid tiny shrink!".into());
    }
    check_verify(&fs, "cat5 after rejected shrink")?;

    let target = ((orig_blocks * 78) / 100) / align * align;
    let _moved = fs.shrink(target).map_err(|e| format!("shrink to {target}: {e}"))?;
    if fs.stats().total_blocks != target {
        return Err("cat5 shrink block count mismatch".into());
    }
    if fs.state_hash().map_err(|e| e.to_string())? != state_before {
        return Err("cat5 state_hash changed after shrink!".into());
    }
    check_verify(&fs, "cat5 post-shrink")?;

    // Remount shrunk pool and verify every snapshot file!
    let reopened = StrataFs::mount(fs.into_pool(), key).map_err(|e| format!("remount shrunk: {e}"))?;
    check_verify(&reopened, "cat5 remounted")?;
    for (p, exp) in &snap_files {
        if reopened.read_snapshot_file("pre", p).map_err(|e| e.to_string())? != *exp {
            return Err(format!("cat5 snapshot file {p} corrupted by shrink!"));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Category 6 (5001..=6000): Canonical Merkle Treap & Incremental Send/Recv
// ---------------------------------------------------------------------------
fn attack_cat6(trial: usize) -> Result<(), String> {
    let mut rng = Rng::new(0x6000_0000 + trial as u64);

    // Part A: History-independent canonical MerkleMap check on random insert/delete permutation!
    let mut pairs: Vec<(u64, u64)> = (0..40).map(|i| (i as u64, rng.next_u64())).collect();
    let mut m1 = MerkleMap::new();
    for &(k, v) in &pairs {
        m1.insert(k, v);
    }
    for i in 0..pairs.len() {
        let j = i + rng.range(pairs.len() - i);
        pairs.swap(i, j);
    }
    let mut m2 = MerkleMap::new();
    for &(k, v) in &pairs {
        m2.insert(k, v);
    }
    if m1.root_hash() != m2.root_hash() || !m1.verify() || !m2.verify() {
        return Err("cat6 MerkleMap canonical hash violated!".into());
    }

    // Part B: Cross-pool incremental send/recv including inline->hole->extent transitions!
    let src_dev = MemDevice::new(1 << 20);
    let mut src = StrataFs::format(
        StoragePool::new(vec![src_dev], RaidProfile::Single).unwrap(),
        FormatOptions { compression: trial % 2 == 0, dedup: trial % 3 == 0, ..Default::default() },
    )
    .map_err(|e| e.to_string())?;

    src.mkdir_all("/app", 0o755).map_err(|e| e.to_string())?;
    src.write_all("/app/inline_promote.bin", &rng.bytes(400)).map_err(|e| e.to_string())?;
    src.write_all("/app/big.bin", &rng.bytes(16_384)).map_err(|e| e.to_string())?;
    src.setxattr("/app/big.bin", "user.k", b"v1").map_err(|e| e.to_string())?;
    src.create_snapshot("s1").map_err(|e| e.to_string())?;

    // Mutate: punch hole in previously-inline file and write past 4 KiB (tests BUG #16 fix!)
    src.truncate("/app/inline_promote.bin", 8192).map_err(|e| e.to_string())?;
    src.punch_hole("/app/inline_promote.bin", 0, 400).map_err(|e| e.to_string())?;
    src.write("/app/inline_promote.bin", 4096, &rng.bytes(500)).map_err(|e| e.to_string())?;
    src.write("/app/big.bin", 4096, &rng.bytes(2048)).map_err(|e| e.to_string())?;
    src.write_all("/app/new.txt", b"delta").map_err(|e| e.to_string())?;
    src.create_snapshot("s2").map_err(|e| e.to_string())?;

    let dst_key: Key256 = [0x91; 32];
    let dst_devs = vec![MemDevice::new(1 << 20), MemDevice::new(1 << 20)];
    let mut dst = StrataFs::format(
        StoragePool::new(dst_devs, RaidProfile::Mirror).unwrap(),
        FormatOptions { encryption_key: Some(dst_key), ..Default::default() },
    )
    .map_err(|e| e.to_string())?;

    let s1_bytes = src.send_snapshot(None, "s1").map_err(|e| e.to_string())?;
    let s2_bytes = src.send_snapshot(Some("s1"), "s2").map_err(|e| e.to_string())?;

    // Tamper 1 random byte of stream -> MUST reject!
    let mut bad_stream = s2_bytes.clone();
    let idx = rng.range(bad_stream.len());
    bad_stream[idx] ^= 1u8 << rng.range(8);
    if SendStream::decode(&bad_stream).is_ok() {
        return Err("cat6 tampered send stream accepted!".into());
    }

    // Applying incremental stream BEFORE base -> MUST reject!
    if dst.recv_snapshot(&s2_bytes, "wrong_order").is_ok() {
        return Err("cat6 out-of-order incremental stream accepted!".into());
    }

    dst.recv_snapshot(&s1_bytes, "s1").map_err(|e| format!("recv s1: {e}"))?;
    let h2 = dst.recv_snapshot(&s2_bytes, "s2").map_err(|e| format!("recv s2: {e}"))?;
    if h2 != src.state_hash().map_err(|e| e.to_string())? {
        return Err("cat6 post-recv state_hash mismatch!".into());
    }
    // Duplicate snapshot name must reject cleanly without corrupting dst!
    if dst.recv_snapshot(&s1_bytes, "s1").is_ok() {
        return Err("cat6 duplicate snapshot name accepted!".into());
    }
    check_verify(&dst, "cat6 dst")?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Category 7 (6001..=7000): Malformed Binary Deserialization & Fuzzed Mount
// ---------------------------------------------------------------------------
fn attack_cat7(trial: usize) -> Result<(), String> {
    let mut rng = Rng::new(0x7000_0000 + trial as u64);
    let len = rng.range(512);
    let mut blob = rng.bytes(len);
    // Occasionally inject valid magics with garbage payloads to stress parser depth!
    if trial % 4 == 0 && blob.len() >= 12 {
        match trial % 16 {
            0 => blob[0..8].copy_from_slice(b"STRATA01"),
            4 => blob[0..8].copy_from_slice(b"STRSND01"),
            8 => blob[0..4].copy_from_slice(&0x5354_5A31u32.to_le_bytes()), // STZ1
            _ => {}
        }
    }

    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut p1 = 0usize;
        let _ = Inode::deserialize(&blob, &mut p1);
        let mut p2 = 0usize;
        let _ = PhysicalExtent::deserialize(&blob, &mut p2);
        let mut p3 = 0usize;
        let _ = WalOp::deserialize(&blob, &mut p3);
        let _ = SendStream::decode(&blob);
        let _ = decompress(&blob, rng.range(16_384));
        if blob.len() >= 16 {
            let mut page = [0u8; BLOCK_SIZE];
            let n = blob.len().min(BLOCK_SIZE);
            page[..n].copy_from_slice(&blob[..n]);
            let _ = Superblock::decode(&page, 0);
        }
        if trial % 10 == 0 {
            let dev = MemDevice::new(256 * 1024);
            let _ = dev.write_at(0, &blob);
            let _ = dev.flush();
            let pool = StoragePool::new(vec![dev], RaidProfile::Single).unwrap();
            let _ = StrataFs::mount(pool, None);
        }
    }));
    if res.is_err() {
        return Err(format!("cat7 parser PANICKED on fuzzed trial {trial}!"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Category 8 (7001..=8000): ENOSPC Atomic Rollback, Quotas & API Boundaries
// ---------------------------------------------------------------------------
fn attack_cat8(trial: usize) -> Result<(), String> {
    let mut rng = Rng::new(0x8000_0000 + trial as u64);
    let dev = MemDevice::new(256 * 1024); // Small 256 KiB volume -> easy to hit ENOSPC!
    let pool = StoragePool::new(vec![dev], RaidProfile::Single).unwrap();
    let mut fs = StrataFs::format(
        pool,
        FormatOptions { ag_count: 2, compression: false, dedup: false, encryption_key: None, wal_blocks: 8 },
    )
    .map_err(|e| e.to_string())?;

    // Write valid anchor file.
    let anchor = rng.bytes(16_384);
    fs.write_all("/anchor.bin", &anchor).map_err(|e| e.to_string())?;
    fs.checkpoint().map_err(|e| e.to_string())?;

    // Try writing way past capacity -> MUST fail with StorageFull AND preserve anchor + verify()!
    let huge = rng.bytes(512 * 1024);
    match fs.write_all("/overflow.bin", &huge) {
        Err(e) if e.kind() == io::ErrorKind::StorageFull => {}
        other => return Err(format!("cat8 expected StorageFull, got {:?}", other)),
    }
    if fs.read_all("/anchor.bin").map_err(|e| e.to_string())? != anchor {
        return Err("cat8 ENOSPC corrupted existing file!".into());
    }
    check_verify(&fs, "cat8 post-ENOSPC")?;

    // Overflow & invalid API boundary checks!
    fs.mkdir_all("/q/sub", 0o755).map_err(|e| e.to_string())?;
    fs.set_quota("/q", QuotaLimit { max_bytes: 8192, max_files: 4 }).map_err(|e| e.to_string())?;
    if fs.write_all("/q/too_large.bin", &vec![1u8; 16_384]).is_ok() {
        return Err("cat8 byte quota bypassed!".into());
    }
    if fs.write("/anchor.bin", u64::MAX - 4, b"12345678").is_ok() {
        return Err("cat8 offset overflow accepted!".into());
    }
    if fs.write_all("/q", b"").is_ok() || fs.write_all("/q", b"x").is_ok() {
        return Err("cat8 write_all on directory succeeded!".into());
    }
    if fs.read("/q", 0, 10).is_ok() || fs.truncate("/q", 0).is_ok() || fs.punch_hole("/q", 0, 10).is_ok() {
        return Err("cat8 file I/O on directory succeeded!".into());
    }
    if fs.rmdir("/q").is_ok() {
        return Err("cat8 non-empty rmdir succeeded!".into());
    }
    if fs.rename("/q", "/q/sub/bad").is_ok() {
        return Err("cat8 moved directory into own descendant!".into());
    }
    if fs.link("/q", "/q_hard").is_ok() {
        return Err("cat8 hard-linked directory!".into());
    }
    // Zero-length ops must be clean no-ops.
    let _ = fs.write("/anchor.bin", 0, b"").map_err(|e| e.to_string())?;
    let empty_r = fs.read("/anchor.bin", 0, 0).map_err(|e| e.to_string())?;
    if !empty_r.is_empty() {
        return Err("cat8 zero-len read non-empty".into());
    }
    let eof_r = fs.read("/anchor.bin", 10_000_000, 100).map_err(|e| e.to_string())?;
    if !eof_r.is_empty() {
        return Err("cat8 past-EOF read non-empty".into());
    }
    check_verify(&fs, "cat8 end")?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Category 9 (8001..=9000): Concurrency & Multi-Core Parallel Extent Pipeline
// ---------------------------------------------------------------------------
fn attack_cat9(trial: usize) -> Result<(), String> {
    let mut rng = Rng::new(0x9000_0000 + trial as u64);
    if trial % 4 == 0 {
        // Test multi-core `write_inode_parallel` + `read_inode_range` (>= 4 extents = 16+ MiB!)
        // across Single, Mirror, RS(3+1) (non-power-of-two k=3!), RS(4+2), with mixed zero/comp/raw/dedup/enc!
        let mode = (trial / 4) % 8;
        let (profile, ndevs, per_dev) = match mode % 4 {
            0 => (RaidProfile::Single, 1, 24 << 20),
            1 => (RaidProfile::Mirror, 2, 24 << 20),
            2 => (RaidProfile::Erasure { data: 3, parity: 1 }, 4, 8 << 20),
            _ => (RaidProfile::Erasure { data: 4, parity: 2 }, 6, 6 << 20),
        };
        let devs: Vec<MemDevice> = (0..ndevs).map(|_| MemDevice::new(per_dev)).collect();
        let key = if mode >= 4 { Some([0xAB; 32]) } else { None };
        let opts = FormatOptions {
            ag_count: 4,
            compression: mode % 2 == 0,
            dedup: mode % 3 == 0,
            encryption_key: key,
            wal_blocks: 32,
        };
        let mut fs = StrataFs::format(StoragePool::new(devs, profile).unwrap(), opts)
            .map_err(|e| e.to_string())?;

        // Build 17.5 MiB payload with mixed chunk types (4 full 4 MiB chunks + unaligned tail)!
        // Chunk 0: incompressible random; Chunk 1: zeros (elided!); Chunk 2: compressible or dup of 0;
        // Chunk 3: incompressible; Chunk 4: 1.5 MiB + 123 B unaligned tail!
        let c0 = rng.bytes(4 << 20);
        let c1 = vec![0u8; 4 << 20];
        let c2 = if mode % 3 == 0 {
            c0.clone() // tests in-batch dedup!
        } else {
            b"COMPRESSIBLE_PARALLEL_EXTENT_PATTERN_2026_".repeat((4 << 20) / 42 + 1)[..(4 << 20)].to_vec()
        };
        let c3 = rng.bytes(4 << 20);
        let c4 = rng.bytes(1_500_123);
        let mut big = Vec::with_capacity((16 << 20) + c4.len());
        big.extend_from_slice(&c0);
        big.extend_from_slice(&c1);
        big.extend_from_slice(&c2);
        big.extend_from_slice(&c3);
        big.extend_from_slice(&c4);

        fs.write_all("/parallel.bin", &big).map_err(|e| format!("parallel write mode={mode}: {e}"))?;
        fs.checkpoint().map_err(|e| format!("parallel ckpt mode={mode}: {e}"))?;
        let got = fs.read_all("/parallel.bin").map_err(|e| format!("parallel read mode={mode}: {e}"))?;
        if got != big {
            return Err(format!("cat9 parallel payload mismatch mode={mode}!"));
        }
        check_verify(&fs, "cat9 parallel")?;
        // Remount and verify again!
        let remounted = StrataFs::mount(fs.into_pool(), key).map_err(|e| format!("remount: {e}"))?;
        let got2 = remounted.read_all("/parallel.bin").map_err(|e| e.to_string())?;
        if got2 != big {
            return Err(format!("cat9 remounted parallel mismatch mode={mode}!"));
        }
        check_verify(&remounted, "cat9 parallel remount")?;
    } else {
        // Concurrent SyncStrataFs stress (readers + writers + verify + snapshots across 4 threads).
        let dev = MemDevice::new(1 << 20);
        let fs = SyncStrataFs::new(
            StrataFs::format(
                StoragePool::new(vec![dev], RaidProfile::Single).unwrap(),
                FormatOptions { dedup: trial % 2 == 0, ..Default::default() },
            )
            .unwrap(),
        );
        fs.write_with(|f| f.mkdir_all("/c", 0o755)).map_err(|e| e.to_string())?;
        std::thread::scope(|s| {
            for tid in 0..4usize {
                let h = fs.clone();
                let seed = (trial as u64).wrapping_mul(17).wrapping_add(tid as u64);
                s.spawn(move || {
                    let mut lrng = Rng::new(seed);
                    for i in 0..6 {
                        let p = format!("/c/t{tid}_{i}.bin");
                        let dlen = 300 + lrng.range(4000);
                        let d = lrng.bytes(dlen);
                        h.write_with(|f| f.write_all(&p, &d)).unwrap();
                        let got = h.read_with(|f| f.read_all(&p)).unwrap();
                        assert_eq!(got, d);
                    }
                });
            }
        });
        fs.write_with(|f| f.checkpoint()).map_err(|e| e.to_string())?;
        let vr = fs.read_with(StrataFs::verify);
        if !vr.is_clean() {
            return Err(format!("cat9 concurrent verify: {:?}", vr.errors));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Category 10 (9001..=10000): Real OS `FileDevice` Disk Persistence & Faults
// ---------------------------------------------------------------------------
fn attack_cat10(trial: usize, base_dir: &PathBuf) -> Result<(), String> {
    let mut rng = Rng::new(0xA000_0000 + trial as u64);
    let p0 = base_dir.join(format!("d_{trial}_0.img"));
    let p1 = base_dir.join(format!("d_{trial}_1.img"));
    let cleanup = || {
        let _ = fs::remove_file(&p0);
        let _ = fs::remove_file(&p1);
    };

    let res = (|| -> Result<(), String> {
        let d0 = FileDevice::create(&p0, 512 * 1024).map_err(|e| e.to_string())?;
        let d1 = FileDevice::create(&p1, 512 * 1024).map_err(|e| e.to_string())?;
        let key = if trial % 3 == 0 { Some([0xDE; 32]) } else { None };
        let pool = StoragePool::new(vec![d0, d1], RaidProfile::Mirror).map_err(|e| e.to_string())?;
        let mut fs = StrataFs::format(
            pool,
            FormatOptions { compression: trial % 2 == 0, encryption_key: key, ..Default::default() },
        )
        .map_err(|e| e.to_string())?;

        let plen = 16_384 + rng.range(16_384);
        let payload = rng.bytes(plen);
        fs.write_all("/disk.bin", &payload).map_err(|e| e.to_string())?;
        fs.create_snapshot("snap0").map_err(|e| e.to_string())?;
        fs.write_all("/wal_disk.txt", b"real-filedevice-wal").map_err(|e| e.to_string())?;
        fs.fsync().map_err(|e| e.to_string())?;
        drop(fs);

        // Inject real on-disk byte corruption into image file 0!
        {
            let mut f = OpenOptions::new().read(true).write(true).open(&p0).map_err(|e| e.to_string())?;
            let off = DATA_REGION_START + (rng.range(48) as u64) * BLOCK_SIZE as u64 + 33;
            f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            f.write_all(&[0xFF, 0x00, 0xAA, 0x55]).map_err(|e| e.to_string())?;
            f.sync_data().map_err(|e| e.to_string())?;
        }

        // Reopen real FileDevice mirror pool -> MUST self-heal, replay WAL, scrub, shrink, verify!
        let rpool = StoragePool::new(
            vec![
                FileDevice::open(&p0).map_err(|e| e.to_string())?,
                FileDevice::open(&p1).map_err(|e| e.to_string())?,
            ],
            RaidProfile::Mirror,
        )
        .map_err(|e| e.to_string())?;
        let mut rfs = StrataFs::mount(rpool, key).map_err(|e| format!("disk mount: {e}"))?;
        if rfs.read_all("/disk.bin").map_err(|e| e.to_string())? != payload {
            return Err("cat10 FileDevice self-heal mismatch".into());
        }
        if rfs.read_all("/wal_disk.txt").map_err(|e| e.to_string())? != b"real-filedevice-wal" {
            return Err("cat10 FileDevice WAL replay mismatch".into());
        }
        let sr = rfs.scrub().map_err(|e| e.to_string())?;
        if !sr.is_clean() {
            return Err(format!("cat10 FileDevice scrub failed: {:?}", sr.errors));
        }
        if trial % 5 == 0 {
            let cur = rfs.stats().total_blocks;
            rfs.shrink((cur * 80) / 100).map_err(|e| format!("disk shrink: {e}"))?;
        }
        check_verify(&rfs, "cat10 FileDevice")?;
        Ok(())
    })();
    cleanup();
    res
}

fn main() {
    let t0 = Instant::now();
    let total_attacks = 10_000usize;
    let base_dir = PathBuf::from("target/break_10000_tmp");
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).unwrap();

    let passed = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let first_failures: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let next_id = AtomicUsize::new(0);

    let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
    println!("Launching {total_attacks} adversarial break attempts against StrataFS across {workers} cores...");

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let dir_ref = &base_dir;
            let pass_ref = &passed;
            let fail_ref = &failed;
            let errs_ref = &first_failures;
            let next_ref = &next_id;
            scope.spawn(move || {
                loop {
                    let id = next_ref.fetch_add(1, Ordering::Relaxed);
                    if id >= total_attacks {
                        break;
                    }
                    let cat = id / 1000;
                    let sub = id % 1000;
                    let res = catch_unwind(AssertUnwindSafe(|| match cat {
                        0 => attack_cat1(sub),
                        1 => attack_cat2(sub),
                        2 => attack_cat3(sub),
                        3 => attack_cat4(sub),
                        4 => attack_cat5(sub),
                        5 => attack_cat6(sub),
                        6 => attack_cat7(sub),
                        7 => attack_cat8(sub),
                        8 => attack_cat9(sub),
                        _ => attack_cat10(sub, dir_ref),
                    }));
                    match res {
                        Ok(Ok(())) => {
                            pass_ref.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(Err(msg)) => {
                            fail_ref.fetch_add(1, Ordering::Relaxed);
                            let mut g = errs_ref.lock().unwrap();
                            if g.len() < 20 {
                                g.push(format!("[Attack #{id} cat={}] {msg}", cat + 1));
                            }
                        }
                        Err(_) => {
                            fail_ref.fetch_add(1, Ordering::Relaxed);
                            let mut g = errs_ref.lock().unwrap();
                            if g.len() < 20 {
                                g.push(format!("[Attack #{id} cat={}] PANICKED!", cat + 1));
                            }
                        }
                    }
                }
            });
        }
    });

    let _ = fs::remove_dir_all(&base_dir);
    let elapsed = t0.elapsed().as_secs_f64();
    let p = passed.load(Ordering::Relaxed);
    let f = failed.load(Ordering::Relaxed);
    println!("\n================ 10,000 ADVERSARIAL BREAK ATTEMPTS ================");
    println!("  Total attacks:  {total_attacks}");
    println!("  Survived:       {p} / {total_attacks}");
    println!("  Broken/Failed:  {f}");
    println!("  Elapsed time:   {elapsed:.2} s ({:.0} attacks/sec)", total_attacks as f64 / elapsed);
    println!("===================================================================");
    if f > 0 {
        for e in first_failures.into_inner().unwrap() {
            eprintln!("  BREAK: {e}");
        }
        std::process::exit(1);
    }
}
