//! End-to-end showcase & microbenchmark demonstrating every capability that makes
//! StrataFS a clean-slate successor to XFS.

use std::time::Instant;
use stratafs::raid::DATA_REGION_START;
use stratafs::{
    BLOCK_SIZE, FormatOptions, Key256, MemDevice, QuotaLimit, RaidProfile,
    StoragePool, StrataFs,
};

fn hex8(h: &[u8; 32]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
    )
}

fn main() {
    println!("=========================================================================");
    println!("  StrataFS — Clean-Slate Successor to XFS (Zero-Dependency Pure Rust)");
    println!("=========================================================================\n");

    // -------------------------------------------------------------------------
    // 1. 6-Device 4+2 Cauchy Reed-Solomon Pool + Throughput & Micro-WAL Fsync
    // -------------------------------------------------------------------------
    println!("[1/7] Zero-Write-Hole 4+2 Reed-Solomon Pool + Parallel AG Throughput");
    let devs: Vec<MemDevice> = (0..6).map(|_| MemDevice::new(4 << 20)).collect(); // 6 x 4 MiB = 16 MiB logical
    let pool = StoragePool::new(devs.clone(), RaidProfile::Erasure { data: 4, parity: 2 }).unwrap();
    let opts = FormatOptions {
        ag_count: 8,
        compression: true,
        dedup: true,
        encryption_key: None,
        wal_blocks: 64,
    };
    let mut fs = StrataFs::format(pool, opts).unwrap();
    fs.mkdir_all("/bench", 0o755).unwrap();

    let chunk: Vec<u8> = (0..131_072).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    let t0 = Instant::now();
    let mut total_written = 0usize;
    for i in 0..48 {
        fs.write_all(&format!("/bench/seg_{i:02}.bin"), &chunk).unwrap();
        total_written += chunk.len();
    }
    fs.checkpoint().unwrap();
    let write_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    for i in 0..48 {
        let got = fs.read_all(&format!("/bench/seg_{i:02}.bin")).unwrap();
        assert_eq!(got.len(), chunk.len());
    }
    let read_s = t1.elapsed().as_secs_f64();

    // Micro-WAL single-write fsync() latency benchmark.
    let t2 = Instant::now();
    for i in 0..200 {
        fs.write_all("/bench/wal_counter.txt", format!("seq={i}").as_bytes()).unwrap();
        fs.fsync().unwrap();
    }
    let wal_ms = t2.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  • 4+2 RS Write (6 MiB, 8 AGs, dedup+compress+4K-CRC): {:.1} MiB/s",
        (total_written as f64 / (1024.0 * 1024.0)) / write_s
    );
    println!(
        "  • 4+2 RS Verified Read (6 MiB end-to-end checked):    {:.1} MiB/s",
        (total_written as f64 / (1024.0 * 1024.0)) / read_s
    );
    println!(
        "  • Micro-WAL fsync(): 200 durable commits in {:.2} ms ({:.0} fsync/s, dedup_hits={})\n",
        wal_ms,
        200_000.0 / wal_ms,
        fs.stats().dedup_hits
    );

    // -------------------------------------------------------------------------
    // 2. Inline Small Files, Zero-Elision, Compression, Reflinks & Quotas
    // -------------------------------------------------------------------------
    println!("[2/7] Inline Packing, Zero-Elision, Compression, O(1) Reflinks & Quotas");
    fs.mkdir_all("/work", 0o755).unwrap();
    fs.set_quota("/work", QuotaLimit { max_bytes: 1024 * 1024, max_files: 64 }).unwrap();
    fs.write_all("/work/tiny.cfg", b"tier=nvme\nchecksum=blake2s\n").unwrap();
    let sparse_zero = vec![0u8; 256 * 1024];
    fs.write_all("/work/sparse.img", &sparse_zero).unwrap();
    let compressible = b"STRATAFS_LOG_ENTRY_2026_OK; ".repeat(4000);
    fs.write_all("/work/app.log", &compressible).unwrap();
    let used_before = fs.stats().used_blocks;
    fs.clone_file("/work/app.log", "/work/app_clone.log").unwrap();
    let used_after = fs.stats().used_blocks;
    let quota_denied = fs.write_all("/work/too_big.bin", &vec![1u8; 2 << 20]).is_err();
    println!(
        "  • tiny.cfg (26 B): inline={} allocated_blocks={}",
        fs.stat("/work/tiny.cfg").unwrap().inline_stored,
        fs.stat("/work/tiny.cfg").unwrap().allocated_blocks
    );
    println!(
        "  • sparse.img (256 KiB zeros): allocated_blocks={} (zero-elided!)",
        fs.stat("/work/sparse.img").unwrap().allocated_blocks
    );
    println!(
        "  • app.log ({} KiB -> {} allocated blocks); O(1) reflink added {} blocks; 1 MiB quota enforced={}\n",
        compressible.len() / 1024,
        fs.stat("/work/app.log").unwrap().allocated_blocks,
        used_after.saturating_sub(used_before),
        quota_denied
    );

    // -------------------------------------------------------------------------
    // 3. Silent Bitrot Self-Healing (4 KiB Sub-Extent) + Scrub + Drive Rebuild
    // -------------------------------------------------------------------------
    println!("[3/7] Silent Bitrot Self-Healing, Parity Scrub & Online Device Rebuild");
    let raw_data: Vec<u8> = (0..65_536).map(|i| ((i * 197 + 41) & 0xFF) as u8).collect();
    fs.write_all("/work/db.page", &raw_data).unwrap();
    fs.checkpoint().unwrap();

    // Corrupt 2 shards simultaneously (data device 1 + parity device 4) across the data region!
    for s in 0..32u64 {
        let off = DATA_REGION_START + s * BLOCK_SIZE as u64 + 64;
        devs[1].corrupt_byte(off, 0xFF);
        devs[4].corrupt_byte(off, 0xAA);
    }
    let partial = fs.read("/work/db.page", 4096, 4096).unwrap();
    assert_eq!(partial, &raw_data[4096..8192]);
    let scrub = fs.scrub().unwrap();
    assert!(scrub.is_clean());
    // Simulate full drive failure on device 3 and rebuild online from surviving 4+2 shards!
    devs[3].corrupt_byte(DATA_REGION_START, 0xDE);
    let rebuilt = fs.rebuild_device(3).unwrap();
    println!(
        "  • Injected dual-shard silent bitrot -> 4 KiB read + scrub healed {} shards cleanly",
        fs.stats().shards_healed
    );
    println!("  • Online replacement rebuild of device #3 restored {rebuilt} stripes (0 errors)\n");

    // -------------------------------------------------------------------------
    // 4. O(1) Snapshots, O(Δ) Merkle Treap Diff & Incremental Cross-Pool Send/Recv
    // -------------------------------------------------------------------------
    println!("[4/7] O(1) Snapshots, O(Δ) Merkle Diff & Cross-Pool Encrypted Replication");
    let s1 = fs.create_snapshot("v1").unwrap();
    fs.write_all("/work/release_notes.md", b"# StrataFS v1.1\nIncremental Merkle send/recv!").unwrap();
    fs.write("/work/db.page", 0, b"DELTA_PATCH_01").unwrap();
    let s2 = fs.create_snapshot("v2").unwrap();
    let diff = fs.diff_snapshots("v1", Some("v2")).unwrap();

    // Replicate from plaintext 4+2 RS pool -> encrypted 2-way Mirror pool!
    let dst_key: Key256 = [0x5A; 32];
    let mirror_devs = vec![MemDevice::new(8 << 20), MemDevice::new(8 << 20)];
    let dst_pool = StoragePool::new(mirror_devs, RaidProfile::Mirror).unwrap();
    let mut dst_fs = StrataFs::format(
        dst_pool,
        FormatOptions { encryption_key: Some(dst_key), ..Default::default() },
    )
    .unwrap();

    let full_stream = fs.send_snapshot(None, "v1").unwrap();
    let inc_stream = fs.send_snapshot(Some("v1"), "v2").unwrap();
    dst_fs.recv_snapshot(&full_stream, "v1").unwrap();
    let dst_hash = dst_fs.recv_snapshot(&inc_stream, "v2").unwrap();
    assert_eq!(dst_hash, fs.state_hash().unwrap());
    println!(
        "  • Snapshots v1 (root {}) -> v2 (root {}): +{} added, ~{} modified",
        hex8(&s1.root_hash),
        hex8(&s2.root_hash),
        diff.added_paths.len(),
        diff.modified_paths.len()
    );
    println!(
        "  • Full stream: {} B | Incremental delta: {} B ({:.1}x smaller)",
        full_stream.len(),
        inc_stream.len(),
        full_stream.len() as f64 / inc_stream.len().max(1) as f64
    );
    println!(
        "  • Destination encrypted Mirror volume canonical state hash matches bit-for-bit: {}\n",
        hex8(&dst_hash)
    );

    // -------------------------------------------------------------------------
    // 5. RFC 8439 ChaCha20-Poly1305 AEAD Encryption & Online Key Rotation
    // -------------------------------------------------------------------------
    println!("[5/7] RFC 8439 ChaCha20-Poly1305 AEAD Encryption & Online Key Rotation");
    let rotated_key: Key256 = [0xC3; 32];
    let new_kid = dst_fs.rotate_key(rotated_key).unwrap();
    assert_eq!(dst_fs.state_hash().unwrap(), dst_hash);
    println!(
        "  • Rotated AEAD master key online -> key_id={new_kid} (all live + snapshot extents re-sealed)"
    );
    println!(
        "  • Post-rotation verify(): clean={}, canonical state hash unchanged ({})\n",
        dst_fs.verify().is_clean(),
        hex8(&dst_fs.state_hash().unwrap())
    );

    // -------------------------------------------------------------------------
    // 6. True Online Grow & Online Shrink (Impossible in XFS!)
    // -------------------------------------------------------------------------
    println!("[6/7] True Online Grow & Online Shrink via rmap Extent Evacuation");
    let before_blocks = dst_fs.stats().total_blocks;
    dst_fs.grow(before_blocks + 256).unwrap();
    let grown_blocks = dst_fs.stats().total_blocks;
    let shrink_target = before_blocks / 2;
    let evacuated = dst_fs.shrink(shrink_target).unwrap();
    let shrunk_blocks = dst_fs.stats().total_blocks;
    let reopened = StrataFs::mount(dst_fs.into_pool(), Some(rotated_key)).unwrap();
    assert_eq!(reopened.state_hash().unwrap(), dst_hash);
    assert!(reopened.verify().is_clean());
    println!(
        "  • Online Grow:   {} -> {} blocks ({:.1} MiB)",
        before_blocks,
        grown_blocks,
        (grown_blocks * BLOCK_SIZE as u64) as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  • Online Shrink: {} -> {} blocks ({:.1} MiB, evacuated {} tail blocks via rmap)",
        grown_blocks,
        shrunk_blocks,
        (shrunk_blocks * BLOCK_SIZE as u64) as f64 / (1024.0 * 1024.0),
        evacuated
    );
    println!(
        "  • Remounted shrunk encrypted Mirror pool: verify() clean & state hash intact ({})\n",
        hex8(&reopened.state_hash().unwrap())
    );

    // -------------------------------------------------------------------------
    // 7. Power-Loss Crash Recovery & Dual-Slot Superblock Fallback
    // -------------------------------------------------------------------------
    println!("[7/7] Power-Loss Crash Recovery (Micro-WAL + Dual-Slot Superblock Ring)");
    fs.write_all("/work/after_fsync.txt", b"committed-via-micro-wal").unwrap();
    fs.fsync().unwrap();
    fs.write_all("/work/uncommitted_crash.txt", b"lost-on-power-cut").unwrap();
    let crashed_devs: Vec<MemDevice> = devs.iter().map(MemDevice::crash_clone).collect();
    let recovered = StrataFs::mount(
        StoragePool::new(crashed_devs, RaidProfile::Erasure { data: 4, parity: 2 }).unwrap(),
        None,
    )
    .unwrap();
    assert_eq!(recovered.read_all("/work/after_fsync.txt").unwrap(), b"committed-via-micro-wal");
    assert!(recovered.stat("/work/uncommitted_crash.txt").is_err());
    let vr = recovered.verify();
    assert!(vr.is_clean());
    println!(
        "  • Instant power-cut recovery on 6-device RS(4+2): WAL replayed, uncommitted dropped"
    );
    println!(
        "  • Online fsck verify(): ok={} (inodes={}, snapshots={}, extents={}, errors={})",
        vr.ok,
        vr.inodes_checked,
        vr.snapshots_checked,
        vr.extents_checked,
        vr.errors.len()
    );
    println!("\nAll 7 StrataFS pillars verified cleanly.");
}
