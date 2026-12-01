//! Command-line administration and file utility for StrataFS images and multi-device pools.

use std::env;
use std::fs;
use std::io;
use std::path::Path;
use std::process;
use stratafs::{
    BLOCK_SIZE, BlockDevice, FileDevice, FormatOptions, Key256, RaidProfile, StoragePool, StrataFs,
    Superblock,
};

fn usage() -> ! {
    eprintln!(
        "\
StrataFS — Next-Generation Successor to XFS

USAGE:
  stratafs format <dev[,dev...]> [--size-mib N] [--raid single|mirror|rs:K+M]
                                 [--ags N] [--no-compress] [--dedup] [--key HEX64]
  stratafs info <dev[,dev...]> [--key HEX64]
  stratafs ls <dev[,dev...]> [path] [--key HEX64]
  stratafs stat <dev[,dev...]> <path> [--key HEX64]
  stratafs mkdir <dev[,dev...]> <path> [--key HEX64]
  stratafs put <dev[,dev...]> <host_file> <fs_path> [--key HEX64]
  stratafs get <dev[,dev...]> <fs_path> <host_file> [--key HEX64]
  stratafs rm <dev[,dev...]> <path> [--key HEX64]
  stratafs mv <dev[,dev...]> <src> <dst> [--key HEX64]
  stratafs cp-reflink <dev[,dev...]> <src> <dst> [--key HEX64]
  stratafs snap <dev[,dev...]> <name> [--key HEX64]
  stratafs snaps <dev[,dev...]> [--key HEX64]
  stratafs diff <dev[,dev...]> <from_snap> [to_snap] [--key HEX64]
  stratafs rollback <dev[,dev...]> <snap> [--key HEX64]
  stratafs send <dev[,dev...]> <target_snap> <out_file> [--base <snap>] [--key HEX64]
  stratafs recv <dev[,dev...]> <in_file> <snap_name> [--key HEX64]
  stratafs scrub <dev[,dev...]> [--key HEX64]
  stratafs verify <dev[,dev...]> [--key HEX64]
  stratafs defrag <dev[,dev...]> <path> [--key HEX64]
  stratafs grow <dev[,dev...]> <new_logical_mib> [--key HEX64]
  stratafs shrink <dev[,dev...]> <new_logical_mib> [--key HEX64]
  stratafs rotate-key <dev[,dev...]> --new-key HEX64 [--key OLD_HEX64]
"
    );
    process::exit(2);
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn parse_key(hex: &str) -> io::Result<Key256> {
    let clean = hex.trim();
    if clean.len() != 64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "encryption key must be 64 hex chars (32 bytes)",
        ));
    }
    let mut key = [0u8; 32];
    for i in 0..32 {
        key[i] = u8::from_str_radix(&clean[i * 2..i * 2 + 2], 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid hex key"))?;
    }
    Ok(key)
}

fn parse_raid(spec: &str) -> io::Result<RaidProfile> {
    if spec.eq_ignore_ascii_case("single") {
        Ok(RaidProfile::Single)
    } else if spec.eq_ignore_ascii_case("mirror") {
        Ok(RaidProfile::Mirror)
    } else if let Some(rest) = spec.strip_prefix("rs:") {
        let (k_s, m_s) = rest
            .split_once('+')
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "use rs:K+M"))?;
        let data: usize = k_s
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "bad K in rs:K+M"))?;
        let parity: usize = m_s
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "bad M in rs:K+M"))?;
        Ok(RaidProfile::Erasure { data, parity })
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidInput, "unknown raid profile"))
    }
}

fn detect_profile(devs: &[FileDevice]) -> io::Result<RaidProfile> {
    for d in devs {
        for off in Superblock::slot_offsets(d.capacity()) {
            let mut page = [0u8; BLOCK_SIZE];
            if d.read_at(off, &mut page).is_ok()
                && let Some(sb) = Superblock::decode(&page, off)
            {
                return Ok(sb.raid_profile);
            }
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "unable to detect StrataFS superblock on supplied devices",
    ))
}

fn open_pool(dev_list: &str) -> io::Result<StoragePool<FileDevice>> {
    let paths: Vec<&str> = dev_list.split(',').filter(|s| !s.is_empty()).collect();
    if paths.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "no device paths supplied"));
    }
    let mut devs = Vec::with_capacity(paths.len());
    for p in paths {
        devs.push(FileDevice::open(Path::new(p))?);
    }
    let profile = detect_profile(&devs)?;
    StoragePool::new(devs, profile)
}

fn find_flag(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn run() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        usage();
    }
    let cmd = args[1].as_str();
    let dev_spec = args[2].as_str();
    let rest = &args[3..];
    let key = match find_flag(rest, "--key") {
        Some(h) => Some(parse_key(&h)?),
        None => None,
    };

    match cmd {
        "format" => {
            let size_mib: u64 = find_flag(rest, "--size-mib")
                .map(|s| s.parse().unwrap_or(16))
                .unwrap_or(16);
            let paths: Vec<&str> = dev_spec.split(',').filter(|s| !s.is_empty()).collect();
            let profile = match find_flag(rest, "--raid") {
                Some(r) => parse_raid(&r)?,
                None if paths.len() == 1 => RaidProfile::Single,
                None => RaidProfile::Mirror,
            };
            let ag_count: u32 = find_flag(rest, "--ags")
                .map(|s| s.parse().unwrap_or(4))
                .unwrap_or(4);
            let opts = FormatOptions {
                ag_count,
                compression: !has_flag(rest, "--no-compress"),
                dedup: has_flag(rest, "--dedup"),
                encryption_key: key,
                ..Default::default()
            };
            let mut devs = Vec::with_capacity(paths.len());
            for p in paths {
                devs.push(FileDevice::create(Path::new(p), size_mib * 1024 * 1024)?);
            }
            let pool = StoragePool::new(devs, profile)?;
            let fs = StrataFs::format(pool, opts)?;
            let st = fs.stats();
            println!(
                "Formatted StrataFS volume uuid={:032x} raid={:?} ags={} logical={} KiB root={}",
                st.uuid,
                st.raid_profile,
                st.ag_count,
                st.total_blocks * 4,
                &hex_encode(&st.root_hash)[..16],
            );
        }
        "info" => {
            let fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let st = fs.stats();
            let sh = fs.state_hash()?;
            println!("UUID:         {:032x}", st.uuid);
            println!("TXG:          {}", st.txg);
            println!("RAID Profile: {:?} ({} devices)", st.raid_profile, st.device_count);
            println!("Alloc Groups: {}", st.ag_count);
            println!(
                "Capacity:     {} blocks total ({} used, {} free, 4 KiB blocks)",
                st.total_blocks, st.used_blocks, st.free_blocks
            );
            println!("Inodes:       {} | Snapshots: {}", st.inode_count, st.snapshot_count);
            println!(
                "Features:     compression={} dedup={} encrypted={} (key_id={})",
                st.compression, st.dedup, st.encrypted, st.active_key_id
            );
            println!("Merkle Root:  {}", hex_encode(&st.root_hash));
            println!("State Hash:   {}", hex_encode(&sh));
        }
        "ls" => {
            let path = rest.first().filter(|a| !a.starts_with("--")).map(String::as_str).unwrap_or("/");
            let fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            for e in fs.list_dir(path)? {
                println!("{:>6}  {:?}\t{}", e.ino, e.kind, e.name);
            }
        }
        "stat" => {
            let path = rest.first().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing path"))?;
            let fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            println!("{:#?}", fs.lstat(path)?);
        }
        "mkdir" => {
            let path = rest.first().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing path"))?;
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            fs.mkdir_all(path, 0o755)?;
            fs.checkpoint()?;
            println!("Created {path}");
        }
        "put" => {
            if rest.len() < 2 {
                usage();
            }
            let bytes = fs::read(&rest[0])?;
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            if let Some((parent, _)) = rest[1].rsplit_once('/')
                && !parent.is_empty()
            {
                fs.mkdir_all(parent, 0o755)?;
            }
            fs.write_all(&rest[1], &bytes)?;
            fs.checkpoint()?;
            println!("Wrote {} bytes -> {}", bytes.len(), rest[1]);
        }
        "get" => {
            if rest.len() < 2 {
                usage();
            }
            let fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let bytes = fs.read_all(&rest[0])?;
            fs::write(&rest[1], &bytes)?;
            println!("Read {} bytes -> {}", bytes.len(), rest[1]);
        }
        "rm" => {
            let path = rest.first().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing path"))?;
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            if fs.lstat(path)?.kind == stratafs::InodeKind::Dir {
                fs.rmdir(path)?;
            } else {
                fs.unlink(path)?;
            }
            fs.checkpoint()?;
            println!("Removed {path}");
        }
        "mv" => {
            if rest.len() < 2 {
                usage();
            }
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            fs.rename(&rest[0], &rest[1])?;
            fs.checkpoint()?;
            println!("Renamed {} -> {}", rest[0], rest[1]);
        }
        "cp-reflink" => {
            if rest.len() < 2 {
                usage();
            }
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            fs.clone_file(&rest[0], &rest[1])?;
            fs.checkpoint()?;
            println!("Reflinked {} -> {} (O(1) CoW)", rest[0], rest[1]);
        }
        "snap" => {
            let name = rest.first().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing snap name"))?;
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let info = fs.create_snapshot(name)?;
            println!(
                "Snapshot '{}' id={} txg={} root={}",
                info.name,
                info.id,
                info.txg,
                &hex_encode(&info.root_hash)[..16]
            );
        }
        "snaps" => {
            let fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            for s in fs.list_snapshots() {
                println!(
                    "id={:<4} txg={:<6} inodes={:<6} root={}  {}",
                    s.id,
                    s.txg,
                    s.inode_count,
                    &hex_encode(&s.root_hash)[..16],
                    s.name
                );
            }
        }
        "diff" => {
            let from = rest.first().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing base snap"))?;
            let to = rest.get(1).filter(|s| !s.starts_with("--")).map(String::as_str);
            let fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let d = fs.diff_snapshots(from, to)?;
            for p in &d.added_paths {
                println!("+ {p}");
            }
            for p in &d.modified_paths {
                println!("M {p}");
            }
            for p in &d.removed_paths {
                println!("- {p}");
            }
        }
        "rollback" => {
            let name = rest.first().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing snap name"))?;
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            fs.rollback_snapshot(name)?;
            println!("Rolled back volume to snapshot '{name}'");
        }
        "send" => {
            if rest.len() < 2 {
                usage();
            }
            let base = find_flag(rest, "--base");
            let fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let stream = fs.send_snapshot(base.as_deref(), &rest[0])?;
            fs::write(&rest[1], &stream)?;
            println!("Sent {} bytes -> {}", stream.len(), rest[1]);
        }
        "recv" => {
            if rest.len() < 2 {
                usage();
            }
            let stream = fs::read(&rest[0])?;
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let hash = fs.recv_snapshot(&stream, &rest[1])?;
            println!("Received snapshot '{}' verified state_hash={}", rest[1], hex_encode(&hash));
        }
        "scrub" => {
            let fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let rep = fs.scrub()?;
            println!(
                "Scrub complete: extents={} blocks={} shards_healed={} errors={}",
                rep.extents_checked,
                rep.blocks_checked,
                rep.shards_healed,
                rep.errors.len()
            );
            for e in &rep.errors {
                eprintln!("  ERR: {e}");
            }
            if !rep.is_clean() {
                process::exit(1);
            }
        }
        "verify" => {
            let fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let rep = fs.verify();
            println!(
                "Verify: ok={} inodes={} snapshots={} extents={} errors={}",
                rep.ok,
                rep.inodes_checked,
                rep.snapshots_checked,
                rep.extents_checked,
                rep.errors.len()
            );
            for e in &rep.errors {
                eprintln!("  ERR: {e}");
            }
            if !rep.is_clean() {
                process::exit(1);
            }
        }
        "defrag" => {
            let path = rest.first().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing path"))?;
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let exts = fs.defrag_file(path)?;
            fs.checkpoint()?;
            println!("Defragmented {path} -> {exts} extent(s)");
        }
        "grow" => {
            let mib: u64 = rest
                .first()
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing size MiB"))?
                .parse()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid MiB"))?;
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            fs.grow((mib * 1024 * 1024) / BLOCK_SIZE as u64)?;
            println!("Grew volume online -> {} blocks", fs.stats().total_blocks);
        }
        "shrink" => {
            let mib: u64 = rest
                .first()
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing size MiB"))?
                .parse()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid MiB"))?;
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let moved = fs.shrink((mib * 1024 * 1024) / BLOCK_SIZE as u64)?;
            println!(
                "Shrank volume online -> {} blocks (evacuated {} blocks via rmap)",
                fs.stats().total_blocks,
                moved
            );
        }
        "rotate-key" => {
            let new_hex = find_flag(rest, "--new-key")
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing --new-key"))?;
            let new_key = parse_key(&new_hex)?;
            let mut fs = StrataFs::mount(open_pool(dev_spec)?, key)?;
            let kid = fs.rotate_key(new_key)?;
            println!("Rotated AEAD master key online -> key_id={kid}");
        }
        _ => usage(),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("stratafs error: {e}");
        process::exit(1);
    }
}
