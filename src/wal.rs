//! XFS-CIL-inspired Micro-WAL for single-write synchronous `fsync()` durability.
//!
//! Pure copy-on-write filesystems pay heavy wandering-tree amplification on small
//! synchronous writes (`fsync`). StrataFS eliminates that penalty with a dedicated
//! stripe-aligned Micro-WAL ring: small metadata and inline updates commit in one
//! sequential CRC-32C + UUID + TXG + LSN-bound stripe write, then fold cleanly
//! into immutable CoW Merkle checkpoints on `checkpoint()` or ring high-water.

use crate::checksum::crc32c;
use crate::device::{BLOCK_SIZE, BlockDevice};
use crate::extent::PhysicalExtent;
use crate::raid::StoragePool;
use std::io;

const WAL_MAGIC: u32 = 0x5357_414C; // "SWAL"
const WAL_HDR: usize = 48;
/// Usable bytes per 4 KiB WAL block (last 4 bytes carry an independent per-block CRC-32C trailer
/// so multi-block WAL frames transparently self-heal from Mirror / Reed-Solomon parity!).
const WAL_BLOCK_PAYLOAD: usize = BLOCK_SIZE - 4;

/// One logical intent entry recorded in the Micro-WAL for TXG replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalOp {
    CreateFile { parent: u64, name: String, ino: u64, mode: u32, now_ns: u64 },
    CreateDir { parent: u64, name: String, ino: u64, mode: u32, now_ns: u64 },
    CreateSymlink { parent: u64, name: String, ino: u64, target: String, now_ns: u64 },
    HardLink { src_ino: u64, dst_parent: u64, dst_name: String, now_ns: u64 },
    Unlink { parent: u64, name: String, now_ns: u64 },
    Rmdir { parent: u64, name: String, now_ns: u64 },
    Rename { src_parent: u64, src_name: String, dst_parent: u64, dst_name: String, now_ns: u64 },
    WriteInline { ino: u64, offset: u64, data: Vec<u8>, now_ns: u64 },
    WriteExtent { ino: u64, file_off: u64, len: u64, skip: u64, phys: PhysicalExtent, now_ns: u64 },
    Truncate { ino: u64, new_size: u64, now_ns: u64 },
    PunchHole { ino: u64, offset: u64, len: u64, now_ns: u64 },
    SetAttr { ino: u64, mode: Option<u32>, uid: Option<u32>, gid: Option<u32>, mtime_ns: Option<u64> },
    SetXattr { ino: u64, key: String, val: Vec<u8> },
    RemoveXattr { ino: u64, key: String },
    SetQuota { dir_ino: u64, max_bytes: u64, max_files: u64 },
}

impl WalOp {
    pub fn serialize(&self, out: &mut Vec<u8>) {
        let put_str = |s: &str, out: &mut Vec<u8>| {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        let put_opt_u32 = |v: Option<u32>, out: &mut Vec<u8>| match v {
            Some(x) => {
                out.push(1);
                out.extend_from_slice(&x.to_le_bytes());
            }
            None => out.push(0),
        };
        match self {
            Self::CreateFile { parent, name, ino, mode, now_ns } => {
                out.push(1);
                out.extend_from_slice(&parent.to_le_bytes());
                put_str(name, out);
                out.extend_from_slice(&ino.to_le_bytes());
                out.extend_from_slice(&mode.to_le_bytes());
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::CreateDir { parent, name, ino, mode, now_ns } => {
                out.push(2);
                out.extend_from_slice(&parent.to_le_bytes());
                put_str(name, out);
                out.extend_from_slice(&ino.to_le_bytes());
                out.extend_from_slice(&mode.to_le_bytes());
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::CreateSymlink { parent, name, ino, target, now_ns } => {
                out.push(3);
                out.extend_from_slice(&parent.to_le_bytes());
                put_str(name, out);
                out.extend_from_slice(&ino.to_le_bytes());
                put_str(target, out);
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::HardLink { src_ino, dst_parent, dst_name, now_ns } => {
                out.push(4);
                out.extend_from_slice(&src_ino.to_le_bytes());
                out.extend_from_slice(&dst_parent.to_le_bytes());
                put_str(dst_name, out);
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::Unlink { parent, name, now_ns } => {
                out.push(5);
                out.extend_from_slice(&parent.to_le_bytes());
                put_str(name, out);
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::Rmdir { parent, name, now_ns } => {
                out.push(6);
                out.extend_from_slice(&parent.to_le_bytes());
                put_str(name, out);
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::Rename { src_parent, src_name, dst_parent, dst_name, now_ns } => {
                out.push(7);
                out.extend_from_slice(&src_parent.to_le_bytes());
                put_str(src_name, out);
                out.extend_from_slice(&dst_parent.to_le_bytes());
                put_str(dst_name, out);
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::WriteInline { ino, offset, data, now_ns } => {
                out.push(8);
                out.extend_from_slice(&ino.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
                out.extend_from_slice(&(data.len() as u32).to_le_bytes());
                out.extend_from_slice(data);
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::WriteExtent { ino, file_off, len, skip, phys, now_ns } => {
                out.push(9);
                out.extend_from_slice(&ino.to_le_bytes());
                out.extend_from_slice(&file_off.to_le_bytes());
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&skip.to_le_bytes());
                phys.serialize(out);
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::Truncate { ino, new_size, now_ns } => {
                out.push(10);
                out.extend_from_slice(&ino.to_le_bytes());
                out.extend_from_slice(&new_size.to_le_bytes());
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::PunchHole { ino, offset, len, now_ns } => {
                out.push(11);
                out.extend_from_slice(&ino.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&now_ns.to_le_bytes());
            }
            Self::SetAttr { ino, mode, uid, gid, mtime_ns } => {
                out.push(12);
                out.extend_from_slice(&ino.to_le_bytes());
                put_opt_u32(*mode, out);
                put_opt_u32(*uid, out);
                put_opt_u32(*gid, out);
                match mtime_ns {
                    Some(t) => {
                        out.push(1);
                        out.extend_from_slice(&t.to_le_bytes());
                    }
                    None => out.push(0),
                }
            }
            Self::SetXattr { ino, key, val } => {
                out.push(13);
                out.extend_from_slice(&ino.to_le_bytes());
                put_str(key, out);
                out.extend_from_slice(&(val.len() as u32).to_le_bytes());
                out.extend_from_slice(val);
            }
            Self::RemoveXattr { ino, key } => {
                out.push(14);
                out.extend_from_slice(&ino.to_le_bytes());
                put_str(key, out);
            }
            Self::SetQuota { dir_ino, max_bytes, max_files } => {
                out.push(15);
                out.extend_from_slice(&dir_ino.to_le_bytes());
                out.extend_from_slice(&max_bytes.to_le_bytes());
                out.extend_from_slice(&max_files.to_le_bytes());
            }
        }
    }

    pub fn deserialize(src: &[u8], pos: &mut usize) -> io::Result<Self> {
        let take = |n: usize, pos: &mut usize| -> io::Result<&[u8]> {
            let end = pos.checked_add(n).ok_or(io::ErrorKind::InvalidData)?;
            if end > src.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated WAL op"));
            }
            let s = &src[*pos..end];
            *pos = end;
            Ok(s)
        };
        let get_u32 = |pos: &mut usize| -> io::Result<u32> {
            Ok(u32::from_le_bytes(take(4, pos)?.try_into().unwrap()))
        };
        let get_u64 = |pos: &mut usize| -> io::Result<u64> {
            Ok(u64::from_le_bytes(take(8, pos)?.try_into().unwrap()))
        };
        let get_str = |pos: &mut usize| -> io::Result<String> {
            let n = get_u32(pos)? as usize;
            let bytes = take(n, pos)?;
            String::from_utf8(bytes.to_vec())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf8 in WAL"))
        };
        let get_opt_u32 = |pos: &mut usize| -> io::Result<Option<u32>> {
            match take(1, pos)?[0] {
                0 => Ok(None),
                1 => Ok(Some(get_u32(pos)?)),
                _ => Err(io::Error::new(io::ErrorKind::InvalidData, "bad opt tag")),
            }
        };
        let tag = take(1, pos)?[0];
        match tag {
            1 => Ok(Self::CreateFile {
                parent: get_u64(pos)?,
                name: get_str(pos)?,
                ino: get_u64(pos)?,
                mode: get_u32(pos)?,
                now_ns: get_u64(pos)?,
            }),
            2 => Ok(Self::CreateDir {
                parent: get_u64(pos)?,
                name: get_str(pos)?,
                ino: get_u64(pos)?,
                mode: get_u32(pos)?,
                now_ns: get_u64(pos)?,
            }),
            3 => Ok(Self::CreateSymlink {
                parent: get_u64(pos)?,
                name: get_str(pos)?,
                ino: get_u64(pos)?,
                target: get_str(pos)?,
                now_ns: get_u64(pos)?,
            }),
            4 => Ok(Self::HardLink {
                src_ino: get_u64(pos)?,
                dst_parent: get_u64(pos)?,
                dst_name: get_str(pos)?,
                now_ns: get_u64(pos)?,
            }),
            5 => Ok(Self::Unlink { parent: get_u64(pos)?, name: get_str(pos)?, now_ns: get_u64(pos)? }),
            6 => Ok(Self::Rmdir { parent: get_u64(pos)?, name: get_str(pos)?, now_ns: get_u64(pos)? }),
            7 => Ok(Self::Rename {
                src_parent: get_u64(pos)?,
                src_name: get_str(pos)?,
                dst_parent: get_u64(pos)?,
                dst_name: get_str(pos)?,
                now_ns: get_u64(pos)?,
            }),
            8 => {
                let ino = get_u64(pos)?;
                let offset = get_u64(pos)?;
                let n = get_u32(pos)? as usize;
                let data = take(n, pos)?.to_vec();
                let now_ns = get_u64(pos)?;
                Ok(Self::WriteInline { ino, offset, data, now_ns })
            }
            9 => Ok(Self::WriteExtent {
                ino: get_u64(pos)?,
                file_off: get_u64(pos)?,
                len: get_u64(pos)?,
                skip: get_u64(pos)?,
                phys: PhysicalExtent::deserialize(src, pos)?,
                now_ns: get_u64(pos)?,
            }),
            10 => Ok(Self::Truncate { ino: get_u64(pos)?, new_size: get_u64(pos)?, now_ns: get_u64(pos)? }),
            11 => Ok(Self::PunchHole {
                ino: get_u64(pos)?,
                offset: get_u64(pos)?,
                len: get_u64(pos)?,
                now_ns: get_u64(pos)?,
            }),
            12 => {
                let ino = get_u64(pos)?;
                let mode = get_opt_u32(pos)?;
                let uid = get_opt_u32(pos)?;
                let gid = get_opt_u32(pos)?;
                let mtime_ns = match take(1, pos)?[0] {
                    0 => None,
                    1 => Some(get_u64(pos)?),
                    _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad mtime tag")),
                };
                Ok(Self::SetAttr { ino, mode, uid, gid, mtime_ns })
            }
            13 => {
                let ino = get_u64(pos)?;
                let key = get_str(pos)?;
                let n = get_u32(pos)? as usize;
                let val = take(n, pos)?.to_vec();
                Ok(Self::SetXattr { ino, key, val })
            }
            14 => Ok(Self::RemoveXattr { ino: get_u64(pos)?, key: get_str(pos)? }),
            15 => Ok(Self::SetQuota {
                dir_ino: get_u64(pos)?,
                max_bytes: get_u64(pos)?,
                max_files: get_u64(pos)?,
            }),
            _ => Err(io::Error::new(io::ErrorKind::InvalidData, "unknown WAL op tag")),
        }
    }
}

/// Manages sequential, stripe-aligned Micro-WAL frames for the current active TXG.
#[derive(Clone, Debug)]
pub struct MicroWal {
    pub start_lba: u64,
    pub total_blocks: u32,
    pub stripe_align: u64,
    pub fs_uuid: u128,
    pub txg: u64,
    pub next_lba: u64,
    pub next_lsn: u64,
}

impl MicroWal {
    pub fn new(start_lba: u64, total_blocks: u32, stripe_align: u64, fs_uuid: u128, txg: u64) -> Self {
        Self {
            start_lba,
            total_blocks,
            stripe_align: stripe_align.max(1),
            fs_uuid,
            txg,
            next_lba: start_lba,
            next_lsn: 1,
        }
    }

    pub fn used_blocks(&self) -> u64 {
        self.next_lba.saturating_sub(self.start_lba)
    }

    pub fn reset_for_txg(&mut self, next_txg: u64) {
        self.txg = next_txg;
        self.next_lba = self.start_lba;
        self.next_lsn = 1;
    }

    /// Appends a batch of `ops` atomically into the Micro-WAL ring in one stripe write + flush.
    /// Returns `Ok(true)` if written, or `Ok(false)` if the WAL needs a CoW checkpoint first.
    pub fn append_batch<D: BlockDevice>(
        &mut self,
        pool: &StoragePool<D>,
        ops: &[WalOp],
    ) -> io::Result<bool> {
        if ops.is_empty() {
            return Ok(true);
        }
        let wal_end = self.start_lba + self.total_blocks as u64;
        let rem_blocks = wal_end.saturating_sub(self.next_lba);
        if rem_blocks < self.stripe_align {
            return Ok(false);
        }
        let max_body_bytes = (rem_blocks as usize) * WAL_BLOCK_PAYLOAD - WAL_HDR;
        let mut body = Vec::with_capacity((ops.len() * 64).min(max_body_bytes).max(64));
        body.extend_from_slice(&(ops.len() as u32).to_le_bytes());
        for op in ops {
            op.serialize(&mut body);
            if body.len() > max_body_bytes {
                return Ok(false);
            }
        }
        let total_payload = WAL_HDR + body.len();
        let blocks =
            (total_payload.div_ceil(WAL_BLOCK_PAYLOAD) as u64).next_multiple_of(self.stripe_align);
        if self.next_lba + blocks > wal_end {
            return Ok(false);
        }

        let mut hdr = [0u8; WAL_HDR];
        hdr[0..4].copy_from_slice(&WAL_MAGIC.to_le_bytes());
        hdr[4..8].copy_from_slice(&(blocks as u32).to_le_bytes());
        hdr[8..24].copy_from_slice(&self.fs_uuid.to_le_bytes());
        hdr[24..32].copy_from_slice(&self.txg.to_le_bytes());
        hdr[32..40].copy_from_slice(&self.next_lsn.to_le_bytes());
        hdr[40..44].copy_from_slice(&(body.len() as u32).to_le_bytes());
        let mut bound_crc = crc32c(&hdr[..44]);
        bound_crc = crate::checksum::crc32c_append(bound_crc, &body);
        hdr[44..48].copy_from_slice(&bound_crc.to_le_bytes());

        // Pack header + body across 4092-byte block payloads with per-block CRC-32C trailers.
        let mut frame = vec![0u8; blocks as usize * BLOCK_SIZE];
        let mut body_pos = 0usize;
        for b in 0..blocks as usize {
            let blk = &mut frame[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
            let mut dst_pos = 0usize;
            if b == 0 {
                blk[..WAL_HDR].copy_from_slice(&hdr);
                dst_pos = WAL_HDR;
            }
            if body_pos < body.len() {
                let take = (body.len() - body_pos).min(WAL_BLOCK_PAYLOAD - dst_pos);
                blk[dst_pos..dst_pos + take].copy_from_slice(&body[body_pos..body_pos + take]);
                body_pos += take;
            }
            let blk_crc = crc32c(&blk[..WAL_BLOCK_PAYLOAD]);
            blk[WAL_BLOCK_PAYLOAD..BLOCK_SIZE].copy_from_slice(&blk_crc.to_le_bytes());
        }

        pool.write_blocks(self.next_lba, &frame)?;
        pool.flush()?;
        self.next_lba += blocks;
        self.next_lsn += 1;
        Ok(true)
    }

    /// Scans the Micro-WAL from `start_lba`, returning all intact, strictly sequential
    /// batches matching `(fs_uuid, expected_txg)` and advancing `next_lba`/`next_lsn`.
    pub fn scan<D: BlockDevice>(&mut self, pool: &StoragePool<D>) -> io::Result<Vec<WalOp>> {
        let mut ops = Vec::new();
        let wal_end = self.start_lba + self.total_blocks as u64;
        let mut lba = self.start_lba;
        let mut lsn = 1u64;

        let verify_wal_blk = |blk: &[u8; BLOCK_SIZE]| -> bool {
            let stored = u32::from_le_bytes(blk[WAL_BLOCK_PAYLOAD..BLOCK_SIZE].try_into().unwrap());
            crc32c(&blk[..WAL_BLOCK_PAYLOAD]) == stored
        };

        while lba < wal_end {
            // Read the first 4 KiB block of the candidate WAL frame with per-block CRC + identity checks.
            let Ok(first) = pool.read_block_verified(lba, false, |blk| {
                verify_wal_blk(blk)
                    && u32::from_le_bytes(blk[0..4].try_into().unwrap()) == WAL_MAGIC
                    && u128::from_le_bytes(blk[8..24].try_into().unwrap()) == self.fs_uuid
                    && u64::from_le_bytes(blk[24..32].try_into().unwrap()) == self.txg
                    && u64::from_le_bytes(blk[32..40].try_into().unwrap()) == lsn
            }) else {
                break;
            };
            let blocks = u32::from_le_bytes(first[4..8].try_into().unwrap()) as u64;
            let body_len = u32::from_le_bytes(first[40..44].try_into().unwrap()) as usize;
            let stored_crc = u32::from_le_bytes(first[44..48].try_into().unwrap());
            if blocks == 0
                || blocks % self.stripe_align != 0
                || lba + blocks > wal_end
                || WAL_HDR + body_len > blocks as usize * WAL_BLOCK_PAYLOAD
            {
                break;
            }
            // Extract body across all blocks, verifying every 4 KiB block's CRC trailer (enabling RS/Mirror heal!).
            let mut body = Vec::with_capacity(body_len);
            let first_take = body_len.min(WAL_BLOCK_PAYLOAD - WAL_HDR);
            body.extend_from_slice(&first[WAL_HDR..WAL_HDR + first_take]);
            let mut ok_read = true;
            for b in 1..blocks {
                if body.len() >= body_len {
                    break;
                }
                match pool.read_block_verified(lba + b, false, verify_wal_blk) {
                    Ok(blk) => {
                        let take = (body_len - body.len()).min(WAL_BLOCK_PAYLOAD);
                        body.extend_from_slice(&blk[..take]);
                    }
                    Err(_) => {
                        ok_read = false;
                        break;
                    }
                }
            }
            if !ok_read || body.len() != body_len {
                break;
            }
            let calc = crate::checksum::crc32c_append(crc32c(&first[..44]), &body);
            if calc != stored_crc {
                break;
            }
            let mut pos = 0usize;
            if body.len() < 4 {
                break;
            }
            let count = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
            pos += 4;
            let mut batch_ops = Vec::with_capacity(count.min(body.len()));
            let mut parse_ok = true;
            for _ in 0..count {
                match WalOp::deserialize(&body, &mut pos) {
                    Ok(op) => batch_ops.push(op),
                    Err(_) => {
                        parse_ok = false;
                        break;
                    }
                }
            }
            if !parse_ok || pos != body.len() {
                break;
            }
            ops.extend(batch_ops);
            lba += blocks;
            lsn += 1;
        }
        self.next_lba = lba;
        self.next_lsn = lsn;
        Ok(ops)
    }
}
