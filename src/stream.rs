//! Incremental Merkle-diff replication stream (`send` / `recv`).
//!
//! Because StrataFS stores its entire namespace and extent map inside a CoW
//! [`crate::merkle::MerkleMap`], computing the delta between `base_snap` and
//! `target_snap` prunes identical subtrees in O(1) and emits a self-verifying
//! BLAKE2s-256 authenticated binary stream touching *only* changed inodes and
//! extents. Receiving on any destination StrataFS volume (even with a different
//! RAID layout, AG geometry, or encryption key) verifies bit-for-bit equality of
//! the destination's canonical logical state hash!

use crate::checksum::{Hash256, blake2s};
use crate::inode::{InodeKind, QuotaLimit};
use std::collections::BTreeMap;
use std::io;

const STREAM_MAGIC: [u8; 8] = *b"STRSND01";

/// One replication instruction inside a [`SendStream`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SendOp {
    /// Creates or replaces an inode's POSIX metadata, directory map, symlink, xattrs, and quota.
    PutInodeMeta {
        ino: u64,
        kind: InodeKind,
        mode: u32,
        uid: u32,
        gid: u32,
        nlink: u32,
        size: u64,
        generation: u64,
        ctime_ns: u64,
        mtime_ns: u64,
        btime_ns: u64,
        entries: BTreeMap<String, u64>,
        symlink_target: Option<String>,
        xattrs: BTreeMap<String, Vec<u8>>,
        project_quota: Option<QuotaLimit>,
    },
    /// Writes logical bytes `[offset .. offset + data.len())` into file `ino`.
    WriteData { ino: u64, offset: u64, data: Vec<u8> },
    /// Clears logical range `[offset .. offset + len)` (sparse hole) in file `ino`.
    PunchHole { ino: u64, offset: u64, len: u64 },
    /// Truncates file `ino` to `new_size`.
    Truncate { ino: u64, new_size: u64 },
    /// Deletes inode `ino` completely.
    RemoveInode { ino: u64 },
}

/// Self-authenticating incremental replication bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SendStream {
    pub is_incremental: bool,
    pub base_state_hash: Hash256,
    pub target_state_hash: Hash256,
    pub ops: Vec<SendOp>,
}

impl SendStream {
    /// Encodes this stream into a self-verifying binary blob with trailing BLAKE2s-256 digest.
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&STREAM_MAGIC);
        buf.push(u8::from(self.is_incremental));
        buf.extend_from_slice(&self.base_state_hash);
        buf.extend_from_slice(&self.target_state_hash);
        buf.extend_from_slice(&(self.ops.len() as u32).to_le_bytes());
        for op in &self.ops {
            encode_op(op, &mut buf);
        }
        let digest = blake2s(&buf);
        buf.extend_from_slice(&digest);
        buf
    }

    /// Decodes and authenticates a binary replication stream produced by [`SendStream::encode`].
    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() < 8 + 1 + 32 + 32 + 4 + 32 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated send stream"));
        }
        let body_len = bytes.len() - 32;
        let stored_hash: Hash256 = bytes[body_len..].try_into().unwrap();
        if blake2s(&bytes[..body_len]) != stored_hash {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "send stream BLAKE2s-256 integrity check failed",
            ));
        }
        let body = &bytes[..body_len];
        if body[0..8] != STREAM_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad send stream magic"));
        }
        let is_incremental = body[8] != 0;
        let base_state_hash: Hash256 = body[9..41].try_into().unwrap();
        let target_state_hash: Hash256 = body[41..73].try_into().unwrap();
        let count = u32::from_le_bytes(body[73..77].try_into().unwrap()) as usize;
        let mut pos = 77usize;
        let mut ops = Vec::with_capacity(count.min(body.len().saturating_sub(pos)));
        for _ in 0..count {
            ops.push(decode_op(body, &mut pos)?);
        }
        if pos != body.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "trailing bytes in send stream"));
        }
        Ok(Self { is_incremental, base_state_hash, target_state_hash, ops })
    }
}

fn encode_op(op: &SendOp, out: &mut Vec<u8>) {
    let put_str = |s: &str, out: &mut Vec<u8>| {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    match op {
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
            out.push(1);
            out.extend_from_slice(&ino.to_le_bytes());
            out.push(kind.tag());
            out.extend_from_slice(&mode.to_le_bytes());
            out.extend_from_slice(&uid.to_le_bytes());
            out.extend_from_slice(&gid.to_le_bytes());
            out.extend_from_slice(&nlink.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&generation.to_le_bytes());
            out.extend_from_slice(&ctime_ns.to_le_bytes());
            out.extend_from_slice(&mtime_ns.to_le_bytes());
            out.extend_from_slice(&btime_ns.to_le_bytes());
            out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for (name, &child) in entries {
                put_str(name, out);
                out.extend_from_slice(&child.to_le_bytes());
            }
            match symlink_target {
                None => out.push(0),
                Some(t) => {
                    out.push(1);
                    put_str(t, out);
                }
            }
            out.extend_from_slice(&(xattrs.len() as u32).to_le_bytes());
            for (k, v) in xattrs {
                put_str(k, out);
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                out.extend_from_slice(v);
            }
            match project_quota {
                None => out.push(0),
                Some(q) => {
                    out.push(1);
                    out.extend_from_slice(&q.max_bytes.to_le_bytes());
                    out.extend_from_slice(&q.max_files.to_le_bytes());
                }
            }
        }
        SendOp::WriteData { ino, offset, data } => {
            out.push(2);
            out.extend_from_slice(&ino.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        SendOp::PunchHole { ino, offset, len } => {
            out.push(3);
            out.extend_from_slice(&ino.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
        }
        SendOp::Truncate { ino, new_size } => {
            out.push(4);
            out.extend_from_slice(&ino.to_le_bytes());
            out.extend_from_slice(&new_size.to_le_bytes());
        }
        SendOp::RemoveInode { ino } => {
            out.push(5);
            out.extend_from_slice(&ino.to_le_bytes());
        }
    }
}

fn decode_op(src: &[u8], pos: &mut usize) -> io::Result<SendOp> {
    let take = |n: usize, pos: &mut usize| -> io::Result<&[u8]> {
        let end = pos.checked_add(n).ok_or(io::ErrorKind::InvalidData)?;
        if end > src.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated send op"));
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
        String::from_utf8(take(n, pos)?.to_vec())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf8 in send op"))
    };
    match take(1, pos)?[0] {
        1 => {
            let ino = get_u64(pos)?;
            let kind = InodeKind::from_tag(take(1, pos)?[0])?;
            let mode = get_u32(pos)?;
            let uid = get_u32(pos)?;
            let gid = get_u32(pos)?;
            let nlink = get_u32(pos)?;
            let size = get_u64(pos)?;
            let generation = get_u64(pos)?;
            let ctime_ns = get_u64(pos)?;
            let mtime_ns = get_u64(pos)?;
            let btime_ns = get_u64(pos)?;
            let ne = get_u32(pos)? as usize;
            let mut entries = BTreeMap::new();
            for _ in 0..ne {
                let k = get_str(pos)?;
                let v = get_u64(pos)?;
                entries.insert(k, v);
            }
            let symlink_target = match take(1, pos)?[0] {
                0 => None,
                1 => Some(get_str(pos)?),
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad symlink flag")),
            };
            let nx = get_u32(pos)? as usize;
            let mut xattrs = BTreeMap::new();
            for _ in 0..nx {
                let k = get_str(pos)?;
                let vlen = get_u32(pos)? as usize;
                let v = take(vlen, pos)?.to_vec();
                xattrs.insert(k, v);
            }
            let project_quota = match take(1, pos)?[0] {
                0 => None,
                1 => Some(QuotaLimit { max_bytes: get_u64(pos)?, max_files: get_u64(pos)? }),
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad quota flag")),
            };
            Ok(SendOp::PutInodeMeta {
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
            })
        }
        2 => {
            let ino = get_u64(pos)?;
            let offset = get_u64(pos)?;
            let n = get_u32(pos)? as usize;
            let data = take(n, pos)?.to_vec();
            Ok(SendOp::WriteData { ino, offset, data })
        }
        3 => Ok(SendOp::PunchHole { ino: get_u64(pos)?, offset: get_u64(pos)?, len: get_u64(pos)? }),
        4 => Ok(SendOp::Truncate { ino: get_u64(pos)?, new_size: get_u64(pos)? }),
        5 => Ok(SendOp::RemoveInode { ino: get_u64(pos)? }),
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "unknown send op tag")),
    }
}
