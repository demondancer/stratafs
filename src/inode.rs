//! POSIX inode model with inline small-file packing, extent maps, hard links,
//! extended attributes, subtree quotas, and Merkle hashing.

use crate::checksum::{Blake2s, Hash256};
use crate::extent::{FileExtent, INLINE_LIMIT, PhysicalExtent};
use crate::merkle::MerkleHash;
use std::collections::BTreeMap;
use std::io;

/// Root directory inode number (`/`).
pub const ROOT_INO: u64 = 1;

/// Type of a POSIX filesystem object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InodeKind {
    File,
    Dir,
    Symlink,
}

impl InodeKind {
    pub fn tag(self) -> u8 {
        match self {
            Self::File => 1,
            Self::Dir => 2,
            Self::Symlink => 3,
        }
    }

    pub fn from_tag(tag: u8) -> io::Result<Self> {
        match tag {
            1 => Ok(Self::File),
            2 => Ok(Self::Dir),
            3 => Ok(Self::Symlink),
            _ => Err(io::Error::new(io::ErrorKind::InvalidData, "unknown inode kind")),
        }
    }
}

/// XFS-style directory subtree / project quota limits (`0` = unlimited).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuotaLimit {
    pub max_bytes: u64,
    pub max_files: u64,
}

/// Current usage vs configured [`QuotaLimit`] for a directory subtree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuotaUsage {
    pub used_bytes: u64,
    pub used_files: u64,
    pub limit: QuotaLimit,
}

/// Public POSIX metadata snapshot returned by `stat()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stat {
    pub ino: u64,
    pub kind: InodeKind,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub nlink: u32,
    pub size: u64,
    pub allocated_blocks: u64,
    pub generation: u64,
    pub ctime_ns: u64,
    pub mtime_ns: u64,
    pub btime_ns: u64,
    pub inline_stored: bool,
    pub extent_count: usize,
    pub xattr_count: usize,
}

/// One directory entry returned by `list_dir()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirEntry {
    pub name: String,
    pub ino: u64,
    pub kind: InodeKind,
}

/// Exact refcount/rmap delta emitted whenever an inode's extent map mutates.
///
/// Callers MUST apply all `added` retains *before* all `removed` releases so
/// physical extents that are split or retained never transiently hit refcount 0.
#[derive(Clone, Debug, Default)]
pub struct ExtentDelta {
    pub added: Vec<(u64, PhysicalExtent)>,
    pub removed: Vec<(u64, PhysicalExtent)>,
}

/// Full POSIX inode stored as a leaf value in StrataFS's CoW `MerkleMap<u64, Inode>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inode {
    pub ino: u64,
    pub kind: InodeKind,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub nlink: u32,
    pub size: u64,
    pub generation: u64,
    pub ctime_ns: u64,
    pub mtime_ns: u64,
    pub btime_ns: u64,
    /// Inline file data when `kind == File`, `extents.is_empty()`, and `size <= INLINE_LIMIT`.
    pub inline_data: Vec<u8>,
    /// Non-overlapping logical file extents keyed by starting byte `file_off`.
    pub extents: BTreeMap<u64, FileExtent>,
    /// Directory children (`name -> child_ino`), valid when `kind == Dir`.
    pub entries: BTreeMap<String, u64>,
    /// Symlink target path, valid when `kind == Symlink`.
    pub symlink_target: Option<String>,
    /// POSIX extended attributes (`namespace.key -> bytes`).
    pub xattrs: BTreeMap<String, Vec<u8>>,
    /// Optional XFS-style directory subtree quota.
    pub project_quota: Option<QuotaLimit>,
}

impl Inode {
    pub fn new_file(ino: u64, mode: u32, now_ns: u64) -> Self {
        Self {
            ino,
            kind: InodeKind::File,
            mode: mode & 0o7777,
            uid: 0,
            gid: 0,
            nlink: 1,
            size: 0,
            generation: 1,
            ctime_ns: now_ns,
            mtime_ns: now_ns,
            btime_ns: now_ns,
            inline_data: Vec::new(),
            extents: BTreeMap::new(),
            entries: BTreeMap::new(),
            symlink_target: None,
            xattrs: BTreeMap::new(),
            project_quota: None,
        }
    }

    pub fn new_dir(ino: u64, mode: u32, now_ns: u64) -> Self {
        Self {
            ino,
            kind: InodeKind::Dir,
            mode: mode & 0o7777,
            uid: 0,
            gid: 0,
            nlink: 2,
            size: 0,
            generation: 1,
            ctime_ns: now_ns,
            mtime_ns: now_ns,
            btime_ns: now_ns,
            inline_data: Vec::new(),
            extents: BTreeMap::new(),
            entries: BTreeMap::new(),
            symlink_target: None,
            xattrs: BTreeMap::new(),
            project_quota: None,
        }
    }

    pub fn new_symlink(ino: u64, target: String, now_ns: u64) -> Self {
        let len = target.len() as u64;
        Self {
            ino,
            kind: InodeKind::Symlink,
            mode: 0o777,
            uid: 0,
            gid: 0,
            nlink: 1,
            size: len,
            generation: 1,
            ctime_ns: now_ns,
            mtime_ns: now_ns,
            btime_ns: now_ns,
            inline_data: Vec::new(),
            extents: BTreeMap::new(),
            entries: BTreeMap::new(),
            symlink_target: Some(target),
            xattrs: BTreeMap::new(),
            project_quota: None,
        }
    }

    pub fn is_inline(&self) -> bool {
        self.kind == InodeKind::File
            && self.extents.is_empty()
            && self.size <= INLINE_LIMIT as u64
    }

    pub fn stat(&self) -> Stat {
        // Count unique physical blocks referenced by this inode's extents.
        let mut seen = std::collections::BTreeSet::new();
        let mut allocated_blocks = 0u64;
        for ext in self.extents.values() {
            if let Some(p) = &ext.phys
                && seen.insert(p.phys_lba)
            {
                allocated_blocks += p.phys_blocks as u64;
            }
        }
        Stat {
            ino: self.ino,
            kind: self.kind,
            mode: self.mode,
            uid: self.uid,
            gid: self.gid,
            nlink: self.nlink,
            size: self.size,
            allocated_blocks,
            generation: self.generation,
            ctime_ns: self.ctime_ns,
            mtime_ns: self.mtime_ns,
            btime_ns: self.btime_ns,
            inline_stored: self.is_inline() && !self.inline_data.is_empty(),
            extent_count: self.extents.len(),
            xattr_count: self.xattrs.len(),
        }
    }

    /// Collects all `(file_off, PhysicalExtent)` references currently owned by this inode.
    pub fn phys_refs(&self) -> Vec<(u64, PhysicalExtent)> {
        self.extents
            .values()
            .filter_map(|e| e.phys.as_ref().map(|p| (e.file_off, p.clone())))
            .collect()
    }

    /// Replaces logical range `[new_ext.file_off .. new_ext.end())` in `self.extents`,
    /// splitting any partially overlapped extents cleanly and returning the exact
    /// [`ExtentDelta`] for `SpaceManager` refcount/`rmap` bookkeeping.
    pub fn apply_extent(&mut self, new_ext: FileExtent) -> ExtentDelta {
        let mut delta = ExtentDelta::default();
        if new_ext.len == 0 {
            return delta;
        }
        let range_start = new_ext.file_off;
        let range_end = new_ext.end();
        self.clear_extent_range(range_start, range_end, &mut delta);
        if let Some(p) = &new_ext.phys {
            delta.added.push((new_ext.file_off, p.clone()));
            self.extents.insert(new_ext.file_off, new_ext);
        }
        delta
    }

    /// Punches a zero hole over `[offset .. offset + len)`, releasing overwritten slices.
    pub fn punch_hole_extents(&mut self, offset: u64, len: u64) -> ExtentDelta {
        let mut delta = ExtentDelta::default();
        if len == 0 {
            return delta;
        }
        let end = offset.saturating_add(len);
        if self.extents.is_empty() {
            if !self.inline_data.is_empty() {
                let a = (offset as usize).min(self.inline_data.len());
                let b = (end as usize).min(self.inline_data.len());
                if a < b {
                    self.inline_data[a..b].fill(0);
                }
            }
            return delta;
        }
        self.clear_extent_range(offset, end, &mut delta);
        delta
    }

    /// Truncates the inode to `new_size`, releasing any extents or tail slices beyond `new_size`.
    pub fn truncate_to(&mut self, new_size: u64) -> ExtentDelta {
        let mut delta = ExtentDelta::default();
        if new_size < self.size {
            if self.extents.is_empty() {
                if self.inline_data.len() > new_size as usize {
                    self.inline_data.truncate(new_size as usize);
                }
            } else {
                self.clear_extent_range(new_size, u64::MAX, &mut delta);
            }
        } else if new_size > self.size && !self.inline_data.is_empty() && new_size <= INLINE_LIMIT as u64 {
            self.inline_data.resize(new_size as usize, 0);
        }
        self.size = new_size;
        delta
    }

    fn clear_extent_range(&mut self, start: u64, end: u64, delta: &mut ExtentDelta) {
        if start >= end {
            return;
        }
        // Find all keys whose extent overlaps `[start .. end)`.
        // Start scanning from the largest key `<= start` (if any).
        let scan_from = self
            .extents
            .range(..=start)
            .next_back()
            .map(|(&k, _)| k)
            .unwrap_or(start);
        let overlapping: Vec<u64> = self
            .extents
            .range(scan_from..end)
            .filter_map(|(&k, ext)| (ext.end() > start && ext.file_off < end).then_some(k))
            .collect();
        for key in overlapping {
            let old = self.extents.remove(&key).unwrap();
            if let Some(p) = &old.phys {
                delta.removed.push((old.file_off, p.clone()));
            }
            // Preserve non-overlapped left piece.
            if old.file_off < start {
                let left = old.slice(old.file_off, start);
                if let Some(p) = &left.phys {
                    delta.added.push((left.file_off, p.clone()));
                }
                self.extents.insert(left.file_off, left);
            }
            // Preserve non-overlapped right piece.
            if old.end() > end {
                let right = old.slice(end, old.end());
                if let Some(p) = &right.phys {
                    delta.added.push((right.file_off, p.clone()));
                }
                self.extents.insert(right.file_off, right);
            }
        }
    }

    /// Rewrites an extent's physical descriptor in-place (used by online shrink/re-encrypt/defrag).
    pub fn remap_physical(&mut self, file_off: u64, old_lba: u64, new_phys: PhysicalExtent) -> bool {
        if let Some(ext) = self.extents.get_mut(&file_off)
            && ext.phys.as_ref().is_some_and(|p| p.phys_lba == old_lba)
        {
            ext.phys = Some(new_phys);
            return true;
        }
        false
    }

    /// Canonical binary serialization for CoW checkpoints.
    pub fn serialize(&self, out: &mut Vec<u8>) {
        let put_str = |s: &str, out: &mut Vec<u8>| {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        out.extend_from_slice(&self.ino.to_le_bytes());
        out.push(self.kind.tag());
        out.extend_from_slice(&self.mode.to_le_bytes());
        out.extend_from_slice(&self.uid.to_le_bytes());
        out.extend_from_slice(&self.gid.to_le_bytes());
        out.extend_from_slice(&self.nlink.to_le_bytes());
        out.extend_from_slice(&self.size.to_le_bytes());
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.extend_from_slice(&self.ctime_ns.to_le_bytes());
        out.extend_from_slice(&self.mtime_ns.to_le_bytes());
        out.extend_from_slice(&self.btime_ns.to_le_bytes());
        out.extend_from_slice(&(self.inline_data.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.inline_data);
        out.extend_from_slice(&(self.extents.len() as u32).to_le_bytes());
        for ext in self.extents.values() {
            out.extend_from_slice(&ext.file_off.to_le_bytes());
            out.extend_from_slice(&ext.len.to_le_bytes());
            out.extend_from_slice(&ext.skip.to_le_bytes());
            match &ext.phys {
                None => out.push(0),
                Some(p) => {
                    out.push(1);
                    p.serialize(out);
                }
            }
        }
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (name, &child) in &self.entries {
            put_str(name, out);
            out.extend_from_slice(&child.to_le_bytes());
        }
        match &self.symlink_target {
            None => out.push(0),
            Some(t) => {
                out.push(1);
                put_str(t, out);
            }
        }
        out.extend_from_slice(&(self.xattrs.len() as u32).to_le_bytes());
        for (k, v) in &self.xattrs {
            put_str(k, out);
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(v);
        }
        match self.project_quota {
            None => out.push(0),
            Some(q) => {
                out.push(1);
                out.extend_from_slice(&q.max_bytes.to_le_bytes());
                out.extend_from_slice(&q.max_files.to_le_bytes());
            }
        }
    }

    pub fn deserialize(src: &[u8], pos: &mut usize) -> io::Result<Self> {
        let take = |n: usize, pos: &mut usize| -> io::Result<&[u8]> {
            let end = pos.checked_add(n).ok_or(io::ErrorKind::InvalidData)?;
            if end > src.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated inode"));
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
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf8 in inode"))
        };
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
        let inline_len = get_u32(pos)? as usize;
        let inline_data = take(inline_len, pos)?.to_vec();
        let nextents = get_u32(pos)? as usize;
        let mut extents = BTreeMap::new();
        for _ in 0..nextents {
            let file_off = get_u64(pos)?;
            let len = get_u64(pos)?;
            let skip = get_u64(pos)?;
            let has_phys = take(1, pos)?[0];
            let phys = match has_phys {
                0 => None,
                1 => Some(PhysicalExtent::deserialize(src, pos)?),
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad phys flag")),
            };
            extents.insert(file_off, FileExtent { file_off, len, skip, phys });
        }
        let nentries = get_u32(pos)? as usize;
        let mut entries = BTreeMap::new();
        for _ in 0..nentries {
            let name = get_str(pos)?;
            let child = get_u64(pos)?;
            entries.insert(name, child);
        }
        let symlink_target = match take(1, pos)?[0] {
            0 => None,
            1 => Some(get_str(pos)?),
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad symlink flag")),
        };
        let nxattrs = get_u32(pos)? as usize;
        let mut xattrs = BTreeMap::new();
        for _ in 0..nxattrs {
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
        Ok(Self {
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
            inline_data,
            extents,
            entries,
            symlink_target,
            xattrs,
            project_quota,
        })
    }
}

impl MerkleHash for Inode {
    fn merkle_hash(&self) -> Hash256 {
        let mut h = Blake2s::new();
        h.update(b"stratafs-inode-v1");
        h.update(&self.ino.to_le_bytes());
        h.update(&[self.kind.tag()]);
        h.update(&self.mode.to_le_bytes());
        h.update(&self.uid.to_le_bytes());
        h.update(&self.gid.to_le_bytes());
        h.update(&self.nlink.to_le_bytes());
        h.update(&self.size.to_le_bytes());
        h.update(&self.generation.to_le_bytes());
        h.update(&self.ctime_ns.to_le_bytes());
        h.update(&self.mtime_ns.to_le_bytes());
        h.update(&self.btime_ns.to_le_bytes());
        h.update(&(self.inline_data.len() as u32).to_le_bytes());
        h.update(&self.inline_data);
        h.update(&(self.extents.len() as u32).to_le_bytes());
        for ext in self.extents.values() {
            h.update(&ext.hash());
        }
        h.update(&(self.entries.len() as u32).to_le_bytes());
        for (name, &child) in &self.entries {
            h.update(&(name.len() as u32).to_le_bytes());
            h.update(name.as_bytes());
            h.update(&child.to_le_bytes());
        }
        if let Some(t) = &self.symlink_target {
            h.update(&[1]);
            h.update(&(t.len() as u32).to_le_bytes());
            h.update(t.as_bytes());
        } else {
            h.update(&[0]);
        }
        h.update(&(self.xattrs.len() as u32).to_le_bytes());
        for (k, v) in &self.xattrs {
            h.update(&(k.len() as u32).to_le_bytes());
            h.update(k.as_bytes());
            h.update(&(v.len() as u32).to_le_bytes());
            h.update(v);
        }
        if let Some(q) = self.project_quota {
            h.update(&[1]);
            h.update(&q.max_bytes.to_le_bytes());
            h.update(&q.max_files.to_le_bytes());
        } else {
            h.update(&[0]);
        }
        h.finalize()
    }
}
