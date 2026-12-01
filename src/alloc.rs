//! Parallel Allocation Groups (XFS `bno` + `cnt` dual free-space trees),
//! reverse mapping (`rmap`), physical refcounting (`refcount`), CoW deferred
//! freeing, and online grow/shrink geometry.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

/// Reverse-mapping backpointer identifying who owns a physical extent.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RmapOwner {
    /// Live inode extent in the active volume tree.
    LiveInode { ino: u64, file_off: u64 },
    /// Immutable inode extent pinned by snapshot `snap_id`.
    SnapshotInode { snap_id: u64, ino: u64, file_off: u64 },
    /// CoW checkpoint metadata bundle for transaction group `txg`.
    Checkpoint { txg: u64 },
}

/// One independent XFS-style Allocation Group managing a contiguous LBA band
/// with dual free-space trees:
/// - `by_off`: `start_lba -> length_blocks` (coalescing neighbors in O(log N))
/// - `by_len`: `(length_blocks, start_lba)` (best-fit allocation in O(log N))
#[derive(Clone, Debug)]
pub struct AllocGroup {
    pub id: u32,
    pub start_lba: u64,
    pub end_lba: u64,
    by_off: BTreeMap<u64, u64>,
    by_len: BTreeSet<(u64, u64)>,
    free_blocks: u64,
}

impl AllocGroup {
    pub fn new(id: u32, start_lba: u64, end_lba: u64) -> Self {
        let mut ag = Self {
            id,
            start_lba,
            end_lba,
            by_off: BTreeMap::new(),
            by_len: BTreeSet::new(),
            free_blocks: 0,
        };
        if end_lba > start_lba {
            ag.insert_free(start_lba, end_lba - start_lba);
        }
        ag
    }

    pub fn free_blocks(&self) -> u64 {
        self.free_blocks
    }

    pub fn total_blocks(&self) -> u64 {
        self.end_lba.saturating_sub(self.start_lba)
    }

    pub fn free_extents(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.by_off.iter().map(|(&off, &len)| (off, len))
    }

    /// Inserts `off .. off + len` into the dual free trees, coalescing with
    /// adjacent predecessor and successor free extents in O(log N).
    pub fn insert_free(&mut self, mut off: u64, mut len: u64) {
        if len == 0 {
            return;
        }
        debug_assert!(off >= self.start_lba && off + len <= self.end_lba);
        // Merge with immediate predecessor if contiguous.
        if let Some((&prev_off, &prev_len)) = self.by_off.range(..=off).next_back()
            && prev_off + prev_len == off
        {
            self.by_off.remove(&prev_off);
            self.by_len.remove(&(prev_len, prev_off));
            self.free_blocks -= prev_len;
            off = prev_off;
            len += prev_len;
        }
        // Merge with immediate successor if contiguous.
        if let Some(&next_len) = self.by_off.get(&(off + len)) {
            let next_off = off + len;
            self.by_off.remove(&next_off);
            self.by_len.remove(&(next_len, next_off));
            self.free_blocks -= next_len;
            len += next_len;
        }
        self.by_off.insert(off, len);
        self.by_len.insert((len, off));
        self.free_blocks += len;
    }

    /// Removes `req_off .. req_off + req_len` from free space (used during mount rebuild / reservation).
    pub fn reserve_exact(&mut self, req_off: u64, req_len: u64) -> bool {
        if req_len == 0 {
            return true;
        }
        let Some((&f_off, &f_len)) = self.by_off.range(..=req_off).next_back() else {
            return false;
        };
        if f_off + f_len < req_off + req_len {
            return false;
        }
        self.by_off.remove(&f_off);
        self.by_len.remove(&(f_len, f_off));
        self.free_blocks -= f_len;
        let left = req_off - f_off;
        let right = (f_off + f_len) - (req_off + req_len);
        if left > 0 {
            self.insert_free(f_off, left);
        }
        if right > 0 {
            self.insert_free(req_off + req_len, right);
        }
        true
    }

    /// Allocates `blocks` aligned to `align` (`align >= 1`) with best-fit lookup,
    /// optionally constrained to finish at or below `max_end_lba`.
    pub fn alloc(&mut self, blocks: u64, align: u64, max_end_lba: Option<u64>) -> Option<u64> {
        if blocks == 0 || self.free_blocks < blocks {
            return None;
        }
        let align = align.max(1);
        let limit = max_end_lba.unwrap_or(self.end_lba).min(self.end_lba);
        // Best-fit scan starting from smallest free extent >= `blocks`.
        let mut chosen: Option<(u64, u64, u64)> = None; // (free_off, free_len, aligned_start)
        for &(f_len, f_off) in self.by_len.range((blocks, 0)..) {
            let aligned = f_off.next_multiple_of(align);
            let Some(end) = aligned.checked_add(blocks) else { continue };
            if end <= f_off + f_len && end <= limit {
                chosen = Some((f_off, f_len, aligned));
                break;
            }
        }
        let (f_off, f_len, start) = chosen?;
        self.by_off.remove(&f_off);
        self.by_len.remove(&(f_len, f_off));
        self.free_blocks -= f_len;
        let left = start - f_off;
        let right = (f_off + f_len) - (start + blocks);
        if left > 0 {
            self.insert_free(f_off, left);
        }
        if right > 0 {
            self.insert_free(start + blocks, right);
        }
        Some(start)
    }

    /// Truncates free space above `new_end_lba` during online shrink.
    pub fn shrink_end(&mut self, new_end_lba: u64) {
        if new_end_lba >= self.end_lba {
            return;
        }
        let cut = new_end_lba.max(self.start_lba);
        let affected: Vec<(u64, u64)> = self
            .by_off
            .iter()
            .filter(|&(&off, &len)| off + len > cut)
            .map(|(&o, &l)| (o, l))
            .collect();
        for (o, l) in affected {
            self.by_off.remove(&o);
            self.by_len.remove(&(l, o));
            self.free_blocks -= l;
            if o < cut {
                self.insert_free(o, cut - o);
            }
        }
        self.end_lba = cut;
    }

    /// Extends free space from `old_end` to `new_end` during online grow.
    pub fn grow_end(&mut self, new_end_lba: u64) {
        if new_end_lba <= self.end_lba {
            return;
        }
        let old_end = self.end_lba;
        self.end_lba = new_end_lba;
        self.insert_free(old_end, new_end_lba - old_end);
    }
}

/// Pool-wide space manager coordinating parallel Allocation Groups, physical
/// reference counts, reverse mappings, and CoW deferred frees.
#[derive(Clone, Debug)]
pub struct SpaceManager {
    pub total_blocks: u64,
    pub alloc_start_lba: u64,
    pub stripe_align: u64,
    pub ags: Vec<AllocGroup>,
    /// Physical extent refcounts: `phys_lba -> (phys_blocks, refcount)`.
    pub refcounts: BTreeMap<u64, (u32, u32)>,
    /// Physical extent reverse mappings: `phys_lba -> sorted owner descriptors`.
    pub rmap: BTreeMap<u64, Vec<RmapOwner>>,
    /// Extents whose refcount hit zero in `txg`, held unallocated until `txg`
    /// commits cleanly to the superblock ring (CoW crash safety!).
    deferred_frees: Vec<(u64, u64, u32)>, // (freed_in_txg, phys_lba, phys_blocks)
}

impl SpaceManager {
    /// Constructs a fresh space manager partitioning `alloc_start_lba .. total_blocks`
    /// into `ag_count` Allocation Groups (stripe-aligned).
    pub fn new(total_blocks: u64, alloc_start_lba: u64, ag_count: u32, stripe_align: u64) -> Self {
        let align = stripe_align.max(1);
        let start = alloc_start_lba.next_multiple_of(align);
        let usable = total_blocks.saturating_sub(start);
        let n = (ag_count.max(1) as u64).min((usable / align).max(1));
        let per_ag = ((usable / n) / align).max(1) * align;
        let mut ags = Vec::with_capacity(n as usize);
        let mut cur = start;
        for id in 0..n {
            let end = if id + 1 == n {
                total_blocks - (total_blocks % align)
            } else {
                (cur + per_ag).min(total_blocks - (total_blocks % align))
            };
            ags.push(AllocGroup::new(id as u32, cur, end));
            cur = end;
        }
        Self {
            total_blocks,
            alloc_start_lba: start,
            stripe_align: align,
            ags,
            refcounts: BTreeMap::new(),
            rmap: BTreeMap::new(),
            deferred_frees: Vec::new(),
        }
    }

    /// Reconstructs AG free trees directly from authoritative `refcounts` (used on mount).
    pub fn rebuild_free_trees(&mut self) {
        for ag in &mut self.ags {
            let (id, s, e) = (ag.id, ag.start_lba, ag.end_lba);
            *ag = AllocGroup::new(id, s, e);
        }
        let live: Vec<(u64, u32)> = self
            .refcounts
            .iter()
            .filter(|&(_, &(_, rc))| rc > 0)
            .map(|(&lba, &(blks, _))| (lba, blks))
            .collect();
        for (lba, blks) in live {
            self.reserve_live_range(lba, blks as u64);
        }
        let deferred = self.deferred_frees.clone();
        for (_, lba, blks) in deferred {
            self.reserve_live_range(lba, blks as u64);
        }
    }

    fn reserve_live_range(&mut self, lba: u64, blks: u64) {
        let end = lba + blks;
        for ag in &mut self.ags {
            let a = lba.max(ag.start_lba);
            let b = end.min(ag.end_lba);
            if a < b {
                ag.reserve_exact(a, b - a);
            }
        }
    }

    pub fn ag_for_lba(&self, lba: u64) -> Option<usize> {
        self.ags.iter().position(|ag| lba >= ag.start_lba && lba < ag.end_lba)
    }

    pub fn free_blocks(&self) -> u64 {
        self.ags.iter().map(AllocGroup::free_blocks).sum()
    }

    pub fn used_blocks(&self) -> u64 {
        self.refcounts.values().filter(|&&(_, rc)| rc > 0).map(|&(b, _)| b as u64).sum()
    }

    /// Allocates `blocks` (rounded up to `stripe_align`), preferring `preferred_ag`
    /// for XFS-style CPU/inode locality and spilling round-robin across AGs.
    pub fn alloc(&mut self, preferred_ag: usize, blocks: u32) -> io::Result<u64> {
        self.alloc_below(preferred_ag, blocks, None)
    }

    /// Like [`SpaceManager::alloc`], optionally constraining allocation to finish `<= max_end_lba`
    /// (used by online shrink evacuation).
    pub fn alloc_below(
        &mut self,
        preferred_ag: usize,
        blocks: u32,
        max_end_lba: Option<u64>,
    ) -> io::Result<u64> {
        let req = (blocks as u64).next_multiple_of(self.stripe_align);
        let n = self.ags.len();
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::StorageFull, "no allocation groups"));
        }
        let start = preferred_ag % n;
        for step in 0..n {
            let idx = (start + step) % n;
            if let Some(lba) = self.ags[idx].alloc(req, self.stripe_align, max_end_lba) {
                return Ok(lba);
            }
        }
        Err(io::Error::new(io::ErrorKind::StorageFull, "storage pool out of free extents"))
    }

    /// Increments refcount and records an `rmap` owner for physical extent `(phys_lba, phys_blocks)`.
    pub fn retain(&mut self, phys_lba: u64, phys_blocks: u32, owner: RmapOwner) {
        let entry = self.refcounts.entry(phys_lba).or_insert((phys_blocks, 0));
        debug_assert_eq!(entry.0, phys_blocks);
        if entry.1 == 0 && !self.deferred_frees.is_empty() {
            // Extent was awaiting CoW deferred release (still reserved, not in AG free trees)
            // and is now retained again (e.g. self-overlapping clone_range or WAL replay).
            self.deferred_frees.retain(|&(_, lba, _)| lba != phys_lba);
        }
        entry.1 = entry.1.saturating_add(1);
        let owners = self.rmap.entry(phys_lba).or_default();
        owners.push(owner);
    }

    /// Decrements refcount and removes `owner` from `rmap`; when refcount reaches 0,
    /// schedules `(phys_lba, phys_blocks)` for CoW deferred release after `txg` commits.
    pub fn release(&mut self, phys_lba: u64, owner: &RmapOwner, txg: u64) {
        if let Some(owners) = self.rmap.get_mut(&phys_lba) {
            if let Some(pos) = owners.iter().position(|o| o == owner) {
                owners.swap_remove(pos);
            }
            if owners.is_empty() {
                self.rmap.remove(&phys_lba);
            }
        }
        if let Some((blks, rc)) = self.refcounts.get_mut(&phys_lba) {
            *rc = rc.saturating_sub(1);
            if *rc == 0 {
                let b = *blks;
                self.refcounts.remove(&phys_lba);
                self.deferred_frees.push((txg, phys_lba, b));
            }
        }
    }

    /// Immediately returns an uncommitted allocation back to free space (e.g., on error).
    pub fn return_uncommitted(&mut self, phys_lba: u64, phys_blocks: u32) {
        self.free_into_ags(phys_lba, phys_blocks as u64);
    }

    /// Clears deferred frees (used before full space reconstruction).
    pub fn clear_deferred_frees(&mut self) {
        self.deferred_frees.clear();
    }

    /// Returns whether any deferred frees from `<= up_to_txg` can be reclaimed immediately.
    pub fn has_reclaimable_deferred(&self, up_to_txg: u64) -> bool {
        self.deferred_frees.iter().any(|&(ftxg, _, _)| ftxg <= up_to_txg)
    }

    /// Reclaims all deferred frees from committed transactions `<= committed_txg`
    /// back into the AG dual free trees, returning the freed ranges for TRIM/discard.
    pub fn drain_deferred_frees(&mut self, committed_txg: u64) -> Vec<(u64, u64)> {
        let mut reclaimed = Vec::new();
        let mut keep = Vec::new();
        for (ftxg, lba, blks) in std::mem::take(&mut self.deferred_frees) {
            if ftxg <= committed_txg {
                if !self.refcounts.contains_key(&lba) {
                    self.free_into_ags(lba, blks as u64);
                    reclaimed.push((lba, blks as u64));
                }
            } else {
                keep.push((ftxg, lba, blks));
            }
        }
        self.deferred_frees = keep;
        reclaimed
    }

    fn free_into_ags(&mut self, lba: u64, blks: u64) {
        let end = lba + blks;
        for ag in &mut self.ags {
            let a = lba.max(ag.start_lba);
            let b = end.min(ag.end_lba);
            if a < b {
                ag.insert_free(a, b - a);
            }
        }
    }

    /// Returns all live physical extents `(phys_lba, phys_blocks, owners)` touching `>= cutoff_lba`.
    pub fn extents_at_or_above(&self, cutoff_lba: u64) -> Vec<(u64, u32, Vec<RmapOwner>)> {
        self.refcounts
            .iter()
            .filter(|&(&lba, &(blks, rc))| rc > 0 && lba + blks as u64 > cutoff_lba)
            .map(|(&lba, &(blks, _))| {
                (lba, blks, self.rmap.get(&lba).cloned().unwrap_or_default())
            })
            .collect()
    }

    /// Grows the pool's AG geometry to `new_total_blocks` online (like `xfs_growfs`).
    pub fn grow_to(&mut self, new_total_blocks: u64) -> io::Result<()> {
        let aligned = new_total_blocks - (new_total_blocks % self.stripe_align);
        if aligned <= self.total_blocks {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "grow target must exceed current capacity",
            ));
        }
        if let Some(last) = self.ags.last_mut() {
            last.grow_end(aligned);
        }
        self.total_blocks = aligned;
        Ok(())
    }

    /// Shrinks the pool's AG geometry down to `new_total_blocks` online (after evacuating tail extents!).
    pub fn shrink_to(&mut self, new_total_blocks: u64) -> io::Result<()> {
        let aligned = new_total_blocks - (new_total_blocks % self.stripe_align);
        if aligned <= self.alloc_start_lba || aligned > self.total_blocks {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid shrink target capacity",
            ));
        }
        if !self.extents_at_or_above(aligned).is_empty() {
            return Err(io::Error::other("tail extents still allocated above shrink target"));
        }
        for ag in &mut self.ags {
            ag.shrink_end(aligned);
        }
        self.ags.retain(|ag| ag.total_blocks() > 0);
        self.total_blocks = aligned;
        Ok(())
    }

    /// Audits `rmap` vs `refcounts` vs AG free trees for overlaps, leaks, or mismatches.
    pub fn verify_invariants(&self) -> Vec<String> {
        let mut errs = Vec::new();
        // 1. Every refcount entry matches rmap owner count and sits in bounds.
        let mut occupied: Vec<(u64, u64)> = Vec::new();
        for (&lba, &(blks, rc)) in &self.refcounts {
            let rmap_cnt = self.rmap.get(&lba).map_or(0, Vec::len) as u32;
            if rc == 0 {
                errs.push(format!("zero-refcount entry leaked at lba {lba}"));
            }
            if rc != rmap_cnt {
                errs.push(format!("refcount/rmap mismatch at lba {lba}: rc={rc} vs rmap={rmap_cnt}"));
            }
            let end = lba + blks as u64;
            if lba < self.alloc_start_lba || end > self.total_blocks {
                errs.push(format!("live extent {lba}..{end} outside pool bounds"));
            }
            occupied.push((lba, end));
        }
        for (_, lba, blks) in &self.deferred_frees {
            occupied.push((*lba, *lba + *blks as u64));
        }
        // 2. Collect all free extents across AGs and verify exact partition of alloc_start_lba..end.
        let mut all_spans = occupied;
        for ag in &self.ags {
            for (o, l) in ag.free_extents() {
                all_spans.push((o, o + l));
            }
        }
        all_spans.sort_unstable();
        let expected_end = self.total_blocks - (self.total_blocks % self.stripe_align);
        if let Some(first) = all_spans.first()
            && first.0 != self.alloc_start_lba
        {
            errs.push(format!("alloc span starts at {} != {}", first.0, self.alloc_start_lba));
        }
        if let Some(last) = all_spans.last()
            && last.1 != expected_end
        {
            errs.push(format!("alloc span ends at {} != {expected_end}", last.1));
        }
        for w in all_spans.windows(2) {
            if w[0].1 > w[1].0 {
                errs.push(format!("overlapping extent/free spans {:?} and {:?}", w[0], w[1]));
            } else if w[0].1 < w[1].0 {
                errs.push(format!("leaked/unaccounted block gap {}..{}", w[0].1, w[1].0));
            }
        }
        errs
    }
}
