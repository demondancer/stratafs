//! Copy-on-Write Canonical Persistent Merkle Treap (`MerkleMap`).
//!
//! Unlike a history-dependent B-tree whose split boundaries depend on insertion
//! and deletion order, a **Cryptographic Merkle Treap** derives every key's heap
//! priority deterministically from `BLAKE2s-256(key)`. This guarantees:
//! 1. **100% History-Independent Canonical Root Hash**: Any two maps holding the
//!    same `(K, V)` pairs produce the *exact same* tree topology and root digest
//!    regardless of insertion, deletion, rollback, or checkpoint deserialization order.
//! 2. **O(1) Instant Snapshots**: `Clone` is a single `Arc::clone`.
//! 3. **O(log N) Persistent Mutations**: Path-copying `split`/`merge` without mutating
//!    any prior snapshot.
//! 4. **O(Δ log N) Structural Diffs**: Identical subtrees share identical topology
//!    and BLAKE2s-256 hashes and are pruned in O(1).

use crate::checksum::{Blake2s, Hash256, ZERO_HASH};
use std::sync::Arc;

/// Trait for keys and values stored inside a [`MerkleMap`] so every node
/// computes a deterministic, collision-resistant BLAKE2s-256 digest.
pub trait MerkleHash {
    fn merkle_hash(&self) -> Hash256;
}

impl MerkleHash for u64 {
    fn merkle_hash(&self) -> Hash256 {
        let mut h = Blake2s::new();
        h.update(b"u64");
        h.update(&self.to_le_bytes());
        h.finalize()
    }
}

impl MerkleHash for String {
    fn merkle_hash(&self) -> Hash256 {
        let mut h = Blake2s::new();
        h.update(b"str");
        h.update(self.as_bytes());
        h.finalize()
    }
}

/// Difference item yielded by [`MerkleMap::diff`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiffEntry<K, V> {
    Added(K, V),
    Removed(K, V),
    Modified { key: K, old: V, new: V },
}

#[inline]
fn key_priority<K: MerkleHash>(key: &K) -> u64 {
    let h = key.merkle_hash();
    u64::from_le_bytes(h[0..8].try_into().unwrap())
}

#[derive(Clone, Debug)]
struct Node<K, V> {
    key: K,
    val: V,
    key_hash: Hash256,
    val_hash: Hash256,
    prio: u64,
    left: Option<Arc<Node<K, V>>>,
    right: Option<Arc<Node<K, V>>>,
    hash: Hash256,
}

impl<K: Ord + Clone + MerkleHash, V: Clone + MerkleHash> Node<K, V> {
    #[inline]
    fn combine_hash(
        kh: &Hash256,
        vh: &Hash256,
        left: &Option<Arc<Self>>,
        right: &Option<Arc<Self>>,
    ) -> Hash256 {
        let lh = left.as_ref().map_or(ZERO_HASH, |n| n.hash);
        let rh = right.as_ref().map_or(ZERO_HASH, |n| n.hash);
        let mut h = Blake2s::new();
        h.update(b"stratafs-merkle-treap-v1");
        h.update(kh);
        h.update(vh);
        h.update(&lh);
        h.update(&rh);
        h.finalize()
    }

    fn new(key: K, val: V, left: Option<Arc<Self>>, right: Option<Arc<Self>>) -> Arc<Self> {
        let key_hash = key.merkle_hash();
        let prio = u64::from_le_bytes(key_hash[0..8].try_into().unwrap());
        let val_hash = val.merkle_hash();
        let hash = Self::combine_hash(&key_hash, &val_hash, &left, &right);
        Arc::new(Self { key, val, key_hash, val_hash, prio, left, right, hash })
    }

    /// Rebuilds an existing node with updated children without re-hashing `key` or `val`.
    #[inline]
    fn with_children(&self, left: Option<Arc<Self>>, right: Option<Arc<Self>>) -> Arc<Self> {
        let hash = Self::combine_hash(&self.key_hash, &self.val_hash, &left, &right);
        Arc::new(Self {
            key: self.key.clone(),
            val: self.val.clone(),
            key_hash: self.key_hash,
            val_hash: self.val_hash,
            prio: self.prio,
            left,
            right,
            hash,
        })
    }

    /// Rebuilds an existing node with an updated value (same key, same topology/children).
    #[inline]
    fn with_val(&self, val: V) -> Arc<Self> {
        let val_hash = val.merkle_hash();
        let hash = Self::combine_hash(&self.key_hash, &val_hash, &self.left, &self.right);
        Arc::new(Self {
            key: self.key.clone(),
            val,
            key_hash: self.key_hash,
            val_hash,
            prio: self.prio,
            left: self.left.clone(),
            right: self.right.clone(),
            hash,
        })
    }

    fn get(&self, key: &K) -> Option<&V> {
        match key.cmp(&self.key) {
            std::cmp::Ordering::Equal => Some(&self.val),
            std::cmp::Ordering::Less => self.left.as_ref()?.get(key),
            std::cmp::Ordering::Greater => self.right.as_ref()?.get(key),
        }
    }

    fn collect_all<'a>(&'a self, out: &mut Vec<(&'a K, &'a V)>) {
        if let Some(l) = &self.left {
            l.collect_all(out);
        }
        out.push((&self.key, &self.val));
        if let Some(r) = &self.right {
            r.collect_all(out);
        }
    }

    fn collect_owned(&self, out: &mut Vec<(K, V)>) {
        if let Some(l) = &self.left {
            l.collect_owned(out);
        }
        out.push((self.key.clone(), self.val.clone()));
        if let Some(r) = &self.right {
            r.collect_owned(out);
        }
    }

    fn verify(&self, min_key: Option<&K>, max_key: Option<&K>) -> bool {
        if let Some(lo) = min_key
            && &self.key <= lo
        {
            return false;
        }
        if let Some(hi) = max_key
            && &self.key >= hi
        {
            return false;
        }
        if self.prio != key_priority(&self.key) {
            return false;
        }
        if let Some(l) = &self.left {
            if (l.prio, &l.key) > (self.prio, &self.key) || !l.verify(min_key, Some(&self.key)) {
                return false;
            }
        }
        if let Some(r) = &self.right {
            if (r.prio, &r.key) > (self.prio, &self.key) || !r.verify(Some(&self.key), max_key) {
                return false;
            }
        }
        let expected = Self::new(
            self.key.clone(),
            self.val.clone(),
            self.left.clone(),
            self.right.clone(),
        );
        expected.hash == self.hash
    }
}

/// Splits `root` into `(keys < pivot, Option<val at pivot>, keys > pivot)` persistently.
fn split<K: Ord + Clone + MerkleHash, V: Clone + MerkleHash>(
    root: Option<&Arc<Node<K, V>>>,
    pivot: &K,
) -> (Option<Arc<Node<K, V>>>, Option<V>, Option<Arc<Node<K, V>>>) {
    let Some(n) = root else {
        return (None, None, None);
    };
    match pivot.cmp(&n.key) {
        std::cmp::Ordering::Equal => (n.left.clone(), Some(n.val.clone()), n.right.clone()),
        std::cmp::Ordering::Less => {
            let (ll, mid, lr) = split(n.left.as_ref(), pivot);
            let right = n.with_children(lr, n.right.clone());
            (ll, mid, Some(right))
        }
        std::cmp::Ordering::Greater => {
            let (rl, mid, rr) = split(n.right.as_ref(), pivot);
            let left = n.with_children(n.left.clone(), rl);
            (Some(left), mid, rr)
        }
    }
}

/// Merges two disjoint treaps where every key in `left` < every key in `right`.
fn merge<K: Ord + Clone + MerkleHash, V: Clone + MerkleHash>(
    left: Option<Arc<Node<K, V>>>,
    right: Option<Arc<Node<K, V>>>,
) -> Option<Arc<Node<K, V>>> {
    match (left, right) {
        (None, r) => r,
        (l, None) => l,
        (Some(l), Some(r)) => {
            if (l.prio, &l.key) >= (r.prio, &r.key) {
                let nr = merge(l.right.clone(), Some(r));
                Some(l.with_children(l.left.clone(), nr))
            } else {
                let nl = merge(Some(l), r.left.clone());
                Some(r.with_children(nl, r.right.clone()))
            }
        }
    }
}

/// Fast path-copying update for an existing key (preserves exact treap topology with 1 pass).
fn update_existing<K: Ord + Clone + MerkleHash, V: Clone + MerkleHash>(
    node: &Arc<Node<K, V>>,
    key: &K,
    val: V,
) -> (Arc<Node<K, V>>, V) {
    match key.cmp(&node.key) {
        std::cmp::Ordering::Equal => {
            let prev = node.val.clone();
            (node.with_val(val), prev)
        }
        std::cmp::Ordering::Less => {
            let (nl, prev) = update_existing(node.left.as_ref().unwrap(), key, val);
            (node.with_children(Some(nl), node.right.clone()), prev)
        }
        std::cmp::Ordering::Greater => {
            let (nr, prev) = update_existing(node.right.as_ref().unwrap(), key, val);
            (node.with_children(node.left.clone(), Some(nr)), prev)
        }
    }
}

/// Persistent, history-independent Copy-on-Write Cryptographic Merkle Treap.
#[derive(Clone, Debug)]
pub struct MerkleMap<K, V> {
    root: Option<Arc<Node<K, V>>>,
    len: usize,
}

impl<K, V> Default for MerkleMap<K, V> {
    fn default() -> Self {
        Self { root: None, len: 0 }
    }
}

impl<K: Ord + Clone + MerkleHash, V: Clone + MerkleHash> MerkleMap<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Canonical, history-independent BLAKE2s-256 root digest (`ZERO_HASH` if empty).
    pub fn root_hash(&self) -> Hash256 {
        self.root.as_ref().map_or(ZERO_HASH, |n| n.hash)
    }

    pub fn get(&self, key: &K) -> Option<&V> {
        self.root.as_ref()?.get(key)
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        if let Some(root) = &self.root
            && root.get(&key).is_some()
        {
            let (new_root, prev) = update_existing(root, &key, val);
            self.root = Some(new_root);
            return Some(prev);
        }
        let (l, prev, r) = split(self.root.as_ref(), &key);
        let mid = Some(Node::new(key, val, None, None));
        self.root = merge(merge(l, mid), r);
        if prev.is_none() {
            self.len += 1;
        }
        prev
    }

    pub fn remove(&mut self, key: &K) -> Option<V> {
        let (l, prev, r) = split(self.root.as_ref(), key);
        if prev.is_some() {
            self.root = merge(l, r);
            self.len -= 1;
        }
        prev
    }

    /// Returns all `(key, value)` pairs in strictly ascending key order.
    pub fn entries(&self) -> Vec<(&K, &V)> {
        let mut out = Vec::with_capacity(self.len);
        if let Some(r) = &self.root {
            r.collect_all(&mut out);
        }
        out
    }

    /// Verifies BST order, heap priority order, and every BLAKE2s-256 Merkle hash.
    pub fn verify(&self) -> bool {
        self.root.as_ref().is_none_or(|r| r.verify(None, None))
    }

    /// Computes exact sorted differences transforming `self` (`old`) into `other` (`new`),
    /// pruning every identical subtree in O(1) via Merkle root hash equality!
    pub fn diff(&self, other: &Self) -> Vec<DiffEntry<K, V>>
    where
        V: PartialEq,
    {
        let mut out = Vec::new();
        diff_opt(self.root.as_ref(), other.root.as_ref(), &mut out);
        out
    }
}

fn diff_opt<K, V>(
    a: Option<&Arc<Node<K, V>>>,
    b: Option<&Arc<Node<K, V>>>,
    out: &mut Vec<DiffEntry<K, V>>,
) where
    K: Ord + Clone + MerkleHash,
    V: Clone + MerkleHash + PartialEq,
{
    match (a, b) {
        (None, None) => {}
        (None, Some(bn)) => {
            let mut items = Vec::new();
            bn.collect_owned(&mut items);
            for (k, v) in items {
                out.push(DiffEntry::Added(k, v));
            }
        }
        (Some(an), None) => {
            let mut items = Vec::new();
            an.collect_owned(&mut items);
            for (k, v) in items {
                out.push(DiffEntry::Removed(k, v));
            }
        }
        (Some(an), Some(bn)) => {
            if Arc::ptr_eq(an, bn) || an.hash == bn.hash {
                return; // O(1) cryptographic subtree pruning!
            }
            if an.key == bn.key {
                // Fast path: identical root key! No split needed!
                diff_opt(an.left.as_ref(), bn.left.as_ref(), out);
                if an.val != bn.val {
                    out.push(DiffEntry::Modified {
                        key: an.key.clone(),
                        old: an.val.clone(),
                        new: bn.val.clone(),
                    });
                }
                diff_opt(an.right.as_ref(), bn.right.as_ref(), out);
            } else if (an.prio, &an.key) >= (bn.prio, &bn.key) {
                let (bl, bmid, br) = split(Some(bn), &an.key);
                diff_opt(an.left.as_ref(), bl.as_ref(), out);
                match bmid {
                    None => out.push(DiffEntry::Removed(an.key.clone(), an.val.clone())),
                    Some(bv) if bv != an.val => out.push(DiffEntry::Modified {
                        key: an.key.clone(),
                        old: an.val.clone(),
                        new: bv,
                    }),
                    Some(_) => {}
                }
                diff_opt(an.right.as_ref(), br.as_ref(), out);
            } else {
                let (al, amid, ar) = split(Some(an), &bn.key);
                diff_opt(al.as_ref(), bn.left.as_ref(), out);
                match amid {
                    None => out.push(DiffEntry::Added(bn.key.clone(), bn.val.clone())),
                    Some(av) if av != bn.val => out.push(DiffEntry::Modified {
                        key: bn.key.clone(),
                        old: av,
                        new: bn.val.clone(),
                    }),
                    Some(_) => {}
                }
                diff_opt(ar.as_ref(), bn.right.as_ref(), out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistent_merkle_tree_snapshots_canonical_hash_and_structural_diff() {
        let mut tree: MerkleMap<u64, u64> = MerkleMap::new();
        for i in 0..500u64 {
            tree.insert(i, i * 10);
        }
        assert!(tree.verify());
        let snap_a = tree.clone(); // O(1) snapshot!
        assert_eq!(snap_a.root_hash(), tree.root_hash());

        // History-independence check: insert same items in reverse order -> identical root hash!
        let mut rev: MerkleMap<u64, u64> = MerkleMap::new();
        for i in (0..500u64).rev() {
            rev.insert(i, i * 10);
        }
        assert_eq!(rev.root_hash(), tree.root_hash());

        tree.insert(42, 9999);
        tree.remove(&100);
        tree.insert(1000, 777);
        assert!(tree.verify());
        assert_ne!(snap_a.root_hash(), tree.root_hash());
        assert_eq!(snap_a.get(&42), Some(&420));
        assert_eq!(snap_a.get(&100), Some(&1000));
        assert_eq!(snap_a.get(&1000), None);

        let diff = snap_a.diff(&tree);
        assert_eq!(
            diff,
            vec![
                DiffEntry::Modified { key: 42, old: 420, new: 9999 },
                DiffEntry::Removed(100, 1000),
                DiffEntry::Added(1000, 777),
            ]
        );
    }
}
