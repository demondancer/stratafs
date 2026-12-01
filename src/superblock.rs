//! Dual-slot alternating atomic Superblock Ring (4 mirrored copies per device).
//!
//! Every committed transaction group (`txg`) alternates between slot 0 and slot 1
//! at both the head (`[0, 4096]`) and tail (`[cap - 8192, cap - 4096]`) of every
//! device in the pool. Each superblock is self-describing and authenticated by
//! both CRC-32C and BLAKE2s-256 over its entire payload. Because the previous TXG
//! slot is never overwritten while writing `txg + 1`, power loss at any byte
//! leaves a complete, verified superblock pointing to an intact immutable Merkle root.

use crate::checksum::{Hash256, blake2s, crc32c};
use crate::device::{BLOCK_SIZE, BlockDevice};
use crate::raid::{RaidProfile, StoragePool};
use std::io;

const SB_MAGIC: [u8; 8] = *b"STRATA01";
const SB_VERSION: u32 = 1;
const SB_PAYLOAD_LEN: usize = 256;

/// On-disk atomic root pointer of a StrataFS volume at transaction group `txg`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Superblock {
    pub uuid: u128,
    pub txg: u64,
    pub total_blocks: u64,
    pub ag_count: u32,
    pub ag_blocks: u64,
    pub raid_profile: RaidProfile,
    /// Logical block address of the CoW checkpoint bundle (`meta_start_lba .. meta_start_lba + meta_blocks`).
    pub meta_start_lba: u64,
    pub meta_blocks: u32,
    pub meta_byte_len: u32,
    /// Cryptographic BLAKE2s-256 root hash of the entire filesystem Merkle state at `txg`.
    pub root_hash: Hash256,
    /// BLAKE2s-256 hash of the serialized checkpoint bundle payload (end-to-end verification).
    pub meta_hash: Hash256,
    /// Dedicated Micro-WAL logical range (`wal_start_lba .. wal_start_lba + wal_blocks`).
    pub wal_start_lba: u64,
    pub wal_blocks: u32,
    /// Active encryption key ID (`0` = unencrypted, `>= 1` = ChaCha20-Poly1305 AEAD enabled).
    pub active_key_id: u32,
    /// Next inode number to allocate.
    pub next_ino: u64,
    /// Next snapshot ID to allocate.
    pub next_snap_id: u64,
    /// Feature flags bitmask (bit 0 = compression, bit 1 = dedup, bit 2 = encryption).
    pub flags: u32,
}

impl Superblock {
    pub const FLAG_COMPRESSION: u32 = 1 << 0;
    pub const FLAG_DEDUP: u32 = 1 << 1;
    pub const FLAG_ENCRYPTED: u32 = 1 << 2;

    /// Serializes the superblock into a 4 KiB page bound to `slot_offset`.
    pub fn encode(&self, slot_offset: u64) -> [u8; BLOCK_SIZE] {
        let mut page = [0u8; BLOCK_SIZE];
        page[0..8].copy_from_slice(&SB_MAGIC);
        page[8..12].copy_from_slice(&SB_VERSION.to_le_bytes());
        page[12] = self.raid_profile.tag();
        page[13] = self.raid_profile.data_width() as u8;
        page[14] = self.raid_profile.parity_width() as u8;
        page[16..32].copy_from_slice(&self.uuid.to_le_bytes());
        page[32..40].copy_from_slice(&self.txg.to_le_bytes());
        page[40..48].copy_from_slice(&self.total_blocks.to_le_bytes());
        page[48..52].copy_from_slice(&self.ag_count.to_le_bytes());
        page[52..56].copy_from_slice(&self.flags.to_le_bytes());
        page[56..64].copy_from_slice(&self.ag_blocks.to_le_bytes());
        page[64..72].copy_from_slice(&self.meta_start_lba.to_le_bytes());
        page[72..76].copy_from_slice(&self.meta_blocks.to_le_bytes());
        page[76..80].copy_from_slice(&self.meta_byte_len.to_le_bytes());
        page[80..112].copy_from_slice(&self.root_hash);
        page[112..144].copy_from_slice(&self.meta_hash);
        page[144..152].copy_from_slice(&self.wal_start_lba.to_le_bytes());
        page[152..156].copy_from_slice(&self.wal_blocks.to_le_bytes());
        page[156..160].copy_from_slice(&self.active_key_id.to_le_bytes());
        page[160..168].copy_from_slice(&self.next_ino.to_le_bytes());
        page[168..176].copy_from_slice(&self.next_snap_id.to_le_bytes());
        page[176..184].copy_from_slice(&slot_offset.to_le_bytes());
        // Checksums cover bytes [0..220]: BLAKE2s-256 at [220..252], CRC-32C at [252..256].
        let digest = blake2s(&page[..220]);
        page[220..252].copy_from_slice(&digest);
        let crc = crc32c(&page[..252]);
        page[252..SB_PAYLOAD_LEN].copy_from_slice(&crc.to_le_bytes());
        page
    }

    /// Decodes and verifies a 4 KiB superblock page bound to `expected_slot_offset`.
    pub fn decode(page: &[u8; BLOCK_SIZE], expected_slot_offset: u64) -> Option<Self> {
        if page[0..8] != SB_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(page[8..12].try_into().unwrap());
        if ver != SB_VERSION {
            return None;
        }
        let stored_crc = u32::from_le_bytes(page[252..256].try_into().unwrap());
        if crc32c(&page[..252]) != stored_crc {
            return None;
        }
        let stored_hash: Hash256 = page[220..252].try_into().unwrap();
        if blake2s(&page[..220]) != stored_hash {
            return None;
        }
        let bound_off = u64::from_le_bytes(page[176..184].try_into().unwrap());
        if bound_off != expected_slot_offset {
            return None;
        }
        let raid_profile = match page[12] {
            0 => RaidProfile::Single,
            1 => RaidProfile::Mirror,
            2 => RaidProfile::Erasure { data: page[13] as usize, parity: page[14] as usize },
            _ => return None,
        };
        let mut root_hash = [0u8; 32];
        root_hash.copy_from_slice(&page[80..112]);
        let mut meta_hash = [0u8; 32];
        meta_hash.copy_from_slice(&page[112..144]);
        Some(Self {
            uuid: u128::from_le_bytes(page[16..32].try_into().unwrap()),
            txg: u64::from_le_bytes(page[32..40].try_into().unwrap()),
            total_blocks: u64::from_le_bytes(page[40..48].try_into().unwrap()),
            ag_count: u32::from_le_bytes(page[48..52].try_into().unwrap()),
            flags: u32::from_le_bytes(page[52..56].try_into().unwrap()),
            ag_blocks: u64::from_le_bytes(page[56..64].try_into().unwrap()),
            raid_profile,
            meta_start_lba: u64::from_le_bytes(page[64..72].try_into().unwrap()),
            meta_blocks: u32::from_le_bytes(page[72..76].try_into().unwrap()),
            meta_byte_len: u32::from_le_bytes(page[76..80].try_into().unwrap()),
            root_hash,
            meta_hash,
            wal_start_lba: u64::from_le_bytes(page[144..152].try_into().unwrap()),
            wal_blocks: u32::from_le_bytes(page[152..156].try_into().unwrap()),
            active_key_id: u32::from_le_bytes(page[156..160].try_into().unwrap()),
            next_ino: u64::from_le_bytes(page[160..168].try_into().unwrap()),
            next_snap_id: u64::from_le_bytes(page[168..176].try_into().unwrap()),
        })
    }

    /// Returns the 2 primary + 2 backup superblock byte offsets on a device of `cap` bytes.
    pub fn slot_offsets(cap: u64) -> [u64; 4] {
        let tail_base = cap.saturating_sub((2 * BLOCK_SIZE) as u64) & !(BLOCK_SIZE as u64 - 1);
        [0, BLOCK_SIZE as u64, tail_base, tail_base + BLOCK_SIZE as u64]
    }

    /// Writes `self` atomically into the alternating TXG ring slot `(txg & 1)` at both
    /// head and tail of every healthy device in `pool`, then flushes.
    pub fn write_ring<D: BlockDevice>(&self, pool: &StoragePool<D>) -> io::Result<()> {
        let slot = (self.txg & 1) as usize;
        let mut ok_devs = 0usize;
        for dev in pool.devices() {
            let offs = Self::slot_offsets(dev.capacity());
            let head_off = offs[slot];
            let tail_off = offs[2 + slot];
            let head_page = self.encode(head_off);
            let tail_page = self.encode(tail_off);
            if dev.write_at(head_off, &head_page).is_ok()
                && dev.write_at(tail_off, &tail_page).is_ok()
                && dev.flush().is_ok()
            {
                ok_devs += 1;
            }
        }
        let need = match pool.profile() {
            RaidProfile::Single | RaidProfile::Mirror => 1,
            RaidProfile::Erasure { data, .. } => data,
        };
        if ok_devs < need {
            return Err(io::Error::other("failed to commit superblock ring to quorum"));
        }
        Ok(())
    }

    /// Scans all 4 ring slots across every device in `pool`, returning all unique valid
    /// superblocks sorted newest-TXG-first (enabling automatic fallback to `txg - 1` if
    /// the newest checkpoint metadata itself suffered catastrophic corruption).
    pub fn scan_all<D: BlockDevice>(pool: &StoragePool<D>) -> io::Result<Vec<Self>> {
        let mut found: Vec<Self> = Vec::new();
        for dev in pool.devices() {
            let offs = Self::slot_offsets(dev.capacity());
            for off in offs {
                let mut page = [0u8; BLOCK_SIZE];
                if dev.read_at(off, &mut page).is_ok()
                    && let Some(sb) = Self::decode(&page, off)
                    && !found.iter().any(|x| x.txg == sb.txg && x.uuid == sb.uuid && x.meta_hash == sb.meta_hash)
                {
                    found.push(sb);
                }
            }
        }
        if found.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "no valid StrataFS superblock found on pool",
            ));
        }
        found.sort_by(|a, b| b.txg.cmp(&a.txg));
        Ok(found)
    }
}
