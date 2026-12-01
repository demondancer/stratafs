//! Merkle-authenticated extents with 4 KiB leaf checksums, compression, and AEAD.
//!
//! Classic filesystems either skip data checksums entirely (XFS) or checksum whole
//! multi-megabyte extents (breaking sub-extent partial verification). StrataFS
//! attaches a compact **per-4 KiB leaf CRC-32C table** + **BLAKE2s-256 content digest**
//! to every physical extent so:
//! 1. Even a single 4 KiB random read inside a 4 MiB extent is 100% end-to-end verified
//!    and triggers transparent self-healing from mirrors or Reed-Solomon parity.
//! 2. Compressed and RFC 8439 ChaCha20-Poly1305 encrypted extents verify authentication
//!    tags *before* decompressing or returning plaintext.

use crate::checksum::{Blake2s, Hash256, blake2s};
use crate::crypto::{Key256, Tag128, derive_nonce, open_in_place, seal_in_place};
use crate::device::BLOCK_SIZE;
use std::borrow::Cow;
use std::io;

/// Maximum inline file size packed directly inside the inode (zero data-block seeks).
pub const INLINE_LIMIT: usize = 2048;
/// Maximum logical bytes in one contiguous physical extent (`4 MiB`).
pub const MAX_EXTENT_BYTES: usize = 4 << 20;

/// Physical encoding of a stored extent on the [`crate::raid::StoragePool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtentEncoding {
    Raw,
    Compressed { stored_bytes: u32 },
}

/// One physical extent allocated in a [`crate::raid::StoragePool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalExtent {
    /// Starting logical block address (`4 KiB` block index) in the storage pool.
    pub phys_lba: u64,
    /// Number of physical 4 KiB blocks occupied on the pool (stripe-aligned for erasure pools).
    pub phys_blocks: u32,
    /// Logical byte length of the full stored extent payload (before slicing by `skip`/`len`).
    pub logical_len: u32,
    /// Transaction group that wrote this physical extent (part of AEAD nonce + provenance).
    pub txg: u64,
    /// Compression encoding.
    pub encoding: ExtentEncoding,
    /// Encryption key ID (`0` = plaintext, `>= 1` = ChaCha20-Poly1305 AEAD).
    pub key_id: u32,
    /// Poly1305 authentication tag over the encrypted on-disk payload (`[0; 16]` if unencrypted).
    pub auth_tag: Tag128,
    /// Per-4 KiB on-disk block CRC-32C checksums (`len == phys_blocks`), enabling
    /// sub-extent 4 KiB verified reads and shard-level bitrot self-healing.
    pub block_crcs: Vec<u32>,
    /// BLAKE2s-256 digest of the uncompressed logical extent payload (for Merkle tree & dedup).
    pub content_hash: Hash256,
}

impl PhysicalExtent {
    /// Deterministic BLAKE2s-256 hash summarizing this extent descriptor for Merkle trees.
    pub fn descriptor_hash(&self) -> Hash256 {
        let mut h = Blake2s::new();
        h.update(b"stratafs-phys-ext-v1");
        h.update(&self.phys_lba.to_le_bytes());
        h.update(&self.phys_blocks.to_le_bytes());
        h.update(&self.logical_len.to_le_bytes());
        h.update(&self.txg.to_le_bytes());
        h.update(&self.key_id.to_le_bytes());
        h.update(&self.auth_tag);
        h.update(&self.content_hash);
        h.finalize()
    }

    /// Builds associated data for RFC 8439 ChaCha20-Poly1305 bound to volume UUID, key, TXG, and LBA.
    pub fn build_aad(fs_uuid: u128, key_id: u32, txg: u64, phys_lba: u64, logical_len: u32) -> [u8; 40] {
        let mut aad = [0u8; 40];
        aad[0..16].copy_from_slice(&fs_uuid.to_le_bytes());
        aad[16..20].copy_from_slice(&key_id.to_le_bytes());
        aad[20..28].copy_from_slice(&txg.to_le_bytes());
        aad[28..36].copy_from_slice(&phys_lba.to_le_bytes());
        aad[36..40].copy_from_slice(&logical_len.to_le_bytes());
        aad
    }

    /// Prepares on-disk stripe-aligned block bytes + [`PhysicalExtent`] metadata from plaintext `raw`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_on_disk(
        raw: &[u8],
        phys_lba: u64,
        stripe_width: u64,
        txg: u64,
        fs_uuid: u128,
        compress_enabled: bool,
        enc_key: Option<(u32, &Key256)>,
    ) -> (Vec<u8>, Self) {
        let content_hash = blake2s(raw);
        let (wire, meta) = Self::prepare_with_hash_cow(
            raw,
            content_hash,
            phys_lba,
            stripe_width,
            txg,
            fs_uuid,
            compress_enabled,
            enc_key,
        );
        (wire.into_owned(), meta)
    }

    /// Stage 1 of zero-copy single-pass preparation: computes optional compression and
    /// exact stripe-aligned `phys_blocks` WITHOUT duplicating `blake2s` or copying raw aligned extents.
    pub fn stage_payload<'a>(
        raw: &'a [u8],
        stripe_width: u64,
        compress_enabled: bool,
    ) -> (ExtentEncoding, Cow<'a, [u8]>, u32) {
        let (encoding, payload) = if compress_enabled
            && let Some(packed) = crate::compress::compress(raw)
        {
            (ExtentEncoding::Compressed { stored_bytes: packed.len() as u32 }, Cow::Owned(packed))
        } else {
            (ExtentEncoding::Raw, Cow::Borrowed(raw))
        };
        let min_blocks = payload.len().div_ceil(BLOCK_SIZE).max(1) as u64;
        let phys_blocks = min_blocks.next_multiple_of(stripe_width) as u32;
        (encoding, payload, phys_blocks)
    }

    /// Stage 2 of zero-copy single-pass preparation: seals AEAD (if encrypted) bound to the
    /// allocated `phys_lba`, pads only when needed (zero-copy for aligned unencrypted raw extents),
    /// and computes per-4 KiB leaf CRC-32C checksums.
    #[allow(clippy::too_many_arguments)]
    pub fn finalize_staged<'a>(
        encoding: ExtentEncoding,
        payload: Cow<'a, [u8]>,
        logical_len: u32,
        phys_blocks: u32,
        content_hash: Hash256,
        phys_lba: u64,
        txg: u64,
        fs_uuid: u128,
        enc_key: Option<(u32, &Key256)>,
    ) -> (Cow<'a, [u8]>, Self) {
        let target_len = phys_blocks as usize * BLOCK_SIZE;
        let (wire, key_id, auth_tag) = if let Some((kid, key)) = enc_key {
            let mut owned = payload.into_owned();
            let nonce = derive_nonce(txg, phys_lba, kid);
            let aad = Self::build_aad(fs_uuid, kid, txg, phys_lba, logical_len);
            let tag = seal_in_place(key, &nonce, &aad, &mut owned);
            if owned.len() < target_len {
                owned.resize(target_len, 0);
            }
            (Cow::Owned(owned), kid, tag)
        } else if payload.len() == target_len {
            // Fast zero-copy path: uncompressed, unencrypted, already stripe-aligned!
            (payload, 0, [0u8; 16])
        } else {
            let mut owned = payload.into_owned();
            owned.resize(target_len, 0);
            (Cow::Owned(owned), 0, [0u8; 16])
        };

        let block_crcs = crate::checksum::crc32c_blocks_4k(&wire);
        let meta = Self {
            phys_lba,
            phys_blocks,
            logical_len,
            txg,
            encoding,
            key_id,
            auth_tag,
            block_crcs,
            content_hash,
        };
        (wire, meta)
    }

    /// Computes per-4 KiB leaf CRC-32C checksums over an already-padded wire buffer.
    #[inline]
    pub fn compute_block_crcs(wire: &[u8]) -> Vec<u32> {
        crate::checksum::crc32c_blocks_4k(wire)
    }

    /// Zero-copy preparation using a precomputed `content_hash`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_with_hash_cow<'a>(
        raw: &'a [u8],
        content_hash: Hash256,
        phys_lba: u64,
        stripe_width: u64,
        txg: u64,
        fs_uuid: u128,
        compress_enabled: bool,
        enc_key: Option<(u32, &Key256)>,
    ) -> (Cow<'a, [u8]>, Self) {
        let (encoding, payload, phys_blocks) = Self::stage_payload(raw, stripe_width, compress_enabled);
        Self::finalize_staged(
            encoding,
            payload,
            raw.len() as u32,
            phys_blocks,
            content_hash,
            phys_lba,
            txg,
            fs_uuid,
            enc_key,
        )
    }

    /// Decrypts (if encrypted), decompresses (if compressed), and verifies BLAKE2s content hash.
    pub fn decode_full(
        &self,
        mut on_disk: Vec<u8>,
        fs_uuid: u128,
        key_lookup: impl Fn(u32) -> Option<Key256>,
    ) -> io::Result<Vec<u8>> {
        let wire_len = match self.encoding {
            ExtentEncoding::Raw => self.logical_len as usize,
            ExtentEncoding::Compressed { stored_bytes } => stored_bytes as usize,
        };
        if wire_len > on_disk.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated extent payload"));
        }
        on_disk.truncate(wire_len);
        if self.key_id != 0 {
            let key = key_lookup(self.key_id).ok_or_else(|| {
                io::Error::new(io::ErrorKind::PermissionDenied, "missing encryption key for extent")
            })?;
            let nonce = derive_nonce(self.txg, self.phys_lba, self.key_id);
            let aad = Self::build_aad(fs_uuid, self.key_id, self.txg, self.phys_lba, self.logical_len);
            if !open_in_place(&key, &nonce, &aad, &mut on_disk, &self.auth_tag) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "AEAD Poly1305 authentication failed (tampered or wrong key)",
                ));
            }
        }
        let plain = match self.encoding {
            ExtentEncoding::Raw => on_disk,
            ExtentEncoding::Compressed { .. } => {
                crate::compress::decompress(&on_disk, self.logical_len as usize).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "corrupt compressed extent frame")
                })?
            }
        };
        if blake2s(&plain) != self.content_hash {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "extent BLAKE2s-256 content hash mismatch",
            ));
        }
        Ok(plain)
    }

    /// Encodes `PhysicalExtent` into binary `out` for CoW checkpoint serialization.
    pub fn serialize(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.phys_lba.to_le_bytes());
        out.extend_from_slice(&self.phys_blocks.to_le_bytes());
        out.extend_from_slice(&self.logical_len.to_le_bytes());
        out.extend_from_slice(&self.txg.to_le_bytes());
        match self.encoding {
            ExtentEncoding::Raw => {
                out.push(0);
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            ExtentEncoding::Compressed { stored_bytes } => {
                out.push(1);
                out.extend_from_slice(&stored_bytes.to_le_bytes());
            }
        }
        out.extend_from_slice(&self.key_id.to_le_bytes());
        out.extend_from_slice(&self.auth_tag);
        out.extend_from_slice(&self.content_hash);
        out.extend_from_slice(&(self.block_crcs.len() as u32).to_le_bytes());
        out.reserve(self.block_crcs.len() * 4);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `[u32]` has no padding bytes and on little-endian targets matches LE wire format.
            let raw_bytes = unsafe {
                std::slice::from_raw_parts(
                    self.block_crcs.as_ptr().cast::<u8>(),
                    self.block_crcs.len() * 4,
                )
            };
            out.extend_from_slice(raw_bytes);
        }
        #[cfg(not(target_endian = "little"))]
        for &c in &self.block_crcs {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }

    /// Decodes a `PhysicalExtent` from `src` starting at `*pos`.
    pub fn deserialize(src: &[u8], pos: &mut usize) -> io::Result<Self> {
        let take = |n: usize, pos: &mut usize| -> io::Result<&[u8]> {
            let end = pos.checked_add(n).ok_or(io::ErrorKind::InvalidData)?;
            if end > src.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated extent meta"));
            }
            let s = &src[*pos..end];
            *pos = end;
            Ok(s)
        };
        let phys_lba = u64::from_le_bytes(take(8, pos)?.try_into().unwrap());
        let phys_blocks = u32::from_le_bytes(take(4, pos)?.try_into().unwrap());
        let logical_len = u32::from_le_bytes(take(4, pos)?.try_into().unwrap());
        let txg = u64::from_le_bytes(take(8, pos)?.try_into().unwrap());
        let enc_tag = take(1, pos)?[0];
        let enc_arg = u32::from_le_bytes(take(4, pos)?.try_into().unwrap());
        let encoding = match enc_tag {
            0 => ExtentEncoding::Raw,
            1 => ExtentEncoding::Compressed { stored_bytes: enc_arg },
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "unknown extent encoding")),
        };
        let key_id = u32::from_le_bytes(take(4, pos)?.try_into().unwrap());
        let auth_tag: Tag128 = take(16, pos)?.try_into().unwrap();
        let content_hash: Hash256 = take(32, pos)?.try_into().unwrap();
        let ncrcs = u32::from_le_bytes(take(4, pos)?.try_into().unwrap()) as usize;
        if ncrcs > 16_384 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "excessive block CRC table"));
        }
        let mut block_crcs = Vec::with_capacity(ncrcs);
        for _ in 0..ncrcs {
            block_crcs.push(u32::from_le_bytes(take(4, pos)?.try_into().unwrap()));
        }
        Ok(Self {
            phys_lba,
            phys_blocks,
            logical_len,
            txg,
            encoding,
            key_id,
            auth_tag,
            block_crcs,
            content_hash,
        })
    }
}

/// One logical slice inside an inode's extent map (`file_offset .. file_offset + len`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileExtent {
    /// Starting byte offset in the file.
    pub file_off: u64,
    /// Logical byte length of this slice.
    pub len: u64,
    /// Byte offset inside the underlying [`PhysicalExtent`]'s logical payload (`0` for holes).
    pub skip: u64,
    /// `Some(phys)` for backed data; `None` for an explicit sparse zero hole.
    pub phys: Option<PhysicalExtent>,
}

impl FileExtent {
    pub fn end(&self) -> u64 {
        self.file_off.saturating_add(self.len)
    }

    /// Slices this extent to sub-range `a .. b` (`self.file_off <= a < b <= self.end()`).
    pub fn slice(&self, a: u64, b: u64) -> Self {
        debug_assert!(a >= self.file_off && b <= self.end() && a < b);
        let new_skip = if self.phys.is_some() { self.skip + (a - self.file_off) } else { 0 };
        Self { file_off: a, len: b - a, skip: new_skip, phys: self.phys.clone() }
    }

    pub fn hash(&self) -> Hash256 {
        let mut h = Blake2s::new();
        h.update(b"stratafs-fext-v1");
        h.update(&self.file_off.to_le_bytes());
        h.update(&self.len.to_le_bytes());
        h.update(&self.skip.to_le_bytes());
        if let Some(p) = &self.phys {
            h.update(&[1]);
            h.update(&p.descriptor_hash());
        } else {
            h.update(&[0]);
        }
        h.finalize()
    }
}
