//! Native zero-write-hole storage pool: Single, N-way Mirror, and Reed-Solomon `k + m`.
//!
//! Because StrataFS allocates every data extent and metadata block Copy-on-Write
//! into free space *before* flipping the atomic superblock epoch, the classic
//! RAID-5/6 write hole cannot exist. Reads verify every block/extent against
//! end-to-end checksums (CRC-32C / BLAKE2s / AEAD) and transparently heal
//! silently corrupted shards from surviving mirrors or Reed-Solomon parity.

use crate::device::{BLOCK_SIZE, BlockDevice};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};

/// Redundancy layout of a StrataFS [`StoragePool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RaidProfile {
    /// Single device (end-to-end bitrot detection, no redundancy).
    Single,
    /// Full N-way replication across all devices (`N >= 2`, tolerates `N - 1` losses/corruptions).
    Mirror,
    /// Systematic Reed-Solomon erasure coding over `GF(2^8)` with `data` (`k`) data
    /// devices and `parity` (`m`) parity devices (tolerates any `m` losses/corruptions).
    Erasure { data: usize, parity: usize },
}

impl RaidProfile {
    pub fn tag(self) -> u8 {
        match self {
            Self::Single => 0,
            Self::Mirror => 1,
            Self::Erasure { .. } => 2,
        }
    }

    pub fn data_width(self) -> usize {
        match self {
            Self::Single | Self::Mirror => 1,
            Self::Erasure { data, .. } => data,
        }
    }

    pub fn parity_width(self) -> usize {
        match self {
            Self::Single => 0,
            Self::Mirror => 0,
            Self::Erasure { parity, .. } => parity,
        }
    }
}

// ---------------------------------------------------------------------------
// Systematic Cauchy Reed-Solomon over GF(2^8) (primitive polynomial 0x11D)
// ---------------------------------------------------------------------------

struct GfTables {
    exp: [u8; 512],
    log: [u8; 256],
}

const fn build_gf() -> GfTables {
    let mut exp = [0u8; 512];
    let mut log = [0u8; 256];
    let mut x = 1u16;
    let mut i = 0usize;
    while i < 255 {
        exp[i] = x as u8;
        exp[i + 255] = x as u8;
        log[x as usize] = i as u8;
        x <<= 1;
        if (x & 0x100) != 0 {
            x ^= 0x11D;
        }
        i += 1;
    }
    exp[510] = exp[0];
    exp[511] = exp[1];
    GfTables { exp, log }
}

static GF: GfTables = build_gf();

#[inline(always)]
fn gf_mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        0
    } else {
        GF.exp[GF.log[a as usize] as usize + GF.log[b as usize] as usize]
    }
}

#[inline(always)]
fn gf_inv(a: u8) -> u8 {
    debug_assert!(a != 0);
    GF.exp[255 - GF.log[a as usize] as usize]
}

#[inline]
fn build_nibble_tables(coeff: u8) -> ([u8; 16], [u8; 16]) {
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    for i in 0..16 {
        lo[i] = gf_mul(i as u8, coeff);
        hi[i] = gf_mul((i as u8) << 4, coeff);
    }
    (lo, hi)
}

#[inline]
fn xor_slices_fast(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            use std::arch::aarch64::{veorq_u8, vld1q_u8, vst1q_u8};
            let len = dst.len();
            let mut i = 0usize;
            let dp = dst.as_mut_ptr();
            let sp = src.as_ptr();
            while i + 64 <= len {
                let d0 = vld1q_u8(dp.add(i));
                let s0 = vld1q_u8(sp.add(i));
                let d1 = vld1q_u8(dp.add(i + 16));
                let s1 = vld1q_u8(sp.add(i + 16));
                let d2 = vld1q_u8(dp.add(i + 32));
                let s2 = vld1q_u8(sp.add(i + 32));
                let d3 = vld1q_u8(dp.add(i + 48));
                let s3 = vld1q_u8(sp.add(i + 48));
                vst1q_u8(dp.add(i), veorq_u8(d0, s0));
                vst1q_u8(dp.add(i + 16), veorq_u8(d1, s1));
                vst1q_u8(dp.add(i + 32), veorq_u8(d2, s2));
                vst1q_u8(dp.add(i + 48), veorq_u8(d3, s3));
                i += 64;
            }
            while i < len {
                *dp.add(i) ^= *sp.add(i);
                i += 1;
            }
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (dc, dt) = dst.as_chunks_mut::<8>();
        let (sc, st) = src.as_chunks::<8>();
        for (d, s) in dc.iter_mut().zip(sc) {
            let v = u64::from_ne_bytes(*d) ^ u64::from_ne_bytes(*s);
            *d = v.to_ne_bytes();
        }
        for (d, &s) in dt.iter_mut().zip(st) {
            *d ^= s;
        }
    }
}

fn gf_mul_xor_tables(dst: &mut [u8], src: &[u8], coeff: u8, lo_tbl: &[u8; 16], hi_tbl: &[u8; 16]) {
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        xor_slices_fast(dst, src);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; nibble-split GF(2^8) linearity:
        // c * s = (c * s_lo) ^ (c * (16 * s_hi)) via hardware `vqtbl1q_u8`.
        unsafe {
            use std::arch::aarch64::{
                vandq_u8, vdupq_n_u8, veorq_u8, vld1q_u8, vqtbl1q_u8, vshrq_n_u8, vst1q_u8,
            };
            let tlo = vld1q_u8(lo_tbl.as_ptr());
            let thi = vld1q_u8(hi_tbl.as_ptr());
            let mask = vdupq_n_u8(0x0F);
            let len = dst.len();
            let mut i = 0usize;
            let dp = dst.as_mut_ptr();
            let sp = src.as_ptr();
            while i + 32 <= len {
                let s0 = vld1q_u8(sp.add(i));
                let s1 = vld1q_u8(sp.add(i + 16));
                let d0 = vld1q_u8(dp.add(i));
                let d1 = vld1q_u8(dp.add(i + 16));
                let p0 = veorq_u8(
                    vqtbl1q_u8(tlo, vandq_u8(s0, mask)),
                    vqtbl1q_u8(thi, vshrq_n_u8::<4>(s0)),
                );
                let p1 = veorq_u8(
                    vqtbl1q_u8(tlo, vandq_u8(s1, mask)),
                    vqtbl1q_u8(thi, vshrq_n_u8::<4>(s1)),
                );
                vst1q_u8(dp.add(i), veorq_u8(d0, p0));
                vst1q_u8(dp.add(i + 16), veorq_u8(d1, p1));
                i += 32;
            }
            while i < len {
                let s = *sp.add(i);
                *dp.add(i) ^= lo_tbl[(s & 0x0F) as usize] ^ hi_tbl[(s >> 4) as usize];
                i += 1;
            }
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d ^= lo_tbl[(s & 0x0F) as usize] ^ hi_tbl[(s >> 4) as usize];
        }
    }
}

fn gf_mul_xor(dst: &mut [u8], src: &[u8], coeff: u8) {
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        xor_slices_fast(dst, src);
        return;
    }
    let (lo, hi) = build_nibble_tables(coeff);
    gf_mul_xor_tables(dst, src, coeff, &lo, &hi);
}

/// Cauchy Reed-Solomon encoder/decoder (`k` data + `m` parity, `k + m <= 255`).
#[derive(Clone)]
pub struct RsCodec {
    k: usize,
    m: usize,
    /// `m x k` parity generator matrix (row 0 is all-1s XOR parity!).
    matrix: Vec<u8>,
    /// Precomputed 16-byte low/high nibble GF(2^8) multiplication tables per matrix entry.
    nibble_tables: Vec<([u8; 16], [u8; 16])>,
}

impl RsCodec {
    pub fn new(k: usize, m: usize) -> Self {
        assert!(k >= 1 && m >= 1 && k + m <= 255);
        // Cauchy matrix C[r, c] = 1 / ((k + r) ^ c), normalized so row 0 is all 1s.
        let mut raw = vec![0u8; m * k];
        for r in 0..m {
            for c in 0..k {
                raw[r * k + c] = gf_inv(((k + r) ^ c) as u8);
            }
        }
        // Scale each column c by (1 / raw[0, c]) so row 0 becomes pure XOR (1, 1, ..., 1).
        for c in 0..k {
            let inv_c = gf_inv(raw[c]);
            for r in 0..m {
                raw[r * k + c] = gf_mul(raw[r * k + c], inv_c);
            }
        }
        let nibble_tables = raw.iter().map(|&c| build_nibble_tables(c)).collect();
        Self { k, m, matrix: raw, nibble_tables }
    }

    /// Encodes `k` equal-length data slices directly into `m` zeroed parity buffers in one SIMD pass.
    pub fn encode_into(&self, data: &[&[u8]], par: &mut [Vec<u8>]) {
        debug_assert_eq!(data.len(), self.k);
        debug_assert_eq!(par.len(), self.m);
        for r in 0..self.m {
            for c in 0..self.k {
                let idx = r * self.k + c;
                let (ref lo, ref hi) = self.nibble_tables[idx];
                gf_mul_xor_tables(&mut par[r], data[c], self.matrix[idx], lo, hi);
            }
        }
    }

    pub fn encode(&self, data: &[&[u8]]) -> Vec<Vec<u8>> {
        debug_assert_eq!(data.len(), self.k);
        let len = data[0].len();
        let mut par = vec![vec![0u8; len]; self.m];
        self.encode_into(data, &mut par);
        par
    }

    /// Reconstructs all `k` data shards from any `k` present shards in `0..(k + m)`.
    pub fn reconstruct_data(&self, shards: &[Option<Vec<u8>>], shard_len: usize) -> Option<Vec<Vec<u8>>> {
        let present: Vec<usize> = shards
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().filter(|b| b.len() == shard_len).map(|_| i))
            .collect();
        if present.len() < self.k {
            return None;
        }
        // Fast path: all k data shards already present.
        if (0..self.k).all(|i| shards[i].as_ref().is_some_and(|b| b.len() == shard_len)) {
            return Some((0..self.k).map(|i| shards[i].clone().unwrap()).collect());
        }
        let chosen = &present[..self.k];
        // Build k x k submatrix A from identity rows (< k) and parity rows (>= k),
        // then invert A via Gauss-Jordan elimination over GF(2^8).
        let mut mat = vec![0u8; self.k * self.k];
        let mut inv = vec![0u8; self.k * self.k];
        for (row, &idx) in chosen.iter().enumerate() {
            inv[row * self.k + row] = 1;
            if idx < self.k {
                mat[row * self.k + idx] = 1;
            } else {
                let p = idx - self.k;
                mat[row * self.k..(row + 1) * self.k]
                    .copy_from_slice(&self.matrix[p * self.k..(p + 1) * self.k]);
            }
        }
        for col in 0..self.k {
            let pivot = (col..self.k).find(|&r| mat[r * self.k + col] != 0)?;
            if pivot != col {
                for j in 0..self.k {
                    mat.swap(col * self.k + j, pivot * self.k + j);
                    inv.swap(col * self.k + j, pivot * self.k + j);
                }
            }
            let scale = gf_inv(mat[col * self.k + col]);
            for j in 0..self.k {
                mat[col * self.k + j] = gf_mul(mat[col * self.k + j], scale);
                inv[col * self.k + j] = gf_mul(inv[col * self.k + j], scale);
            }
            for r in 0..self.k {
                if r == col {
                    continue;
                }
                let factor = mat[r * self.k + col];
                if factor != 0 {
                    for j in 0..self.k {
                        mat[r * self.k + j] ^= gf_mul(factor, mat[col * self.k + j]);
                        inv[r * self.k + j] ^= gf_mul(factor, inv[col * self.k + j]);
                    }
                }
            }
        }

        let mut data_out = vec![vec![0u8; shard_len]; self.k];
        for r in 0..self.k {
            for (c, &src_idx) in chosen.iter().enumerate() {
                let coeff = inv[r * self.k + c];
                if coeff != 0 {
                    gf_mul_xor(&mut data_out[r], shards[src_idx].as_ref().unwrap(), coeff);
                }
            }
        }
        Some(data_out)
    }
}

/// Multi-device storage pool presenting a linear logical block address space
/// (`0 .. logical_blocks()`) with transparent self-healing and online rebuild.
///
/// Reserved superblock margins (`2 * BLOCK_SIZE` at start and end of every raw
/// device) are excluded from the logical block space so mirrored superblocks
/// live safely outside all stripe payloads.
pub struct StoragePool<D: BlockDevice> {
    devices: Vec<D>,
    profile: RaidProfile,
    codec: Option<RsCodec>,
    healed_shards: AtomicU64,
}

/// Byte offset on each raw device where logical stripe storage begins (after 2 primary superblocks).
pub const DATA_REGION_START: u64 = (2 * BLOCK_SIZE) as u64;
/// Reserved bytes at the tail of each raw device (2 backup superblocks).
pub const DATA_REGION_TAIL_RESERVE: u64 = (2 * BLOCK_SIZE) as u64;

impl<D: BlockDevice> StoragePool<D> {
    /// Creates a new storage pool over `devices` using `profile`.
    pub fn new(devices: Vec<D>, profile: RaidProfile) -> io::Result<Self> {
        if devices.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "pool requires at least one device"));
        }
        let codec = match profile {
            RaidProfile::Single => {
                if devices.len() != 1 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Single profile requires exactly 1 device",
                    ));
                }
                None
            }
            RaidProfile::Mirror => {
                if devices.len() < 2 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Mirror profile requires at least 2 devices",
                    ));
                }
                None
            }
            RaidProfile::Erasure { data, parity } => {
                if data < 1 || parity < 1 || data + parity != devices.len() || data + parity > 255 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Erasure profile requires data >= 1, parity >= 1, data + parity == devices.len()",
                    ));
                }
                Some(RsCodec::new(data, parity))
            }
        };
        let min_raw = devices.iter().map(BlockDevice::capacity).min().unwrap_or(0);
        if min_raw < DATA_REGION_START + DATA_REGION_TAIL_RESERVE + (16 * BLOCK_SIZE as u64) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "device capacity too small for StrataFS",
            ));
        }
        Ok(Self { devices, profile, codec, healed_shards: AtomicU64::new(0) })
    }

    pub fn profile(&self) -> RaidProfile {
        self.profile
    }

    pub fn device_count(&self) -> usize {
        self.devices.len()
    }

    pub fn devices(&self) -> &[D] {
        &self.devices
    }

    pub fn devices_mut(&mut self) -> &mut [D] {
        &mut self.devices
    }

    pub fn healed_shards(&self) -> u64 {
        self.healed_shards.load(Ordering::Relaxed)
    }

    /// Per-device usable byte capacity between primary and backup superblocks.
    pub fn per_device_usable_bytes(&self) -> u64 {
        let min_raw = self.devices.iter().map(BlockDevice::capacity).min().unwrap_or(0);
        let usable = min_raw.saturating_sub(DATA_REGION_START + DATA_REGION_TAIL_RESERVE);
        usable & !(BLOCK_SIZE as u64 - 1)
    }

    /// Total usable logical bytes across the pool (`k * per_device_usable_bytes`).
    pub fn logical_bytes(&self) -> u64 {
        self.per_device_usable_bytes() * self.profile.data_width() as u64
    }

    /// Total usable logical 4 KiB blocks across the pool.
    pub fn logical_blocks(&self) -> u64 {
        self.logical_bytes() / BLOCK_SIZE as u64
    }

    /// Maps logical block `lba` to `(stripe_row_byte_offset_on_device, data_shard_index)`.
    #[inline]
    fn map_lba(&self, lba: u64) -> (u64, usize) {
        let k = self.profile.data_width() as u64;
        let stripe_row = lba / k;
        let shard = (lba % k) as usize;
        (DATA_REGION_START + stripe_row * BLOCK_SIZE as u64, shard)
    }

    /// Number of logical blocks aligned to one full redundancy stripe (`1` for Single/Mirror, `k` for Erasure).
    pub fn stripe_blocks(&self) -> u64 {
        self.profile.data_width() as u64
    }

    /// Writes `data` (length must be a multiple of `BLOCK_SIZE` and fit in the stripe-aligned
    /// range starting at `start_lba`) across devices, computing mirrors or Reed-Solomon parity.
    ///
    /// For [`RaidProfile::Erasure`], `start_lba` and `blocks` are written in full stripes of `k`
    /// blocks (zero-padded if a partial final stripe is passed), guaranteeing zero write-hole
    /// because StrataFS only ever writes to freshly allocated CoW blocks.
    pub fn write_blocks(&self, start_lba: u64, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if data.len() % BLOCK_SIZE != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "write_blocks length must be a multiple of 4 KiB",
            ));
        }
        let nblocks = (data.len() / BLOCK_SIZE) as u64;
        if start_lba.checked_add(nblocks).is_none_or(|end| end > self.logical_blocks()) {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        match self.profile {
            RaidProfile::Single => {
                let (off, _) = self.map_lba(start_lba);
                self.devices[0].write_at(off, data)
            }
            RaidProfile::Mirror => {
                let (off, _) = self.map_lba(start_lba);
                let mut ok = 0usize;
                for d in &self.devices {
                    if d.write_at(off, data).is_ok() {
                        ok += 1;
                    }
                }
                if ok == 0 {
                    return Err(io::Error::other("all mirror devices failed write"));
                }
                Ok(())
            }
            RaidProfile::Erasure { data: k, parity: m } => {
                let codec = self.codec.as_ref().unwrap();
                let k64 = k as u64;
                if start_lba % k64 != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "erasure writes must be stripe-aligned",
                    ));
                }
                let stripes = (nblocks as usize).div_ceil(k);
                let dev_bytes = stripes * BLOCK_SIZE;
                let mut data_bufs: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; dev_bytes]).collect();
                for s in 0..stripes {
                    for c in 0..k {
                        let blk_idx = s * k + c;
                        if blk_idx < nblocks as usize {
                            data_bufs[c][s * BLOCK_SIZE..(s + 1) * BLOCK_SIZE]
                                .copy_from_slice(&data[blk_idx * BLOCK_SIZE..(blk_idx + 1) * BLOCK_SIZE]);
                        }
                    }
                }
                // Single contiguous NEON SIMD pass over all stripes (zero per-stripe allocations!).
                let refs: Vec<&[u8]> = data_bufs.iter().map(Vec::as_slice).collect();
                let mut par_bufs: Vec<Vec<u8>> = (0..m).map(|_| vec![0u8; dev_bytes]).collect();
                codec.encode_into(&refs, &mut par_bufs);

                let (base_off, _) = self.map_lba(start_lba);
                let mut ok = 0usize;
                for (i, dev) in self.devices.iter().enumerate() {
                    let slice = if i < k { &data_bufs[i] } else { &par_bufs[i - k] };
                    if dev.write_at(base_off, slice).is_ok() {
                        ok += 1;
                    }
                }
                if ok < k {
                    return Err(io::Error::other("fewer than k devices accepted erasure write"));
                }
                Ok(())
            }
        }
    }

    /// Reads a single 4 KiB logical block `lba`, verifying integrity via `verify`
    /// and transparently reconstructing & healing from mirrors/parity on bitrot
    /// or device error (writing repairs back when `allow_heal` is `true`).
    pub fn read_block_verified<F>(
        &self,
        lba: u64,
        allow_heal: bool,
        verify: F,
    ) -> io::Result<[u8; BLOCK_SIZE]>
    where
        F: Fn(&[u8; BLOCK_SIZE]) -> bool,
    {
        if lba >= self.logical_blocks() {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let (row_off, shard_idx) = self.map_lba(lba);
        match self.profile {
            RaidProfile::Single => {
                let mut buf = [0u8; BLOCK_SIZE];
                self.devices[0].read_at(row_off, &mut buf)?;
                if !verify(&buf) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "block checksum mismatch on single device",
                    ));
                }
                Ok(buf)
            }
            RaidProfile::Mirror => {
                let mut good: Option<[u8; BLOCK_SIZE]> = None;
                let mut bad_devs = Vec::new();
                for (i, d) in self.devices.iter().enumerate() {
                    let mut buf = [0u8; BLOCK_SIZE];
                    match d.read_at(row_off, &mut buf) {
                        Ok(()) if verify(&buf) => {
                            if good.is_none() {
                                good = Some(buf);
                            }
                        }
                        Ok(()) => bad_devs.push(i),
                        Err(_) => {}
                    }
                }
                let Some(clean) = good else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "all mirror replicas failed checksum or I/O",
                    ));
                };
                if allow_heal {
                    for i in bad_devs {
                        if self.devices[i].write_at(row_off, &clean).is_ok() {
                            self.healed_shards.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                Ok(clean)
            }
            RaidProfile::Erasure { data: k, parity: m } => {
                // Fast path: read the direct data shard first.
                let mut direct = [0u8; BLOCK_SIZE];
                if self.devices[shard_idx].read_at(row_off, &mut direct).is_ok() && verify(&direct) {
                    return Ok(direct);
                }
                // Degraded / bitrot path: fetch all k + m shards in the stripe row and search
                // for a valid k-shard reconstruction whose target block passes `verify`.
                let codec = self.codec.as_ref().unwrap();
                let mut all: Vec<Option<Vec<u8>>> = Vec::with_capacity(k + m);
                for dev in &self.devices {
                    let mut b = vec![0u8; BLOCK_SIZE];
                    all.push(dev.read_at(row_off, &mut b).ok().map(|()| b));
                }
                let clean_data = self.recover_erasure_row(codec, &all, shard_idx, &verify)?;
                let target: [u8; BLOCK_SIZE] = clean_data[shard_idx].as_slice().try_into().unwrap();
                if allow_heal {
                    self.heal_erasure_row(codec, row_off, &all, &clean_data);
                }
                Ok(target)
            }
        }
    }

    /// Fast specialized variant of [`StoragePool::read_blocks_verified_into`] verifying
    /// every 4 KiB block against `expected_crcs` using batched hardware CRC-32C (zero per-block
    /// closure or feature-dispatch overhead) in L2-resident 256 KiB tiles.
    pub fn read_blocks_verified_crcs_into(
        &self,
        start_lba: u64,
        dst: &mut [u8],
        expected_crcs: &[u32],
        allow_heal: bool,
    ) -> io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let nblocks = dst.len() / BLOCK_SIZE;
        if dst.len() % BLOCK_SIZE != 0 || expected_crcs.len() != nblocks {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid buffer or expected_crcs length",
            ));
        }
        if start_lba
            .checked_add(nblocks as u64)
            .is_none_or(|e| e > self.logical_blocks())
        {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        if matches!(self.profile, RaidProfile::Single | RaidProfile::Mirror) {
            const TILE_BLOCKS: usize = 128; // 512 KiB per tile -> halves pread syscalls while staying L2-hot!
            let (base_off, _) = self.map_lba(start_lba);
            let mut bad_blocks = Vec::new();
            let mut blk_pos = 0usize;
            let mut io_ok = true;
            while blk_pos < nblocks {
                let take = (nblocks - blk_pos).min(TILE_BLOCKS);
                let byte_off = blk_pos * BLOCK_SIZE;
                let tile = &mut dst[byte_off..byte_off + take * BLOCK_SIZE];
                if self.devices[0].read_at(base_off + byte_off as u64, tile).is_err() {
                    io_ok = false;
                    break;
                }
                crate::checksum::verify_blocks_crc32c_4k(
                    tile,
                    &expected_crcs[blk_pos..blk_pos + take],
                    blk_pos,
                    &mut bad_blocks,
                );
                blk_pos += take;
            }
            if io_ok {
                if bad_blocks.is_empty() {
                    return Ok(());
                }
                for i in bad_blocks {
                    let exp = expected_crcs[i];
                    let clean = self.read_block_verified(start_lba + i as u64, allow_heal, |b| {
                        crate::checksum::crc32c(b) == exp
                    })?;
                    dst[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE].copy_from_slice(&clean);
                }
                return Ok(());
            }
        }
        self.read_blocks_verified_into(start_lba, dst, allow_heal, |i, blk| {
            crate::checksum::crc32c(blk) == expected_crcs[i]
        })
    }

    /// Reads an entire contiguous extent (`start_lba .. start_lba + nblocks`) directly into
    /// caller-provided `dst` (`dst.len() == nblocks * BLOCK_SIZE`), verifying every 4 KiB block
    /// independently with `verify_block(blk_idx, &block)` and self-healing degraded/corrupted
    /// shards on the fly without intermediate buffer allocation or copying.
    pub fn read_blocks_verified_into<F>(
        &self,
        start_lba: u64,
        dst: &mut [u8],
        allow_heal: bool,
        verify_block: F,
    ) -> io::Result<()>
    where
        F: Fn(usize, &[u8; BLOCK_SIZE]) -> bool,
    {
        if dst.is_empty() {
            return Ok(());
        }
        if dst.len() % BLOCK_SIZE != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read_blocks_verified_into buffer must be a multiple of 4 KiB",
            ));
        }
        let nblocks = dst.len() / BLOCK_SIZE;
        if start_lba
            .checked_add(nblocks as u64)
            .is_none_or(|e| e > self.logical_blocks())
        {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        // Fast L2-cache-hot tiled path for Single & Mirror: reads and CRC-verifies in 256 KiB
        // (64-block) tiles so data stays hot in L1/L2 cache across all cores during verification!
        if matches!(self.profile, RaidProfile::Single | RaidProfile::Mirror) {
            const TILE_BLOCKS: usize = 128; // 512 KiB per tile -> halves pread syscalls while staying L2-hot!
            let (base_off, _) = self.map_lba(start_lba);
            let mut bad_blocks = Vec::new();
            let mut blk_pos = 0usize;
            let mut io_ok = true;
            while blk_pos < nblocks {
                let take = (nblocks - blk_pos).min(TILE_BLOCKS);
                let byte_off = blk_pos * BLOCK_SIZE;
                let tile = &mut dst[byte_off..byte_off + take * BLOCK_SIZE];
                if self.devices[0].read_at(base_off + byte_off as u64, tile).is_err() {
                    io_ok = false;
                    break;
                }
                for (j, blk) in tile.as_chunks::<BLOCK_SIZE>().0.iter().enumerate() {
                    let idx = blk_pos + j;
                    if !verify_block(idx, blk) {
                        bad_blocks.push(idx);
                    }
                }
                blk_pos += take;
            }
            if io_ok {
                if bad_blocks.is_empty() {
                    return Ok(());
                }
                for i in bad_blocks {
                    let clean = self.read_block_verified(start_lba + i as u64, allow_heal, |b| {
                        verify_block(i, b)
                    })?;
                    dst[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE].copy_from_slice(&clean);
                }
                return Ok(());
            }
        }

        // Fast bulk path for stripe-aligned Erasure reads.
        let fast_ok = match self.profile {
            RaidProfile::Single | RaidProfile::Mirror => false,
            RaidProfile::Erasure { data: k, .. } if start_lba % (k as u64) == 0 && nblocks >= k => {
                let stripes = nblocks.div_ceil(k);
                let dev_bytes = stripes * BLOCK_SIZE;
                let (base_off, _) = self.map_lba(start_lba);
                let mut shard_bufs: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; dev_bytes]).collect();
                let mut all_ok = true;
                for c in 0..k {
                    if self.devices[c].read_at(base_off, &mut shard_bufs[c]).is_err() {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    for s in 0..stripes {
                        for c in 0..k {
                            let blk_idx = s * k + c;
                            if blk_idx < nblocks {
                                dst[blk_idx * BLOCK_SIZE..(blk_idx + 1) * BLOCK_SIZE]
                                    .copy_from_slice(&shard_bufs[c][s * BLOCK_SIZE..(s + 1) * BLOCK_SIZE]);
                            }
                        }
                    }
                    true
                } else {
                    false
                }
            }
            RaidProfile::Erasure { .. } => false,
        };
        if fast_ok {
            let mut bad_blocks = Vec::new();
            for (i, blk) in dst.as_chunks::<BLOCK_SIZE>().0.iter().enumerate() {
                if !verify_block(i, blk) {
                    bad_blocks.push(i);
                }
            }
            if bad_blocks.is_empty() {
                return Ok(());
            }
            for i in bad_blocks {
                let clean = self.read_block_verified(start_lba + i as u64, allow_heal, |b| {
                    verify_block(i, b)
                })?;
                dst[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE].copy_from_slice(&clean);
            }
            return Ok(());
        }
        for i in 0..nblocks {
            let clean = self.read_block_verified(start_lba + i as u64, allow_heal, |b| {
                verify_block(i, b)
            })?;
            dst[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE].copy_from_slice(&clean);
        }
        Ok(())
    }

    /// Reads an entire contiguous extent (`start_lba .. start_lba + nblocks`), verifying
    /// every 4 KiB block independently with `verify_block(blk_idx, &block)` and self-healing
    /// any degraded or corrupted shards on the fly.
    pub fn read_blocks_verified<F>(
        &self,
        start_lba: u64,
        nblocks: usize,
        allow_heal: bool,
        verify_block: F,
    ) -> io::Result<Vec<u8>>
    where
        F: Fn(usize, &[u8; BLOCK_SIZE]) -> bool,
    {
        if nblocks == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; nblocks * BLOCK_SIZE];
        self.read_blocks_verified_into(start_lba, &mut out, allow_heal, verify_block)?;
        Ok(out)
    }

    /// Scrubs every replica/parity shard of stripe row containing `lba`, healing any
    /// silently corrupted data or parity shard (even parity bitrot that reads wouldn't hit!).
    pub fn scrub_stripe<F>(&self, stripe_start_lba: u64, verify_block: F) -> io::Result<u64>
    where
        F: Fn(usize, &[u8; BLOCK_SIZE]) -> bool,
    {
        let (row_off, _) = self.map_lba(stripe_start_lba);
        match self.profile {
            RaidProfile::Single => {
                let mut b = [0u8; BLOCK_SIZE];
                self.devices[0].read_at(row_off, &mut b)?;
                if !verify_block(0, &b) {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "unrecoverable bitrot"));
                }
                Ok(0)
            }
            RaidProfile::Mirror => {
                let before = self.healed_shards();
                let _ = self.read_block_verified(stripe_start_lba, true, |b| verify_block(0, b))?;
                Ok(self.healed_shards() - before)
            }
            RaidProfile::Erasure { data: k, parity: m } => {
                let codec = self.codec.as_ref().unwrap();
                let mut all: Vec<Option<Vec<u8>>> = Vec::with_capacity(k + m);
                for dev in &self.devices {
                    let mut b = vec![0u8; BLOCK_SIZE];
                    all.push(dev.read_at(row_off, &mut b).ok().map(|()| b));
                }
                let check_all = |cand: &[Vec<u8>]| -> bool {
                    (0..k).all(|c| {
                        let arr: &[u8; BLOCK_SIZE] = cand[c].as_slice().try_into().unwrap();
                        verify_block(c, arr)
                    })
                };
                let clean = self.recover_erasure_row_full(codec, &all, check_all)?;
                let before = self.healed_shards();
                self.heal_erasure_row(codec, row_off, &all, &clean);
                Ok(self.healed_shards() - before)
            }
        }
    }

    /// Rebuilds replacement device `dev_idx` across all `live_stripes` (`stripe_start_lba`s).
    pub fn rebuild_device<F>(
        &self,
        dev_idx: usize,
        live_stripes: &[u64],
        verify_stripe: F,
    ) -> io::Result<u64>
    where
        F: Fn(u64, usize, &[u8; BLOCK_SIZE]) -> bool,
    {
        if dev_idx >= self.devices.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "device index out of range"));
        }
        let mut rebuilt = 0u64;
        match self.profile {
            RaidProfile::Single => {
                return Err(io::Error::other("cannot rebuild single-device pool without redundancy"));
            }
            RaidProfile::Mirror => {
                for &lba in live_stripes {
                    let (row_off, _) = self.map_lba(lba);
                    let mut good = None;
                    for (i, d) in self.devices.iter().enumerate() {
                        if i == dev_idx {
                            continue;
                        }
                        let mut b = [0u8; BLOCK_SIZE];
                        if d.read_at(row_off, &mut b).is_ok() && verify_stripe(lba, 0, &b) {
                            good = Some(b);
                            break;
                        }
                    }
                    let clean = good.ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "no intact mirror replica for rebuild")
                    })?;
                    self.devices[dev_idx].write_at(row_off, &clean)?;
                    rebuilt += 1;
                }
            }
            RaidProfile::Erasure { data: k, parity: m } => {
                let codec = self.codec.as_ref().unwrap();
                for &lba in live_stripes {
                    let (row_off, _) = self.map_lba(lba);
                    let mut all: Vec<Option<Vec<u8>>> = Vec::with_capacity(k + m);
                    for (i, dev) in self.devices.iter().enumerate() {
                        if i == dev_idx {
                            all.push(None);
                        } else {
                            let mut b = vec![0u8; BLOCK_SIZE];
                            all.push(dev.read_at(row_off, &mut b).ok().map(|()| b));
                        }
                    }
                    let clean = self.recover_erasure_row_full(codec, &all, |cand| {
                        (0..k).all(|c| {
                            let arr: &[u8; BLOCK_SIZE] = cand[c].as_slice().try_into().unwrap();
                            verify_stripe(lba, c, arr)
                        })
                    })?;
                    let bytes = if dev_idx < k {
                        clean[dev_idx].clone()
                    } else {
                        let refs: Vec<&[u8]> = clean.iter().map(Vec::as_slice).collect();
                        codec.encode(&refs)[dev_idx - k].clone()
                    };
                    self.devices[dev_idx].write_at(row_off, &bytes)?;
                    rebuilt += 1;
                }
            }
        }
        self.devices[dev_idx].flush()?;
        Ok(rebuilt)
    }

    fn recover_erasure_row<F>(
        &self,
        codec: &RsCodec,
        all: &[Option<Vec<u8>>],
        target_shard: usize,
        verify: &F,
    ) -> io::Result<Vec<Vec<u8>>>
    where
        F: Fn(&[u8; BLOCK_SIZE]) -> bool,
    {
        self.recover_erasure_row_full(codec, all, |cand| {
            let arr: &[u8; BLOCK_SIZE] = cand[target_shard].as_slice().try_into().unwrap();
            verify(arr)
        })
    }

    fn recover_erasure_row_full<F>(
        &self,
        codec: &RsCodec,
        all: &[Option<Vec<u8>>],
        check: F,
    ) -> io::Result<Vec<Vec<u8>>>
    where
        F: Fn(&[Vec<u8>]) -> bool,
    {
        let k = codec.k;
        let present: Vec<usize> =
            all.iter().enumerate().filter_map(|(i, s)| s.is_some().then_some(i)).collect();
        if present.len() < k {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "fewer than k intact shards"));
        }
        // Try all k-subsets of `present` (bounded budget handles arbitrary m cleanly).
        let mut chosen = Vec::with_capacity(k);
        let mut budget = 4096usize;
        fn dfs<F>(
            codec: &RsCodec,
            present: &[usize],
            start: usize,
            need: usize,
            all: &[Option<Vec<u8>>],
            chosen: &mut Vec<usize>,
            budget: &mut usize,
            check: &F,
        ) -> Option<Vec<Vec<u8>>>
        where
            F: Fn(&[Vec<u8>]) -> bool,
        {
            if need == 0 {
                if *budget == 0 {
                    return None;
                }
                *budget -= 1;
                let mut trial = vec![None; all.len()];
                for &idx in chosen.iter() {
                    trial[idx] = all[idx].clone();
                }
                let cand = codec.reconstruct_data(&trial, BLOCK_SIZE)?;
                return check(&cand).then_some(cand);
            }
            let max_i = present.len().saturating_sub(need);
            for i in start..=max_i {
                if *budget == 0 {
                    return None;
                }
                chosen.push(present[i]);
                if let Some(hit) = dfs(codec, present, i + 1, need - 1, all, chosen, budget, check) {
                    return Some(hit);
                }
                chosen.pop();
            }
            None
        }
        dfs(codec, &present, 0, k, all, &mut chosen, &mut budget, &check)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "unrecoverable stripe corruption"))
    }

    fn heal_erasure_row(
        &self,
        codec: &RsCodec,
        row_off: u64,
        observed: &[Option<Vec<u8>>],
        clean_data: &[Vec<u8>],
    ) {
        for (d, clean) in clean_data.iter().enumerate() {
            if observed[d].as_deref() != Some(clean.as_slice())
                && self.devices[d].write_at(row_off, clean).is_ok()
            {
                self.healed_shards.fetch_add(1, Ordering::Relaxed);
            }
        }
        let refs: Vec<&[u8]> = clean_data.iter().map(Vec::as_slice).collect();
        let parity = codec.encode(&refs);
        for (r, expected_p) in parity.iter().enumerate() {
            let z = codec.k + r;
            if observed[z].as_deref() != Some(expected_p.as_slice())
                && self.devices[z].write_at(row_off, expected_p).is_ok()
            {
                self.healed_shards.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Trims freed stripe-aligned blocks across devices.
    pub fn trim_blocks(&self, start_lba: u64, nblocks: u64) -> io::Result<()> {
        if nblocks == 0 {
            return Ok(());
        }
        let k = self.profile.data_width() as u64;
        if start_lba % k != 0 || nblocks % k != 0 {
            return Ok(());
        }
        let (off, _) = self.map_lba(start_lba);
        let len = (nblocks / k) * BLOCK_SIZE as u64;
        for d in &self.devices {
            let _ = d.trim(off, len);
        }
        Ok(())
    }

    /// Flushes all healthy devices in the pool.
    pub fn flush(&self) -> io::Result<()> {
        let mut ok = 0usize;
        for d in &self.devices {
            if d.flush().is_ok() {
                ok += 1;
            }
        }
        let need = match self.profile {
            RaidProfile::Single => 1,
            RaidProfile::Mirror => 1,
            RaidProfile::Erasure { data, .. } => data,
        };
        if ok < need {
            return Err(io::Error::other("storage pool lost flush quorum"));
        }
        Ok(())
    }

    /// Resizes every device in the pool to hold `new_logical_blocks` (plus superblock margins).
    pub fn resize_logical(&self, new_logical_blocks: u64) -> io::Result<()> {
        let k = self.profile.data_width() as u64;
        if new_logical_blocks == 0 || new_logical_blocks % k != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "new_logical_blocks must be non-zero and stripe-aligned",
            ));
        }
        let per_dev_data = (new_logical_blocks / k) * BLOCK_SIZE as u64;
        let new_raw = DATA_REGION_START + per_dev_data + DATA_REGION_TAIL_RESERVE;
        for d in &self.devices {
            d.resize(new_raw)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checksum::crc32c;
    use crate::device::MemDevice;

    #[test]
    fn rs_erasure_heals_two_corrupt_or_failed_shards() {
        let devs: Vec<MemDevice> = (0..6).map(|_| MemDevice::new(512 * 1024)).collect();
        let pool = StoragePool::new(devs.clone(), RaidProfile::Erasure { data: 4, parity: 2 }).unwrap();
        let payload: Vec<u8> = (0..4 * BLOCK_SIZE).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
        let crcs: Vec<u32> = payload.chunks_exact(BLOCK_SIZE).map(crc32c).collect();
        pool.write_blocks(0, &payload).unwrap();
        pool.flush().unwrap();

        // Fail device 0 and silently corrupt device 2: 4+2 RS must recover & heal device 2!
        devs[0].set_failed(true);
        devs[2].corrupt_byte(DATA_REGION_START + 100, 0xFF);
        let got = pool
            .read_blocks_verified(0, 4, true, |i, blk| crc32c(blk) == crcs[i])
            .unwrap();
        assert_eq!(got, payload);
        assert!(pool.healed_shards() >= 1);

        // Restore device 0 (blank/stale) and rebuild it cleanly from surviving shards!
        devs[0].set_failed(false);
        devs[0].corrupt_byte(DATA_REGION_START, 0xAA);
        pool.rebuild_device(0, &[0], |_, idx, blk| crc32c(blk) == crcs[idx]).unwrap();
        devs[4].set_failed(true);
        devs[5].set_failed(true);
        let verify = pool
            .read_blocks_verified(0, 4, false, |i, blk| crc32c(blk) == crcs[i])
            .unwrap();
        assert_eq!(verify, payload);
    }
}
