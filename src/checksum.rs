//! Hardware-accelerated CRC-32C (Castagnoli) and RFC 7693 BLAKE2s-256.
//!
//! StrataFS uses two complementary integrity primitives:
//! - **CRC-32C** for fast wire/block framing and 4 KiB data-leaf verification
//!   (Castagnoli polynomial `0x82F63B78`, matching XFS v5 `xfs_cksum`), using
//!   4-way pipelined ARMv8 / x86_64 hardware CRC instructions combined via
//!   exact `GF(2)[x]/(P(x))` linear shift operators, with a slicing-by-8 fallback.
//! - **BLAKE2s-256** (RFC 7693) for collision-resistant Merkle tree node hashes,
//!   snapshot root digests, content-addressed deduplication fingerprints, and
//!   key derivation — with fully unrolled scalar compression and 4-way transversal
//!   ARM64 NEON SIMD (`blake2s_4x`), zero external dependencies.

const CRC32C_POLY: u32 = 0x82F6_3B78;

const fn make_crc_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if (c & 1) != 0 { (c >> 1) ^ CRC32C_POLY } else { c >> 1 };
            b += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut j = 0;
        while j < 256 {
            let prev = t[k - 1][j];
            t[k][j] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            j += 1;
        }
        k += 1;
    }
    t
}

static CRC_TABLES: [[u32; 256]; 8] = make_crc_tables();

// ---------------------------------------------------------------------------
// GF(2)[x]/(P_Castagnoli(x)) Linear Shift Operator T_{1024} for 4-Way Parallel CRC-32C
// ---------------------------------------------------------------------------

/// Applies a 32x32 binary matrix `mat` (column-major: `mat[i]` = image of `1 << i`) to `vec`.
const fn gf2_mat_vec(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut acc = 0u32;
    let mut i = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            acc ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    acc
}

/// Multiplies two 32x32 binary matrices (`a * b`) over `GF(2)`.
const fn gf2_mat_mul(a: &[u32; 32], b: &[u32; 32]) -> [u32; 32] {
    let mut out = [0u32; 32];
    let mut i = 0usize;
    while i < 32 {
        out[i] = gf2_mat_vec(a, b[i]);
        i += 1;
    }
    out
}

/// Builds the 32x32 linear operator advancing raw CRC-32C state by `zero_bits` zero bits.
const fn build_crc_shift_bits_matrix(mut zero_bits: usize) -> [u32; 32] {
    let mut base = [0u32; 32];
    base[0] = CRC32C_POLY;
    let mut i = 1usize;
    while i < 32 {
        base[i] = 1u32 << (i - 1);
        i += 1;
    }
    let mut res = [0u32; 32];
    let mut j = 0usize;
    while j < 32 {
        res[j] = 1u32 << j;
        j += 1;
    }
    while zero_bits > 0 {
        if (zero_bits & 1) != 0 {
            res = gf2_mat_mul(&base, &res);
        }
        base = gf2_mat_mul(&base, &base);
        zero_bits >>= 1;
    }
    res
}

/// Builds the 32x32 linear operator advancing raw CRC-32C state by `zero_bytes` zero bytes.
const fn build_crc_shift_matrix(zero_bytes: usize) -> [u32; 32] {
    build_crc_shift_bits_matrix(zero_bytes * 8)
}

/// Computes the exact 32-bit reflected `pmull` shift constant `K_L` such that
/// `__crc32cd(0, vmull_p64(c as u64, K_L as u64) as u64) == T_L(c)` over `GF(2)[x]/(P_Castagnoli)`.
#[cfg(target_arch = "aarch64")]
const fn build_pmull_shift_const(zero_bytes: usize) -> u64 {
    let mat = build_crc_shift_bits_matrix(zero_bytes * 8 - 33);
    gf2_mat_vec(&mat, 1u32 << 31) as u64
}

#[cfg(target_arch = "aarch64")]
const PMULL_K_1024: u64 = build_pmull_shift_const(1024);
#[cfg(target_arch = "aarch64")]
const PMULL_K_2048: u64 = build_pmull_shift_const(2048);
#[cfg(target_arch = "aarch64")]
const PMULL_K_3072: u64 = build_pmull_shift_const(3072);

/// Expands a 32x32 binary linear operator into 4x256-entry L1-resident byte lookup tables.
/// By `GF(2)` linearity: `T(c) = tbl[0][c0] ^ tbl[1][c1] ^ tbl[2][c2] ^ tbl[3][c3]`.
const fn build_shift_table(zero_bytes: usize) -> [[u32; 256]; 4] {
    let mat = build_crc_shift_matrix(zero_bytes);
    let mut tbl = [[0u32; 256]; 4];
    let mut byte_idx = 0usize;
    while byte_idx < 4 {
        let mut v = 0usize;
        while v < 256 {
            tbl[byte_idx][v] = gf2_mat_vec(&mat, (v as u32) << (byte_idx * 8));
            v += 1;
        }
        byte_idx += 1;
    }
    tbl
}

static CRC_SHIFT_1024: [[u32; 256]; 4] = build_shift_table(1024);

#[inline(always)]
fn crc_shift_1024(c: u32) -> u32 {
    CRC_SHIFT_1024[0][(c & 0xFF) as usize]
        ^ CRC_SHIFT_1024[1][((c >> 8) & 0xFF) as usize]
        ^ CRC_SHIFT_1024[2][((c >> 16) & 0xFF) as usize]
        ^ CRC_SHIFT_1024[3][(c >> 24) as usize]
}

/// Computes CRC-32C over `data`.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_append(0, data)
}

/// Extends an existing CRC-32C `seed` with `data`.
#[inline]
pub fn crc32c_append(seed: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if data.len() >= 4096
            && std::arch::is_aarch64_feature_detected!("crc")
            && std::arch::is_aarch64_feature_detected!("aes")
        {
            // SAFETY: CPU features `crc` and `aes` (providing `pmull`) verified at runtime.
            return unsafe { crc32c_aarch64_pmull(seed, data) };
        }
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: CPU feature `crc` verified via runtime feature detection.
            return unsafe { crc32c_aarch64(seed, data) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: CPU feature `sse4.2` verified via runtime feature detection.
            return unsafe { crc32c_x86_64(seed, data) };
        }
    }
    crc32c_sw(seed, data)
}

/// Computes CRC-32C for every 4096-byte block in `data` in a single hardware-dispatched pass
/// (eliminating per-block feature detection and call overhead).
pub fn crc32c_blocks_4k(data: &[u8]) -> Vec<u32> {
    let n = data.len() / 4096;
    let mut out = Vec::with_capacity(n);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc")
            && std::arch::is_aarch64_feature_detected!("aes")
        {
            // SAFETY: CPU features `crc` and `aes` (pmull) verified once for entire batch.
            unsafe {
                crc32c_blocks_4k_aarch64_pmull(data, &mut out);
            }
            return out;
        }
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: CPU feature `crc` verified once for entire batch.
            unsafe {
                for blk in data.chunks_exact(4096) {
                    out.push(crc32c_aarch64(0, blk));
                }
            }
            return out;
        }
    }
    for blk in data.chunks_exact(4096) {
        out.push(crc32c(blk));
    }
    out
}

/// Verifies every 4096-byte block in `data` against `expected`, pushing `base_idx + i`
/// into `bad_out` for any mismatch — single hardware dispatch, zero per-block closure overhead.
pub fn verify_blocks_crc32c_4k(
    data: &[u8],
    expected: &[u32],
    base_idx: usize,
    bad_out: &mut Vec<usize>,
) {
    debug_assert_eq!(data.len(), expected.len() * 4096);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc")
            && std::arch::is_aarch64_feature_detected!("aes")
        {
            // SAFETY: CPU features `crc` and `aes` (pmull) verified once for entire tile.
            unsafe {
                verify_blocks_4k_aarch64_pmull(data, expected, base_idx, bad_out);
            }
            return;
        }
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: CPU feature `crc` verified once for entire tile.
            unsafe {
                for (i, blk) in data.chunks_exact(4096).enumerate() {
                    if crc32c_aarch64(0, blk) != expected[i] {
                        bad_out.push(base_idx + i);
                    }
                }
            }
            return;
        }
    }
    for (i, blk) in data.chunks_exact(4096).enumerate() {
        if crc32c(blk) != expected[i] {
            bad_out.push(base_idx + i);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc,aes")]
#[inline]
unsafe fn crc32c_4k_block_pmull(seed_inv: u32, p: *const u8) -> u32 {
    use std::arch::aarch64::{__crc32cd, vmull_p64};
    let mut c0 = seed_inv;
    let mut c1 = 0u32;
    let mut c2 = 0u32;
    let mut c3 = 0u32;
    let mut off = 0usize;
    while off < 1024 {
        // SAFETY: caller guarantees `p` points to at least 4096 readable bytes.
        unsafe {
            let w0 = p.add(off).cast::<u64>().read_unaligned().to_le();
            let w1 = p.add(1024 + off).cast::<u64>().read_unaligned().to_le();
            let w2 = p.add(2048 + off).cast::<u64>().read_unaligned().to_le();
            let w3 = p.add(3072 + off).cast::<u64>().read_unaligned().to_le();
            c0 = __crc32cd(c0, w0);
            c1 = __crc32cd(c1, w1);
            c2 = __crc32cd(c2, w2);
            c3 = __crc32cd(c3, w3);
        }
        off += 8;
    }
    // 3 independent carryless polynomial multiplications in GF(2)[x] executed in parallel!
    let p0 = vmull_p64(c0 as u64, PMULL_K_3072) as u64;
    let p1 = vmull_p64(c1 as u64, PMULL_K_2048) as u64;
    let p2 = vmull_p64(c2 as u64, PMULL_K_1024) as u64;
    __crc32cd(0, p0 ^ p1 ^ p2) ^ c3
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc,aes")]
unsafe fn crc32c_aarch64_pmull(seed: u32, mut data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32cw};
    let mut c = !seed;
    while data.len() >= 4096 {
        c = unsafe { crc32c_4k_block_pmull(c, data.as_ptr()) };
        data = &data[4096..];
    }
    let (chunks, tail) = data.as_chunks::<8>();
    for ch in chunks {
        c = __crc32cd(c, u64::from_le_bytes(*ch));
    }
    let (w4, rem) = tail.as_chunks::<4>();
    for ch in w4 {
        c = __crc32cw(c, u32::from_le_bytes(*ch));
    }
    for &b in rem {
        c = __crc32cb(c, b);
    }
    !c
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc,aes")]
unsafe fn crc32c_blocks_4k_aarch64_pmull(data: &[u8], out: &mut Vec<u32>) {
    let n = data.len() / 4096;
    let base = data.as_ptr();
    for i in 0..n {
        // SAFETY: `i * 4096 + 4096 <= data.len()`.
        let c = unsafe { crc32c_4k_block_pmull(!0u32, base.add(i * 4096)) };
        out.push(!c);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc,aes")]
unsafe fn verify_blocks_4k_aarch64_pmull(
    data: &[u8],
    expected: &[u32],
    base_idx: usize,
    bad_out: &mut Vec<usize>,
) {
    let n = expected.len();
    let base = data.as_ptr();
    for i in 0..n {
        // SAFETY: caller ensures `data.len() == expected.len() * 4096`.
        let c = !unsafe { crc32c_4k_block_pmull(!0u32, base.add(i * 4096)) };
        if c != expected[i] {
            bad_out.push(base_idx + i);
        }
    }
}

/// Pure software slicing-by-8 CRC-32C.
pub fn crc32c_sw(seed: u32, data: &[u8]) -> u32 {
    let mut c = !seed;
    let (chunks, tail) = data.as_chunks::<8>();
    for ch in chunks {
        let lo = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) ^ c;
        let hi = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
        c = CRC_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC_TABLES[4][(lo >> 24) as usize]
            ^ CRC_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC_TABLES[0][(hi >> 24) as usize];
    }
    for &b in tail {
        c = (c >> 8) ^ CRC_TABLES[0][((c as u8) ^ b) as usize];
    }
    !c
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_aarch64(seed: u32, mut data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32cw};
    let mut c = !seed;

    // 4-way ILP pipelined path for every 4096-byte page (4 x 1024-byte lanes).
    // Breaks the 2-cycle serial dependency chain of `crc32cx` into 4 independent pipelines,
    // then combines lanes via exact Horner evaluation of linear operator T_{1024}.
    while data.len() >= 4096 {
        let mut c0 = c;
        let mut c1 = 0u32;
        let mut c2 = 0u32;
        let mut c3 = 0u32;
        let p = data.as_ptr();
        let mut off = 0usize;
        while off < 1024 {
            // SAFETY: `data.len() >= 4096` and `off + 8 <= 1024`, so all 4 offsets are in bounds.
            unsafe {
                let w0 = p.add(off).cast::<u64>().read_unaligned().to_le();
                let w1 = p.add(1024 + off).cast::<u64>().read_unaligned().to_le();
                let w2 = p.add(2048 + off).cast::<u64>().read_unaligned().to_le();
                let w3 = p.add(3072 + off).cast::<u64>().read_unaligned().to_le();
                c0 = __crc32cd(c0, w0);
                c1 = __crc32cd(c1, w1);
                c2 = __crc32cd(c2, w2);
                c3 = __crc32cd(c3, w3);
            }
            off += 8;
        }
        c = crc_shift_1024(crc_shift_1024(crc_shift_1024(c0) ^ c1) ^ c2) ^ c3;
        data = &data[4096..];
    }

    let (chunks, tail) = data.as_chunks::<8>();
    for ch in chunks {
        c = __crc32cd(c, u64::from_le_bytes(*ch));
    }
    let (w4, rem) = tail.as_chunks::<4>();
    for ch in w4 {
        c = __crc32cw(c, u32::from_le_bytes(*ch));
    }
    for &b in rem {
        c = __crc32cb(c, b);
    }
    !c
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_x86_64(seed: u32, mut data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u32, _mm_crc32_u64};
    let mut c32 = !seed;
    while data.len() >= 4096 {
        let mut c0 = c32 as u64;
        let mut c1 = 0u64;
        let mut c2 = 0u64;
        let mut c3 = 0u64;
        let p = data.as_ptr();
        let mut off = 0usize;
        while off < 1024 {
            unsafe {
                c0 = _mm_crc32_u64(c0, p.add(off).cast::<u64>().read_unaligned().to_le());
                c1 = _mm_crc32_u64(c1, p.add(1024 + off).cast::<u64>().read_unaligned().to_le());
                c2 = _mm_crc32_u64(c2, p.add(2048 + off).cast::<u64>().read_unaligned().to_le());
                c3 = _mm_crc32_u64(c3, p.add(3072 + off).cast::<u64>().read_unaligned().to_le());
            }
            off += 8;
        }
        c32 = crc_shift_1024(crc_shift_1024(crc_shift_1024(c0 as u32) ^ (c1 as u32)) ^ (c2 as u32))
            ^ (c3 as u32);
        data = &data[4096..];
    }
    let mut c = c32 as u64;
    let (chunks, tail) = data.as_chunks::<8>();
    for ch in chunks {
        c = _mm_crc32_u64(c, u64::from_le_bytes(*ch));
    }
    c32 = c as u32;
    let (w4, rem) = tail.as_chunks::<4>();
    for ch in w4 {
        c32 = _mm_crc32_u32(c32, u32::from_le_bytes(*ch));
    }
    for &b in rem {
        c32 = _mm_crc32_u8(c32, b);
    }
    !c32
}

// ---------------------------------------------------------------------------
// RFC 7693 BLAKE2s-256 (32-byte cryptographic digest)
// ---------------------------------------------------------------------------

/// 32-byte BLAKE2s-256 digest used for Merkle roots, block authentication, and dedup.
pub type Hash256 = [u8; 32];

/// All-zero sentinel hash representing an empty tree or unallocated subtree.
pub const ZERO_HASH: Hash256 = [0u8; 32];

const BLAKE2S_IV: [u32; 8] = [
    0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
    0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
];

/// Streaming RFC 7693 BLAKE2s-256 hasher.
#[derive(Clone)]
pub struct Blake2s {
    h: [u32; 8],
    t: u64,
    buf: [u8; 64],
    buflen: usize,
}

impl Default for Blake2s {
    fn default() -> Self {
        Self::new()
    }
}

macro_rules! blake2s_g {
    ($v:expr, $a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {
        $v[$a] = $v[$a].wrapping_add($v[$b]).wrapping_add($x);
        $v[$d] = ($v[$d] ^ $v[$a]).rotate_right(16);
        $v[$c] = $v[$c].wrapping_add($v[$d]);
        $v[$b] = ($v[$b] ^ $v[$c]).rotate_right(12);
        $v[$a] = $v[$a].wrapping_add($v[$b]).wrapping_add($y);
        $v[$d] = ($v[$d] ^ $v[$a]).rotate_right(8);
        $v[$c] = $v[$c].wrapping_add($v[$d]);
        $v[$b] = ($v[$b] ^ $v[$c]).rotate_right(7);
    };
}

macro_rules! blake2s_round {
    ($v:expr, $m:expr, $s0:expr, $s1:expr, $s2:expr, $s3:expr, $s4:expr, $s5:expr, $s6:expr, $s7:expr,
     $s8:expr, $s9:expr, $s10:expr, $s11:expr, $s12:expr, $s13:expr, $s14:expr, $s15:expr) => {
        blake2s_g!($v, 0, 4, 8, 12, $m[$s0], $m[$s1]);
        blake2s_g!($v, 1, 5, 9, 13, $m[$s2], $m[$s3]);
        blake2s_g!($v, 2, 6, 10, 14, $m[$s4], $m[$s5]);
        blake2s_g!($v, 3, 7, 11, 15, $m[$s6], $m[$s7]);
        blake2s_g!($v, 0, 5, 10, 15, $m[$s8], $m[$s9]);
        blake2s_g!($v, 1, 6, 11, 12, $m[$s10], $m[$s11]);
        blake2s_g!($v, 2, 7, 8, 13, $m[$s12], $m[$s13]);
        blake2s_g!($v, 3, 4, 9, 14, $m[$s14], $m[$s15]);
    };
}

impl Blake2s {
    /// Creates an unkeyed 256-bit BLAKE2s hasher.
    #[inline]
    pub fn new() -> Self {
        Self::new_keyed(&[])
    }

    /// Creates a keyed 256-bit BLAKE2s hasher (`key.len() <= 32`).
    #[inline]
    pub fn new_keyed(key: &[u8]) -> Self {
        assert!(key.len() <= 32, "BLAKE2s key must be at most 32 bytes");
        let mut h = BLAKE2S_IV;
        // Parameter block word 0: digest_len=32, key_len, fanout=1, depth=1.
        h[0] ^= 0x0101_0000 ^ ((key.len() as u32) << 8) ^ 32;
        let mut st = Self { h, t: 0, buf: [0u8; 64], buflen: 0 };
        if !key.is_empty() {
            let mut block = [0u8; 64];
            block[..key.len()].copy_from_slice(key);
            st.update(&block);
        }
        st
    }

    /// Feeds `data` into the hasher.
    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.buflen > 0 {
            let take = (64 - self.buflen).min(data.len());
            self.buf[self.buflen..self.buflen + take].copy_from_slice(&data[..take]);
            self.buflen += take;
            data = &data[take..];
            if !data.is_empty() && self.buflen == 64 {
                self.t += 64;
                let block = self.buf;
                self.compress(&block, false);
                self.buflen = 0;
            }
        }
        while data.len() > 64 {
            self.t += 64;
            let blk: &[u8; 64] = data[..64].try_into().unwrap();
            self.compress(blk, false);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buflen = data.len();
        }
    }

    /// Finalizes the digest and returns the 32-byte BLAKE2s-256 hash.
    pub fn finalize(mut self) -> Hash256 {
        self.t += self.buflen as u64;
        self.buf[self.buflen..].fill(0);
        let block = self.buf;
        self.compress(&block, true);
        let mut out = [0u8; 32];
        for (i, &w) in self.h.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[inline(always)]
    fn compress(&mut self, block: &[u8; 64], last: bool) {
        let mut m = [0u32; 16];
        let words = block.as_chunks::<4>().0;
        for i in 0..16 {
            m[i] = u32::from_le_bytes(words[i]);
        }
        let mut v = [
            self.h[0],
            self.h[1],
            self.h[2],
            self.h[3],
            self.h[4],
            self.h[5],
            self.h[6],
            self.h[7],
            BLAKE2S_IV[0],
            BLAKE2S_IV[1],
            BLAKE2S_IV[2],
            BLAKE2S_IV[3],
            BLAKE2S_IV[4] ^ (self.t as u32),
            BLAKE2S_IV[5] ^ ((self.t >> 32) as u32),
            if last { !BLAKE2S_IV[6] } else { BLAKE2S_IV[6] },
            BLAKE2S_IV[7],
        ];

        // All 10 RFC 7693 rounds fully unrolled with compile-time SIGMA indices.
        blake2s_round!(v, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        blake2s_round!(v, m, 14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3);
        blake2s_round!(v, m, 11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4);
        blake2s_round!(v, m, 7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8);
        blake2s_round!(v, m, 9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13);
        blake2s_round!(v, m, 2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9);
        blake2s_round!(v, m, 12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11);
        blake2s_round!(v, m, 13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10);
        blake2s_round!(v, m, 6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5);
        blake2s_round!(v, m, 10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0);

        for i in 0..8 {
            self.h[i] ^= v[i] ^ v[i + 8];
        }
    }
}

/// Computes 4 independent RFC 7693 BLAKE2s-256 digests simultaneously.
///
/// On ARM64 (NEON), when all 4 slices share the same length, executes a 4-way
/// transversal SIMD compression across 16 `uint32x4_t` registers (~3.5-4x throughput
/// with zero message-schedule gather stalls), producing bit-for-bit identical digests.
pub fn blake2s_4x(inputs: [&[u8]; 4]) -> [Hash256; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        let len = inputs[0].len();
        if inputs[1].len() == len && inputs[2].len() == len && inputs[3].len() == len {
            // SAFETY: NEON is mandatory on all aarch64 targets.
            return unsafe { blake2s_4x_neon(inputs, len) };
        }
    }
    [
        blake2s(inputs[0]),
        blake2s(inputs[1]),
        blake2s(inputs[2]),
        blake2s(inputs[3]),
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn blake2s_4x_neon(inputs: [&[u8]; 4], len: usize) -> [Hash256; 4] {
    use std::arch::aarch64::{
        uint32x4_t, vaddq_u32, vdupq_n_u32, veorq_u32, vld1q_u32, vreinterpretq_u16_u32,
        vreinterpretq_u32_u16, vreinterpretq_u32_u64, vreinterpretq_u64_u32, vrev32q_u16,
        vshrq_n_u32, vsliq_n_u32, vst1q_u32, vtrn1q_u32, vtrn1q_u64, vtrn2q_u32, vtrn2q_u64,
    };

    #[target_feature(enable = "neon")]
    #[inline]
    fn transpose_4x4(
        r0: uint32x4_t,
        r1: uint32x4_t,
        r2: uint32x4_t,
        r3: uint32x4_t,
    ) -> [uint32x4_t; 4] {
        let t0 = vtrn1q_u32(r0, r1);
        let t1 = vtrn2q_u32(r0, r1);
        let t2 = vtrn1q_u32(r2, r3);
        let t3 = vtrn2q_u32(r2, r3);
        [
            vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))),
            vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))),
            vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))),
            vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))),
        ]
    }

    macro_rules! g4 {
        ($v:expr, $a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
            $v[$a] = vaddq_u32(vaddq_u32($v[$a], $v[$b]), $x);
            $v[$d] = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(veorq_u32($v[$d], $v[$a]))));
            $v[$c] = vaddq_u32($v[$c], $v[$d]);
            let t1 = veorq_u32($v[$b], $v[$c]);
            $v[$b] = vsliq_n_u32::<20>(vshrq_n_u32::<12>(t1), t1);
            $v[$a] = vaddq_u32(vaddq_u32($v[$a], $v[$b]), $y);
            let t2 = veorq_u32($v[$d], $v[$a]);
            $v[$d] = vsliq_n_u32::<24>(vshrq_n_u32::<8>(t2), t2);
            $v[$c] = vaddq_u32($v[$c], $v[$d]);
            let t3 = veorq_u32($v[$b], $v[$c]);
            $v[$b] = vsliq_n_u32::<25>(vshrq_n_u32::<7>(t3), t3);
        }};
    }

    macro_rules! round4 {
        ($v:expr, $m:expr, $s0:expr, $s1:expr, $s2:expr, $s3:expr, $s4:expr, $s5:expr, $s6:expr, $s7:expr,
         $s8:expr, $s9:expr, $s10:expr, $s11:expr, $s12:expr, $s13:expr, $s14:expr, $s15:expr) => {{
            g4!($v, 0, 4, 8, 12, $m[$s0], $m[$s1]);
            g4!($v, 1, 5, 9, 13, $m[$s2], $m[$s3]);
            g4!($v, 2, 6, 10, 14, $m[$s4], $m[$s5]);
            g4!($v, 3, 7, 11, 15, $m[$s6], $m[$s7]);
            g4!($v, 0, 5, 10, 15, $m[$s8], $m[$s9]);
            g4!($v, 1, 6, 11, 12, $m[$s10], $m[$s11]);
            g4!($v, 2, 7, 8, 13, $m[$s12], $m[$s13]);
            g4!($v, 3, 4, 9, 14, $m[$s14], $m[$s15]);
        }};
    }

    let iv = [
        vdupq_n_u32(BLAKE2S_IV[0]),
        vdupq_n_u32(BLAKE2S_IV[1]),
        vdupq_n_u32(BLAKE2S_IV[2]),
        vdupq_n_u32(BLAKE2S_IV[3]),
        vdupq_n_u32(BLAKE2S_IV[4]),
        vdupq_n_u32(BLAKE2S_IV[5]),
        vdupq_n_u32(BLAKE2S_IV[6]),
        vdupq_n_u32(BLAKE2S_IV[7]),
    ];
    let mut h = iv;
    h[0] = vdupq_n_u32(BLAKE2S_IV[0] ^ 0x0101_0020);
    let last_iv6 = vdupq_n_u32(!BLAKE2S_IV[6]);

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn compress4(
        h: &mut [uint32x4_t; 8],
        iv: &[uint32x4_t; 8],
        last_iv6: uint32x4_t,
        p0: *const u8,
        p1: *const u8,
        p2: *const u8,
        p3: *const u8,
        t: u64,
        last: bool,
    ) {
        let mut m = [iv[0]; 16];
        let mut j = 0usize;
        while j < 4 {
            let boff = j * 16;
            // SAFETY: caller guarantees 64 readable bytes at each pointer.
            let cols = unsafe {
                transpose_4x4(
                    vld1q_u32(p0.add(boff).cast::<u32>()),
                    vld1q_u32(p1.add(boff).cast::<u32>()),
                    vld1q_u32(p2.add(boff).cast::<u32>()),
                    vld1q_u32(p3.add(boff).cast::<u32>()),
                )
            };
            m[j * 4] = cols[0];
            m[j * 4 + 1] = cols[1];
            m[j * 4 + 2] = cols[2];
            m[j * 4 + 3] = cols[3];
            j += 1;
        }
        let mut v = [
            h[0],
            h[1],
            h[2],
            h[3],
            h[4],
            h[5],
            h[6],
            h[7],
            iv[0],
            iv[1],
            iv[2],
            iv[3],
            veorq_u32(iv[4], vdupq_n_u32(t as u32)),
            veorq_u32(iv[5], vdupq_n_u32((t >> 32) as u32)),
            if last { last_iv6 } else { iv[6] },
            iv[7],
        ];

        round4!(v, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        round4!(v, m, 14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3);
        round4!(v, m, 11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4);
        round4!(v, m, 7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8);
        round4!(v, m, 9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13);
        round4!(v, m, 2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9);
        round4!(v, m, 12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11);
        round4!(v, m, 13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10);
        round4!(v, m, 6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5);
        round4!(v, m, 10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0);

        for i in 0..8 {
            h[i] = veorq_u32(h[i], veorq_u32(v[i], v[i + 8]));
        }
    }

    let p0 = inputs[0].as_ptr();
    let p1 = inputs[1].as_ptr();
    let p2 = inputs[2].as_ptr();
    let p3 = inputs[3].as_ptr();

    let mut off = 0usize;
    while len.saturating_sub(off) > 64 {
        let t = (off + 64) as u64;
        unsafe {
            compress4(
                &mut h,
                &iv,
                last_iv6,
                p0.add(off),
                p1.add(off),
                p2.add(off),
                p3.add(off),
                t,
                false,
            );
        }
        off += 64;
    }

    let rem = len - off;
    let mut tails = [[0u8; 64]; 4];
    if rem > 0 {
        for lane in 0..4 {
            tails[lane][..rem].copy_from_slice(&inputs[lane][off..len]);
        }
    }
    unsafe {
        compress4(
            &mut h,
            &iv,
            last_iv6,
            tails[0].as_ptr(),
            tails[1].as_ptr(),
            tails[2].as_ptr(),
            tails[3].as_ptr(),
            len as u64,
            true,
        );
    }

    let mut out = [[0u8; 32]; 4];
    for word_idx in 0..8 {
        let mut tmp = [0u32; 4];
        unsafe { vst1q_u32(tmp.as_mut_ptr(), h[word_idx]) };
        for lane in 0..4 {
            out[lane][word_idx * 4..(word_idx + 1) * 4].copy_from_slice(&tmp[lane].to_le_bytes());
        }
    }
    out
}

/// One-shot RFC 7693 BLAKE2s-256 hash.
#[inline]
pub fn blake2s(data: &[u8]) -> Hash256 {
    let mut h = Blake2s::new();
    h.update(data);
    h.finalize()
}

/// Domain-separated BLAKE2s-256 hash (`H(domain || parts...)`).
pub fn blake2s_domain(domain: &[u8], parts: &[&[u8]]) -> Hash256 {
    let mut h = Blake2s::new();
    h.update(&(domain.len() as u32).to_le_bytes());
    h.update(domain);
    for p in parts {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    h.finalize()
}

/// Computes a fast 64-bit SplitMix64 hash for directory name buckets.
#[inline]
pub fn hash64(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed ^ 0x9E37_79B9_7F4A_7C15;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_matches_rfc_and_hardware() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_sw(0, b"123456789"), 0xE306_9283);
        for &sz in &[0usize, 1, 7, 8, 9, 1024, 4095, 4096, 4097, 8192, 13_579, 65_536] {
            let sample: Vec<u8> = (0..sz).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
            assert_eq!(crc32c(&sample), crc32c_sw(0, &sample), "mismatch at len={sz}");
            if sz > 17 {
                let split = crc32c_append(crc32c(&sample[..sz / 2]), &sample[sz / 2..]);
                assert_eq!(split, crc32c(&sample), "split mismatch at len={sz}");
            }
        }
    }

    #[test]
    fn blake2s_matches_rfc7693_test_vectors() {
        // RFC 7693 Appendix A: BLAKE2s-256("abc")
        let digest = blake2s(b"abc");
        let expected: Hash256 = [
            0x50, 0x8C, 0x5E, 0x8C, 0x32, 0x7C, 0x14, 0xE2,
            0xE1, 0xA7, 0x2B, 0xA3, 0x4E, 0xEB, 0x45, 0x2F,
            0x37, 0x45, 0x8B, 0x20, 0x9E, 0xD6, 0x3A, 0x29,
            0x4D, 0x99, 0x9B, 0x4C, 0x86, 0x67, 0x59, 0x82,
        ];
        assert_eq!(digest, expected);

        // BLAKE2s-256("")
        let empty = blake2s(b"");
        let expected_empty: Hash256 = [
            0x69, 0x21, 0x7A, 0x30, 0x79, 0x90, 0x80, 0x94,
            0xE1, 0x11, 0x21, 0xD0, 0x42, 0x35, 0x4A, 0x7C,
            0x1F, 0x55, 0xB6, 0x48, 0x2C, 0xA1, 0xA5, 0x1E,
            0x1B, 0x25, 0x0D, 0xFD, 0x1E, 0xD0, 0xEE, 0xF9,
        ];
        assert_eq!(empty, expected_empty);

        // Streaming matches one-shot across arbitrary chunk boundaries.
        let msg: Vec<u8> = (0..500).map(|i| (i * 13) as u8).collect();
        let mut s = Blake2s::new();
        for ch in msg.chunks(17) {
            s.update(ch);
        }
        assert_eq!(s.finalize(), blake2s(&msg));

        // 4-way NEON transversal SIMD matches scalar RFC 7693 bit-for-bit across all boundary sizes!
        for &sz in &[0usize, 1, 3, 63, 64, 65, 127, 128, 129, 4096, 65_536] {
            let a: Vec<u8> = (0..sz).map(|i| ((i * 17 + 1) & 0xFF) as u8).collect();
            let b: Vec<u8> = (0..sz).map(|i| ((i * 31 + 2) & 0xFF) as u8).collect();
            let c: Vec<u8> = (0..sz).map(|i| ((i * 73 + 3) & 0xFF) as u8).collect();
            let d: Vec<u8> = (0..sz).map(|i| ((i * 131 + 4) & 0xFF) as u8).collect();
            let got = blake2s_4x([&a, &b, &c, &d]);
            assert_eq!(got[0], blake2s(&a), "lane 0 mismatch at sz={sz}");
            assert_eq!(got[1], blake2s(&b), "lane 1 mismatch at sz={sz}");
            assert_eq!(got[2], blake2s(&c), "lane 2 mismatch at sz={sz}");
            assert_eq!(got[3], blake2s(&d), "lane 3 mismatch at sz={sz}");
        }
    }
}
