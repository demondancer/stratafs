//! Authenticated Encryption at Rest: pure-Rust RFC 8439 ChaCha20-Poly1305.
//!
//! Uses 4-way ARM64 NEON SIMD ChaCha20 (256 bytes/iteration) and radix-`2^44`
//! `u128` Poly1305 (9 wide multiplies per 16-byte block modulo `2^130 - 5`).
//! Every encrypted extent in StrataFS is authenticated with a 128-bit Poly1305
//! tag bound to associated data `(fs_uuid, key_id, txg, phys_addr, logical_len)`
//! and encrypted with a unique 96-bit nonce derived from `(txg, phys_addr)`.

use crate::checksum::{Blake2s, Hash256};

/// 256-bit encryption key.
pub type Key256 = [u8; 32];
/// 96-bit AEAD nonce.
pub type Nonce96 = [u8; 12];
/// 128-bit Poly1305 authentication tag.
pub type Tag128 = [u8; 16];

/// Derives a per-key subkey from a master volume key and `key_id`.
pub fn derive_key(master: &Key256, key_id: u32) -> Key256 {
    let mut h = Blake2s::new_keyed(master);
    h.update(b"stratafs-key-v1");
    h.update(&key_id.to_le_bytes());
    h.finalize()
}

/// Derives a deterministic, unique 96-bit nonce from `(txg, phys_addr, salt)`.
/// Because StrataFS never overwrites a physical block in the same TXG (strict CoW),
/// `(txg, phys_addr)` is globally unique per key for the lifetime of the volume.
pub fn derive_nonce(txg: u64, phys_addr: u64, salt: u32) -> Nonce96 {
    let mut h = Blake2s::new();
    h.update(b"stratafs-nonce-v1");
    h.update(&txg.to_le_bytes());
    h.update(&phys_addr.to_le_bytes());
    h.update(&salt.to_le_bytes());
    let d: Hash256 = h.finalize();
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&d[..12]);
    nonce
}

#[inline(always)]
fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

#[inline]
fn chacha20_init_state(key: &Key256, counter: u32, nonce: &Nonce96) -> [u32; 16] {
    [
        0x6170_7865,
        0x3320_646E,
        0x7962_2D32,
        0x6B20_6574,
        u32::from_le_bytes(key[0..4].try_into().unwrap()),
        u32::from_le_bytes(key[4..8].try_into().unwrap()),
        u32::from_le_bytes(key[8..12].try_into().unwrap()),
        u32::from_le_bytes(key[12..16].try_into().unwrap()),
        u32::from_le_bytes(key[16..20].try_into().unwrap()),
        u32::from_le_bytes(key[20..24].try_into().unwrap()),
        u32::from_le_bytes(key[24..28].try_into().unwrap()),
        u32::from_le_bytes(key[28..32].try_into().unwrap()),
        counter,
        u32::from_le_bytes(nonce[0..4].try_into().unwrap()),
        u32::from_le_bytes(nonce[4..8].try_into().unwrap()),
        u32::from_le_bytes(nonce[8..12].try_into().unwrap()),
    ]
}

fn chacha20_block(key: &Key256, counter: u32, nonce: &Nonce96) -> [u8; 64] {
    let state = chacha20_init_state(key, counter, nonce);
    let mut w = state;
    for _ in 0..10 {
        qr(&mut w, 0, 4, 8, 12);
        qr(&mut w, 1, 5, 9, 13);
        qr(&mut w, 2, 6, 10, 14);
        qr(&mut w, 3, 7, 11, 15);
        qr(&mut w, 0, 5, 10, 15);
        qr(&mut w, 1, 6, 11, 12);
        qr(&mut w, 2, 7, 8, 13);
        qr(&mut w, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = w[i].wrapping_add(state[i]);
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn chacha20_xor_neon_4x(
    base: &[u32; 16],
    mut ctr: u32,
    mut buf: &mut [u8],
) -> (u32, usize) {
    use std::arch::aarch64::{
        uint32x4_t, vaddq_u32, vdupq_n_u32, veorq_u32, vld1q_u32, vreinterpretq_u16_u32,
        vreinterpretq_u32_u16, vreinterpretq_u32_u64, vreinterpretq_u64_u32, vrev32q_u16,
        vshlq_n_u32, vsriq_n_u32, vst1q_u32, vtrn1q_u32, vtrn1q_u64, vtrn2q_u32, vtrn2q_u64,
    };

    macro_rules! qr4 {
        ($w:expr, $a:expr, $b:expr, $c:expr, $d:expr) => {{
            $w[$a] = vaddq_u32($w[$a], $w[$b]);
            $w[$d] = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(veorq_u32($w[$d], $w[$a]))));
            $w[$c] = vaddq_u32($w[$c], $w[$d]);
            let t1 = veorq_u32($w[$b], $w[$c]);
            $w[$b] = vsriq_n_u32::<20>(vshlq_n_u32::<12>(t1), t1);
            $w[$a] = vaddq_u32($w[$a], $w[$b]);
            let t2 = veorq_u32($w[$d], $w[$a]);
            $w[$d] = vsriq_n_u32::<24>(vshlq_n_u32::<8>(t2), t2);
            $w[$c] = vaddq_u32($w[$c], $w[$d]);
            let t3 = veorq_u32($w[$b], $w[$c]);
            $w[$b] = vsriq_n_u32::<25>(vshlq_n_u32::<7>(t3), t3);
        }};
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn xor_transposed_4x4(
        dst: *mut u8,
        w0: uint32x4_t,
        w1: uint32x4_t,
        w2: uint32x4_t,
        w3: uint32x4_t,
    ) {
        let t0 = vtrn1q_u32(w0, w1);
        let t1 = vtrn2q_u32(w0, w1);
        let t2 = vtrn1q_u32(w2, w3);
        let t3 = vtrn2q_u32(w2, w3);
        let b0 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
        let b1 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
        let b2 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
        let b3 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
        unsafe {
            let p0 = dst.cast::<u32>();
            let p1 = dst.add(64).cast::<u32>();
            let p2 = dst.add(128).cast::<u32>();
            let p3 = dst.add(192).cast::<u32>();
            vst1q_u32(p0, veorq_u32(vld1q_u32(p0), b0));
            vst1q_u32(p1, veorq_u32(vld1q_u32(p1), b1));
            vst1q_u32(p2, veorq_u32(vld1q_u32(p2), b2));
            vst1q_u32(p3, veorq_u32(vld1q_u32(p3), b3));
        }
    }

    let mut init = [vdupq_n_u32(0); 16];
    for i in 0..16 {
        init[i] = vdupq_n_u32(base[i]);
    }
    let ctr_offsets_arr: [u32; 4] = [0, 1, 2, 3];
    let ctr_offsets = unsafe { vld1q_u32(ctr_offsets_arr.as_ptr()) };

    let mut consumed = 0usize;
    while buf.len() >= 256 {
        init[12] = vaddq_u32(vdupq_n_u32(ctr), ctr_offsets);
        let mut w = init;
        for _ in 0..10 {
            qr4!(w, 0, 4, 8, 12);
            qr4!(w, 1, 5, 9, 13);
            qr4!(w, 2, 6, 10, 14);
            qr4!(w, 3, 7, 11, 15);
            qr4!(w, 0, 5, 10, 15);
            qr4!(w, 1, 6, 11, 12);
            qr4!(w, 2, 7, 8, 13);
            qr4!(w, 3, 4, 9, 14);
        }
        for i in 0..16 {
            w[i] = vaddq_u32(w[i], init[i]);
        }
        let p = buf.as_mut_ptr();
        unsafe {
            xor_transposed_4x4(p, w[0], w[1], w[2], w[3]);
            xor_transposed_4x4(p.add(16), w[4], w[5], w[6], w[7]);
            xor_transposed_4x4(p.add(32), w[8], w[9], w[10], w[11]);
            xor_transposed_4x4(p.add(48), w[12], w[13], w[14], w[15]);
        }
        ctr = ctr.wrapping_add(4);
        consumed += 256;
        buf = &mut buf[256..];
    }
    (ctr, consumed)
}

fn chacha20_xor(key: &Key256, initial_counter: u32, nonce: &Nonce96, mut buf: &mut [u8]) {
    let mut ctr = initial_counter;
    #[cfg(target_arch = "aarch64")]
    {
        if buf.len() >= 256 {
            let base = chacha20_init_state(key, ctr, nonce);
            // SAFETY: NEON is mandatory on aarch64.
            let (new_ctr, done) = unsafe { chacha20_xor_neon_4x(&base, ctr, buf) };
            ctr = new_ctr;
            buf = &mut buf[done..];
        }
    }
    for chunk in buf.chunks_mut(64) {
        let ks = chacha20_block(key, ctr, nonce);
        let n = chunk.len();
        for (b, &k) in chunk.iter_mut().zip(&ks[..n]) {
            *b ^= k;
        }
        ctr = ctr.wrapping_add(1);
    }
}

/// RFC 8439 Poly1305 one-time MAC in radix-`2^44` `u128` arithmetic modulo `2^130 - 5`.
/// Uses 3 limbs `(44, 44, 42)` bits -> 9 wide multiplies per 16-byte block (vs 25 in radix-26).
struct Poly1305 {
    r0: u64,
    r1: u64,
    r2: u64,
    s1: u64,
    s2: u64,
    h0: u64,
    h1: u64,
    h2: u64,
    pad: u128,
    buf: [u8; 16],
    buflen: usize,
}

const MASK44: u64 = (1u64 << 44) - 1;
const MASK42: u64 = (1u64 << 42) - 1;

impl Poly1305 {
    fn new(otk: &[u8; 32]) -> Self {
        let lo = u64::from_le_bytes(otk[0..8].try_into().unwrap()) & 0x0FFF_FFFC_0FFF_FFFF;
        let hi = u64::from_le_bytes(otk[8..16].try_into().unwrap()) & 0x0FFF_FFFC_0FFF_FFFC;
        let r0 = lo & MASK44;
        let r1 = ((lo >> 44) | (hi << 20)) & MASK44;
        let r2 = (hi >> 24) & MASK42;
        let pad = u128::from_le_bytes(otk[16..32].try_into().unwrap());
        Self {
            r0,
            r1,
            r2,
            s1: r1 * 20,
            s2: r2 * 20,
            h0: 0,
            h1: 0,
            h2: 0,
            pad,
            buf: [0; 16],
            buflen: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        if self.buflen > 0 {
            let take = (16 - self.buflen).min(data.len());
            self.buf[self.buflen..self.buflen + take].copy_from_slice(&data[..take]);
            self.buflen += take;
            data = &data[take..];
            if self.buflen == 16 {
                let blk = self.buf;
                self.block(&blk, false);
                self.buflen = 0;
            }
        }
        let (chunks, rem) = data.as_chunks::<16>();
        for blk in chunks {
            self.block(blk, false);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buflen = rem.len();
        }
    }

    fn pad16(&mut self, len: usize) {
        let rem = len & 15;
        if rem != 0 {
            let zeros = [0u8; 16];
            self.update(&zeros[..16 - rem]);
        }
    }

    #[inline(always)]
    fn block(&mut self, blk: &[u8; 16], partial: bool) {
        let hibit = if partial { 0u64 } else { 1u64 << 40 };
        let lo = u64::from_le_bytes(blk[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(blk[8..16].try_into().unwrap());

        let h0 = (self.h0 + (lo & MASK44)) as u128;
        let h1 = (self.h1 + (((lo >> 44) | (hi << 20)) & MASK44)) as u128;
        let h2 = (self.h2 + ((hi >> 24) | hibit)) as u128;

        let r0 = self.r0 as u128;
        let r1 = self.r1 as u128;
        let r2 = self.r2 as u128;
        let s1 = self.s1 as u128;
        let s2 = self.s2 as u128;

        let d0 = h0 * r0 + h1 * s2 + h2 * s1;
        let d1 = h0 * r1 + h1 * r0 + h2 * s2 + (d0 >> 44);
        let d2 = h0 * r2 + h1 * r1 + h2 * r0 + (d1 >> 44);

        let mut nh0 = (d0 as u64) & MASK44;
        let mut nh1 = (d1 as u64) & MASK44;
        let nh2 = (d2 as u64) & MASK42;

        let c = (d2 >> 42) as u64;
        nh0 += c * 5;
        nh1 += nh0 >> 44;
        nh0 &= MASK44;

        self.h0 = nh0;
        self.h1 = nh1;
        self.h2 = nh2;
    }

    fn finalize(mut self) -> Tag128 {
        if self.buflen > 0 {
            let mut last = [0u8; 16];
            last[..self.buflen].copy_from_slice(&self.buf[..self.buflen]);
            last[self.buflen] = 1;
            self.block(&last, true);
        }

        let mut h0 = self.h0;
        let mut h1 = self.h1;
        let mut h2 = self.h2;

        let c = h1 >> 44;
        h1 &= MASK44;
        h2 += c;
        let c = h2 >> 42;
        h2 &= MASK42;
        h0 += c * 5;
        let c = h0 >> 44;
        h0 &= MASK44;
        h1 += c;
        let c = h1 >> 44;
        h1 &= MASK44;
        h2 += c;

        // Constant-time conditional subtraction of (2^130 - 5):
        // g = h + 5; if g >= 2^130 (bit 42 of g2 set), select g - 2^130.
        let mut g0 = h0 + 5;
        let c = g0 >> 44;
        g0 &= MASK44;
        let mut g1 = h1 + c;
        let c = g1 >> 44;
        g1 &= MASK44;
        let g2 = h2 + c;

        let mask = (g2 >> 42).wrapping_neg();
        let nmask = !mask;
        h0 = (h0 & nmask) | (g0 & mask);
        h1 = (h1 & nmask) | (g1 & mask);
        h2 = (h2 & nmask) | ((g2 & MASK42) & mask);

        let lo = h0 | (h1 << 44);
        let hi = (h1 >> 20) | (h2 << 24);
        let acc = (lo as u128) | ((hi as u128) << 64);
        acc.wrapping_add(self.pad).to_le_bytes()
    }
}

fn poly1305_aead_tag(key: &Key256, nonce: &Nonce96, aad: &[u8], ciphertext: &[u8]) -> Tag128 {
    let block0 = chacha20_block(key, 0, nonce);
    let otk: [u8; 32] = block0[..32].try_into().unwrap();
    let mut mac = Poly1305::new(&otk);
    mac.update(aad);
    mac.pad16(aad.len());
    mac.update(ciphertext);
    mac.pad16(ciphertext.len());
    mac.update(&(aad.len() as u64).to_le_bytes());
    mac.update(&(ciphertext.len() as u64).to_le_bytes());
    mac.finalize()
}

/// Constant-time 16-byte tag equality check.
#[inline]
fn ct_eq_16(a: &Tag128, b: &Tag128) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Encrypts `buf` in place using RFC 8439 ChaCha20-Poly1305 and returns the 16-byte tag.
pub fn seal_in_place(key: &Key256, nonce: &Nonce96, aad: &[u8], buf: &mut [u8]) -> Tag128 {
    chacha20_xor(key, 1, nonce, buf);
    poly1305_aead_tag(key, nonce, aad, buf)
}

/// Verifies `tag` in constant time and decrypts `buf` in place; returns `false`
/// without mutating `buf` if authentication fails.
pub fn open_in_place(
    key: &Key256,
    nonce: &Nonce96,
    aad: &[u8],
    buf: &mut [u8],
    tag: &Tag128,
) -> bool {
    let expected = poly1305_aead_tag(key, nonce, aad, buf);
    if !ct_eq_16(&expected, tag) {
        return false;
    }
    chacha20_xor(key, 1, nonce, buf);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc8439_section_2_8_2_vector() {
        let key: Key256 = [
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
            0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x8D, 0x8E, 0x8F,
            0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
            0x98, 0x99, 0x9A, 0x9B, 0x9C, 0x9D, 0x9E, 0x9F,
        ];
        let nonce: Nonce96 = [
            0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        ];
        let aad = [0x50, 0x51, 0x52, 0x53, 0xC0, 0xC1, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7];
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_ct: [u8; 114] = [
            0xD3, 0x1A, 0x8D, 0x34, 0x64, 0x8E, 0x60, 0xDB, 0x7B, 0x86, 0xAF, 0xBC, 0x53, 0xEF, 0x7E, 0xC2,
            0xA4, 0xAD, 0xED, 0x51, 0x29, 0x6E, 0x08, 0xFE, 0xA9, 0xE2, 0xB5, 0xA7, 0x36, 0xEE, 0x62, 0xD6,
            0x3D, 0xBE, 0xA4, 0x5E, 0x8C, 0xA9, 0x67, 0x12, 0x82, 0xFA, 0xFB, 0x69, 0xDA, 0x92, 0x72, 0x8B,
            0x1A, 0x71, 0xDE, 0x0A, 0x9E, 0x06, 0x0B, 0x29, 0x05, 0xD6, 0xA5, 0xB6, 0x7E, 0xCD, 0x3B, 0x36,
            0x92, 0xDD, 0xBD, 0x7F, 0x2D, 0x77, 0x8B, 0x8C, 0x98, 0x03, 0xAE, 0xE3, 0x28, 0x09, 0x1B, 0x58,
            0xFA, 0xB3, 0x24, 0xE4, 0xFA, 0xD6, 0x75, 0x94, 0x55, 0x85, 0x80, 0x8B, 0x48, 0x31, 0xD7, 0xBC,
            0x3F, 0xF4, 0xDE, 0xF0, 0x8E, 0x4B, 0x7A, 0x9D, 0xE5, 0x76, 0xD2, 0x65, 0x86, 0xCE, 0xC6, 0x4B,
            0x61, 0x16,
        ];
        let expected_tag: Tag128 = [
            0x1A, 0xE1, 0x0B, 0x59, 0x4F, 0x09, 0xE2, 0x6A,
            0x7E, 0x90, 0x2E, 0xCB, 0xD0, 0x60, 0x06, 0x91,
        ];

        let mut buf = pt.to_vec();
        let tag = seal_in_place(&key, &nonce, &aad, &mut buf);
        assert_eq!(buf, expected_ct);
        assert_eq!(tag, expected_tag);

        // Tampered AAD or ciphertext must reject without mutating ciphertext.
        let mut bad_aad = aad;
        bad_aad[0] ^= 1;
        assert!(!open_in_place(&key, &nonce, &bad_aad, &mut buf, &tag));
        assert_eq!(buf, expected_ct);

        buf[0] ^= 0x80;
        assert!(!open_in_place(&key, &nonce, &aad, &mut buf, &tag));
        buf[0] ^= 0x80;

        assert!(open_in_place(&key, &nonce, &aad, &mut buf, &tag));
        assert_eq!(buf, pt);

        // Large payload (> 256 B) exercises the 4-way NEON ChaCha20 path + multi-block Poly1305.
        let big: Vec<u8> = (0..17_777).map(|i| ((i * 59 + 13) & 0xFF) as u8).collect();
        let mut ct = big.clone();
        let t = seal_in_place(&key, &nonce, &aad, &mut ct);
        // Verify NEON 4x matches scalar block-by-block keystream exactly.
        let mut scalar_ct = big.clone();
        for (idx, ch) in scalar_ct.chunks_mut(64).enumerate() {
            let ks = chacha20_block(&key, (idx + 1) as u32, &nonce);
            let n = ch.len();
            for (b, &k) in ch.iter_mut().zip(&ks[..n]) {
                *b ^= k;
            }
        }
        assert_eq!(ct, scalar_ct);
        assert!(open_in_place(&key, &nonce, &aad, &mut ct, &t));
        assert_eq!(ct, big);
    }
}
