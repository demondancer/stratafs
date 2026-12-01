//! Self-describing transparent extent compression and zero-block elision.
//!
//! Every compressed frame carries a 12-byte self-describing header
//! `[magic: u32, raw_len: u32, raw_crc32c: u32]` so decompression validates both
//! frame integrity and uncompressed byte identity end to end. High-entropy data
//! is skipped via an early-probe bailout with near-zero CPU overhead.

use crate::checksum::crc32c;

const FRAME_MAGIC: u32 = 0x5354_5A31; // "STZ1"
const FRAME_HDR: usize = 12;
const HASH_BITS: usize = 12;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MIN_MATCH: usize = 4;
const TAIL_LITS: usize = 5;
const MFLIMIT: usize = 12;
const MAX_OFFSET: usize = u16::MAX as usize;

/// Fast 64-byte-unrolled all-zero check for sparse zero-block elision.
pub fn is_zero(data: &[u8]) -> bool {
    let (blocks, tail) = data.as_chunks::<64>();
    for b in blocks {
        let mut acc = 0u64;
        for w in b.as_chunks::<8>().0 {
            acc |= u64::from_ne_bytes(*w);
        }
        if acc != 0 {
            return false;
        }
    }
    tail.iter().all(|&b| b == 0)
}

#[inline(always)]
fn hash4(src: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap());
    (v.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize
}

#[inline(always)]
fn push_ext_len(out: &mut Vec<u8>, mut rem: usize) {
    while rem >= 255 {
        out.push(255);
        rem -= 255;
    }
    out.push(rem as u8);
}

fn read_ext_len(src: &[u8], pos: &mut usize, base: usize) -> Option<usize> {
    let mut total = base;
    if base == 15 {
        loop {
            let b = *src.get(*pos)? as usize;
            *pos += 1;
            total = total.checked_add(b)?;
            if b < 255 {
                break;
            }
        }
    }
    Some(total)
}

fn encode_raw(src: &[u8], max_out: usize, with_crc: bool) -> Option<Vec<u8>> {
    if src.len() < 32 || src.len() > u32::MAX as usize || max_out <= FRAME_HDR {
        return None;
    }
    let mut table = [0u32; HASH_SIZE];
    let mut out = Vec::with_capacity(max_out.min(src.len() / 2 + 64));
    out.extend_from_slice(&FRAME_MAGIC.to_le_bytes());
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let limit = src.len().saturating_sub(MFLIMIT);
    let match_limit = src.len().saturating_sub(TAIL_LITS);
    let mut anchor = 0usize;
    let mut ip = 1usize;
    table[hash4(src, 0)] = 0;
    let mut misses = 32usize;

    while ip < limit {
        let h = hash4(src, ip);
        let mut cand = table[h] as usize;
        table[h] = ip as u32;
        if ip - cand > MAX_OFFSET || src[cand..cand + 4] != src[ip..ip + 4] {
            ip += misses >> 5;
            misses += 1;
            continue;
        }
        misses = 32;
        while ip > anchor && cand > 0 && src[ip - 1] == src[cand - 1] {
            ip -= 1;
            cand -= 1;
        }
        let lit_len = ip - anchor;
        let offset = (ip - cand) as u16;
        let mut m_len = MIN_MATCH;
        while ip + m_len + 8 <= match_limit {
            let a = u64::from_le_bytes(src[ip + m_len..ip + m_len + 8].try_into().unwrap());
            let b = u64::from_le_bytes(src[cand + m_len..cand + m_len + 8].try_into().unwrap());
            let diff = a ^ b;
            if diff != 0 {
                m_len += (diff.trailing_zeros() / 8) as usize;
                break;
            }
            m_len += 8;
        }
        while ip + m_len < match_limit && src[ip + m_len] == src[cand + m_len] {
            m_len += 1;
        }

        let seq_est = 1 + lit_len / 255 + 1 + lit_len + 2 + m_len / 255 + 1;
        if out.len().saturating_add(seq_est) > max_out {
            return None;
        }
        let tok = ((lit_len.min(15) as u8) << 4) | ((m_len - MIN_MATCH).min(15) as u8);
        out.push(tok);
        if lit_len >= 15 {
            push_ext_len(&mut out, lit_len - 15);
        }
        out.extend_from_slice(&src[anchor..ip]);
        out.extend_from_slice(&offset.to_le_bytes());
        if m_len - MIN_MATCH >= 15 {
            push_ext_len(&mut out, m_len - MIN_MATCH - 15);
        }
        ip += m_len;
        anchor = ip;
        if ip >= 2 && ip < limit {
            table[hash4(src, ip - 2)] = (ip - 2) as u32;
        }
    }

    let tail = src.len() - anchor;
    if out.len().saturating_add(1 + tail / 255 + 1 + tail) > max_out {
        return None;
    }
    out.push((tail.min(15) as u8) << 4);
    if tail >= 15 {
        push_ext_len(&mut out, tail - 15);
    }
    out.extend_from_slice(&src[anchor..]);
    if out.len() > max_out {
        return None;
    }
    if with_crc {
        let crc = crc32c(src);
        out[8..12].copy_from_slice(&crc.to_le_bytes());
    }
    Some(out)
}

/// Fast stack-only (zero-heap-allocation) LZ compressibility probe over a small window `src`.
/// Uses a compact 2 KiB L1-resident hash table (`1024 x u16`) so probing 239 extents takes <0.5 ms.
fn probe_compressible(src: &[u8], max_out: usize) -> bool {
    if src.len() < 32 || max_out <= FRAME_HDR {
        return false;
    }
    const PROBE_BITS: usize = 10;
    const PROBE_SIZE: usize = 1 << PROBE_BITS;
    #[inline(always)]
    fn phash4(s: &[u8], pos: usize) -> usize {
        let v = u32::from_le_bytes(s[pos..pos + 4].try_into().unwrap());
        (v.wrapping_mul(2_654_435_761) >> (32 - PROBE_BITS)) as usize
    }
    let mut table = [0u16; PROBE_SIZE];
    let mut out_len = FRAME_HDR;
    let limit = src.len().saturating_sub(MFLIMIT);
    let match_limit = src.len().saturating_sub(TAIL_LITS);
    let mut anchor = 0usize;
    let mut ip = 1usize;
    table[phash4(src, 0)] = 0;
    let mut misses = 32usize;

    while ip < limit {
        let h = phash4(src, ip);
        let mut cand = table[h] as usize;
        table[h] = ip as u16;
        if ip - cand > MAX_OFFSET || src[cand..cand + 4] != src[ip..ip + 4] {
            ip += misses >> 5;
            misses += 1;
            continue;
        }
        misses = 32;
        while ip > anchor && cand > 0 && src[ip - 1] == src[cand - 1] {
            ip -= 1;
            cand -= 1;
        }
        let lit_len = ip - anchor;
        let mut m_len = MIN_MATCH;
        while ip + m_len + 8 <= match_limit {
            let a = u64::from_le_bytes(src[ip + m_len..ip + m_len + 8].try_into().unwrap());
            let b = u64::from_le_bytes(src[cand + m_len..cand + m_len + 8].try_into().unwrap());
            let diff = a ^ b;
            if diff != 0 {
                m_len += (diff.trailing_zeros() / 8) as usize;
                break;
            }
            m_len += 8;
        }
        while ip + m_len < match_limit && src[ip + m_len] == src[cand + m_len] {
            m_len += 1;
        }
        let lit_ext = if lit_len >= 15 { (lit_len - 15) / 255 + 1 } else { 0 };
        let m_ext = if m_len - MIN_MATCH >= 15 { (m_len - MIN_MATCH - 15) / 255 + 1 } else { 0 };
        out_len += 1 + lit_ext + lit_len + 2 + m_ext;
        if out_len > max_out {
            return false;
        }
        ip += m_len;
        anchor = ip;
        if ip >= 2 && ip < limit {
            table[phash4(src, ip - 2)] = (ip - 2) as u16;
        }
    }
    let tail = src.len() - anchor;
    let tail_ext = if tail >= 15 { (tail - 15) / 255 + 1 } else { 0 };
    out_len + 1 + tail_ext + tail <= max_out
}

/// Fast O(1) zero-allocation entropy probe indicating whether `src` is worth compressing.
#[inline]
pub fn likely_compressible(src: &[u8]) -> bool {
    if src.len() < 64 {
        return false;
    }
    if src.len() >= 16 * 1024 {
        let mid = src.len() / 2;
        return probe_compressible(&src[..2048], 1920)
            || probe_compressible(&src[mid..mid + 2048], 1920);
    }
    true
}

/// Compresses `src` when it shrinks by at least 12.5%; returns `None` otherwise.
pub fn compress(src: &[u8]) -> Option<Vec<u8>> {
    if !likely_compressible(src) {
        return None;
    }
    let max_out = src.len() - (src.len() >> 3);
    encode_raw(src, max_out, true)
}

/// Decompresses a self-describing frame, verifying magic, length, and CRC-32C.
pub fn decompress(frame: &[u8], expected_len: usize) -> Option<Vec<u8>> {
    if frame.len() < FRAME_HDR {
        return None;
    }
    let magic = u32::from_le_bytes(frame[0..4].try_into().unwrap());
    let raw_len = u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize;
    let raw_crc = u32::from_le_bytes(frame[8..12].try_into().unwrap());
    if magic != FRAME_MAGIC || raw_len != expected_len {
        return None;
    }
    let src = &frame[FRAME_HDR..];
    let mut dst = vec![0u8; raw_len];
    let mut pos = 0usize;
    let mut out_pos = 0usize;

    while pos < src.len() {
        let tok = src[pos];
        pos += 1;
        let lit_len = read_ext_len(src, &mut pos, (tok >> 4) as usize)?;
        let lit_end = pos.checked_add(lit_len)?;
        let out_lit_end = out_pos.checked_add(lit_len)?;
        if lit_end > src.len() || out_lit_end > raw_len {
            return None;
        }
        dst[out_pos..out_lit_end].copy_from_slice(&src[pos..lit_end]);
        pos = lit_end;
        out_pos = out_lit_end;
        if pos == src.len() {
            if (tok & 0x0F) != 0 {
                return None;
            }
            break;
        }
        let off_bytes = src.get(pos..pos + 2)?;
        pos += 2;
        let offset = u16::from_le_bytes(off_bytes.try_into().unwrap()) as usize;
        if offset == 0 || offset > out_pos {
            return None;
        }
        let m_base = read_ext_len(src, &mut pos, (tok & 0x0F) as usize)?;
        let m_len = m_base.checked_add(MIN_MATCH)?;
        let out_m_end = out_pos.checked_add(m_len)?;
        if out_m_end > raw_len {
            return None;
        }
        if offset == 1 {
            let b = dst[out_pos - 1];
            dst[out_pos..out_m_end].fill(b);
            out_pos = out_m_end;
        } else if offset >= m_len {
            let start = out_pos - offset;
            dst.copy_within(start..start + m_len, out_pos);
            out_pos = out_m_end;
        } else {
            let mut rem = m_len;
            while rem > 0 {
                let start = out_pos - offset;
                let take = rem.min(out_pos - start);
                dst.copy_within(start..start + take, out_pos);
                out_pos += take;
                rem -= take;
            }
        }
    }
    if out_pos != raw_len || crc32c(&dst) != raw_crc {
        return None;
    }
    Some(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compress_roundtrip_and_tamper_rejection() {
        let mut data = Vec::new();
        for i in 0..512u32 {
            data.extend_from_slice(b"STRATAFS-EXTENT-RECORD:");
            data.extend_from_slice(&i.to_le_bytes());
            data.extend_from_slice(&[0u8; 37]);
        }
        let packed = compress(&data).expect("should compress");
        assert!(packed.len() < data.len() / 2);
        assert_eq!(decompress(&packed, data.len()).as_deref(), Some(&data[..]));
        let mut bad = packed.clone();
        bad[15] ^= 1;
        assert!(decompress(&bad, data.len()).is_none());
        assert!(is_zero(&vec![0u8; 8192]));
        let mut nz = vec![0u8; 8192];
        nz[5000] = 1;
        assert!(!is_zero(&nz));
    }
}
