//! BC1, BC3, BC4 and BC5 history in output order. Each word holds one
//! colour or alpha block, with indices still counted along the endpoint line.

use super::*;

pub(super) struct Packed {
    rank1: [u32; 256],
    rank3c: [u32; 256],
    rank3a: [u8; 64],
    rank4: [u8; 64],
    rank5: [u8; 64],
    bc1: Vec<[u64; 1]>,
    bc3: Vec<[u64; 2]>,
    bc4: Vec<[u64; 1]>,
    bc5: Vec<[u64; 2]>,
}

impl Packed {
    pub(super) fn new(t: &PlainTables) -> Self {
        let quad = |v: u8| u32::from(v & 15) | u32::from(v >> 4) << 8;
        let pair = |v: u8| (v & 7) | (v >> 4 & 7) << 3;
        let color = |ep: &[u8], ix: &[u8]| {
            let ends = [
                (0, 11, 31),
                (1, 5, 63),
                (2, 0, 31),
                (3, 27, 31),
                (4, 21, 63),
                (5, 16, 31),
            ];
            let ends = ends
                .iter()
                .fold(0, |a, &(k, at, m)| a | u64::from(ep[k] & m) << at);
            (0..16).fold(ends, |a, p| a | u64::from(ix[p] & 3) << (32 + 2 * p))
        };
        let alpha = |ep: &[u8], ix: &[u8]| {
            let ends = u64::from(ep[0]) | u64::from(ep[1]) << 8;
            (0..16).fold(ends, |a, p| a | u64::from(ix[p] & 7) << (16 + 3 * p))
        };
        Self {
            rank1: t.rank1.map(quad),
            rank3c: t.rank3c.map(quad),
            rank3a: t.rank3a.map(pair),
            rank4: t.rank4.map(pair),
            rank5: t.rank5.map(pair),
            bc1: t.bc1.iter().map(|p| [color(&p.ep, &p.ix)]).collect(),
            bc3: t
                .bc3
                .iter()
                .map(|p| [alpha(&p.ep[6..], &p.ix), color(&p.ep, &p.ix[16..])])
                .collect(),
            bc4: t.bc4.iter().map(|p| [alpha(&p.ep, &p.ix)]).collect(),
            bc5: t
                .bc5
                .iter()
                .map(|p| [alpha(&p.ep, &p.ix), alpha(&p.ep[2..], &p.ix[16..])])
                .collect(),
        }
    }

    pub(super) fn decode<'a>(
        &self,
        bc: u8,
        records: impl Iterator<Item = &'a [u8]>,
        out: impl Iterator<Item = &'a mut [u8]>,
    ) -> Result<(), Error> {
        match bc {
            1 => blocks(
                records,
                out,
                &self.bc1,
                [COLOR],
                |s| [color(&self.rank1, &s[2..8], &s[8..12])],
                [color_code],
            ),
            3 => blocks(
                records,
                out,
                &self.bc3,
                [ALPHA, COLOR],
                |s| {
                    // Colour lanes carry each channel's two endpoints together.
                    let ends = [s[14], s[16], s[18], s[15], s[17], s[19]];
                    [
                        alpha(&self.rank3a, &s[4..6], &s[6..14]),
                        color(&self.rank3c, &ends, &s[20..24]),
                    ]
                },
                [alpha_code, color_code],
            ),
            4 => blocks(
                records,
                out,
                &self.bc4,
                [ALPHA],
                |s| [alpha(&self.rank4, &s[2..4], &s[4..12])],
                [alpha_code],
            ),
            5 => blocks(
                records,
                out,
                &self.bc5,
                [ALPHA; 2],
                |s| {
                    [
                        alpha(&self.rank5, &s[4..6], &s[8..16]),
                        alpha(&self.rank5, &s[6..8], &s[16..24]),
                    ]
                },
                [alpha_code; 2],
            ),
            _ => unreachable!(),
        }
        Ok(())
    }
}

/// Each word has a mask for the high bits and one for the endpoint fields.
#[derive(Clone, Copy)]
struct Half {
    top: u64,
    ends: u64,
}

const COLOR: Half = Half {
    top: 0xaaaa_aaaa_8410_8410,
    ends: 0xffff_ffff,
};
const ALPHA: Half = Half {
    top: 0x9249_2492_4924_8080,
    ends: 0xffff,
};

/// Clear each field's high bit so a carry can reach it but never cross it.
/// XOR restores the two high bits modulo the field width.
#[inline(always)]
fn add(a: u64, b: u64, top: u64) -> u64 {
    ((a & !top) + (b & !top)) ^ ((a ^ b) & top)
}

/// Zigzag residuals, a byte each, not yet cut to their width.
#[inline(always)]
fn unzigzag(v: u64) -> u64 {
    const ONES: u64 = 0x0101_0101_0101_0101;
    (v >> 1 & (0x7f * ONES)) ^ ((v & ONES) * 0xff)
}

#[inline(always)]
fn color(rank: &[u32; 256], ends: &[u8], quads: &[u8]) -> u64 {
    let mut e = [0; 8];
    e[..6].copy_from_slice(&ends[..6]);
    let e = unzigzag(u64::from_le_bytes(e));
    let ends = (e & 31) << 11
        | (e >> 8 & 63) << 5
        | (e >> 16 & 31)
        | (e >> 24 & 31) << 27
        | (e >> 32 & 63) << 21
        | (e >> 40 & 31) << 16;
    let q = |k: usize| u64::from(rank[usize::from(quads[k])]);
    ends | (q(0) | q(1) << 4 | q(2) << 16 | q(3) << 20) << 32
}

#[inline(always)]
fn alpha(rank: &[u8; 64], ends: &[u8], pairs: &[u8]) -> u64 {
    let ends = unzigzag(u64::from(ends[0]) | u64::from(ends[1]) << 8) & 0xffff;
    let pairs = &pairs[..8];
    (0..8).fold(ends, |a, k| {
        a | u64::from(rank[usize::from(pairs[k] & 63)]) << (16 + 6 * k)
    })
}

/// Steps along the line -> BC1 codes (0 2 3 1).
#[inline(always)]
fn color_code(v: u64) -> u64 {
    const LOWS: u64 = 0x5555_5555 << 32;
    let high = v >> 1 & LOWS;
    (v & 0xffff_ffff) | high | ((v & LOWS) ^ high) << 1
}

/// Map steps to BC4 codes (0 2 3 4 5 6 7 1) and undo the endpoint bias.
#[inline(always)]
fn alpha_code(v: u64) -> u64 {
    const LOWS: u64 = 0x2492_4924_9249 << 16;
    let (a, b, c) = (v & LOWS, v >> 1 & LOWS, v >> 2 & LOWS);
    // Clear sevens before incrementing nonzero codes to keep carries local.
    let last = a & b & c;
    ((v ^ (last * 7)) + (a | b | c)) ^ 0x8080
}

fn blocks<'a, const N: usize>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[[u64; N]],
    halves: [Half; N],
    residual: impl Fn(&[u8]) -> [u64; N],
    codes: [fn(u64) -> u64; N],
) {
    let zero = [0; N];
    let mut history = [zero; HISTORY];
    for (i, (s, block)) in records.zip(out).enumerate() {
        let (ep, ix) = references(s, N == 2);
        let ep = pick(i, ep, &history, dictionary, &zero);
        let ix = pick(i, ix, &history, dictionary, &zero);
        let mut v = residual(s);
        for (k, word) in block.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let half = halves[k];
            v[k] = add(v[k], (ep[k] & half.ends) | (ix[k] & !half.ends), half.top);
            *word = codes[k](v[k]).to_le_bytes();
        }
        history[i % HISTORY] = v;
    }
}
