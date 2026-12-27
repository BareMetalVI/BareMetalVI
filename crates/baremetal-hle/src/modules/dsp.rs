//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! A mono convolution stream is computed with the title's own impulse response, which it hands over as
//! spectra (`title_spectra`) and fills in between activation and the first command. A response of
//! another layout, a stereo stream (the title asks for none) and the other block transforms, whose shape
//! is unknown, stay silent; `BAREMETAL_GUESS_DSP=1` gives such a convolution stream a short synthetic
//! decaying-noise tail (`synthetic_ir`) instead.
//!
//! With `BAREMETAL_DUMP_DSP=<dir>` set at activation, each stream's own
//! impulse response is, at its first command, captured to `<dir>/stream<n>_ir.f32` and every
//! command's gains, input block and output block are appended to
//! `<dir>/stream<n>_blocks.f32` / `_out.f32`, so the guessed convolution can
//! be checked against what the title actually sends and hears. The capture
//! files are the title's own audio data: never commit, attach or post them,
//! as for the shader dumps; each stream's block and output capture stops at
//! 64 MiB.
// shortcut: every partition is convolved over all its bins; the table that ends a response names fewer for the
// later ones. Read it if the reverb costs too much of the audio thread.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export, sound};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

/// Cap on how many floats a `BAREMETAL_DUMP_DSP` capture of `StreamDesc::ir`
/// reads, so a bogus `ir_floats` cannot make the diagnostic allocate
/// gigabytes; a larger count is logged as truncated.
const DUMP_IR_MAX: usize = 0x100_0000;
/// Cap on the block and output bytes a `BAREMETAL_DUMP_DSP` stream appends:
/// a capture stops (one line when it reaches the cap) rather than growing
/// for as long as the title runs. 64 MiB is about a few minutes of a
/// 48 kHz stream.
const DUMP_MAX: u64 = 64 << 20;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    /// Uniformly partitioned overlap-save FFT convolver for `CONVOLUTION`
    /// streams (preallocated at activation, zero allocations per block).
    convolver: Option<PartitionedConvolver>,
    /// The title's impulse response, until the first command: the title fills it only after activation.
    ir: Option<(*const f32, usize)>,
    /// Capture directory and stream number when `BAREMETAL_DUMP_DSP` is set.
    dump: Option<(PathBuf, u32, std::cell::Cell<u64>)>,
    status: Box<Status>,
}

/// Streams activated so far under `BAREMETAL_DUMP_DSP`, numbering capture
/// files.
static DUMP_ID: AtomicU32 = AtomicU32::new(0);

fn dump_dir() -> Option<PathBuf> {
    #[cfg(test)]
    if let Some(dir) = tests::DUMP_DIR.with(|d| d.borrow().clone()) {
        return Some(dir);
    }
    baremetal_core::switches::DUMP_DSP.var_os().map(PathBuf::from)
}

/// Appends one block's floats to a stream's capture, under
/// [`DUMP_MAX`]: the first bytes the title plays, not an ever-growing
/// file.
fn append_f32(
    dir: &std::path::Path,
    n: u32,
    name: &'static str,
    written: &std::cell::Cell<u64>,
    floats: &[f32],
) {
    use std::io::Write as _;
    let was = written.get();
    if was >= DUMP_MAX {
        return;
    }
    if was + floats.len() as u64 * 4 > DUMP_MAX {
        written.set(DUMP_MAX);
        tracing::warn!(n, name, DUMP_MAX, "audio DSP dump reached its cap");
        return;
    }
    let path = dir.join(format!("stream{n}_{name}.f32"));
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    else {
        tracing::warn!(?path, "audio DSP dump write failed");
        return;
    };
    let mut bytes = Vec::with_capacity(floats.len() * 4);
    bytes.extend(floats.iter().flat_map(|s| s.to_le_bytes()));
    let _ = file.write_all(&bytes);
    written.set(was + bytes.len() as u64);
}

/// A stream's one-shot impulse-response capture, its size already bounded
/// by `ir_floats` and [`DUMP_IR_MAX`].
fn append_ir(path: &std::path::Path, floats: &[f32]) {
    use std::io::Write as _;
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    else {
        tracing::warn!(?path, "audio DSP dump write failed");
        return;
    };
    let mut bytes = Vec::with_capacity(floats.len() * 4);
    bytes.extend(floats.iter().flat_map(|s| s.to_le_bytes()));
    let _ = file.write_all(&bytes);
}

/// Writes a convolution stream's own impulse response - the title's bytes, not the synthetic tail - to
/// `<dir>/stream<n>_ir.f32`, bounded by `DUMP_IR_MAX`.
fn dump_ir(dir: &std::path::Path, n: u32, ir: &[f32]) {
    let kept = &ir[..ir.len().min(DUMP_IR_MAX)];
    append_ir(&dir.join(format!("stream{n}_ir.f32")), kept);
    tracing::info!(n, ir_floats = ir.len(), dumped = kept.len(), "dumped audio DSP stream's own impulse response");
}

/// Appends one command's gains and input block to
/// `<dir>/stream<n>_blocks.f32`, so a capture shows what the title fed the
/// DSP in block order.
fn dump_block(
    dir: &std::path::Path,
    n: u32,
    written: &std::cell::Cell<u64>,
    gains: [f32; 2],
    input: &[f32],
) {
    let mut block = Vec::with_capacity(2 + input.len());
    block.extend_from_slice(&gains);
    block.extend_from_slice(input);
    append_f32(dir, n, "blocks", written, &block);
}

/// Appends one command's output block to `<dir>/stream<n>_out.f32`, after
/// the stream has filled it, so a capture shows either the silence or the
/// `BAREMETAL_GUESS_DSP` result the title actually heard.
fn dump_output(dir: &std::path::Path, n: u32, written: &std::cell::Cell<u64>, output: &[f32]) {
    append_f32(dir, n, "out", written, output);
}

/// Taps of the synthetic reverb tail: a fixed decaying-noise burst,
/// deterministic so the same stream always gets the same tail. About 100 ms
/// at 48 kHz, convolved in the frequency domain via uniformly partitioned
/// overlap-save FFT so the audio thread pays O(N log N) instead of O(N * TAPS).
const TAPS: usize = 4800;

/// First word of the `2 * block` floats that end a response; a table of partitions and bands follows, which is not
/// needed to convolve them all.
const IR_END: u32 = 0xFFFF_ACE1;

/// What the result is multiplied by. A guess (issue #26), by ear: at 1 a radio in the world was too quiet beside its
/// surroundings and beside a vehicle's radio.
const RESPONSE_GAIN: f32 = 2.0;

/// The spectra in a mono stream's impulse response, laid out as [`PartitionedConvolver`] takes them. (Read from the
/// title's own responses, issue #26: neighbours agree on the block they share, and the first begins with zeros.)
fn title_spectra(floats: &[f32], block: usize) -> Option<&[f32]> {
    let size = block * 2;
    let (parts, end) = floats.split_at(floats.len().checked_sub(size)?);
    let known = !parts.is_empty() && parts.len() % size == 0 && end[0].to_bits() == IR_END;
    (known && parts.iter().all(|v| v.is_finite())).then_some(parts)
}

fn synthetic_ir(len: usize) -> Vec<f32> {
    let mut seed = 0x9E37_79B9_u32;
    (0..len)
        .map(|k| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let noise = (seed as f32 / u32::MAX as f32) * 2.0 - 1.0;
            let decay = (-(k as f32) / (len as f32 / 5.0)).exp();
            noise * decay
        })
        .collect()
}

/// Complex sample `(re, im)` for the radix-2 FFT.
#[derive(Clone, Copy, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    #[inline]
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    #[inline]
    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    #[inline]
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

/// Precomputed bit-reversal and twiddle tables for an in-place radix-2 FFT of
/// size `n` (a power of two).
struct FftPlan {
    n: usize,
    bit_rev: Vec<usize>,
    /// Per-stage twiddles for forward FFT (`exp(-i * 2*pi*k / len)`), packed
    /// sequentially for `half = 1, 2, 4, ..., n/2`.
    twiddles: Vec<Complex>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two() && n >= 2);
        let bits = n.trailing_zeros();
        let bit_rev = (0..n)
            .map(|i| i.reverse_bits() >> (usize::BITS - bits))
            .collect();
        let mut twiddles = Vec::with_capacity(n.saturating_sub(1));
        let mut half = 1usize;
        while half < n {
            let step = -std::f64::consts::PI / (half as f64);
            for k in 0..half {
                let angle = step * (k as f64);
                twiddles.push(Complex::new(angle.cos() as f32, angle.sin() as f32));
            }
            half <<= 1;
        }
        Self {
            n,
            bit_rev,
            twiddles,
        }
    }

    fn transform(&self, buf: &mut [Complex], inverse: bool) {
        let n = self.n;
        debug_assert_eq!(buf.len(), n);
        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                buf.swap(i, j);
            }
        }
        let mut half = 1usize;
        let mut tw_offset = 0usize;
        while half < n {
            let step = half << 1;
            let stage_tw = &self.twiddles[tw_offset..tw_offset + half];
            for base in (0..n).step_by(step) {
                for (k, &tw_raw) in stage_tw.iter().enumerate() {
                    let tw = if inverse {
                        Complex::new(tw_raw.re, -tw_raw.im)
                    } else {
                        tw_raw
                    };
                    let u = buf[base + k];
                    let v = buf[base + k + half].mul(tw);
                    buf[base + k] = u.add(v);
                    buf[base + k + half] = u.sub(v);
                }
            }
            tw_offset += half;
            half = step;
        }
        if inverse {
            let scale = 1.0 / (n as f32);
            for c in buf.iter_mut() {
                c.re *= scale;
                c.im *= scale;
            }
        }
    }
}

/// Uniformly partitioned FFT convolver: exact causal FIR convolution per channel with zero heap
/// allocations on the audio path.
///
/// The response is one real FFT of `2 * block` samples for each block, over that block and the one before it. Times the
/// spectrum of an input block with zeros behind it, its second half is that input's share of a later output block.
/// Spectra are the bins below `block`, real parts and imaginary parts apart, for the compiler to vectorize; bin `block` is
/// real, as bin 0 is, and lies in the imaginary part of bin 0.
struct PartitionedConvolver {
    block: usize,
    channels: usize,
    partitions: usize,
    plan: FftPlan,
    /// `partitions * 2 * block`: the response.
    ir_spectra: Vec<f32>,
    /// Per-channel frequency-domain delay line: `channels * partitions * 2 * block`.
    fdl: Vec<f32>,
    /// Current write slot in the circular delay line (`0..partitions`).
    cursor: usize,
    /// Reusable accumulation (one spectrum) and FFT scratch buffers.
    acc: Vec<f32>,
    fft_buf: Vec<Complex>,
}

impl PartitionedConvolver {
    /// `ir` in samples.
    fn new(block: usize, channels: usize, ir: &[f32]) -> Self {
        let plan = FftPlan::new(block * 2);
        let blocks = ir.len().div_ceil(block).max(1);
        let mut padded = vec![0.0; (blocks + 2) * block];
        padded[block..block + ir.len()].copy_from_slice(ir);
        let mut pairs = Vec::with_capacity((blocks + 1) * block * 2);
        for part in 0..=blocks {
            let window = &padded[part * block..(part + 2) * block];
            let mut bins: Vec<_> = window.iter().map(|&v| Complex::new(v, 0.0)).collect();
            plan.transform(&mut bins, false);
            bins[0].im = bins[block].re;
            pairs.extend(bins[..block].iter().flat_map(|c| [c.re, c.im]));
        }
        Self::from_spectra(block, channels, &pairs)
    }

    /// `spectra` as pairs `(re, im)`.
    fn from_spectra(block: usize, channels: usize, spectra: &[f32]) -> Self {
        debug_assert!(block.is_power_of_two() && block >= 1);
        debug_assert!((1..=2).contains(&channels));
        let size = block * 2;
        let partitions = spectra.len() / size;
        let mut ir_spectra = Vec::with_capacity(partitions * size);
        for pairs in spectra.chunks_exact(size) {
            ir_spectra.extend(pairs.iter().step_by(2));
            ir_spectra.extend(pairs.iter().skip(1).step_by(2));
        }
        Self {
            block,
            channels,
            partitions,
            plan: FftPlan::new(size),
            ir_spectra,
            fdl: vec![0.0; channels * partitions * size],
            cursor: 0,
            acc: vec![0.0; size],
            fft_buf: vec![Complex::default(); size],
        }
    }

    /// Processes one interleaved block (`block * channels` floats) into `out`.
    fn process(&mut self, input: &[f32], gains: [f32; 2], out: &mut [f32]) {
        self.process_channel_io(gains, |c, i, ch| input[i * ch + c], |c, i, ch, v| {
            out[i * ch + c] = v;
        });
    }

    /// Processes one interleaved block in-place (`command.input == command.output`)
    /// with zero allocations: each channel's input is loaded into `fft_buf`
    /// before that channel's output is written back.
    fn process_in_place(&mut self, buf: &mut [f32], gains: [f32; 2]) {
        let block = self.block;
        let channels = self.channels;
        debug_assert_eq!(buf.len(), block * channels);
            for (c, &gain) in gains.iter().enumerate().take(channels) {
                self.load_and_convolve_channel(c, |i| buf[i * channels + c]);
                for i in 0..block {
                    buf[i * channels + c] = self.fft_buf[block + i].re * gain;
                }
            }
        self.cursor = (self.cursor + 1) % self.partitions;
    }

    fn process_channel_io(
        &mut self,
        gains: [f32; 2],
        read_in: impl Fn(usize, usize, usize) -> f32,
        mut write_out: impl FnMut(usize, usize, usize, f32),
    ) {
        let block = self.block;
        let channels = self.channels;
        for (c, &gain) in gains.iter().enumerate().take(channels) {
            self.load_and_convolve_channel(c, |i| read_in(c, i, channels));
            for i in 0..block {
                write_out(c, i, channels, self.fft_buf[block + i].re * gain);
            }
        }
        self.cursor = (self.cursor + 1) % self.partitions;
    }

    /// Leaves the output block in the second half of `fft_buf`.
    fn load_and_convolve_channel(&mut self, c: usize, read_sample: impl Fn(usize) -> f32) {
        let (block, size, partitions) = (self.block, self.block * 2, self.partitions);
        for (i, bin) in self.fft_buf.iter_mut().enumerate() {
            *bin = Complex::new(if i < block { read_sample(i) } else { 0.0 }, 0.0);
        }
        self.plan.transform(&mut self.fft_buf, false);

        let fdl = &mut self.fdl[c * partitions * size..(c + 1) * partitions * size];
        let (re, im) = fdl[self.cursor * size..(self.cursor + 1) * size].split_at_mut(block);
        for ((re, im), bin) in re.iter_mut().zip(im.iter_mut()).zip(&self.fft_buf) {
            (*re, *im) = (bin.re, bin.im);
        }
        im[0] = self.fft_buf[block].re;

        self.acc.fill(0.0);
        let (acc_re, acc_im) = self.acc.split_at_mut(block);
        let (mut first, mut last) = (0.0, 0.0);
        for (p, h) in self.ir_spectra.chunks_exact(size).enumerate() {
            let slot = (self.cursor + partitions - p) % partitions;
            let (x_re, x_im) = fdl[slot * size..(slot + 1) * size].split_at(block);
            let (h_re, h_im) = h.split_at(block);
            first += x_re[0] * h_re[0];
            last += x_im[0] * h_im[0];
            for k in 0..block {
                acc_re[k] += x_re[k] * h_re[k] - x_im[k] * h_im[k];
                acc_im[k] += x_re[k] * h_im[k] + x_im[k] * h_re[k];
            }
        }

        // Input and response are real: the upper bins mirror the lower ones.
        self.fft_buf[0] = Complex::new(first, 0.0);
        self.fft_buf[block] = Complex::new(last, 0.0);
        for k in 1..block {
            self.fft_buf[k] = Complex::new(acc_re[k], acc_im[k]);
            self.fft_buf[size - k] = Complex::new(acc_re[k], -acc_im[k]);
        }
        self.plan.transform(&mut self.fft_buf, true);
    }
}

/// Direct scalar reference convolution used by unit tests to verify the
/// partitioned FFT engine matches causal per-channel FIR convolution.
#[cfg(test)]
fn convolve_merged(
    merged: &[f32],
    hist_frames: usize,
    channels: usize,
    ir: &[f32],
    gains: [f32; 2],
    out: &mut [f32],
) {
    let frames = out.len() / channels;
    for c in 0..channels {
        let gain = gains[c];
        for n in 0..frames {
            let base = hist_frames + n;
            let mut acc = 0.0f32;
            for (k, &h) in ir.iter().enumerate() {
                if k > base {
                    break;
                }
                acc += merged[(base - k) * channels + c] * h;
            }
            out[n * channels + c] = acc * gain;
        }
    }
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

/// Whether the synthetic convolution tail (module docs) is turned on; off by
/// default since it is unverified against a real run, leaving the title's
/// reverb silent as before. Checked fresh each call, not cached; a test turns
/// it on for its own thread (`tests::GUESS`).
fn guess_dsp() -> bool {
    #[cfg(test)]
    if tests::GUESS.with(std::cell::Cell::get) {
        return true;
    }
    baremetal_core::switches::GUESS_DSP.on()
}

/// Logs the leading floats of a convolution stream's own impulse response at
/// activation, to help settle what format `StreamDesc::ir` is actually in
/// (see native-host.md). Off by default; reads at most 8 floats, bounded by
/// `ir_floats`.
fn trace_ir(desc: &StreamDesc) {
    if desc.kind != CONVOLUTION
        || desc.ir.is_null()
        || !baremetal_core::switches::TRACE_DSP.on()
    {
        return;
    }
    let ir_floats = desc.ir_floats;
    let len = (ir_floats as usize).min(8);
    // SAFETY: `len` is bounded by the title's own `ir_floats` count.
    let head = unsafe { std::slice::from_raw_parts(desc.ir, len) };
    tracing::info!(ir_floats, ?head, "audio DSP stream's own impulse response");
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream activated"
    );
    trace_ir(desc);
    let dump = dump_dir().map(|dir| {
        if std::fs::create_dir_all(&dir).is_ok() {
            let n = DUMP_ID.fetch_add(1, Ordering::Relaxed);
            Some((dir, n, std::cell::Cell::new(0u64)))
        } else {
            tracing::warn!(?dir, "audio DSP dump directory unusable");
            None
        }
    });
    let dump = dump.flatten();
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let convolver = (kind == CONVOLUTION && guess_dsp()).then(|| {
        let ir = synthetic_ir(TAPS);
        PartitionedConvolver::new(frames as usize, channels as usize, &ir)
    });
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        convolver,
        ir: (kind == CONVOLUTION && !desc.ir.is_null()).then_some((desc.ir, desc.ir_floats as usize)),
        dump,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Completes the command at once: a convolution stream with an input gets
/// the synthetic reverb tail (see module docs); everything else stays
/// silence.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    sound::title_thread("mixer");
    let start = Instant::now();
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    let samples = (stream.frames * stream.channels) as usize;
    if let Some((dir, n, written)) = &stream.dump {
        let input = if command.input.is_null() {
            &[][..]
        } else {
            // SAFETY: the title's input buffer holds one block of the stream.
            unsafe { std::slice::from_raw_parts(command.input, samples) }
        };
        dump_block(dir, *n, written, command.gains, input);
    }
    if let Some((ir, len)) = stream.ir.take() {
        // SAFETY: the title's response, which its stream reads for as long as it is active.
        let ir = unsafe { std::slice::from_raw_parts(ir, len) };
        if let Some((dir, n, _)) = &stream.dump {
            dump_ir(dir, *n, ir);
        }
        let block = stream.frames as usize;
        match title_spectra(ir, block).filter(|_| stream.channels == 1) {
            Some(spectra) => {
                let mut convolver = PartitionedConvolver::from_spectra(block, 1, spectra);
                convolver.ir_spectra.iter_mut().for_each(|v| *v *= RESPONSE_GAIN);
                stream.convolver = Some(convolver);
            }
            None => tracing::warn!(len, block, "audio DSP: the layout of this impulse response is not known"),
        }
    }
    if !command.output.is_null() {
        if !command.input.is_null()
            && let Some(convolver) = stream.convolver.as_mut()
        {
            if std::ptr::eq(command.input, command.output) {
                // SAFETY: `command.output` holds `samples` floats for one block.
                let buf = unsafe { std::slice::from_raw_parts_mut(command.output, samples) };
                convolver.process_in_place(buf, command.gains);
            } else {
                // SAFETY: `command.input` holds `samples` floats for one block.
                let input = unsafe { std::slice::from_raw_parts(command.input, samples) };
                // SAFETY: `command.output` holds `samples` floats for one block
                // and does not equal `command.input`.
                let out = unsafe { std::slice::from_raw_parts_mut(command.output, samples) };
                convolver.process(input, command.gains, out);
            }
        } else {
            // SAFETY: the title's input buffer, if any, holds one block of the stream.
            let sound_in = !command.input.is_null()
                && unsafe { std::slice::from_raw_parts(command.input, samples) }.iter().any(|&s| s != 0.0);
            sound::DSP_SILENCED.add(u64::from(sound_in));
            // SAFETY: the title's output buffer holds one block of the stream.
            unsafe { std::ptr::write_bytes(command.output, 0, samples) };
        }
    }
    if let (Some((dir, n, written)), false) = (&stream.dump, command.output.is_null()) {
        // SAFETY: the title's output buffer, just filled above.
        let out = unsafe { std::slice::from_raw_parts(command.output, samples) };
        dump_output(dir, *n, written, out);
    }
    sound::DSP.add(start.elapsed());
    let status = &mut *stream.status;
    let next = status.submitted.wrapping_add(1);
    // SAFETY: the status block is read by title code on other threads.
    unsafe {
        std::ptr::write_volatile(&mut status.submitted, next);
        std::ptr::write_volatile(&mut status.result, S_OK);
        std::ptr::write_volatile(&mut status.completed, next);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// `BAREMETAL_DUMP_DSP` and `BAREMETAL_GUESS_DSP` for the test on this thread only. The
        /// environment is the whole process's, so a test that set it also changed the streams
        /// of the tests running beside it (#148).
        pub(super) static DUMP_DIR: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
        pub(super) static GUESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        GUESS.with(|g| g.set(true));
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for.
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut output = vec![1f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe { ((*status).completed, (*status).result) };
        assert_eq!((completed, result), (ticket, S_OK));
        // A convolution stream with real input no longer returns digital
        // silence: it gets the synthetic reverb tail.
        assert!(output.iter().any(|&s| s != 0.0));
        assert_ne!(output, vec![1f32; 0x800]);
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
        GUESS.with(|g| g.set(false));
    }

    #[test]
    fn convolve_merged_is_a_causal_fir_per_channel_scaled_by_gain() {
        // Stereo, no history (hist_frames 0), 3 frames/channel: interleaved
        // L0 R0 L1 R1 L2 R2.
        let merged = [1.0, 2.0, 0.0, 0.0, 0.0, 0.0];
        let ir = [1.0, 0.5, 0.25];
        let mut out = [0.0; 6];
        convolve_merged(&merged, 0, 2, &ir, [2.0, 3.0], &mut out);
        // Left channel is [1,0,0] convolved with ir, times gain 2: [1, 0.5, 0.25] * 2.
        // Right channel is [2,0,0] convolved with ir, times gain 3: [2, 1, 0.5] * 3.
        assert_eq!(out, [2.0, 6.0, 1.0, 3.0, 0.5, 1.5]);
    }

    #[test]
    fn convolve_merged_reads_history_as_the_frames_before_the_block() {
        // Mono, one frame of history (5.0), then the block [0.0, 0.0].
        let merged = [5.0, 0.0, 0.0];
        let ir = [1.0, 0.5, 0.25];
        let mut out = [0.0; 2];
        convolve_merged(&merged, 1, 1, &ir, [1.0, 0.0], &mut out);
        // n=0 reaches one frame back into history: 0*1 + 5*0.5 = 2.5.
        // n=1 reaches two frames back: 0*1 + 0*0.5 + 5*0.25 = 1.25.
        assert_eq!(out, [2.5, 1.25]);
    }

    #[test]
    fn a_block_split_matches_one_convolution_over_the_whole_signal() {
        // The point of carrying history across calls: splitting one signal
        // into two blocks and convolving them in sequence, carrying the
        // tail, must give the same result as convolving it in one go. This
        // is the property that stops a reverb tail from clicking at every
        // block boundary.
        let ir = synthetic_ir(5);
        let channels = 1;
        let whole = [1.0, 0.3, -0.2, 0.0, 0.5, 0.1, -0.4, 0.2];
        let gains = [1.0, 0.0];

        let mut reference = [0.0; 8];
        convolve_merged(&whole, 0, channels, &ir, gains, &mut reference);

        let (first, second) = whole.split_at(4);
        let mut history = vec![0.0; ir.len() - 1];
        let mut out1 = [0.0; 4];
        let mut scratch: Vec<f32> = history.clone();
        scratch.extend_from_slice(first);
        convolve_merged(&scratch, history.len(), channels, &ir, gains, &mut out1);
        let keep = history.len();
        history.copy_from_slice(&scratch[scratch.len() - keep..]);

        let mut out2 = [0.0; 4];
        scratch.clear();
        scratch.extend_from_slice(&history);
        scratch.extend_from_slice(second);
        convolve_merged(&scratch, history.len(), channels, &ir, gains, &mut out2);

        let streamed: Vec<f32> = out1.iter().chain(out2.iter()).copied().collect();
        assert_eq!(streamed, reference);
    }

    #[test]
    fn dump_captures_the_titles_ir_blocks_and_output() {
        let dir = std::env::temp_dir().join(format!("baremetal-dsp-dump-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // The dump captures whatever the stream actually wrote, so this
        // test does not touch BAREMETAL_GUESS_DSP, which the other test
        // toggles.
        DUMP_DIR.with(|d| *d.borrow_mut() = Some(dir.clone()));
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        // A recognisable pattern, to prove the dump holds the title's own
        // IR bytes and not the synthetic tail.
        let ir: Vec<f32> = (0..0x800).map(|i| i as f32 * 0.25).collect();
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        // Every dumped stream of the process takes the next number (`DUMP_ID`), so the files
        // are named by this stream's own.
        // SAFETY: the stream `XDspActivate` just made.
        let n = unsafe { &*stream }.dump.as_ref().map(|d| d.1).expect("a dumped stream");
        let mut output = vec![0f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 0.5],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);

        let read_f32 = |name: &str| -> Vec<f32> {
            let bytes = std::fs::read(dir.join(name)).unwrap();
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        assert_eq!(read_f32(&format!("stream{n}_ir.f32")), ir);
        let blocks = read_f32(&format!("stream{n}_blocks.f32"));
        assert_eq!(&blocks[..2], &[1.0, 0.5]);
        assert_eq!(&blocks[2..], &input[..]);
        assert_eq!(read_f32(&format!("stream{n}_out.f32")), output);

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
        DUMP_DIR.with(|d| *d.borrow_mut() = None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A response as the title hands it over, filled in after activation: what comes back is the convolution with it.
    #[test]
    fn a_mono_stream_convolves_with_the_titles_own_response() {
        const BLOCK: usize = 0x200;
        let noise = |seed: u32, len: usize| -> Vec<f32> {
            let mut s = seed;
            (0..len).map(|_| { s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345); (s >> 16) as f32 / 65_536.0 - 0.5 }).collect()
        };
        let ir = noise(7, 3 * BLOCK);
        let plan = FftPlan::new(2 * BLOCK);
        let padded = [vec![0.0; BLOCK], ir.clone(), vec![0.0; BLOCK]].concat();
        let mut spectra = Vec::new();
        for at in (0..=ir.len()).step_by(BLOCK) {
            let mut bins: Vec<_> = padded[at..at + 2 * BLOCK].iter().map(|&v| Complex::new(v, 0.0)).collect();
            plan.transform(&mut bins, false);
            bins[0].im = bins[BLOCK].re;
            spectra.extend(bins[..BLOCK].iter().flat_map(|c| [c.re, c.im]));
        }
        spectra.push(f32::from_bits(IR_END));
        spectra.resize(5 * 2 * BLOCK, 0.0);

        let mut dsp = std::ptr::null_mut();
        let mut memory = 0u64;
        let base = std::ptr::from_mut(&mut memory).cast();
        assert_eq!(XDspConnectWithMaximumStreamLimit(base, 0x1_0000, 30, 1, 1, &mut dsp), S_OK);
        let mut held = vec![0f32; spectra.len()];
        let desc = StreamDesc {
            kind: CONVOLUTION, options: 0, frames: BLOCK as u32, channels: 1, ir_floats: held.len() as u32, ir: held.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        held.copy_from_slice(&spectra);
        let input = noise(9, 5 * BLOCK);
        let mut output = vec![1f32; input.len()];
        for (input, output) in input.chunks(BLOCK).zip(output.chunks_mut(BLOCK)) {
            let command = Command { gains: [1.0; 2], input: input.as_ptr(), output: output.as_mut_ptr(), reserved: 0 };
            assert_eq!(XDspSubmitCommand(stream, &command, std::ptr::null_mut()), S_OK);
        }
        let mut expected = vec![0f32; input.len()];
        convolve_merged(&input, 0, 1, &ir, [RESPONSE_GAIN; 2], &mut expected);
        let worst = output.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst < 1e-3, "off by {worst}");
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
        assert!(title_spectra(&spectra[..spectra.len() - 1], BLOCK).is_none(), "another layout");
    }

    #[test]
    fn synthetic_ir_is_deterministic_and_decays() {
        let a = synthetic_ir(16);
        let b = synthetic_ir(16);
        assert_eq!(a, b);
        assert_eq!(a.len(), 16);
        // The tail dies out: the back half carries much less energy than the front half.
        let front: f32 = a[..8].iter().map(|s| s * s).sum();
        let back: f32 = a[8..].iter().map(|s| s * s).sum();
        assert!(back < front);
    }

    #[test]
    fn partitioned_fft_matches_scalar_reference_across_blocks_and_channels() {
        for &(block, channels, ir_len, num_blocks, gains) in &[
            (4usize, 1usize, 3usize, 5usize, [1.0f32, 0.0]),
            (4, 2, 11, 6, [2.0, 0.5]),
            (8, 2, 16, 5, [0.75, 1.25]),
            (64, 1, 200, 6, [1.5, 0.0]),
            (512, 2, TAPS, 12, [0.8, 1.2]),
        ] {
            let ir = synthetic_ir(ir_len);
            let total_frames = block * num_blocks;
            let whole: Vec<f32> = (0..total_frames * channels)
                .map(|i| ((i as f32 * 0.137).sin()) * 0.5)
                .collect();
            let mut reference = vec![0.0f32; whole.len()];
            convolve_merged(&whole, 0, channels, &ir, gains, &mut reference);

            let mut conv = PartitionedConvolver::new(block, channels, &ir);
            let mut streamed = Vec::with_capacity(whole.len());
            let mut out = vec![0.0f32; block * channels];
            for b in 0..num_blocks {
                let start = b * block * channels;
                conv.process(&whole[start..start + block * channels], gains, &mut out);
                streamed.extend_from_slice(&out);
            }
            let max_err = streamed
                .iter()
                .zip(reference.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-3,
                "block={block} ch={channels} ir_len={ir_len}: max_err={max_err}"
            );
        }
    }

    #[test]
    fn partitioned_fft_unit_impulse_reproduces_ir_across_partitions() {
        let ir = synthetic_ir(1300);
        let block = 512;
        let channels = 2;
        let gains = [1.0, -0.5];
        let mut conv = PartitionedConvolver::new(block, channels, &ir);
        let mut collected = Vec::new();
        let mut out = vec![0.0f32; block * channels];
        for b in 0..4 {
            let mut input = vec![0.0f32; block * channels];
            if b == 0 {
                input[0] = 1.0; // L impulse
                input[1] = 2.0; // R impulse
            }
            conv.process(&input, gains, &mut out);
            collected.extend_from_slice(&out);
        }
        for (i, &h) in ir.iter().enumerate() {
            let l = collected[i * 2];
            let r = collected[i * 2 + 1];
            assert!((l - h * gains[0]).abs() < 1e-4, "L mismatch at {i}: {l} vs {}", h * gains[0]);
            assert!(
                (r - h * 2.0 * gains[1]).abs() < 1e-4,
                "R mismatch at {i}: {r} vs {}",
                h * 2.0 * gains[1]
            );
        }
        // Past the end of the IR, output returns to 0.
        for i in ir.len()..(block * 4) {
            assert!(collected[i * 2].abs() < 1e-4, "L tail non-zero at {i}");
            assert!(collected[i * 2 + 1].abs() < 1e-4, "R tail non-zero at {i}");
        }
    }

    #[test]
    fn partitioned_fft_in_place_matches_out_of_place() {
        let ir = synthetic_ir(1500);
        let block = 512;
        let channels = 2;
        let gains = [0.6, 1.4];
        let mut conv_oop = PartitionedConvolver::new(block, channels, &ir);
        let mut conv_ip = PartitionedConvolver::new(block, channels, &ir);
        for b in 0..5 {
            let input: Vec<f32> = (0..block * channels)
                .map(|i| (((b * block * channels + i) as f32) * 0.23).cos())
                .collect();
            let mut out_oop = vec![0.0f32; block * channels];
            conv_oop.process(&input, gains, &mut out_oop);
            let mut buf_ip = input.clone();
            conv_ip.process_in_place(&mut buf_ip, gains);
            assert_eq!(out_oop, buf_ip);
        }
    }
}
