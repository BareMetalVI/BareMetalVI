#!/usr/bin/env python3
"""M0's picture score: one number pair per comparison, nothing written anywhere else.

Usage: tools/macos/picture-score.py <reference.png> <actual.png> [<mask.png>]

SSIM on the tone-mapped frame's luminance (8x8 uniform windows, the usual constants) plus the
mean absolute colour error over the mask -- the mask is the character mask when a scene keeps
one (<mask.png>, non-zero pixels select), else the whole frame. Reference pictures live outside
the repository (one per bench scene); this tool reads two files and prints one line:

    ssim=<0..1> mean_err=<0..255>

Shortcuts, marked as such: 8-bit RGB/RGBA non-interlaced PNGs and binary P6 PPMs (the pass
trace's dumps are PPM; sips converts when a screen capture is compared); uniform-window SSIM
rather than a Gaussian one; no colour-management, the dumps are compared as stored. A scene's
mask, when it has none, scores the whole frame -- name that in the issue the score enters.
"""
import struct
import sys
import zlib


def read_png(path):
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] == b"P6\n" or data[:2] == b"P6":
        return read_ppm(data, path)
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        sys.exit(f"{path}: not a PNG nor a P6 PPM (the pass trace's dumps are PPM)")
    pos = 8
    width = height = depth = ctype = None
    idat = bytearray()
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            width, height, depth, ctype, comp, filt, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or interlace != 0 or ctype not in (2, 6):  # PPM takes its own reader
                sys.exit(f"{path}: need 8-bit RGB/RGBA, non-interlaced (got depth={depth} type={ctype} interlace={interlace})")
            if comp or filt:
                sys.exit(f"{path}: unsupported compression/filter method")
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
        pos += 12 + length
    channels = 3 if ctype == 2 else 4
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    out = bytearray(width * height * channels)
    prev = bytearray(stride)
    pos = 0
    for y in range(height):
        (ftype,) = struct.unpack("B", raw[pos:pos + 1])
        pos += 1
        line = bytearray(raw[pos:pos + stride])
        pos += stride
        if ftype == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                upleft = prev[i - channels] if i >= channels else 0
                up = prev[i]
                p = left + up - upleft
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - upleft)
                pred = left if (pa <= pb and pa <= pc) else (up if pb <= pc else upleft)
                line[i] = (line[i] + pred) & 0xFF
        elif ftype != 0:
            sys.exit(f"{path}: row filter {ftype}")
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return width, height, channels, out


def read_ppm(data, path):
    # P6 only, binary, 255 max: the pass trace's dumps and nothing else.
    pos = 0
    fields = []
    while len(fields) < 4:
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos] not in b"\n\r":
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        fields.append(data[start:pos])
    width, height, maximum = (int(f) for f in fields[1:4])
    pos += 1
    if maximum != 255:
        sys.exit(f"{path}: PPM max {maximum}, need 255")
    px = data[pos:pos + width * height * 3]
    if len(px) != width * height * 3:
        sys.exit(f"{path}: truncated PPM")
    return width, height, 3, bytearray(px)


def luminance(width, height, channels, px):
    lum = [0.0] * (width * height)
    for i in range(width * height):
        r, g, b = px[i * channels], px[i * channels + 1], px[i * channels + 2]
        lum[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return lum


def ssim(a, b, width, height, win=8):
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    total = count = 0
    for oy in range(0, height - win + 1, win):
        for ox in range(0, width - win + 1, win):
            n = win * win
            sa = sb = saa = sbb = sab = 0.0
            for y in range(oy, oy + win):
                row = y * width
                for x in range(ox, ox + win):
                    av, bv = a[row + x], b[row + x]
                    sa += av
                    sb += bv
                    saa += av * av
                    sbb += bv * bv
                    sab += av * bv
            ma, mb = sa / n, sb / n
            va, vb = saa / n - ma * ma, sbb / n - mb * mb
            cov = sab / n - ma * mb
            num = (2 * ma * mb + c1) * (2 * cov + c2)
            den = (ma * ma + mb * mb + c1) * (va + vb + c2)
            total += num / den
            count += 1
    return total / count if count else 0.0


def mean_err(width, height, channels_a, px_a, channels_b, px_b, mask):
    # Each image strides by its own channels (a PNG reference may be RGBA, a dump RGB).
    total = count = 0
    for i in range(width * height):
        if mask is not None and mask[i] == 0:
            continue
        base_a, base_b = i * channels_a, i * channels_b
        for c in range(3):
            total += abs(px_a[base_a + c] - px_b[base_b + c])
            count += 1
    return total / count if count else 0.0


def main(argv):
    if len(argv) not in (3, 4):
        sys.exit(__doc__)
    rw, rh, rc, rp = read_png(argv[1])
    aw, ah, ac, ap = read_png(argv[2])
    if (rw, rh) != (aw, ah):
        sys.exit(f"size mismatch: {argv[1]} is {rw}x{rh}, {argv[2]} is {aw}x{ah}")
    mp = None
    if len(argv) == 4:
        mw, mh, mc, mp = read_png(argv[3])
        if (mw, mh) != (rw, rh):
            sys.exit(f"mask size mismatch: {mw}x{mh} vs {rw}x{rh}")
        if mc not in (3, 4):
            sys.exit("mask must be RGB/RGBA")
    lum_a = luminance(rw, rh, rc, rp)
    lum_b = luminance(aw, ah, ac, ap)
    mask = [mp[i * mc] for i in range(rw * rh)] if mp is not None else None
    print(f"ssim={ssim(lum_a, lum_b, rw, rh):.4f} mean_err={mean_err(rw, rh, rc, rp, ac, ap, mask):.2f}")


if __name__ == "__main__":
    main(sys.argv)