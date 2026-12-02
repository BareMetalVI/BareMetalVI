/// Fused f32 reference for the Windows shader probes. Callers prepare operands
/// according to the instruction's input denormal rules before calling this.
pub(super) fn fused_f32(a: f32, b: f32, c: f32) -> u32 {
    let rounded = a.mul_add(b, c);
    let magnitude = rounded.abs();
    if magnitude < f32::MIN_POSITIVE {
        return rounded.to_bits() & 0x8000_0000;
    }
    // At the normal boundary, keep the probe's before-rounding flush rule.
    // Keep its existing NaN conversion as well.
    if magnitude == f32::MIN_POSITIVE || rounded.is_nan() {
        let wide = f64::from(a).mul_add(f64::from(b), f64::from(c));
        if wide.abs() < f64::from(f32::MIN_POSITIVE) {
            return rounded.to_bits() & 0x8000_0000;
        }
        if wide.is_nan() {
            return (wide as f32).to_bits();
        }
    }
    rounded.to_bits()
}

#[test]
fn fused_f32_rounds_directly_at_a_normal_midpoint() {
    let a = f32::from_bits(0x3f80_0800);
    let c = f32::from_bits(0x0d80_0000);
    assert_eq!(fused_f32(a, a, c), 0x3f80_1001);
    assert_eq!(fused_f32(-a, a, -c), 0xbf80_1001);
}

#[test]
fn fused_f32_preserves_signed_zero_and_flushes_before_rounding() {
    let below_one = f32::from_bits(1.0f32.to_bits() - 1);
    let min = f32::MIN_POSITIVE;
    assert_eq!(fused_f32(min, below_one, 0.0), 0.0f32.to_bits());
    assert_eq!(fused_f32(-min, below_one, 0.0), (-0.0f32).to_bits());
    assert_eq!(fused_f32(min, 1.0, 0.0), min.to_bits());
    assert_eq!(fused_f32(-0.0, 1.0, -0.0), (-0.0f32).to_bits());
}
