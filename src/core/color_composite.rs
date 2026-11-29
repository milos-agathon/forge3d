//! Linear premultiplied pixels for CPU-authored GPU textures.

#[derive(Clone, Copy, Default)]
pub(crate) struct LinearPremultiplied(pub(crate) [f32; 4]);

pub(crate) fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

pub(crate) fn decode_straight_srgb(mut rgba: [f32; 4]) -> [f32; 4] {
    for channel in &mut rgba[..3] {
        *channel = srgb_to_linear(*channel);
    }
    rgba
}

impl LinearPremultiplied {
    pub(crate) fn from_srgb8(pixel: &[u8]) -> Self {
        let alpha = f32::from(pixel[3]) / 255.0;
        let decode = |channel: u8| srgb_to_linear(f32::from(channel) / 255.0) * alpha;
        Self([decode(pixel[0]), decode(pixel[1]), decode(pixel[2]), alpha])
    }

    pub(crate) fn over(self, destination: Self) -> Self {
        let remaining = 1.0 - self.0[3];
        Self(std::array::from_fn(|i| {
            self.0[i] + destination.0[i] * remaining
        }))
    }

    pub(crate) fn rgba16f_bits(self) -> [u16; 4] {
        self.0.map(|channel| half::f16::from_f32(channel).to_bits())
    }

    pub(crate) fn srgb8(self) -> [u8; 4] {
        let alpha = self.0[3].clamp(0.0, 1.0);
        let mut bytes = [0; 4];
        if alpha > 0.0 {
            for (encoded, channel) in bytes.iter_mut().zip(&self.0[..3]) {
                let value = (channel / alpha).clamp(0.0, 1.0);
                let srgb = if value <= 0.0031308 {
                    value * 12.92
                } else {
                    1.055 * value.powf(1.0 / 2.4) - 0.055
                };
                *encoded = (srgb * 255.0).round_ties_even() as u8;
            }
        }
        bytes[3] = (alpha * 255.0).round_ties_even() as u8;
        bytes
    }
}
