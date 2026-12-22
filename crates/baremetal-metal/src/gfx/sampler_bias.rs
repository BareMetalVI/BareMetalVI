//! A Metal heap entry carries its own bias. With the converter's sampler-bias flag,
//! that field affects implicit samples, but explicit gradients can ignore it.
//! On systems with native bias use the sampler state for both and zero the entry
//! bias. Keep the descriptor-only path for other systems and unsupported values.
use super::{
    Metal, Sampler, SamplerDesc, SamplerReduction, dynamic_sampler_descriptor, resource_id,
    set_sampler_reduction,
};
use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2_metal::{MTLDevice, MTLGPUFamily, MTLSamplerState};
use std::cell::RefCell;

type State = Retained<ProtocolObject<dyn MTLSamplerState>>;

struct Variant {
    base: u64,
    units: i16,
    state: State,
}

#[derive(Default)]
pub(crate) struct NativeBias {
    // Each heap contains just a GPU ID. Retain old states across a slot rewrite and
    // until device teardown, like the zero-bias cache. There are few distinct pairs.
    states: RefCell<Vec<Variant>>,
}

fn representable(bias: f32) -> Option<i16> {
    // MTLSamplerDescriptor.lodBias has six fractional bits. Never round an existing
    // converter bias to a different value merely to move it to the sampler.
    let units = bias * 64.0;
    (bias != 0.0 && (-1024.0..1024.0).contains(&units) && units.trunc() == units)
        .then_some(units as i16)
}

impl Metal {
    pub(super) fn sampler_entry(&self, sampler: &Sampler, bias: f32) -> (u64, f32) {
        let base = resource_id(sampler.0.gpuResourceID());
        let Some(units) = representable(bias) else {
            return (base, bias);
        };
        if let Some(hit) = self
            .native_bias
            .states
            .borrow()
            .iter()
            .find(|v| v.base == base && v.units == units)
        {
            return (resource_id(hit.state.gpuResourceID()), 0.);
        }
        // The limit counts unique argument-buffer samplers for the entire app.
        // Reserve at least half for the original cache and the static samplers.
        let max = self.dev.maxArgumentBufferSamplerCount();
        let count = self.native_bias.states.borrow().len();
        if count >= max / 2 || count + self.samplers.borrow().len() >= max.saturating_sub(1) {
            return (base, bias);
        }
        let desc = self
            .samplers
            .borrow()
            .iter()
            .find(|(_, v)| std::ptr::eq(&**v, &*sampler.0))
            .map(|(d, _)| *d);
        let Some(state) = desc.and_then(|d| self.make_sampler(&d, bias)) else {
            return (base, bias);
        };
        let id = resource_id(state.gpuResourceID());
        self.native_bias
            .states
            .borrow_mut()
            .push(Variant { base, units, state });
        (id, 0.)
    }

    pub(super) fn make_sampler(&self, d: &SamplerDesc, bias: f32) -> Option<State> {
        let sd = dynamic_sampler_descriptor(d);
        if bias != 0. {
            if !sd.respondsToSelector(objc2::sel!(setLodBias:)) {
                return None;
            }
            sd.setLodBias(bias);
            if sd.lodBias() != bias {
                return None;
            }
        }
        if baremetal_core::switch_on!(baremetal_core::switches::SAMPLER_REDUCTION)
            && d.reduction != SamplerReduction::WeightedAverage
            && self.dev.supportsFamily(MTLGPUFamily::Apple10)
        {
            set_sampler_reduction(&sd, d);
        }
        self.dev.newSamplerStateWithDescriptor(&sd)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::{Filter, ResourceBackend};

    #[test]
    fn bias_accepts_only_exact_nonzero_s4_6_values() {
        for units in -1024..1024 {
            let bias = units as f32 / 64.0;
            assert_eq!(representable(bias), (units != 0).then_some(units));
        }
        for invalid in [
            -0.0,
            1. / 128.,
            -0.1,
            15.999,
            16.,
            -16.01,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert!(representable(invalid).is_none());
        }
    }

    #[test]
    fn different_rewrites_are_distinct_and_earlier_states_remain_alive() {
        let m = Metal::new().unwrap();
        let d = SamplerDesc {
            mip: Filter::Linear,
            ..Default::default()
        };
        let s = m.create_sampler(&d).unwrap();
        let first = m.sampler_entry(&s, 0.);
        assert_eq!(m.sampler_entry(&s, 1. / 128.), (first.0, 1. / 128.));
        if !dynamic_sampler_descriptor(&d).respondsToSelector(objc2::sel!(setLodBias:)) {
            assert_eq!(m.sampler_entry(&s, -0.75), (first.0, -0.75));
            return;
        }
        let second = m.sampler_entry(&s, -0.75);
        let third = m.sampler_entry(&s, -1.5);
        assert_eq!((second.1, third.1), (0., 0.));
        assert_ne!(first.0, second.0);
        assert_ne!(second.0, third.0);
        drop(s);
        let s = m.create_sampler(&d).unwrap();
        assert_eq!(m.sampler_entry(&s, -0.75), second);
        assert_eq!(m.sampler_entry(&s, 0.), first);
        let other = m
            .create_sampler(&SamplerDesc {
                mag: Filter::Linear,
                min: Filter::Linear,
                ..d
            })
            .unwrap();
        let fourth = m.sampler_entry(&other, -0.75);
        assert_ne!(fourth.0, second.0);
        assert_eq!(m.native_bias.states.borrow().len(), 3);
    }
}
