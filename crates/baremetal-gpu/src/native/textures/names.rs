use baremetal_core::fast_hash::HashSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use baremetal_backend::resources::PresentBackend;
use baremetal_metal::frame_time::{Metric, stream_timer};
use baremetal_metal::metal::Metal;

use super::super::host::DescriptorBackend;
use super::bake::named_offlock::Prepared;
use super::Title;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::native) enum Mode {
    Off,
    On,
    Verify,
}

impl Mode {
    pub(super) fn of(value: &str) -> Self {
        match value {
            "1" => Mode::On,
            "verify" => Mode::Verify,
            _ => Mode::Off,
        }
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| Mode::of(&baremetal_core::switches::NAMES_ONCE_A_FRAME.value()))
}

#[derive(Default)]
pub(super) struct FrameNames {
    frame: u64,
    give_ups: u64,
    pub(super) keys: HashSet<usize>,
    // SUBMIT_ORDER permits only one cached submission between sync and queue handoff.
    pub(super) in_flight: bool,
    pub(super) under_way: super::under_way::UnderWay,
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    pub(in crate::native) fn names_for_frame(
        &mut self,
        frame: u64,
        mode: Mode,
        scan: impl FnOnce(&Self) -> HashSet<usize>,
    ) -> HashSet<usize> {
        let give_ups = self.host.texture_give_ups();
        let budget = &mut self.budget;
        let budget_due = budget.check_due(frame, budget.serial.saturating_add(1));
        let cached = &budget.frame_names;
        if frame == 0
            || frame != cached.frame
            || give_ups != cached.give_ups
            || budget_due
            || budget.trace_due()
        {
            let keys = scan(self);
            self.realize_names(&keys);
            self.pin_names(&keys);
            let cached = &mut self.budget.frame_names;
            cached.frame = frame;
            cached.give_ups = give_ups;
            cached.keys.clone_from(&keys);
            return keys;
        }

        if mode == Mode::Verify {
            let full = scan(self);
            let cached = &self.budget.frame_names.keys;
            let missing = full.difference(cached).count();
            static WARNED: AtomicBool = AtomicBool::new(false);
            if missing > 0 && !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    missing,
                    full = full.len(),
                    cached = cached.len(),
                    "frame texture names omitted keys from the full scan"
                );
            }
        }

        // Plain stores can add names without any host notification. Protect unknown names by
        // deferring reclamation through queue handoff, even if sync brings us over budget.
        // Bindless discovery and the existing wanted queue still make textures during sync.
        self.budget.frame_names.in_flight = true;
        if super::bake::scan_fast_mode() == super::bake::FastMode::On {
            return HashSet::default();
        }
        let keys = self.budget.frame_names.keys.clone();
        self.pin_names(&keys);
        keys
    }

    pub(in crate::native) fn finish_submission_names(&mut self, named: HashSet<usize>) {
        let _finish = stream_timer(Metric::StreamFinishNames);
        if !named.is_empty() {
            self.let_named_go(named);
        }
        self.budget.frame_names.in_flight = false;
        self.names_under_way(self.host.backend.work_mark());
        self.forget_done(|t, mark| t.host.backend.work_done(mark));
    }

    #[cfg(test)]
    pub(in crate::native) fn name_pins(&self, key: usize) -> u32 {
        self.budget
            .named
            .get(&key)
            .copied()
            .unwrap_or(0)
            .max(u32::from(
                self.budget.frame_names.in_flight && self.budget.frame_names.keys.contains(&key),
            ))
    }
}

impl Title<Metal> {
    pub(in crate::native) fn keep_submission_names(
        &mut self,
        lists: &super::super::glue::Lists,
        prepared: Option<Prepared>,
    ) -> HashSet<usize> {
        let prepared = prepared.filter(|p| p.current(self) && p.slots_unchanged());
        let mode = mode();
        let named = {
            let _frame_names = baremetal_metal::frame_time::Timer::new(
                baremetal_metal::frame_time::Metric::SyncNamedFrameNames,
            );
            // `BAREMETAL_COVERED_NAMED`, `BAREMETAL_COVERED_UNDER_WAY` and for a while
            // `BAREMETAL_TARGETS_LET_GO`: every submission's names, also those a frame's first one
            // stands in for below.
            let bring_back = super::covered::named_on();
            let under_way = self.budget.frame_names.under_way.mode != Mode::Off;
            let census = super::copy_census::on();
            let watched = self.let_go.reads_names();
            let mut own = (bring_back || under_way || census || watched).then(|| {
                let names = super::super::list_local::scan_names_for_lists(self, lists);
                if watched {
                    names.iter().for_each(|&key| self.target_named(key));
                }
                if census {
                    super::copy_census::named(names.iter().copied());
                }
                if under_way {
                    self.note_names(lists, names.clone());
                }
                let covered: HashSet<usize> = names.iter().copied().filter(|&k| bring_back && self.host.is_covered(k)).collect();
                if !covered.is_empty() {
                    self.bring_back_named(super::super::list_local::namers(self, lists, &covered));
                }
                names
            });
            if baremetal_metal::gfx::texture_layout::metering() {
                let keys = own.get_or_insert_with(|| prepared.as_ref().map_or_else(
                    || super::super::list_local::scan_names_for_lists(self, lists), |p| p.names(self, lists)));
                super::at_use::meter_names(keys.iter().copied());
            }
            let scan_names = |t: &Self| own.clone().unwrap_or_else(|| prepared.as_ref().map_or_else(
                || super::super::list_local::scan_names_for_lists(t, lists), |p| p.names(t, lists)));
            if mode == Mode::Off {
                if self.names_wanted() {
                    let keys = scan_names(self);
                    self.realize_names(&keys);
                    self.pin_names(&keys);
                    keys
                } else {
                    HashSet::default()
                }
            } else {
                self.names_for_frame(crate::frame::current(), mode, |t| {
                    scan_names(t)
                })
            }
        };
        super::super::list_local::keep_heap_draw_sources_for_lists(self, lists, prepared);
        named
    }
}
