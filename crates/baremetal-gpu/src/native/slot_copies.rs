//! `BAREMETAL_SLOT_COPIES`: the views the title copied into a heap, read as the slots of a submission's tables are.
//!
//! The title copies some 4,500 views a frame into its ring, one at a time. The drain before each submission wrote every one
//! with a stamp, which the read of that submission's slots then had to look at again, and which went when the ring came
//! round. [`NativeHost::read_heap`] writes most of them with none, so the later read finds them as it leaves them itself.
use super::*;

/// A slot written by the title: its heap, index and address, whether that can be read, and the record written.
type Written<B> = (Rc<NativeHeap<B>>, usize, u64, bool, [u8; 12]);

impl<B: DescriptorBackend> NativeHost<B> {
    /// Reads the slots `written` of `heap`. Whether it did: else they are mirrored one by one.
    pub(in crate::native) fn read_copies(&self, heap: &Rc<NativeHeap<B>>, written: &[Written<B>]) -> bool {
        let on = crate::native::ab::Switch::SlotCopies.enabled(self.slots.copies);
        if !on || !self.slots.on.get() || !self.reads_heap(heap) { return false; }
        let mut wanted = self.slots.copied.take();
        wanted.fit(heap.count);
        for &(_, index, handle, _, record) in written {
            self.clean_tables.invalidate(heap.start, index, index + 1);
            // SAFETY: `reads_heap` found the whole heap readable.
            let now = unsafe { record_loaded(handle) };
            // Another record there now was written later and is in the queue too.
            if same_record(&now, &record) { wanted.add(index..index + 1, TypedPromote::None); }
        }
        wanted.sort();
        self.read_heap(heap, &wanted, None);
        wanted.clear();
        self.slots.copied.replace(wanted);
        frame_time::count(Metric::SlotCopies, written.len() as u64);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::direct_vsharp::tests::{cbv_vsharp, struct_vsharp, write_guest_slot};
    use super::super::tests::{TEXTURES, World, random, texture_view, typed_view};
    use super::*;
    use crate::descriptor::View;
    use PrepMode::{On, Verify};

    /// What the title copies after a submission's slots were read is no part of its cover, and ends it.
    #[test]
    fn copies_read_later_do_not_stand_for_the_read_of_the_cover() {
        let mut w = World::new((On, true));
        w.host.slots.copies = true;
        w.host.slots.keep = true;
        w.host.slots.changes = On;
        w.host.slots.threads = slot_threads::Threads::new(2, false, 1);
        write_guest_slot(&mut w.records[0], u32::MAX, 1, cbv_vsharp(0x7000_0400, 256));
        let list = w.list(&[(0, 192, None)]);
        let _tables = w.host.clean_tables.begin(true);
        w.host.take_slots(&[&list]);
        assert!(w.host.slots.deferred.get().is_some() && w.host.clean_tables.covered.get().is_some());
        write_guest_slot(&mut w.records[0], u32::MAX, 1, cbv_vsharp(0x7001_0400, 256));
        let copies: Vec<_> = (0..192).map(|index| {
            let handle = w.heap.start + index as u64 * 32;
            (w.heap.clone(), index, handle, true, record_at(handle))
        }).collect();
        assert!(w.host.read_copies(&w.heap, &copies));
        assert!(w.host.slots.kept.borrow().is_empty());
        w.host.register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
        assert!(!w.host.keep_cover());
    }

    /// Views of every kind written at random: read at the drain, every entry shows after the next submission what it does
    /// when each was mirrored, whether a table reaches it or not.
    #[test]
    fn copies_read_together_show_what_a_mirror_of_each_shows() {
        let (mut light, mut waited, mut found) = ([0; 2], 0, 0);
        for seed in 1..=60 {
            let mut random = random(seed);
            let mut worlds = [(On, false), (On, true), (Verify, true)].map(|(mode, copies)| {
                let mut world = World::new((mode, true));
                world.host.slots.copies = copies;
                if seed % 2 == 0 { world.host.mirror_cache_limit = 4; }
                world
            });
            // What the views in the slots are of: typed buffers, or which texture until that is released. The host makes no
            // writable view of a whole texture.
            let (mut alive, mut typed, mut names) = ([false; TEXTURES.len()], [false; 200], [None::<usize>; 200]);
            for step in 0..50 {
                for (few, (key, alive)) in TEXTURES.into_iter().zip(&mut alive).enumerate() {
                    match random(if *alive { 30 } else { 3 }) {
                        0 if *alive => {
                            for world in &worlds { world.host.release_resource(key); }
                            crate::descriptor::forget(key);
                            names.iter_mut().for_each(|name| *name = name.filter(|&n| n != few));
                            *alive = false;
                        }
                        1 => {
                            for world in &worlds {
                                world.host.register_texture(key, &Rc::new(key + step));
                                world.host.remirror_shown(key);
                            }
                            *alive = true;
                        }
                        _ => {}
                    }
                }
                let mut written = std::collections::BTreeSet::new();
                for _ in 0..random(24) {
                    let (index, from, few, kind) = (random(200) as usize, random(200) as usize, random(3) as usize, random(12));
                    // Within one pool: a view over two is a span, and which of several shows it is up to a hash map.
                    let (at, size) = (0x7000_0000 + random(4) * 0x1_0000 + random(200) * 256, 16 * (1 + random(180) as u32));
                    let stride = [4, 8, 16, 32, 48][random(5) as usize];
                    typed[index] = if kind < 9 { kind == 8 } else { typed[from] };
                    names[index] = match kind { 0..=3 | 8 => None, 4..=7 if alive[few] => (kind != 7).then_some(few), _ => names[from] };
                    written.insert(index);
                    for world in &mut worlds {
                        let copied = world.records[from];
                        match kind {
                            0 => write_guest_slot(&mut world.records[index], u32::MAX, 1, cbv_vsharp(at, size)),
                            1 => write_guest_slot(&mut world.records[index], u32::MAX, 1, struct_vsharp(at, size.div_ceil(stride), stride)),
                            2 => world.records[index] = [0; 8],
                            3 => world.record(index, &View::Constant(at, size)),
                            4..=7 if alive[few] => world.record(index, &texture_view(TEXTURES[few], kind == 7)),
                            8 => world.record(index, &typed_view(0x7000_0000 + few as u64 * 0x1_8000, 64)),
                            _ => world.records[index] = copied,
                        }
                    }
                }
                for world in &worlds {
                    let copies: Vec<_> = written.iter().map(|&index| {
                        let handle = world.heap.start + index as u64 * 32;
                        (world.heap.clone(), index, handle, true, record_at(handle))
                    }).collect();
                    assert!(world.host.mirror_expected_batch(&copies).is_empty());
                }
                for (light, world) in light.iter_mut().zip(&worlds) {
                    *light += written.iter().filter(|&&i| world.heap.light.borrow().shown(i).is_some()).count();
                }
                let tables: Vec<_> = (0..random(6))
                    .map(|_| {
                        let (at, slots) = (random(200) as usize, 1 + random(90) as usize);
                        let mask = (at..(at + 64).min(200)).filter(|&i| typed[i] || worlds[0].is_typed(i)).fold(0, |mask, i| mask | 1 << (i - at));
                        (at, slots, (random(3) == 0).then(|| mask & random(u64::MAX)))
                    })
                    .collect();
                for world in &worlds { world.submit(&tables); }
                for index in 0..200 {
                    let [each, together, verified] = [0, 1, 2].map(|n| { let shown = worlds[n].shown(index).0; (shown.0, shown.1, shown.2) });
                    if let Some(few) = names[index] {
                        assert_eq!(together.0[1] as usize & !0xff, TEXTURES[few], "seed {seed}, step {step}, slot {index}: {each:x?}, {together:x?}");
                        found += 1;
                    }
                    // The read also clears the entry of a slot without a view. A view that cannot be made, as its texture was
                    // released, leaves what the entry showed, and that hangs on the clearing.
                    let cleared = worlds[0].holds_view(index).is_none() && together.0 == [0; 3];
                    let waits = names[index].is_none() && worlds[1].heap.pending_mirror.borrow().contains_key(&index);
                    waited += usize::from(waits && together != each);
                    assert!(together == verified && (together == each || cleared || waits), "seed {seed}, step {step}, slot {index}: {each:x?}, {together:x?}, {verified:x?}");
                }
                assert_eq!(worlds[2].host.slots.differs.get(), 0, "seed {seed}, step {step}: {}", worlds[2].host.slots.last.borrow());
                assert_eq!(worlds[2].host.slots.rewritten.get(), 0, "nobody writes between the scans: seed {seed}, step {step}");
            }
        }
        eprintln!("{light:?} copies were light at once; {found} views of a texture showed it; {waited} of 600,000 entries are of a released one and differed");
        assert!(light[0] == 0 && light[1] > 3_000 && found > 10_000 && waited < 3_000);
    }

    /// The title writes slots while the read at the drain and that of the tables are checked.
    #[test]
    fn slots_written_during_the_check_are_no_differences() {
        let mut rewritten = 0;
        for seed in 1..=60 {
            let (mut random, mut during) = (random(seed), random(1000 + seed));
            let mut world = World::new((Verify, true));
            if seed % 4 < 2 { world = world.names(); }
            world.host.slots.copies = true;
            if seed % 2 == 0 { world.host.mirror_cache_limit = 4; }
            for key in TEXTURES { world.host.register_texture(key, &Rc::new(key)); }
            let start = world.heap.start;
            let write = move |index: u64, kind: u64, few: u64| {
                let at = start + index * 32;
                let direct = |v| {
                    // SAFETY: a slot of the test's heap, which only this thread uses.
                    write_guest_slot(unsafe { &mut *(at as *mut [u32; 8]) }, u32::MAX, crate::descriptor::direct_guest_gen(v), v);
                };
                match kind {
                    0 | 1 => direct(NULL_VSHARP),
                    2 | 3 => direct(struct_vsharp(0x7000_0000 + few * 2048, 1, 2044)),
                    4 => direct(cbv_vsharp(0x7001_0000 + few * 256, 256)),
                    5 if few == 0 => crate::descriptor::record(at, View::Constant(0x7000_0400, 256)),
                    5 => crate::descriptor::record(at, typed_view(0x7000_0000 + few * 0x1_8000, 64)),
                    6 | 7 => crate::descriptor::record(at, texture_view(TEXTURES[few as usize], false)),
                    // SAFETY: as above. The first leaves the slot as one whose writer is not done, if it holds a buffer.
                    8 => unsafe { (at as *mut u32).add(3).write(0) },
                    _ => unsafe { (at as *mut [u32; 8]).write([0; 8]) },
                }
            };
            world.host.slots.meanwhile.replace(Some(Box::new(move || for _ in 0..during(12) { write(during(40), during(10), during(3)); })));
            for step in 0..50 {
                let copies: Vec<_> = (0..random(24)).map(|_| {
                    let index = random(40);
                    write(index, random(8), random(3));
                    (world.heap.clone(), index as usize, start + index * 32, true, record_at(start + index * 32))
                }).collect();
                world.host.mirror_expected_batch(&copies);
                world.submit(&[(random(30) as usize, 1 + random(10) as usize, None)]);
                assert_eq!(world.host.slots.differs.get(), 0, "seed {seed}, step {step}: {}", world.host.slots.last.borrow());
            }
            rewritten += world.host.slots.rewritten.get();
        }
        assert!(rewritten > 1_000, "{rewritten}");
    }
}
