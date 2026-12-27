#![cfg(test)]
#[cfg(not(loom))]
compile_error!("Run this model with RUSTFLAGS='--cfg loom'");
use loom::sync::atomic as slot_atomic;
use loom::{sync::Arc, thread};
#[path = "../../aetheris-rt-core/src/slot.rs"]
mod slot;
use slot::AtomicSeqlockSlot;

fn explore(readers: usize, writers: usize) {
    let mut model = loom::model::Builder::new();
    model.preemption_bound = Some(2);
    let schedules = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = schedules.clone();
    model.check(move || {
        count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let s = Arc::new(AtomicSeqlockSlot::<2>::new());
        let mut handles = Vec::new();
        let mut publications = Vec::new();
        for i in 1..=writers {
            let w = s.clone();
            publications.push(thread::spawn(move || {
                let v = i as u8;
                if writers == 1 {
                    assert_eq!(w.write(&[1, 1]), 2);
                    assert_eq!(w.write(&[2, 2]), 4);
                    Some((4, 2))
                } else {
                    w.write_slice(&[v, v]).map(|seq| (seq, v))
                }
            }));
        }
        for _ in 0..readers {
            let r = s.clone();
            handles.push(thread::spawn(move || {
                let mut out = [9, 9];
                let observed = r.read(&mut out, 1);
                if let Some(seq) = observed {
                    assert_eq!(out[0], out[1]);
                    if writers == 1 {
                        assert_eq!(seq, 2 * out[0] as u64);
                    }
                } else {
                    assert_eq!(out, [9, 9]);
                }
                observed.map(|seq| (seq, out[0]))
            }));
        }
        let mut committed = vec![(0, 0)];
        if writers == 1 {
            committed.push((2, 1));
        }
        for writer in publications {
            if let Some(pair) = writer.join().unwrap() {
                committed.push(pair);
            }
        }
        committed.sort_unstable();
        for (i, pair) in committed.iter().enumerate() {
            assert_eq!(pair.0, 2 * i as u64);
        }
        for h in handles {
            if let Some(pair) = h.join().unwrap() {
                assert!(committed.contains(&pair));
            }
        }
        let (seq, v) = s.read_copy(1).unwrap();
        assert_eq!(Some(&(seq, v[0])), committed.last());
        assert!(v == [1, 1] || v == [2, 2]);
    });
    eprintln!(
        "readers={readers} writers={writers} schedules={}",
        schedules.load(std::sync::atomic::Ordering::Relaxed)
    );
}

#[test]
fn last_publication() {
    loom::model(|| {
        let s = Arc::new(AtomicSeqlockSlot::<2>::new());
        s.set_test_seq(u64::MAX - 3);
        let other = s.clone();
        let writer = thread::spawn(move || other.write(&[1, 1]));
        let first = s.write(&[2, 2]);
        let second = writer.join().unwrap();
        let end = u64::MAX - 1;
        assert!((first, second) == (end, 0) || (first, second) == (0, end));
        assert_eq!(s.write(&[3, 3]), 0);
        let v = if first == end { 2 } else { 1 };
        assert_eq!(s.read_copy(0), Some((end, [v, v])));
    });
}

#[test]
fn one_reader() {
    explore(1, 1)
}
#[test]
fn two_readers() {
    explore(2, 1)
}
#[test]
fn competing_writers() {
    explore(1, 2)
}
