//! MAD-FWSP: `reload_ple_rows` patches the owned plegg table in place.
//! Runs against the real LFO artifacts when present, skips otherwise.
//! The test restores the sidecar row bytes exactly and re-verifies.

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};

fn paths() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    let gguf = std::env::var_os("LFO_GGUF")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/home/sn/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf".into());
    let plegg = gguf.with_extension("plegg");
    (gguf.is_file() && plegg.is_file()).then_some((gguf, plegg))
}

#[test]
fn reload_ple_rows_patches_owned() {
    let Some((gguf, plegg)) = paths() else {
        eprintln!("skip: LFO artifacts not present");
        return;
    };
    let mut w = model::Weights::open_with_ngram(&gguf, Some(plegg.as_path()), false).unwrap();
    assert!(w.plegg.is_some(), "plegg path recorded");
    assert!(w.ngram.owned, "table is the owned mirror");

    let row = 7u64;
    let srow = |f: &mut std::fs::File| {
        let mut buf = vec![0u8; 80];
        f.seek(SeekFrom::Start(4096 + row * 80)).unwrap();
        f.read_exact(&mut buf).unwrap();
        buf
    };
    let baseline = w.ple_table.dequant_rows(&w.model, row, 1);

    // tamper the sidecar row: zero the first code byte (values must move)
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&plegg)
        .unwrap();
    let orig = srow(&mut f);
    let mut tampered = orig.clone();
    tampered[0] = 0;
    f.seek(SeekFrom::Start(4096 + row * 80)).unwrap();
    f.write_all(&tampered).unwrap();
    f.sync_all().unwrap();

    let n = w.reload_ple_rows(&[row]).unwrap();
    assert_eq!(n, 1);
    let after = w.ple_table.dequant_rows(&w.model, row, 1);
    assert_ne!(after, baseline, "reloaded row must differ after the tamper");

    // restore exactly, reload again, and the decode must be the baseline
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&plegg)
        .unwrap();
    f.seek(SeekFrom::Start(4096 + row * 80)).unwrap();
    f.write_all(&orig).unwrap();
    f.sync_all().unwrap();
    w.reload_ple_rows(&[row]).unwrap();
    let restored = w.ple_table.dequant_rows(&w.model, row, 1);
    assert_eq!(restored, baseline, "restore must be exact");
}

#[test]
fn reload_refuses_without_plegg() {
    // bundled table: reload must refuse, not corrupt
    let Some(g) = std::env::var_os("LFO_GGUF") else {
        eprintln!("skip: LFO_GGUF not set");
        return;
    };
    let gguf = std::path::PathBuf::from(g);
    if !gguf.is_file() {
        return;
    }
    let mut w = model::Weights::open(&gguf).unwrap();
    assert!(w.plegg.is_none());
    assert!(w.reload_ple_rows(&[0]).is_err());
}
