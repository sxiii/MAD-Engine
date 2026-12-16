//! Host-side per-layer embeddings. Only applications resolve an override.
//! Generic GGUF reads, model discovery, draft and vision loads never consult it.
use crate::{Error, Result};
use gguf::{GgmlType, Model, TensorInfo, Value};
use std::path::{Path, PathBuf};

pub const NAME: &str = "per_layer_token_embd.weight";
pub const ROWS: u64 = 160_003_584;

/// A specified but unusable table must never silently select the bundled one.
pub fn resolve(explicit: Option<PathBuf>) -> Result<Option<PathBuf>> {
    let path = explicit.or_else(|| std::env::var_os("AMD_ENGINE_NGRAM").map(PathBuf::from));
    if let Some(p) = &path {
        let md = p
            .metadata()
            .map_err(|e| Error(format!("n-gram file {p:?}: {e}")))?;
        if !md.is_file() {
            return Err(Error(format!("n-gram path {p:?} is not a regular file")));
        }
    }
    Ok(path)
}

/// File placement is independent of the quantisation of the primary weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table {
    pub replacement: bool,
    pub format: GgmlType,
    pub offset: u64,
    pub row_bytes: u64,
    pub bytes: u64,
    pub mapped_bytes: u64,
}

impl Table {
    pub fn source(self) -> &'static str {
        if self.replacement {
            "replacement"
        } else {
            "bundled"
        }
    }
}

impl std::fmt::Display for Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} {}, {} bytes per row, {:.2} GiB on host",
            self.source(),
            self.format,
            self.row_bytes,
            self.bytes as f64 / (1u64 << 30) as f64
        )
    }
}

pub(crate) fn mismatch(t: &TensorInfo) -> Option<String> {
    (t.shard != 1 || t.dims != [128, ROWS] || !matches!(t.ty, GgmlType::IQ4_NL | GgmlType::BF16))
        .then(|| {
            format!(
                "{NAME}: {} {:?} in shard {}, expected IQ4_NL or BF16 [128, {ROWS}] in shard 2",
                t.ty,
                t.dims,
                t.shard + 1
            )
        })
}

/// MAD-FWSP: LFO files are a single shard with the AQ4 n-gram table bundled
/// as an ordinary tensor (`per_layer_token_embd.weight`, AQ4 gs=32, 160_003_584
/// rows of 80 B). Verified by the MadLfo layout before this runs.
pub(crate) fn select_mad(model: &Model) -> Result<Table> {
    let t = model
        .tensor(NAME)
        .ok_or_else(|| Error(format!("missing {NAME}")))?;
    let a = t.aq.ok_or_else(|| Error(format!("{NAME}: not an AQ tensor")))?;
    anyhow_ensure(
        t.dims == vec![128, ROWS] && a.bits == 4 && a.group_size == 32,
        format!(
            "{NAME}: {:?} {:?} aq(bits={}, gs={}), expected [128, {ROWS}] AQ4 gs=32",
            t.ty, t.dims, a.bits, a.group_size
        ),
    )?;
    let file = &model.files[t.shard];
    Ok(Table {
        replacement: false,
        format: t.ty,
        offset: file.data_offset + t.offset,
        row_bytes: t.row_byte_len(),
        bytes: t.n_bytes(),
        mapped_bytes: file.mmap.len() as u64,
    })
}

fn anyhow_ensure(ok: bool, msg: String) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error(msg))
    }
}

/// Called only after verifying the original layout, including the bundled table.
pub(crate) fn select(model: &mut Model, path: Option<&Path>) -> Result<Table> {
    if model.files.len() != 2 {
        return if path.is_none() {
            select_mad(model)
        } else {
            Err(Error(
                "n-gram replacement needs the two-shard Qwen4 layout".into(),
            ))
        };
    }
    for (i, file) in model.files.iter().enumerate() {
        for (key, expected) in [
            ("split.no", i as u64),
            ("split.count", 2),
            ("split.tensors.count", 912),
        ] {
            if file.kv.get(key).and_then(Value::as_u64) != Some(expected) {
                return Err(Error(format!(
                    "shard {}: expected {key} = {expected}",
                    i + 1
                )));
            }
        }
    }
    if let Some(p) = path {
        model
            .replace_tensor_file(NAME, p)
            .map_err(|e| Error(format!("n-gram file {p:?}: {e}")))?;
    }
    let t = model
        .tensor(NAME)
        .ok_or_else(|| Error(format!("missing {NAME}")))?;
    if let Some(reason) = mismatch(t) {
        return Err(Error(reason));
    }
    let file = &model.files[t.shard];
    Ok(Table {
        replacement: path.is_some(),
        format: t.ty,
        offset: file.data_offset + t.offset,
        row_bytes: t.ty.row_bytes(t.row_len()),
        bytes: t.n_bytes(),
        mapped_bytes: file.mmap.len() as u64,
    })
}
