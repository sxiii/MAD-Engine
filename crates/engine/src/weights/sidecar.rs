//! The MTP sidecar's placement (TODO AR3): the teacher GGUF goes into its own device arena(s),
//! never mixed with the target's, so the trunk and the drafter free independently. Every tensor of
//! [`crate::mtp35::TENSORS`] must be present with its type and dims and carry no AQ header; the
//! upload is sequential (the file is ~2.2 GB, a single stream is plenty and keeps the code simple).

use super::{DeviceTensor, DeviceWeights, LoadReport, STAGING, read};
use crate::mtp35::TENSORS;
use gguf::Model;
use gpu::{Gpu, Heap, Result, Staging};
use std::time::Instant;

/// Loads the teacher MTP sidecar of the `qwen35` dense path: validates the 18 tensors, allocates
/// one device arena sized to their bytes and uploads them in list order.
pub fn load_mtp_sidecar(gpu: &Gpu, model: &Model) -> Result<(DeviceWeights, LoadReport)> {
    if model.kv_str("general.architecture").unwrap_or_default() != "qwen35" {
        return Err(gpu::Error::Missing(format!(
            "the MTP sidecar of a qwen35 dense file, not {:?}",
            model.kv_str("general.architecture").unwrap_or("?")
        )));
    }
    let mut picked = Vec::with_capacity(TENSORS.len());
    let mut total = 0u64;
    for &(name, ty, dims) in TENSORS {
        let t = model
            .tensor(name)
            .ok_or_else(|| gpu::Error::Missing(format!("sidecar: {name}")))?;
        if t.ty != ty || t.dims != dims {
            return Err(gpu::Error::Missing(format!(
                "sidecar: {name} is {:?} {:?}, expected {ty:?} {dims:?}",
                t.ty, t.dims
            )));
        }
        if t.aq.is_some() {
            return Err(gpu::Error::Missing(format!(
                "sidecar: {name} carries an AQ header (repack the file)"
            )));
        }
        total += t.n_bytes().next_multiple_of(256);
        picked.push(t);
    }
    gpu.check_budget(Heap::Device, total, 0)?;
    let t0 = Instant::now();
    // one dedicated arena per tensor: the 18 tensors total ~2.16 GB, over the 2 GiB `ARENA_MAX`
    let mut arenas = Vec::with_capacity(picked.len());
    for t in &picked {
        arenas.push(gpu.arena(Heap::Device, t.n_bytes().next_multiple_of(256))?);
    }
    let mut st = Staging::new(gpu, STAGING)?;
    let result = (|| {
        let mut tensors = Vec::with_capacity(picked.len());
        for (i, t) in picked.iter().enumerate() {
            let n = t.n_bytes();
            st.upload_with(gpu, &arenas[i].buffer, 0, n, |at, out| {
                read(model, t, at, out)
            })?;
            tensors.push(DeviceTensor {
                name: t.name.clone(),
                ty: t.ty,
                dims: t.dims.clone(),
                bytes: n,
                heap: Heap::Device,
                arena: i,
                offset: 0,
                addr: arenas[i].buffer.addr,
            });
        }
        st.flush(gpu)?;
        Ok(tensors)
    })();
    st.destroy(gpu);
    let tensors = match result {
        Ok(t) => t,
        Err(e) => {
            for a in arenas {
                gpu.free(a.buffer);
            }
            return Err(e);
        }
    };
    // fault attribution, as in `upload_plan`
    for t in &tensors {
        gpu.note_alloc(t.addr, t.bytes, t.heap, &t.name);
    }
    let index = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();
    let report = LoadReport {
        device_bytes: total,
        bar_bytes: 0,
        host_bytes: 0,
        tensors: tensors.len(),
        arenas: arenas.len(),
        upload_s: t0.elapsed().as_secs_f64(),
    };
    Ok((
        DeviceWeights {
            arenas,
            tensors,
            index,
            lora_alpha: 0.0,
            // the sidecar is neither trunk arch: only its own views read it (mtp35.rs)
            q35: false,
            q35d: false,
            _warm: None,
        },
        report,
    ))
}
