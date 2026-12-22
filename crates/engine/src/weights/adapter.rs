//! The LoRA adapter's upload ([`super::load_adapter`]): the adapter GGUF's tensors go into their
//! own device arena(s), to be [`super::DeviceWeights::merge`]d into the base. Every A/B pair must
//! name a tensor the engine records an adapter for ([`crate::lora::unknown_targets`]) — an unknown
//! target is an error, never silently ignored.

use super::{DeviceWeights, plan};
use gguf::Model;
use gpu::{Gpu, Heap, Result};

/// Loads a LoRA adapter GGUF (`adapter.type = "lora"`) into device arenas for [`DeviceWeights::merge`].
/// The whole adapter is small (tens of MB of f16); no BAR or host placement is involved.
pub fn load_adapter(gpu: &Gpu, model: &Model) -> Result<DeviceWeights> {
    match model.kv("adapter.type") {
        Some(gguf::Value::Str(s)) if s == "lora" => {}
        _ => {
            return Err(gpu::Error::Missing(
                "not a LoRA adapter: adapter.type is missing or not \"lora\"".into(),
            ));
        }
    }
    let unknown = crate::lora::unknown_targets(model);
    if !unknown.is_empty() {
        return Err(gpu::Error::Missing(format!(
            "adapter tensors the engine does not apply (supported: {}): {}",
            crate::lora::TARGETS.join(", "),
            unknown.join(", ")
        )));
    }
    let p = plan(model);
    let mut need = p.bytes(Heap::Device);
    if gpu.heap_index(Heap::Bar)? == gpu.heap_index(Heap::Device)? {
        need += p.bytes(Heap::Bar);
    }
    gpu.check_budget(Heap::Device, need, 0)?;
    let (mut dw, _) = super::upload_plan(gpu, model, p, &|| false)?;
    dw.lora_alpha = model.kv_f64("adapter.lora.alpha").unwrap_or(1.0) as f32;
    // a LoRA adapter is always a qwen4exp file; the merge keeps the base model's discriminator
    Ok(dw)
}
