//! MAD-FWSP forensic probe: dump the GDN decay parameters of trunk layer `il`.
//! `dump_gdn <model.gguf> [il]` prints blk.<il>.ssm_a and blk.<il>.ssm_dt.bias (f32[32])
//! and per value head j the decay = exp(softplus(ba32 + dtb) · a) for plausible softplus values.

use gguf::{Model, TensorInfo};

fn f32s(m: &Model, t: &TensorInfo) -> Vec<f32> {
    m.data(t)
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let il: usize = a.get(2).map_or(0, |s| s.parse().unwrap());
    let m = Model::open(&a[1]).unwrap();
    let want_a = format!("blk.{il}.ssm_a");
    let want_d = format!("blk.{il}.ssm_dt.bias");
    let (mut av, mut dv) = (Vec::new(), Vec::new());
    for t in m.tensors() {
        if t.name == want_a {
            av = f32s(&m, t);
        } else if t.name == want_d {
            dv = f32s(&m, t);
        }
    }
    println!("{} ({} floats)", want_a, av.len());
    println!("{} ({} floats)", want_d, dv.len());
    println!("decay head bounds (decay = exp(softplus(ba32 + dtb) * a)):");
    for j in 0..32usize {
        let a = av[j] as f64;
        let marks: Vec<String> = [0.0f64, 1.0, 3.0, 5.0, 10.0, 20.0]
            .iter()
            .map(|sp| format!("sp={}->{:.3}", sp, (sp * a).exp()))
            .collect();
        println!(
            "  j={j:2} a={:?} dt_bias={:?}  {}",
            av[j],
            dv[j],
            marks.join("  ")
        );
    }
}
