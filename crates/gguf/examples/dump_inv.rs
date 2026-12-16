//! MAD-FWSP: tensor inventory of a GGUF — `dump_inv <model.gguf> [filter]` prints
//! name, dims and type of every tensor (optionally only those matching `filter`).
use gguf::Model;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = Model::open(&a[1]).unwrap();
    let filter = a.get(2);
    for t in m.tensors() {
        if let Some(f) = filter {
            if !t.name.contains(f.as_str()) {
                continue;
            }
        }
        println!("{} {:?} {:?} aq={:?}", t.name, t.dims, t.ty, t.aq.is_some());
    }
}