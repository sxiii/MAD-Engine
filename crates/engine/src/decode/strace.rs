//! `MAD_STATE_TRACE=<path>`: per-round hashes of the committed state, to pin the residual
//! draft-tree parity bug (TODO R3). Tree rounds move tokens only from a `[0, 2]` conversion on,
//! yet the static audit of the tree machinery found no wrong write — so this probe hashes every
//! component that must be identical between the two arms at the same sequence position; the first
//! component that diverges names the kernel that wrote it.
//!
//! The hook runs in `Gen::round` (`spec/machine/solo.rs`) after each round's trunk execution,
//! which is when the previous round's lazy commit has landed: the committed state then covers
//! exactly the positions `[0, committed)`. One JSON line per round; `committed` is the join key
//! across arms, and the round log's `pos` + `tree` flag give the verdict of that round.
//!
//! Per cache: the K/V cells below the committed length (contiguous for an untiered cache; for a
//! tiered cache only while `committed` fits the ring), the pooled blocks fully inside it, and the
//! eight raw-key ring slots separately — the newest slots legitimately belong to this round's
//! columns, so the slot-level hashes tell those apart from a real divergence.

use super::*;
use std::io::Write;
use std::sync::OnceLock;

/// `MAD_STATE_TRACE` = the trace file to append to; unset or empty = no tracing.
fn trace_path() -> Option<&'static str> {
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    PATH.get_or_init(|| {
        std::env::var("MAD_STATE_TRACE")
            .ok()
            .filter(|v| !v.is_empty())
    })
    .as_deref()
}

/// FNV-1a over 8-byte chunks — a host-side diagnostic hash, not cryptographic.
fn hash(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i + 8 <= data.len() {
        h ^= u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
        h = h.wrapping_mul(0x0100_0000_01b3);
        i += 8;
    }
    if i < data.len() {
        let mut t = [0u8; 8];
        t[..data.len() - i].copy_from_slice(&data[i..]);
        h ^= u64::from_le_bytes(t);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// `len` bytes at `off` of `b`, downloaded and hashed.
fn dl(gpu: &Gpu, b: &Buffer, off: u64, len: u64, hbuf: &mut Vec<u8>) -> Result<u64> {
    hbuf.clear();
    hbuf.resize(len as usize, 0);
    gpu.download(b, off, hbuf)?;
    Ok(hash(hbuf))
}

/// `len` bytes at `off` of `b`, downloaded and hex-dumped (the `[0, 2]` fix-up localization:
/// whether the repair wrote anything at all, and what it wrote, in plain bytes).
fn dl_hex(gpu: &Gpu, b: &Buffer, off: u64, len: u64, hbuf: &mut Vec<u8>) -> Result<String> {
    hbuf.clear();
    hbuf.resize(len as usize, 0);
    gpu.download(b, off, hbuf)?;
    Ok(hbuf.iter().map(|x| format!("{x:02x}")).collect())
}

impl<'g> Decoder<'g> {
    /// `MAD_STATE_TRACE=<path>`: appends one line of per-component hashes of the state after this
    /// round's trunk execution. `pos` = the round's window/step position, `committed` = the number
    /// of sequence positions the committed state covers afterwards (`[0, committed)`), `tree` =
    /// whether this round's trunk execution was a tree window. A no-op without the env var.
    pub(crate) fn state_trace(&mut self, pos: u32, committed: u32, tree: bool) -> Result<()> {
        let Some(path) = trace_path() else {
            return Ok(());
        };
        let io = |e: std::io::Error| gpu::Error::Io(format!("state trace {path}: {e}"));
        let c = self.cache_layout();
        let cell = AttnCache::cell_bytes(c.q8);
        let mut hbuf = Vec::new();
        let t0 = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        let mut s = format!(r#"{{"t":{t0},"pos":{pos},"committed":{committed},"tree":{tree}"#);

        // the GDN states + conv windows, per layer
        let st = &self.states.buffer;
        let stride = GdnState::BYTES.next_multiple_of(256);
        let n = st.size / stride;
        s.push_str(r#","states":["#);
        for i in 0..n {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "\"{:016x}\"",
                dl(self.gpu, st, i * stride, stride, &mut hbuf)?
            ));
        }
        s.push_str("],");

        // the PLE conv history (gathered rows and history commit with it)
        s.push_str(&format!(
            r#""ple":"{:016x}","#,
            dl(
                self.gpu,
                &self.scratch.buffer,
                self.ple_win - self.scratch.buffer.addr,
                WIN_BYTES,
                &mut hbuf
            )?
        ));

        // the final residual: the hidden row of the last plain step — stale after a window, but it
        // must still agree between the arms at the same point
        s.push_str(&format!(
            r#""res":"{:016x}","#,
            dl(
                self.gpu,
                &self.scratch.buffer,
                self.res_final - self.scratch.buffer.addr,
                8192 * 4,
                &mut hbuf
            )?
        ));

        // per attention cache (trunk layers, then the MTP block): the committed K/V cells, the
        // complete pooled blocks, and the ring's slots one by one. The MTP cells are appended by
        // the head drafts, so its committed prefix stops at `mtp_pos`.
        s.push_str(r#""caches":["#);
        let (nc, mtp_pos) = (self.caches.len(), self.mtp_pos);
        for (i, b) in self.caches.iter().enumerate() {
            let want = if i + 1 == nc {
                committed.min(mtp_pos)
            } else {
                committed
            };
            if i > 0 {
                s.push(',');
            }
            // a tiered cache whose sequence outgrew the ring has no contiguous committed prefix
            let cells = if c.tiered() && want > c.hot {
                0
            } else {
                want.min(c.hot)
            } as u64;
            let kh = dl(self.gpu, b, c.k(), cells * cell, &mut hbuf)?;
            let vh = dl(self.gpu, b, c.v(), cells * cell, &mut hbuf)?;
            let ph = dl(self.gpu, b, c.pooled(), (cells / 4) * 256, &mut hbuf)?;
            s.push_str(&format!(
                r#"{{"cells":{cells},"k":"{kh:016x}","v":"{vh:016x}","p":"{ph:016x}","#
            ));
            // per-cell hashes of the boundary cells: the whole-plane hash says the cache diverged,
            // only the per-cell ones say WHICH cell — the [0, 2] fix-up writes cell committed-1
            let lo = cells.saturating_sub(16);
            s.push_str(r#""kc":["#);
            for j in lo..cells {
                if j > lo {
                    s.push(',');
                }
                s.push_str(&format!(
                    "\"{:016x}\"",
                    dl(self.gpu, b, c.k() + j * cell, cell / 2, &mut hbuf)?
                ));
            }
            s.push_str(r#"],"vc":["#);
            for j in lo..cells {
                if j > lo {
                    s.push(',');
                }
                s.push_str(&format!(
                    "\"{:016x}\"",
                    dl(self.gpu, b, c.v() + j * cell, cell / 2, &mut hbuf)?
                ));
            }
            // per-block pooled hashes of the last blocks: the repair re-pools block (cell+1)/4 - 1
            s.push_str(r#"],"pc":["#);
            let nb = cells / 4;
            let blo = nb.saturating_sub(4);
            for bi in blo..nb {
                if bi > blo {
                    s.push(',');
                }
                s.push_str(&format!(
                    "\"{:016x}\"",
                    dl(self.gpu, b, c.pooled() + bi * 256, 256, &mut hbuf)?
                ));
            }
            // close the pooled blocks, then the raw leading bytes of the boundary cell's K/V
            // planes and of its ring slot: whether the fix-up wrote anything into cell
            // committed-1, and what cell holds
            s.push(']');
            if cells > 0 {
                let c1 = cells - 1;
                s.push(',');
                s.push_str(&format!(
                    r#""kraw":"{}","vraw":"{}","rraw":"{}","#,
                    dl_hex(self.gpu, b, c.k() + c1 * cell, 64, &mut hbuf)?,
                    dl_hex(self.gpu, b, c.v() + c1 * cell, 64, &mut hbuf)?,
                    dl_hex(self.gpu, b, c.ring() + (c1 % 8) * 256, 64, &mut hbuf)?
                ));
            }
            s.push_str(r#""r":["#);
            for j in 0..8u64 {
                if j > 0 {
                    s.push(',');
                }
                s.push_str(&format!(
                    "\"{:016x}\"",
                    dl(self.gpu, b, c.ring() + j * 256, 256, &mut hbuf)?
                ));
            }
            s.push_str("]}");
        }
        s.push_str("]");

        // the step words as the just-finished trunk execution read them (v[0..19] = bytes 0..76):
        // commit mode/path (v[3], v[8..10]), the tree marker (v[13]), the window positions
        // (v[14..18]) and the scratch slot parity (v[18]) — what the [0, 2] fix-up gate reads
        s.push_str(r#","sw":["#);
        hbuf.clear();
        hbuf.resize(19 * 4, 0);
        self.gpu.download(&self.step, 0, &mut hbuf)?;
        for (i, w) in hbuf.chunks(4).enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "\"{:08x}\"",
                u32::from_le_bytes(w.try_into().unwrap())
            ));
        }

        // the tree stash regions of the WINDOW arena, per attention layer: every layer's column
        // 2 stashes into its own [`TKV_LAYER_BYTES`] region (the r3 fix — before it the ten
        // layers shared one slot and clobbered each other, which is what this dump caught: all
        // layers' repaired cells held the LAST layer's K/V). Dumps both parity slots of all
        // attention layers at the three offsets the analyzer matches against the repaired cell
        // (0 = K plane head, 544 = Q8 V head, 3072 = raw key), layer-major: entry
        // `(lay * 2 + slot) * 3 + off_idx`. `dl_hex` is a synchronous download per entry, so
        // this stays at 60 entries; the resident dump below aliases layer 0's region.
        s.push_str(r#"],"tkv":{"w":["#);
        let wtkv = self.ws.attn.tkv - self.wscratch.buffer.addr;
        let n_attn = (0..N_LAYER).filter(|&i| is_attn(i)).count();
        for lay in 0..n_attn {
            for slot in 0..2u64 {
                for off in [0u64, 544, 3072] {
                    s.push_str(&format!(
                        "\"{}\",",
                        dl_hex(
                            self.gpu,
                            &self.wscratch.buffer,
                            wtkv + lay as u64 * crate::attn::TKV_LAYER_BYTES + slot * 4096 + off,
                            64,
                            &mut hbuf
                        )?
                    ));
                }
            }
        }
        s.pop();
        s.push_str(r#"],"r":["#);
        // the resident slot normally aliases the window one (build.rs points it there); dump
        // whichever arena actually contains it, so the contrast column shows the same bytes
        // until something splits them again
        let (rbuf, rtkv) = {
            let (base, size) = (self.scratch.buffer.addr, self.scratch.buffer.size);
            let t = self.s.attn.tkv;
            if t >= base && t < base + size {
                (&self.scratch.buffer, t - base)
            } else {
                (&self.wscratch.buffer, t - self.wscratch.buffer.addr)
            }
        };
        for slot in 0..2u64 {
            for off in [0u64, 544, 1024, 2048, 3072] {
                s.push_str(&format!(
                    "\"{}\",",
                    dl_hex(self.gpu, rbuf, rtkv + slot * 4096 + off, 64, &mut hbuf)?
                ));
            }
        }
        // trailing comma trimmed below
        s.pop();
        // the host's lazy-commit state at trace time: the round's verdict lands after the trace
        // (round_end -> accept_path), so this shows the previous round's leftovers — commit is
        // 0 after a window ran, `awaiting` the columns it left open, `tree_slot` the parity the
        // next tree window will write. Closes: r array, tkv object, then the host object and root.
        s.push_str(&format!(
            r#"]}},"host":{{"commit":{},"commit_tree":{},"commit_path":[{}],"tree_slot":{},"awaiting":{}}}}}"#,
            self.commit,
            self.commit_tree,
            self.commit_path
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(","),
            self.tree_slot,
            self.awaiting
        ));
        s.push('\n');

        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(io)?
            .write_all(s.as_bytes())
            .map_err(io)?;
        Ok(())
    }
}
