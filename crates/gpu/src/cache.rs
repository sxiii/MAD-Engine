//! The pipeline cache of one [`Gpu`]: a `vkCreatePipelineCache` seeded from a file in the user's
//! cache directory, written back when the device closes.
//!
//! Every kernel of the engine is a `vkCreateComputePipelines` call (`exec.rs`), and every one of
//! them used to pass `vk::PipelineCache::null()`, so the driver compiled each shader from scratch on
//! every start-up. RADV's own on-disk cache catches most of that (IDEAS item 276 measured it alive
//! on this machine), but a cache handle is the only surface the Vulkan API gives for *this*
//! engine's pipelines: it is what a per-shape occupancy cap (`VK_EXT_alternateoccupancy`,
//! `patches/rdna3-few-waves-occupancy.md` step 2) would attach to, and what a
//! `VK_KHR_pipeline_binary` warm-up would write through.
//!
//! A pipeline cache is a **hint**: the loader validates the blob against the driver and the SPIR-V
//! it was compiled from, and a stale, truncated or foreign one is ignored — the pipelines are then
//! compiled exactly as they were without a cache. Nothing here changes what a pipeline does, only
//! how long it takes to exist. `MAD_ENGINE_NO_PIPELINE_CACHE=1` returns to the null cache.

use super::*;
use std::path::PathBuf;

/// Magic at the head of the cache file, so a foreign file at the path is ignored, not read.
const MAGIC: &[u8; 8] = b"MADCACHE";
/// Wrapper version: bumped when the payload's meaning changes; a mismatch drops the seed.
const VERSION: u32 = 1;
/// A driver blob larger than this is not written to disk: the file is a start-up hint, not an
/// archive, and a pathological blob should not eat the home partition.
const MAX_BYTES: usize = 32 << 20;

/// Where the cache file lives: `$XDG_CACHE_HOME/mad-engine/pipelines-<tag>.cache`, then
/// `$HOME/.cache/mad-engine/…` — the same home-relative shape as the `crates/model` sha256 cache.
/// The tag is a hash of [`Gpu::cache_identity`], so a driver or device change starts cold.
/// `None` when neither variable is set, which disables persistence for this process.
fn path_for(identity: &[u8]) -> Option<PathBuf> {
    let tag = format!("{:016x}", fnv1a(identity));
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(
        base.join("mad-engine")
            .join(format!("pipelines-{tag}.cache")),
    )
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h = (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The driver blob inside the cache file, or `None` when there is nothing usable to seed with.
fn read_seed(path: &std::path::Path) -> Option<Vec<u8>> {
    let all = std::fs::read(path).ok()?;
    let body = all.strip_prefix(MAGIC)?;
    let (version, body) = body.split_at(core::cmp::min(4, body.len()));
    if version.len() != 4 || u32::from_le_bytes(version.try_into().ok()?) != VERSION {
        return None;
    }
    Some(body.to_vec())
}

/// Writes `blob` to `path` through a temporary file and a rename, so an interrupted write leaves
/// the previous cache intact rather than a half file.
fn write_seed(path: &std::path::Path, blob: &[u8]) {
    let Some(dir) = path.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let mut head = Vec::with_capacity(MAGIC.len() + 4 + blob.len());
    head.extend_from_slice(MAGIC);
    head.extend_from_slice(&VERSION.to_le_bytes());
    head.extend_from_slice(blob);
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
    let saved = std::fs::write(&tmp, &head)
        .and_then(|_| std::fs::rename(&tmp, path))
        .or_else(|_| {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp, path)
        });
    if saved.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.save_cache();
            if let Some(cache) = self.cache {
                self.device.destroy_pipeline_cache(cache, None);
            }
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_query_pool(self.query_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl Gpu {
    /// Opens (or creates) this process's pipeline cache. Never fails the start-up: any problem —
    /// no cache directory, no device identity, a refused `vkCreatePipelineCache` — leaves the
    /// cache null and [`Gpu::kernel`] on the null-cache path it had before.
    pub(crate) fn open_cache(&mut self) {
        if std::env::var_os("MAD_ENGINE_NO_PIPELINE_CACHE").is_some() {
            return;
        }
        let Some(identity) = self.cache_identity() else {
            return;
        };
        let Some(path) = path_for(&identity) else {
            return;
        };
        let seed = read_seed(&path).unwrap_or_default();
        let ci = vk::PipelineCacheCreateInfo::default().initial_data(&seed);
        let cache = unsafe {
            self.device
                .create_pipeline_cache(&ci, None)
                .ctx("vkCreatePipelineCache")
        };
        match cache {
            Ok(cache) => {
                self.cache = Some(cache);
                self.cache_path = Some(path);
            }
            Err(e) => eprintln!("mad-engine: pipeline cache unavailable ({e}); compiling fresh"),
        }
    }

    /// The handle every [`Gpu::kernel`] passes to `vkCreateComputePipelines`: this process's
    /// cache, or a null handle when there is none.
    pub(crate) fn pipeline_cache(&self) -> vk::PipelineCache {
        self.cache.unwrap_or_else(vk::PipelineCache::null)
    }

    /// Asks the driver for its blob and writes it to the cache file. Called from [`Drop`], after
    /// the device is idle: the blob is complete only once every shader of the session has been
    /// compiled into it.
    fn save_cache(&self) {
        let (Some(cache), Some(path)) = (self.cache, self.cache_path.as_ref()) else {
            return;
        };
        // SAFETY: this live device owns this live cache handle.
        let blob = match unsafe { self.device.get_pipeline_cache_data(cache) } {
            Ok(blob) => blob,
            Err(_) => return,
        };
        if blob.is_empty() || blob.len() > MAX_BYTES {
            return;
        }
        write_seed(path, &blob);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_round_trip_and_rejects_foreign_files() {
        let dir = std::env::temp_dir().join(format!("mad-gpu-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pipelines-test.cache");
        let blob = b"driver-blob\x00\x01\xfe\xff";
        write_seed(&path, blob);
        assert_eq!(read_seed(&path).as_deref(), Some(&blob[..]));
        // A foreign file, a truncated header and a wrong version all read as no seed.
        std::fs::write(&path, b"NOT-MAD-CACHE-at-all").unwrap();
        assert!(read_seed(&path).is_none());
        std::fs::write(&path, b"MADC").unwrap();
        assert!(read_seed(&path).is_none());
        let mut wrong = MAGIC.to_vec();
        wrong.extend_from_slice(&99u32.to_le_bytes());
        std::fs::write(&path, wrong).unwrap();
        assert!(read_seed(&path).is_none());
        // A missing file is no seed, not an error.
        assert!(read_seed(&dir.join("absent.cache")).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fnv1a_is_stable_and_separates_identities() {
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_ne!(fnv1a(b"navi31-driver-a"), fnv1a(b"navi31-driver-b"));
    }
}
