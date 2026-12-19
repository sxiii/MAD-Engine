//! Errors, and the latch that stops this process using the card once it has faulted on it or lost it.

use super::*;
use std::sync::OnceLock;

/// The MAD_KTRACE fault report and the allocation dump each print once per process: after a fault the
/// query keeps returning the same address, and a report after every dispatch buries the log.
static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static DUMPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Debug)]
pub enum Error {
    /// A Vulkan call failed.
    Vk {
        call: &'static str,
        result: vk::Result,
    },
    /// The Vulkan loader could not be opened.
    Loader(String),
    /// No device to open: none of the RDNA3 chips, or none the selector names.
    NoDevice(String),
    /// The device lacks an extension the engine needs.
    Missing(String),
    /// The device has no compute-only queue family.
    NoComputeQueue,
    /// No memory type with the wanted properties.
    NoMemoryType(Heap),
    /// An allocation would exceed the heap's budget.
    OutOfBudget { heap: Heap, need: u64, free: u64 },
    /// An arena allocation did not fit.
    ArenaFull { need: u64, left: u64 },
    /// Invalid SPIR-V bytes.
    Shader(String),
    /// Reading the data of an upload failed.
    Io(String),
    /// A caller abandoned a staged upload. Earlier copies have been drained.
    Cancelled,
    /// The card is lost to this process ([`lost`], with the reason): nothing more is submitted from it.
    DeviceLost(String),
}

impl Error {
    /// Only call on errors returned while allocating an optional host cache
    /// buffer, before recording a copy. Queue and device failures remain fatal.
    pub fn host_cache_allocation(self, need: u64) -> Self {
        match self {
            Self::Vk {
                call: "vkCreateBuffer" | "vkAllocateMemory" | "vkBindBufferMemory" | "vkMapMemory",
                result:
                    vk::Result::ERROR_OUT_OF_HOST_MEMORY
                    | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    | vk::Result::ERROR_MEMORY_MAP_FAILED,
            } => Self::OutOfBudget {
                heap: Heap::Host,
                need,
                free: 0,
            },
            other => other,
        }
    }
}

#[test]
fn host_allocation_refusal_excludes_device_and_transfer_errors() {
    let oom = vk::Result::ERROR_OUT_OF_HOST_MEMORY;
    for call in ["vkAllocateMemory", "vkBindBufferMemory", "vkMapMemory"] {
        assert!(matches!(
            vk_error(call, oom).host_cache_allocation(123),
            Error::OutOfBudget {
                heap: Heap::Host,
                need: 123,
                ..
            }
        ));
    }
    assert!(matches!(
        vk_error("vkQueueSubmit", oom).host_cache_allocation(1),
        Error::Vk { .. }
    ));
    assert!(matches!(
        Error::DeviceLost("lost".into()).host_cache_allocation(1),
        Error::DeviceLost(_)
    ));
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Vk { call, result } => write!(f, "{call} failed: {result:?}"),
            Error::Loader(e) => write!(f, "cannot load the Vulkan loader: {e}"),
            Error::NoDevice(why) | Error::Missing(why) => write!(f, "{why}"),
            Error::NoComputeQueue => write!(f, "no compute-only queue family"),
            Error::NoMemoryType(h) => write!(f, "no memory type for heap {h:?}"),
            Error::OutOfBudget { heap, need, free } => write!(
                f,
                "heap {heap:?}: need {:.3} GiB, only {:.3} GiB free in the budget, short {} bytes",
                gib(*need),
                gib(*free),
                need.saturating_sub(*free)
            ),
            Error::ArenaFull { need, left } => {
                write!(f, "arena full: need {need} B, {left} B left")
            }
            Error::Shader(e) => write!(f, "bad shader: {e}"),
            Error::Cancelled => write!(f, "upload cancelled"),
            Error::Io(e) => write!(f, "io: {e}"),
            Error::DeviceLost(why) => write!(f, "device lost: {why}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) trait VkCtx<T> {
    fn ctx(self, call: &'static str) -> Result<T>;
}
impl<T> VkCtx<T> for std::result::Result<T, vk::Result> {
    fn ctx(self, call: &'static str) -> Result<T> {
        self.map_err(|result| vk_error(call, result))
    }
}

// ---------------------------------------------------------------------------------------------
// Device loss

/// Why the card is lost to this process; set once.
static LOST: OnceLock<String> = OnceLock::new();

/// Why this process no longer submits anything to the card, once that is so: a kernel or a transfer of
/// it page-faulted on the card ([`Gpu::run`] asks the driver after every run), or a Vulkan call returned
/// `VK_ERROR_DEVICE_LOST` (a GPU reset, also one another process caused). `None` while all is well.
///
/// The latch is for the whole process and for good: every later [`Gpu::run`], upload and [`Gpu::new`]
/// fails with [`Error::DeviceLost`] without touching the card. On this card a page fault hangs the
/// queue; the kernel resets the queue after 2 s and completes the fence, and radv reports nothing — it
/// declares the device lost only when the kernel refuses a submission. Work that goes on faults again:
/// on 2026-12-11 a test hung the queue 13 times in 75 s, each chunk's results still correct; after the
/// 13th the kernel reset the whole card, and the desktop session was lost with it.
pub fn lost() -> Option<&'static str> {
    LOST.get().map(String::as_str)
}

/// Sets the latch (the first reason stays) and returns its error.
pub(crate) fn set_lost(why: String) -> Error {
    Error::DeviceLost(LOST.get_or_init(|| why).clone())
}

/// Fails once the card is lost to this process: called before anything is submitted.
pub(crate) fn check_lost() -> Result<()> {
    match LOST.get() {
        Some(why) => Err(Error::DeviceLost(why.clone())),
        None => Ok(()),
    }
}

/// The error of a failed Vulkan call; `VK_ERROR_DEVICE_LOST` sets the latch.
pub(crate) fn vk_error(call: &'static str, result: vk::Result) -> Error {
    if result == vk::Result::ERROR_DEVICE_LOST {
        return set_lost(format!(
            "{call} returned VK_ERROR_DEVICE_LOST (a GPU reset)"
        ));
    }
    Error::Vk { call, result }
}

/// The extension behind [`Gpu::check_fault`]; enabled when the device has it.
pub(crate) const FAULT_EXT: &CStr = c"VK_EXT_device_fault";

impl Gpu {
    /// The compute queue handle (for the serialized MAD_SYNC=1 diagnosis path in `record.rs`).
    pub(crate) fn queue_handle(&self) -> vk::Queue {
        self.queue
    }
    /// Sets the latch if this process has page-faulted on the card: a kernel or a transfer addressed
    /// memory outside its buffers. Asks the driver (`vkGetDeviceFaultInfoEXT`), and radv asks the kernel
    /// for the last fault in this process's GPU address space: one ioctl, whether or not the device is
    /// lost. (The specification wants a lost device for that call, so a validation layer objects.)
    /// Without the extension, or if the query fails, nothing is known and nothing is reported.
    pub(crate) fn check_fault(&self) -> Result<()> {
        let Some(ext) = &self.fault else {
            return Ok(());
        };
        let query = ext.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        // SAFETY: counts only (no info), on the live device the extension was loaded for.
        let _ = unsafe { query(ext.device(), &mut counts, std::ptr::null_mut()) };
        if counts.address_info_count == 0 {
            return Ok(());
        }
        // the address, for the message: arrays of the counted sizes, as the call requires
        let mut addrs =
            vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendor =
            vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        let mut binary = vec![0u8; counts.vendor_binary_size as usize];
        let mut info = vk::DeviceFaultInfoEXT {
            p_address_infos: addrs.as_mut_ptr(),
            p_vendor_infos: vendor.as_mut_ptr(),
            p_vendor_binary_data: binary.as_mut_ptr().cast(),
            ..Default::default()
        };
        // SAFETY: the three arrays hold what `counts` says and outlive the call.
        let r = unsafe { query(ext.device(), &mut counts, &mut info) };
        let at = match addrs.first() {
            Some(a) if r == vk::Result::SUCCESS || r == vk::Result::INCOMPLETE => format!(
                " at address {:#x} ({:?}, ± {} B)",
                a.reported_address, a.address_type, a.address_precision
            ),
            _ => String::new(),
        };
        // MAD_KTRACE=1: everything the driver reports about the fault. radv names the offending
        // shader in its vendor info/binary, which is the one thing static analysis cannot give.
        // The full report prints once per process: after a fault the query keeps returning the same
        // address until the device resets, and repeating it after every dispatch buries the log.
        let ktrace = std::env::var("MAD_KTRACE").is_ok_and(|v| v == "1")
            && !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed);
        if ktrace {
            eprintln!(
                "gpu fault query: {r:?}, {} address(es), {} vendor info(s), {} B binary",
                counts.address_info_count, counts.vendor_info_count, counts.vendor_binary_size
            );
            for a in &addrs {
                eprintln!(
                    "  addr {:#018x} type={:?} precision={:?}",
                    a.reported_address, a.address_type, a.address_precision
                );
            }
            for vinfo in &vendor {
                eprintln!(
                    "  vendor desc={:?} code={:#x} data={:?}",
                    vinfo.description, vinfo.vendor_fault_code, vinfo.vendor_fault_data
                );
            }
            // printable strings from the vendor binary, then the raw bytes
            let mut run: Vec<u8> = Vec::new();
            for (i, b) in binary.iter().enumerate() {
                if b.is_ascii_graphic() || *b == b' ' {
                    run.push(*b);
                } else {
                    if run.len() >= 4 {
                        eprintln!("  bin+{i:06}: {}", String::from_utf8_lossy(&run));
                    }
                    run.clear();
                }
            }
            if run.len() >= 4 {
                eprintln!(
                    "  bin+{:06}: {}",
                    binary.len() - run.len(),
                    String::from_utf8_lossy(&run)
                );
            }
            for chunk in binary.chunks(32) {
                let mut hex = String::new();
                for b in chunk {
                    hex.push_str(&format!("{b:02x}"));
                }
                eprintln!("  bin {hex}");
            }
            eprintln!("last dispatches before the fault:");
            for line in super::record::recent_dispatches() {
                eprintln!("  {line}");
            }
        }
        // attribute the fault: dump the live allocation map (sorted). Faults on this driver have all
        // equalled a valid in-buffer address with bit 32 set, so mark those variants too.
        if let Some(fa) = addrs
            .first()
            .map(|a| a.reported_address)
            .filter(|_| !DUMPED.swap(true, std::sync::atomic::Ordering::Relaxed))
        {
            let variants = [
                fa,
                fa ^ (1u64 << 32),
                fa.wrapping_add(1u64 << 32),
                fa.wrapping_sub(1u64 << 32),
            ];
            let mut v: Vec<(u64, u64, Heap, String)> = self.allocs.borrow().clone();
            v.sort_by_key(|(a, ..)| *a);
            eprintln!("gpu fault at {fa:#x}; live allocations:");
            for (lo, sz, h, label) in &v {
                let hit = variants.iter().position(|x| *x >= *lo && *x < *lo + *sz);
                let mark = match hit {
                    Some(0) => "  <== CONTAINS FAULT",
                    Some(_) => "  <== CONTAINS FAULT±2^32",
                    None if fa >= lo.saturating_sub(1 << 20) && fa < *lo + *sz + (1 << 20) => {
                        "  (neighbour)"
                    }
                    _ => "",
                };
                eprintln!(
                    "  {lo:#018x}..{:018x} {sz:>12} {h:?} {label}{mark}",
                    lo + sz
                );
            }
        }
        Err(set_lost(format!(
            "this process page-faulted on the card{at}: a kernel or a transfer addressed memory \
             outside its buffers (the kernel log names the thread)"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test: the latch is the process's, so the order matters.
    #[test]
    fn device_lost_latches_once() {
        let e = vk_error("vkAllocateMemory", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        assert!(matches!(e, Error::Vk { .. }));
        assert!(lost().is_none() && check_lost().is_ok());
        let e = vk_error("vkQueueSubmit", vk::Result::ERROR_DEVICE_LOST);
        assert!(matches!(&e, Error::DeviceLost(why) if why.starts_with("vkQueueSubmit")));
        assert!(e.to_string().starts_with("device lost: vkQueueSubmit"));
        // the first reason stays, and nothing is submitted any more
        let e = set_lost("another reason".into());
        assert!(matches!(&e, Error::DeviceLost(why) if why.starts_with("vkQueueSubmit")));
        assert!(lost().is_some_and(|why| why.starts_with("vkQueueSubmit")));
        assert!(matches!(check_lost(), Err(Error::DeviceLost(_))));
    }
}
