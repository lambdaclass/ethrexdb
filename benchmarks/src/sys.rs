use std::fs::{self, File};
use std::io;
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Linux `/proc/self/io` snapshot for measuring real kernel-level storage write amplification.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ProcIoSnapshot {
    pub rchar: u64,
    pub wchar: u64,
    pub read_bytes: u64,
    pub write_bytes: u64,
    pub cancelled_write_bytes: u64,
}

impl ProcIoSnapshot {
    pub fn read() -> Self {
        let Ok(text) = fs::read_to_string("/proc/self/io") else {
            return Self::default();
        };
        let mut snap = Self::default();
        for line in text.lines() {
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            let Ok(val) = v.trim().parse::<u64>() else {
                continue;
            };
            match k.trim() {
                "rchar" => snap.rchar = val,
                "wchar" => snap.wchar = val,
                "read_bytes" => snap.read_bytes = val,
                "write_bytes" => snap.write_bytes = val,
                "cancelled_write_bytes" => snap.cancelled_write_bytes = val,
                _ => {}
            }
        }
        snap
    }

    pub fn delta_write_bytes(self, after: Self) -> u64 {
        let raw = after.write_bytes.saturating_sub(self.write_bytes);
        let cancelled = after
            .cancelled_write_bytes
            .saturating_sub(self.cancelled_write_bytes);
        raw.saturating_sub(cancelled)
    }
}

/// Process memory snapshot from `/proc/self/status` (`VmHWM` peak RSS & `VmRSS` current RSS).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ProcMemSnapshot {
    pub vm_hwm_kib: u64,
    pub vm_rss_kib: u64,
}

impl ProcMemSnapshot {
    pub fn read() -> Self {
        let Ok(text) = fs::read_to_string("/proc/self/status") else {
            return Self::default();
        };
        let mut snap = Self::default();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                snap.vm_hwm_kib = parse_kib(rest);
            } else if let Some(rest) = line.strip_prefix("VmRSS:") {
                snap.vm_rss_kib = parse_kib(rest);
            }
        }
        snap
    }

    pub fn peak_rss_mib(self) -> f64 {
        self.vm_hwm_kib as f64 / 1024.0
    }
}

fn parse_kib(s: &str) -> u64 {
    s.split_whitespace()
        .next()
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(0)
}

/// Fail-closed report from evicting OS page cache via `posix_fadvise(POSIX_FADV_DONTNEED)`
/// and inspecting residual residency via `mincore(2)`.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct CacheEvictionReport {
    pub files_evicted: usize,
    pub total_bytes: u64,
    pub resident_pages_before: u64,
    pub resident_pages_after: u64,
    pub total_pages: u64,
}

impl CacheEvictionReport {
    pub fn resident_pct_after(self) -> f64 {
        if self.total_pages == 0 {
            0.0
        } else {
            (self.resident_pages_after as f64) * 100.0 / (self.total_pages as f64)
        }
    }
}

/// Maximum residual page-cache residency allowed after eviction before failing closed.
pub const MAX_COLD_RESIDENCY_PCT: f64 = 1.0;

pub fn evict_tree_page_cache(path: &Path) -> io::Result<CacheEvictionReport> {
    let mut files = Vec::new();
    collect_files(path, &mut files)?;
    let mut report = CacheEvictionReport::default();
    let page_size = os_page_size()? as u64;
    for file_path in files {
        let f = File::open(&file_path)?;
        let meta = f.metadata()?;
        let len = meta.len();
        if len == 0 {
            continue;
        }
        let before = count_resident_pages(&f, len)?;
        let fd = f.as_raw_fd();
        // SAFETY: `fd` is a valid open file descriptor; `posix_fadvise` with length 0 advises the
        // kernel over the entire file and performs no pointer dereferences.
        #[allow(unsafe_code)]
        let rc = unsafe { libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED) };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        let after = count_resident_pages(&f, len)?;
        let pages = len.div_ceil(page_size);
        report.files_evicted += 1;
        report.total_bytes += len;
        report.resident_pages_before += before;
        report.resident_pages_after += after;
        report.total_pages += pages;
    }
    if report.files_evicted == 0 {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no non-empty database files found under {}", path.display()),
        ));
    }
    if report.resident_pct_after() > MAX_COLD_RESIDENCY_PCT {
        return Err(io::Error::other(format!(
            "cold page-cache eviction exceeded threshold: {:.2}% > {:.2}% under {}",
            report.resident_pct_after(),
            MAX_COLD_RESIDENCY_PCT,
            path.display()
        )));
    }
    Ok(report)
}

fn os_page_size() -> io::Result<usize> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is always safe to call and returns the OS page size.
    #[allow(unsafe_code)]
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps <= 0 {
        return Err(io::Error::last_os_error());
    }
    usize::try_from(ps).map_err(|_| io::Error::other("invalid OS page size"))
}

fn count_resident_pages(file: &File, len: u64) -> io::Result<u64> {
    if len == 0 {
        return Ok(0);
    }
    let page_size = os_page_size()? as u64;
    let total_pages = usize::try_from(len.div_ceil(page_size))
        .map_err(|_| io::Error::other("file too large for mincore page count"))?;
    let map_len = usize::try_from(len).map_err(|_| io::Error::other("file too large for mmap"))?;
    let fd = file.as_raw_fd();
    // SAFETY: Read-only private PROT_NONE mmap solely for `mincore(2)` residency inspection,
    // immediately unmapped before returning; no dereference of the mapped bytes occurs.
    #[allow(unsafe_code)]
    unsafe {
        let ptr = libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE,
            fd,
            0,
        );
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let mut vec = vec![0u8; total_pages];
        let rc = libc::mincore(ptr, map_len, vec.as_mut_ptr());
        let saved_err = if rc != 0 {
            Some(io::Error::last_os_error())
        } else {
            None
        };
        let munmap_rc = libc::munmap(ptr, map_len);
        if let Some(err) = saved_err {
            return Err(err);
        }
        if munmap_rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(vec.iter().filter(|&&b| (b & 1) != 0).count() as u64)
    }
}

/// Both apparent (`st_size`) and physically allocated (`st_blocks * 512`) disk utilization.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct DiskUsage {
    pub apparent_bytes: u64,
    pub allocated_bytes: u64,
}

pub fn dir_disk_usage(path: &Path) -> io::Result<DiskUsage> {
    let mut files = Vec::new();
    collect_files(path, &mut files)?;
    let mut usage = DiskUsage::default();
    for p in files {
        let m = fs::metadata(&p)?;
        usage.apparent_bytes = usage.apparent_bytes.saturating_add(m.len());
        usage.allocated_bytes = usage
            .allocated_bytes
            .saturating_add(m.blocks().saturating_mul(512));
    }
    Ok(usage)
}

pub fn file_disk_usage(path: &Path) -> io::Result<DiskUsage> {
    let m = fs::metadata(path)?;
    Ok(DiskUsage {
        apparent_bytes: m.len(),
        allocated_bytes: m.blocks().saturating_mul(512),
    })
}

fn collect_files(path: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    let meta = fs::metadata(path)?;
    if meta.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if !meta.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let p = entry.path();
        let em = fs::metadata(&p)?;
        if em.is_dir() {
            collect_files(&p, out)?;
        } else if em.is_file() {
            out.push(p);
        }
    }
    Ok(())
}

/// Hardware & OS metadata captured directly from the machine executing the benchmark.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub hostname: String,
    pub cpu_model: String,
    pub logical_cpus: usize,
    pub total_ram_gib: f64,
    pub kernel: String,
    pub arch: String,
}

impl HardwareInfo {
    pub fn detect() -> Self {
        let hostname = fs::read_to_string("/etc/hostname")
            .unwrap_or_else(|_| "unknown".to_string())
            .trim()
            .to_string();
        let cpu_model = fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|txt| {
                txt.lines()
                    .find(|l| l.starts_with("model name"))
                    .and_then(|l| l.split_once(':'))
                    .map(|(_, v)| v.trim().to_string())
            })
            .unwrap_or_else(|| "unknown".to_string());
        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let total_ram_gib = fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|txt| {
                txt.lines().find(|l| l.starts_with("MemTotal:")).map(|l| {
                    parse_kib(l.trim_start_matches("MemTotal:")) as f64 / (1024.0 * 1024.0)
                })
            })
            .unwrap_or(0.0);
        let kernel = fs::read_to_string("/proc/sys/kernel/osrelease")
            .unwrap_or_else(|_| "unknown".to_string())
            .trim()
            .to_string();
        Self {
            hostname,
            cpu_model,
            logical_cpus,
            total_ram_gib: (total_ram_gib * 10.0).round() / 10.0,
            kernel,
            arch: std::env::consts::ARCH.to_string(),
        }
    }
}
