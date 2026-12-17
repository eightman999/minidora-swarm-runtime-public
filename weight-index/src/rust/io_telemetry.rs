//! Disk pread, Linux posix_fadvise (POSIX_FADV_RANDOM / POSIX_FADV_DONTNEED), and /proc/self/io telemetry.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_os = "linux")]
extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

#[cfg(target_os = "linux")]
pub const POSIX_FADV_RANDOM: i32 = 1;
#[cfg(target_os = "linux")]
pub const POSIX_FADV_DONTNEED: i32 = 4;

pub fn advise_random(file: &File) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
    }
}

pub fn advise_dontneed(file: &File, offset: i64, len: i64) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    unsafe {
        let rc = posix_fadvise(file.as_raw_fd(), offset, len, POSIX_FADV_DONTNEED);
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ProcIoSnapshot {
    pub rchar: u64,
    pub wchar: u64,
    pub syscr: u64,
    pub read_bytes: u64,
    pub write_bytes: u64,
    pub available: bool,
}

impl ProcIoSnapshot {
    pub fn read_current() -> Self {
        #[cfg(target_os = "linux")]
        {
            if let Ok(text) = std::fs::read_to_string("/proc/self/io") {
                let mut snap = ProcIoSnapshot {
                    available: true,
                    ..Default::default()
                };
                for line in text.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if let Ok(n) = v.trim().parse::<u64>() {
                            match k.trim() {
                                "rchar" => snap.rchar = n,
                                "wchar" => snap.wchar = n,
                                "syscr" => snap.syscr = n,
                                "read_bytes" => snap.read_bytes = n,
                                "write_bytes" => snap.write_bytes = n,
                                _ => {}
                            }
                        }
                    }
                }
                return snap;
            }
        }
        ProcIoSnapshot::default()
    }

    pub fn delta_since(&self, earlier: ProcIoSnapshot) -> ProcIoSnapshot {
        ProcIoSnapshot {
            rchar: self.rchar.saturating_sub(earlier.rchar),
            wchar: self.wchar.saturating_sub(earlier.wchar),
            syscr: self.syscr.saturating_sub(earlier.syscr),
            read_bytes: self.read_bytes.saturating_sub(earlier.read_bytes),
            write_bytes: self.write_bytes.saturating_sub(earlier.write_bytes),
            available: self.available && earlier.available,
        }
    }
}

pub struct IoCounter {
    logical_bytes: AtomicU64,
    pread_calls: AtomicU64,
}

impl IoCounter {
    pub fn new() -> Self {
        Self {
            logical_bytes: AtomicU64::new(0),
            pread_calls: AtomicU64::new(0),
        }
    }

    pub fn read_exact_at(&self, file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.read_at(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "incomplete pread at offset {} (got {}/{})",
                        offset,
                        done,
                        buf.len()
                    ),
                ));
            }
            done += n;
            self.pread_calls.fetch_add(1, Ordering::Relaxed);
        }
        self.logical_bytes
            .fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    pub fn logical_bytes(&self) -> u64 {
        self.logical_bytes.load(Ordering::Relaxed)
    }

    pub fn pread_calls(&self) -> u64 {
        self.pread_calls.load(Ordering::Relaxed)
    }

    pub fn reset(&self) {
        self.logical_bytes.store(0, Ordering::Relaxed);
        self.pread_calls.store(0, Ordering::Relaxed);
    }
}

impl Default for IoCounter {
    fn default() -> Self {
        Self::new()
    }
}

/// Convert IEEE BF16 (u16) to f32.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
