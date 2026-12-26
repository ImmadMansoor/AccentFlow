use windows::core::PCWSTR;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::{
    AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW,
};

/// RAII guard for Windows MMCSS `"Pro Audio"` thread priority promotion.
/// Guarantees `AvRevertMmThreadCharacteristics` runs on thread exit or hot-plug teardown,
/// preventing `ERROR_TOO_MANY_THREADS` leaks across reconnect cycles.
pub struct MmcssGuard {
    handle: Option<HANDLE>,
}

impl MmcssGuard {
    pub fn enter_pro_audio() -> Self {
        let wide: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
        let mut task_index: u32 = 0;
        let handle = unsafe {
            AvSetMmThreadCharacteristicsW(PCWSTR(wide.as_ptr()), &mut task_index).ok()
        };
        if handle.is_none() {
            tracing::warn!("MMCSS Pro Audio promotion unavailable; continuing at normal priority");
        }
        Self { handle }
    }
}

impl Drop for MmcssGuard {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            unsafe {
                let _ = AvRevertMmThreadCharacteristics(h);
            }
        }
    }
}
