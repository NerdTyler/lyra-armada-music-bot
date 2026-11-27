//! Small shared helpers.

use std::time::{SystemTime, UNIX_EPOCH};

#[cfg_attr(not(feature = "public"), allow(dead_code))]
pub fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// The current local hour (0-23) on the machine the bot runs on, honouring its timezone
/// (TZ / /etc/localtime) — the proactive starter window is a wall-clock concept, so UTC
/// won't do. Falls back to the UTC hour where local time can't be read.
#[cfg(unix)]
pub fn local_hour() -> u32 {
    // SAFETY: `time` with a null out-pointer just returns the time, and `localtime_r`
    // writes into the `tm` we own; both are the standard thread-safe forms.
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if !libc::localtime_r(&t, &mut tm).is_null() && (0..24).contains(&tm.tm_hour) {
            return tm.tm_hour as u32;
        }
    }
    (now_secs() / 3600 % 24) as u32
}

/// Non-unix fallback: UTC hour (the bot's targets are unix, this just keeps it building).
#[cfg(not(unix))]
pub fn local_hour() -> u32 {
    (now_secs() / 3600 % 24) as u32
}

/// Tidy an LLM reply for sending: normalize dashes to commas (no em/en dashes in user-facing
/// text) and trim surrounding whitespace.
pub fn sanitize_reply(text: &str) -> String {
    text.replace(['—', '–', '―'], ",").trim().to_string()
}
