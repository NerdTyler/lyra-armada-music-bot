//! Barge-in: cut the reference bot's speech when a human starts talking
//! (voice phase 2, the operator 2026-11-22).
//!
//! The detector is pure onset logic over 20 ms frames, fed by
//! BOTH legs from the same shared instance on [`crate::voice::CallShared`]:
//! the Iroh serve loop sees raw [`vector_sdk::voice::Speech`]
//! frames before segmentation, and the LiveKit track reader sees
//! decoded frames per participant before its [`crate::livekit::segment::Segmenter`].
//!
//! Rules:
//! - **Onset:** one speaker's frames clearing the level gate for
//!   `onset_frames` consecutive frames (default 10 × 20 ms = 200 ms)
//!   fires. A quiet frame resets that speaker's count, so a cough
//!   or a clipped syllable never cuts him off.
//! - **Echo discipline:** frames from the reference bot himself (`is_self`)
//!   never count — he must not interrupt himself — and frames
//!   whose speaker the call hasn't identified yet (`None`) never
//!   count either: on the Iroh leg an unmapped link could be his
//!   own published audio coming back, and cutting on it would
//!   read as a glitch.
//! - **Race rule : the
//!   user wins, delayed at most one grace window.** When the reference bot
//!   starts speaking, a 300 ms grace window opens during which a
//!   fire is held — so a user who started talking in the same
//!   instant the reference bot did doesn't clip his opening word before it
//!   lands — but the onset frames keep counting through the
//!   grace, so a user who keeps talking cuts him the moment the
//!   window closes. There is no "the reference bot's start wins the whole
//!   sentence" case: once the grace passes, any sustained human
//!   onset stops him.
//! - **Latched:** once fired, the detector stays fired until the
//!   caller resets it (a new reply starts). The firing side
//!   hushes both transports and sets the call's `interrupted`
//!   flag, which also abandons the rest of a streaming reply.
//!
//! Kill switch: `LYRA_BARGEIN=off` (default on).

use std::collections::HashMap;

/// Peak level (0..1) a frame must clear to count as speech —
/// the same gate the LiveKit segmenter uses, deliberately low:
/// Whisper + the transcript quality gate downstream are the
/// real filters, and barge-in only needs "someone is talking".
pub const LEVEL_GATE: f32 = 0.02;

/// Grace after the reference bot starts speaking during which a fire is
/// held (the race rule above). Frames keep counting, so the
/// cut lands at most this late.
pub const GRACE_MS: u64 = 300;

/// Default onset: 200 ms of continuous speech.
pub const DEFAULT_ONSET_MS: u32 = 200;

/// `LYRA_BARGEIN=off` disables barge-in entirely (legacy alias
/// `CHRIS_BARGEIN`; pattern of LYRA_VOICE / LYRA_LIVEKIT).
pub fn enabled() -> bool {
    let v = std::env::var("LYRA_BARGEIN").ok().filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("CHRIS_BARGEIN").ok());
    !v.map(|v| v.eq_ignore_ascii_case("off")).unwrap_or(false)
}

/// Onset window in ms: `LYRA_BARGEIN_ONSET_MS` (legacy alias
/// `CHRIS_BARGEIN_ONSET_MS`), default 200,
/// clamped to 100..1000 (5..50 frames — below 100 ms a door
/// slam fires it; above 1 s it stops feeling interruptible).
pub fn onset_ms() -> u32 {
    std::env::var("LYRA_BARGEIN_ONSET_MS").ok().filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("CHRIS_BARGEIN_ONSET_MS").ok())
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_ONSET_MS)
        .clamp(100, 1000)
}

/// Onset window in 20 ms frames.
pub fn onset_frames() -> u32 {
    (onset_ms() / 20).max(1)
}

/// One speaker's worth of onset state is a count; the detector
/// tracks a count per identified speaker and fires on the first
/// one to sustain speech through the onset window.
pub struct BargeInDetector {
    counts: HashMap<String, u32>,
    onset_frames: u32,
    level_gate: f32,
    grace_until_ms: u64,
    fired: bool,
}

impl BargeInDetector {
    pub fn new(onset_frames: u32, level_gate: f32) -> Self {
        Self {
            counts: HashMap::new(),
            onset_frames: onset_frames.max(1),
            level_gate,
            grace_until_ms: 0,
            fired: false,
        }
    }

    /// Production shape: onset from the environment.
    pub fn from_env() -> Self {
        Self::new(onset_frames(), LEVEL_GATE)
    }

    /// Open the start grace at `now_ms` (called when the reference bot
    /// starts a spoken reply): no fire before `now_ms +
    /// grace_ms`, but onset frames still accumulate.
    pub fn set_grace(&mut self, now_ms: u64, grace_ms: u64) {
        self.grace_until_ms = now_ms.saturating_add(grace_ms);
    }

    /// Feed one 20 ms frame. Returns `true` exactly on the
    /// transition to fired — the caller hushes and stops the
    /// reply on that frame, and later frames return `false`
    /// until [`reset`](Self::reset).
    pub fn feed(&mut self, speaker: Option<&str>, is_self: bool, pcm: &[i16], now_ms: u64) -> bool {
        if self.fired || is_self {
            return false;
        }
        let Some(name) = speaker else {
            return false; // unidentified audio never fires (echo discipline)
        };
        let loud = crate::livekit::segment::frame_level(pcm) >= self.level_gate;
        let count = self.counts.entry(name.to_string()).or_insert(0);
        if loud {
            *count = count.saturating_add(1);
        } else {
            *count = 0;
        }
        if *count >= self.onset_frames && now_ms >= self.grace_until_ms {
            self.fired = true;
            return true;
        }
        false
    }

    /// Clear the latch and all counts — a new reply starts.
    pub fn reset(&mut self) {
        self.counts.clear();
        self.grace_until_ms = 0;
        self.fired = false;
    }
}

impl Default for BargeInDetector {
    fn default() -> Self {
        Self::new(DEFAULT_ONSET_MS / 20, LEVEL_GATE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loud() -> Vec<i16> {
        vec![8_000i16; 960]
    }
    fn quiet() -> Vec<i16> {
        vec![0i16; 960]
    }

    fn det() -> BargeInDetector {
        BargeInDetector::new(10, LEVEL_GATE)
    }

    #[test]
    fn sustained_speech_fires_at_the_onset_window() {
        let mut d = det();
        for i in 0..9 {
            assert!(!d.feed(Some("npubA"), false, &loud(), i * 20), "frame {i} must not fire yet");
        }
        assert!(d.feed(Some("npubA"), false, &loud(), 9 * 20), "10th consecutive loud frame fires");
        // Latched: further frames don't re-fire.
        assert!(!d.feed(Some("npubA"), false, &loud(), 10 * 20));
    }

    #[test]
    fn a_quiet_frame_resets_the_onset() {
        let mut d = det();
        for _ in 0..9 {
            assert!(!d.feed(Some("npubA"), false, &loud(), 0));
        }
        // One quiet frame: back to zero, nine more loud frames
        // are not enough — the onset must be continuous.
        assert!(!d.feed(Some("npubA"), false, &quiet(), 0));
        for _ in 0..9 {
            assert!(!d.feed(Some("npubA"), false, &loud(), 0));
        }
        assert!(d.feed(Some("npubA"), false, &loud(), 0));
    }

    #[test]
    fn self_frames_never_fire() {
        let mut d = det();
        for i in 0..30 {
            assert!(!d.feed(Some("npubBOT"), true, &loud(), i * 20), "his own audio must not cut him off");
        }
    }

    #[test]
    fn unidentified_frames_never_fire() {
        let mut d = det();
        for i in 0..30 {
            assert!(!d.feed(None, false, &loud(), i * 20), "an unmapped link could be his own echo");
        }
    }

    #[test]
    fn speakers_are_tracked_independently() {
        let mut d = det();
        // A's burst never reaches onset and does not pollute
        // B's count: B sustains 10 frames and fires on her own.
        for i in 0..5 {
            assert!(!d.feed(Some("npubA"), false, &loud(), i * 20));
        }
        for i in 0..9 {
            assert!(!d.feed(Some("npubB"), false, &loud(), i * 20));
        }
        assert!(d.feed(Some("npubB"), false, &loud(), 9 * 20));
    }

    #[test]
    fn grace_holds_the_fire_but_not_the_count() {
        let mut d = det();
        d.set_grace(1_000, GRACE_MS);
        // 10 loud frames land inside the grace window: counted,
        // not fired.
        for i in 0..10 {
            assert!(!d.feed(Some("npubA"), false, &loud(), 1_000 + i * 20));
        }
        // The user is still talking past the grace: the very
        // next frame fires (the count was kept).
        assert!(d.feed(Some("npubA"), false, &loud(), 1_000 + GRACE_MS + 1));
    }

    #[test]
    fn grace_does_not_swallow_a_late_onset() {
        let mut d = det();
        d.set_grace(1_000, GRACE_MS);
        // The user starts well after the grace closed: a plain
        // 10-frame onset fires on schedule.
        for i in 0..9 {
            assert!(!d.feed(Some("npubA"), false, &loud(), 2_000 + i * 20));
        }
        assert!(d.feed(Some("npubA"), false, &loud(), 2_000 + 9 * 20));
    }

    #[test]
    fn reset_clears_the_latch() {
        let mut d = det();
        for _ in 0..10 {
            d.feed(Some("npubA"), false, &loud(), 0);
        }
        d.reset();
        for i in 0..9 {
            assert!(!d.feed(Some("npubA"), false, &loud(), i * 20));
        }
        assert!(d.feed(Some("npubA"), false, &loud(), 9 * 20), "fires again after reset");
    }

    #[test]
    fn onset_env_parsing() {
        // Default when unset/unparseable; clamps at both ends.
        assert_eq!(DEFAULT_ONSET_MS, 200);
        assert!(onset_frames() >= 5 && onset_frames() <= 50);
    }
}
