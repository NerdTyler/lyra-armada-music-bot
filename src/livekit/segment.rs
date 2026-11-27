//! Utterance segmentation for LiveKit inbound audio.
//!
//! The Iroh leg gets this from the SDK (`Utterances`: per-speaker
//! frames cut at an 800 ms pause). LiveKit delivers raw RTP, so
//! the same job happens here: accumulate one participant's
//! decoded 48 kHz mono PCM in 20 ms frames; a frame whose level
//! clears the gate is speech; 800 ms of quiet after speech closes
//! the utterance. Pure and unit-tested — the room layer only
//! feeds frames and collects what comes out.

/// Samples in one 20 ms frame at 48 kHz.
pub const FRAME_SAMPLES: usize = 960;
/// The pause that ends an utterance (mirrors the SDK's default).
pub const PAUSE_MS: u32 = 800;
/// Hard cap so one monologue can't grow without bound.
pub const LONGEST_MS: u32 = 30_000;
/// Speech gate: peak level (0..1) a frame must clear to count as
/// speech. Deliberately low — Whisper + the transcript quality
/// gate downstream are the real filters.
pub const LEVEL_GATE: f32 = 0.02;
/// Trailing quiet kept on a finished utterance (a breath of
/// context for the transcription).
const TAIL_MS: u32 = 200;

/// Peak level of a PCM frame, 0..1.
pub fn frame_level(pcm: &[i16]) -> f32 {
    pcm.iter()
        .map(|s| (*s as i32).unsigned_abs())
        .max()
        .unwrap_or(0) as f32
        / i16::MAX as f32
}

/// One participant's segmenter.
pub struct Segmenter {
    /// Buffered audio of the utterance in progress.
    buf: Vec<i16>,
    /// Consecutive quiet milliseconds since the last loud frame.
    quiet_ms: u32,
    /// Whether any loud frame has landed in `buf` yet.
    speaking: bool,
    /// The pause that ends an utterance, in ms.
    pause_ms: u32,
}

impl Segmenter {
    /// The historical 800 ms pause.
    pub fn new() -> Self {
        Self::with_pause(PAUSE_MS)
    }

    /// A segmenter with an explicit pause — the voice loop
    /// passes [`crate::voice::endpoint_ms`] (phase 2: 400 ms
    /// by default, 800 ms restoring the old behavior).
    pub fn with_pause(pause_ms: u32) -> Self {
        Self { buf: Vec::new(), quiet_ms: 0, speaking: false, pause_ms: pause_ms.max(20) }
    }

    /// Feed one 20 ms frame (any length is accepted and treated
    /// as its own duration). Returns a finished utterance's PCM
    /// when the pause (or the length cap) closes one.
    pub fn push(&mut self, frame: &[i16]) -> Option<Vec<i16>> {
        let frame_ms = (frame.len() as u64 * 1000 / 48_000) as u32;
        if frame_level(frame) >= LEVEL_GATE {
            self.speaking = true;
            self.quiet_ms = 0;
        } else if self.speaking {
            self.quiet_ms = self.quiet_ms.saturating_add(frame_ms.max(1));
        }
        if self.speaking {
            self.buf.extend_from_slice(frame);
        }
        let buf_ms = (self.buf.len() as u64 * 1000 / 48_000) as u32;
        if self.speaking && (self.quiet_ms >= self.pause_ms || buf_ms >= LONGEST_MS) {
            return self.finish();
        }
        None
    }

    /// Close out whatever is buffered (participant left, room
    /// ended). Short fragments come back too — the caller's
    /// duration + quality gates decide what they're worth.
    pub fn flush(&mut self) -> Option<Vec<i16>> {
        if self.speaking && !self.buf.is_empty() {
            return self.finish();
        }
        self.buf.clear();
        self.speaking = false;
        self.quiet_ms = 0;
        None
    }

    fn finish(&mut self) -> Option<Vec<i16>> {
        // Trim trailing quiet beyond the kept tail: on the pause
        // path the buffer ends with `quiet_ms` of silence.
        let trim = if self.quiet_ms >= self.pause_ms {
            let quiet_samples = (self.quiet_ms as usize * 48).min(self.buf.len());
            quiet_samples.saturating_sub(TAIL_MS as usize * 48)
        } else {
            0
        };
        let end = self.buf.len().saturating_sub(trim);
        let out = self.buf[..end].to_vec();
        self.buf.clear();
        self.speaking = false;
        self.quiet_ms = 0;
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }
}

impl Default for Segmenter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loud() -> Vec<i16> {
        vec![8_000i16; FRAME_SAMPLES]
    }
    fn quiet() -> Vec<i16> {
        vec![0i16; FRAME_SAMPLES]
    }

    #[test]
    fn silence_alone_never_emits() {
        let mut s = Segmenter::new();
        for _ in 0..100 {
            assert!(s.push(&quiet()).is_none());
        }
        assert!(s.flush().is_none());
    }

    #[test]
    fn speech_then_pause_emits_once() {
        let mut s = Segmenter::new();
        // 500 ms of speech.
        for _ in 0..25 {
            assert!(s.push(&loud()).is_none());
        }
        // 800 ms of quiet closes it exactly at the pause.
        let mut out = None;
        for _ in 0..40 {
            let r = s.push(&quiet());
            if r.is_some() {
                out = r;
            }
        }
        let pcm = out.expect("the pause must close the utterance");
        // 500 ms speech + 200 ms kept tail = 700 ms = 33_600 samples.
        assert_eq!(pcm.len(), 33_600);
        // Nothing further without new speech.
        assert!(s.flush().is_none());
    }

    #[test]
    fn short_gap_does_not_split() {
        let mut s = Segmenter::new();
        for _ in 0..10 {
            s.push(&loud());
        }
        for _ in 0..10 {
            // 200 ms gap: same utterance.
            assert!(s.push(&quiet()).is_none());
        }
        for _ in 0..10 {
            s.push(&loud());
        }
        let pcm = s.flush().expect("flush returns the buffered utterance");
        assert_eq!(pcm.len(), 30 * FRAME_SAMPLES);
    }

    #[test]
    fn longest_cap_forces_a_cut() {
        let mut s = Segmenter::new();
        let mut emitted = None;
        for _ in 0..(LONGEST_MS / 20 + 5) {
            if let Some(pcm) = s.push(&loud()) {
                emitted = Some(pcm);
                break;
            }
        }
        let pcm = emitted.expect("30 s of speech must be cut by the cap");
        assert!(pcm.len() as u64 >= (LONGEST_MS as u64 * 48) - FRAME_SAMPLES as u64);
    }

    #[test]
    fn with_pause_closes_at_the_tighter_endpoint() {
        // Phase 2: LYRA_ENDPOINT_MS=400 closes an utterance
        // after 400 ms of quiet instead of 800.
        let mut s = Segmenter::with_pause(400);
        for _ in 0..25 {
            assert!(s.push(&loud()).is_none());
        }
        let mut out = None;
        for _ in 0..20 {
            if let Some(pcm) = s.push(&quiet()) {
                out = Some(pcm);
            }
        }
        let pcm = out.expect("400 ms of quiet must close the utterance");
        // 500 ms speech + 200 ms kept tail = 700 ms = 33_600 samples.
        assert_eq!(pcm.len(), 33_600);
    }

    #[test]
    fn level_gate_distinguishes_speech_from_room_tone() {
        assert!(frame_level(&loud()) >= LEVEL_GATE);
        assert!(frame_level(&quiet()) < LEVEL_GATE);
        assert!(frame_level(&vec![100i16; FRAME_SAMPLES]) < LEVEL_GATE);
    }
}
