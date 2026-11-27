//! Dual-transport dedupe (the reference bot-specific; the reference
//! simulcast bots are publish-only, so this logic has no
//! reference counterpart).
//!
//! A member can be in one call on BOTH transports at once — the
//! Vector app on Iroh and armada.buzz in a browser tab — speaking
//! into two microphones. Without dedupe the reference bot would store their
//! sentence twice and answer it twice. Two mechanisms, layered:
//!
//! 1. **Identity mapping.** CORD-07 §4 presence binds a member
//!    (npub, the rumor's author) to the SFU identity their client
//!    was assigned. The presence observer (see presence.rs) folds
//!    every `joined` rumor's `identity` tag into
//!    [`IdentityMap`], so a LiveKit track's identity resolves to
//!    the member's npub before anything is stored. The §4
//!    conflict rule applies: an identity claimed by two authors'
//!    fresh presence is claimed by NEITHER (a copied identity
//!    proves nothing), and claims go stale with the presence
//!    itself (90 s freshness + slack).
//!
//! 2. **Utterance dedupe.** Even with the speaker resolved to one
//!    npub, the same sentence arrives twice — once per leg, two
//!    independent transcriptions, a second or two apart. The
//!    transcript pipeline (voice::process_transcript) consults
//!    [`UtteranceDedupe`] per call + speaker: a near-identical
//!    normalized text from the OTHER transport within the window
//!    is the same utterance heard twice and is dropped. The same
//!    text on the SAME transport is a person repeating themselves
//!    and always passes.

use std::collections::HashMap;
use std::sync::Mutex;

/// Which leg an utterance arrived on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    Iroh,
    Livekit,
}

/// How long a presence claim stays believable after its last
/// heartbeat: the spec's 90 s staleness, plus slack for the
/// observer's fetch cadence.
pub const CLAIM_TTL_MS: u64 = 150_000;

/// member npub ↔ SFU identity, learned from presence.
pub struct IdentityMap {
    /// identity → (npub, last_seen_ms). A contested identity is
    /// simply absent (removed on the second claim).
    by_identity: HashMap<String, (String, u64)>,
    /// npub → identity (reverse view for tests/diagnostics).
    by_npub: HashMap<String, String>,
    /// identity → set of claimant npubs whose claims are fresh;
    /// ≥2 claimants = contested = unresolvable.
    claimants: HashMap<String, HashMap<String, u64>>,
}

impl IdentityMap {
    pub fn new() -> Self {
        Self {
            by_identity: HashMap::new(),
            by_npub: HashMap::new(),
            claimants: HashMap::new(),
        }
    }

    /// Fold one presence observation: `npub` claims `identity`
    /// at `at_ms` (their heartbeat time / our receive time).
    pub fn observe(&mut self, npub: &str, identity: &str, at_ms: u64) {
        let claims = self.claimants.entry(identity.to_string()).or_default();
        // Fetches can surface heartbeats out of order; a claim
        // never moves backwards.
        let entry = claims.entry(npub.to_string()).or_insert(at_ms);
        *entry = (*entry).max(at_ms);
        self.refresh(identity, at_ms);
    }

    /// The author stopped claiming (a `left`, or the claim aged
    /// out elsewhere): drop their claim.
    pub fn release(&mut self, npub: &str, identity: &str) {
        if let Some(claims) = self.claimants.get_mut(identity) {
            claims.remove(npub);
        }
        self.refresh(identity, 0);
    }

    fn refresh(&mut self, identity: &str, now_ms: u64) {
        let fresh: Vec<(String, u64)> = self
            .claimants
            .get(identity)
            .map(|claims| {
                claims
                    .iter()
                    .filter(|(_, seen)| now_ms.saturating_sub(**seen) <= CLAIM_TTL_MS || **seen >= now_ms)
                    .map(|(n, s)| (n.clone(), *s))
                    .collect()
            })
            .unwrap_or_default();
        // Retire any reverse mapping this identity used to hold.
        if let Some((old_npub, _)) = self.by_identity.remove(identity) {
            if self.by_npub.get(&old_npub).map(|i| i == identity).unwrap_or(false) {
                self.by_npub.remove(&old_npub);
            }
        }
        if fresh.len() == 1 {
            let (npub, seen) = fresh.into_iter().next().unwrap();
            self.by_identity.insert(identity.to_string(), (npub.clone(), seen));
            self.by_npub.insert(npub, identity.to_string());
        }
        // 0 fresh claims → gone; ≥2 → contested, unresolvable.
    }

    /// Resolve an SFU identity to its member npub, when exactly
    /// one member's fresh presence claims it.
    pub fn npub_of(&self, identity: &str, now_ms: u64) -> Option<String> {
        let (npub, seen) = self.by_identity.get(identity)?;
        if now_ms.saturating_sub(*seen) > CLAIM_TTL_MS {
            return None;
        }
        Some(npub.clone())
    }

    /// The SFU identity a member is currently mapped to, if any.
    pub fn identity_of(&self, npub: &str, now_ms: u64) -> Option<String> {
        let identity = self.by_npub.get(npub)?;
        self.npub_of(identity, now_ms)?;
        Some(identity.clone())
    }
}

impl Default for IdentityMap {
    fn default() -> Self {
        Self::new()
    }
}

/// Normalize a transcript for sameness comparison: lowercase,
/// punctuation dropped, whitespace collapsed. Two legs'
/// independent Whisper passes at the same sentence differ in
/// exactly these ways (and in small word errors — see
/// [`texts_match`] for the tolerance).
pub fn normalize_text(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() || c.is_whitespace() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Are two normalized transcripts the same utterance heard twice?
/// Equal, or — for utterances of 4+ words — differing by at most
/// one word (a Whisper disagreement between the two legs' audio
/// paths). Short utterances must match exactly: "yeah" vs "no"
/// is one word apart and they are not the same sentence.
pub fn texts_match(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let aw: Vec<&str> = a.split_whitespace().collect();
    let bw: Vec<&str> = b.split_whitespace().collect();
    if aw.len() < 4 || aw.len() != bw.len() {
        return false;
    }
    aw.iter().zip(bw.iter()).filter(|(x, y)| x != y).count() <= 1
}

/// The cross-transport window: the same sentence on two legs
/// lands within a few seconds (two STT passes over two network
/// paths), never minutes apart.
pub const DEDUPE_WINDOW_MS: u64 = 6_000;

struct LastUtterance {
    normalized: String,
    transport: Transport,
    at_ms: u64,
}

/// Per-(call, speaker) last accepted utterance, for cross-leg
/// dedupe. Interior-locked; the lock is never held across an
/// await (the check is a single short critical section).
pub struct UtteranceDedupe {
    last: Mutex<HashMap<(String, String), LastUtterance>>,
}

impl UtteranceDedupe {
    pub fn new() -> Self {
        Self { last: Mutex::new(HashMap::new()) }
    }

    /// Decide whether `text` from `speaker` in `call`, arriving
    /// on `transport` at `now_ms`, is the same utterance already
    /// accepted from the OTHER transport. Accepted utterances
    /// (Ok) are recorded; duplicates are not (so a third hearing
    /// still compares against the accepted original).
    pub fn is_duplicate(
        &self,
        call: &str,
        speaker: &str,
        text: &str,
        transport: Transport,
        now_ms: u64,
    ) -> bool {
        let normalized = normalize_text(text);
        let key = (call.to_string(), speaker.to_string());
        let mut map = self.last.lock().unwrap();
        if let Some(prev) = map.get(&key) {
            let within = now_ms.saturating_sub(prev.at_ms) <= DEDUPE_WINDOW_MS;
            if within && prev.transport != transport && texts_match(&prev.normalized, &normalized) {
                return true;
            }
        }
        map.insert(
            key,
            LastUtterance { normalized, transport, at_ms: now_ms },
        );
        false
    }
}

impl Default for UtteranceDedupe {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALICE: &str = "npub1alice";
    const BOB: &str = "npub1bob";

    #[test]
    fn identity_map_resolves_a_single_claimant() {
        let mut map = IdentityMap::new();
        map.observe(ALICE, "sfu-id-1", 1_000);
        assert_eq!(map.npub_of("sfu-id-1", 2_000).as_deref(), Some(ALICE));
        assert_eq!(map.identity_of(ALICE, 2_000).as_deref(), Some("sfu-id-1"));
        assert_eq!(map.npub_of("sfu-id-unknown", 2_000), None);
    }

    #[test]
    fn contested_identity_resolves_to_nobody() {
        // CORD-07 §4: a copied identity proves nothing about
        // either claimant.
        let mut map = IdentityMap::new();
        map.observe(ALICE, "sfu-id-1", 1_000);
        map.observe(BOB, "sfu-id-1", 1_100);
        assert_eq!(map.npub_of("sfu-id-1", 2_000), None);
        // When one claimant leaves, the other stands again.
        map.release(BOB, "sfu-id-1");
        // release refreshes with now=0: alice's claim (t=1000) is
        // still within TTL of 0? saturating_sub keeps it fresh.
        assert_eq!(map.npub_of("sfu-id-1", 2_000).as_deref(), Some(ALICE));
    }

    #[test]
    fn claims_go_stale() {
        let mut map = IdentityMap::new();
        map.observe(ALICE, "sfu-id-1", 1_000);
        assert!(map.npub_of("sfu-id-1", 1_000 + CLAIM_TTL_MS).is_some());
        assert!(map.npub_of("sfu-id-1", 1_000 + CLAIM_TTL_MS + 1).is_none());
    }

    #[test]
    fn reannouncing_moves_the_mapping() {
        let mut map = IdentityMap::new();
        map.observe(ALICE, "sfu-old", 1_000);
        map.observe(ALICE, "sfu-new", 2_000);
        assert_eq!(map.identity_of(ALICE, 2_500).as_deref(), Some("sfu-new"));
    }

    #[test]
    fn normalize_strips_case_and_punctuation() {
        assert_eq!(normalize_text("Hey Lyra, what's up?"), "hey lyra what s up");
        assert_eq!(normalize_text("  Multiple   spaces  "), "multiple spaces");
    }

    #[test]
    fn texts_match_tolerates_one_word_of_stt_disagreement() {
        assert!(texts_match("hey lyra play some country music", "hey lyra play some country music"));
        assert!(texts_match("hey lyra play some country music", "hey lyra play sum country music"));
        assert!(!texts_match("hey lyra play some country music", "hey lyra play some jazz music please"));
        assert!(!texts_match("yeah", "no"), "short utterances must match exactly");
        assert!(!texts_match("skip", "stop"));
        assert!(texts_match("skip", "skip"));
    }

    #[test]
    fn cross_transport_repeat_is_a_duplicate() {
        let d = UtteranceDedupe::new();
        assert!(!d.is_duplicate("chan", ALICE, "hey lyra play some country music", Transport::Iroh, 10_000));
        // Same sentence, other leg, 2s later, one STT word off.
        assert!(d.is_duplicate("chan", ALICE, "Hey Lyra, play sum country music!", Transport::Livekit, 12_000));
    }

    #[test]
    fn same_transport_repeat_is_not_a_duplicate() {
        let d = UtteranceDedupe::new();
        assert!(!d.is_duplicate("chan", ALICE, "that was a great play", Transport::Iroh, 10_000));
        assert!(!d.is_duplicate("chan", ALICE, "that was a great play", Transport::Iroh, 11_000));
    }

    #[test]
    fn outside_the_window_is_not_a_duplicate() {
        let d = UtteranceDedupe::new();
        assert!(!d.is_duplicate("chan", ALICE, "let us start the game now", Transport::Iroh, 10_000));
        assert!(!d.is_duplicate(
            "chan",
            ALICE,
            "let us start the game now",
            Transport::Livekit,
            10_000 + DEDUPE_WINDOW_MS + 1
        ));
    }

    #[test]
    fn different_speaker_or_text_is_not_a_duplicate() {
        let d = UtteranceDedupe::new();
        assert!(!d.is_duplicate("chan", ALICE, "let us start the game now", Transport::Iroh, 10_000));
        assert!(!d.is_duplicate("chan", BOB, "let us start the game now", Transport::Livekit, 10_500));
        assert!(!d.is_duplicate("chan", ALICE, "something entirely different said", Transport::Livekit, 10_500));
    }
}
