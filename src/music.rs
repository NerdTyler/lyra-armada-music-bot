//! Music in voice calls : "lyra play this
//! video <url>", "play some country music", `!play`, `!stop`,
//! `!skip`, `!queue`, `!remove` — typed or SPOKEN in the call (the voice
//! pipeline runs the same detector over transcripts).
//!
//! Pipeline: a request is resolved with yt-dlp (metadata first, so
//! the ack can name the track), queued FIFO behind whatever is
//! playing, downloaded with yt-dlp at play time, decoded to 48 kHz
//! mono PCM by the SDK's ffmpeg helper, and fed through
//! voice::play_pcm_to_call — the same speech-out path TTS uses.
//!
//! Single vs continuous (genre) requests — the heuristic in
//! [`classify`]: a URL or a named song/artist is ONE track. A vague
//! request ("play some country music", "play lofi", "play something
//! chill") names no track, so the reference bot pulls a batch of search hits
//! (ytsearch10) and queues them — the music keeps rolling instead
//! of ending after one song. A YouTube URL carrying a `list=`
//! parameter is a playlist: the whole list is queued in order
//! (capped at [`PLAYLIST_MAX_TRACKS`]), each entry downloaded at
//! play time like a batch track. A play request made while music plays
//! QUEUES behind the current track; `!skip` is how you change now.
//!
//! the operator's no-talk rule: while a track plays, the reference bot never speaks
//! (see voice::speech_allowed) and never announces tracks out loud
//! — "now playing" and all acks are TEXT, here in the chat.
//!
//! Prerequisites on the machine: yt-dlp (NOT installed on the PC as
//! of 2026-11-22 — commands fail with a clear line until it is) and
//! ffmpeg (present). Tracks over 30 minutes are refused: the whole
//! track is decoded into RAM, radio-style, like the SDK example.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, Result};
use log::{info, warn};
use vector_sdk::VectorBot;

use crate::voice::{self, CallShared};

use crate::{web, Ctx};

/// The voice bridge bot's Armada npub (e.g. Janus, the
/// Discord<->Armada voice bridge), from the `JANUS_NPUB` env var.
/// When a music session starts, Lyra summons the bridge into the
/// call (see [`maybe_summon_janus`]) unless it is already there.
/// Unset/empty: the presence check simply never matches, so the
/// summon is attempted whenever the kill switch allows it.
pub fn janus_npub() -> String {
    std::env::var("JANUS_NPUB").map(|v| v.trim().to_string()).unwrap_or_default()
}

/// `LYRA_JANUS=off` disables the music→Janus auto-summon
/// (pattern of the reference bot's toggles).
pub fn janus_enabled() -> bool {
    janus_enabled_from(std::env::var("LYRA_JANUS").ok().as_deref())
}

fn janus_enabled_from(v: Option<&str>) -> bool {
    !v.map(|v| v.eq_ignore_ascii_case("off")).unwrap_or(false)
}

/// Standing output cap (2026-11-24): Lyra broadcasts at
/// `LYRA_OUTPUT_GAIN` (default [`DEFAULT_OUTPUT_GAIN`]) so she
/// can never be loud enough to drown out people talking;
/// listeners keep their own client volume control on top. This
/// is a cap, never a boost: the accepted range is (0, 1] —
/// anything above 1.0 clamps to 1.0, and unparseable or
/// non-positive values fall back to the default rather than
/// silencing her over a typo.
pub const DEFAULT_OUTPUT_GAIN: f32 = 0.80;

pub fn output_gain() -> f32 {
    output_gain_from(std::env::var("LYRA_OUTPUT_GAIN").ok().as_deref())
}

fn output_gain_from(v: Option<&str>) -> f32 {
    match v.and_then(|s| s.trim().parse::<f32>().ok()) {
        Some(g) if g > 0.0 => g.min(1.0),
        _ => DEFAULT_OUTPUT_GAIN,
    }
}

/// Scale decoded PCM by `gain` in place. Gain is in (0, 1], so
/// samples can only shrink toward zero; the clamp is belt-and-
/// braces so nothing can ever wrap, whatever the caller passes.
pub fn apply_output_gain(pcm: &mut [i16], gain: f32) {
    if gain == 1.0 {
        return;
    }
    for s in pcm.iter_mut() {
        *s = ((*s as f32 * gain).round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
}

/// THE live output level — one variable, two writers : initialized from the `LYRA_OUTPUT_GAIN` cap at
/// startup, moved by `!vol` / conversational volume commands,
/// and read by both publish legs (the LiveKit publisher applies
/// it per 20 ms frame, so changes land mid-track; the native
/// SDK leg applies it when a track is handed over). There is
/// exactly one scaling stage per leg — never two in series.
/// Stored as f32 bits in an atomic so the publisher can read
/// it lock-free every frame. A restart re-reads the cap: the
/// level always starts at the cap default.
fn level_cell() -> &'static AtomicU32 {
    static CELL: std::sync::OnceLock<AtomicU32> = std::sync::OnceLock::new();
    CELL.get_or_init(|| AtomicU32::new(output_gain().to_bits()))
}

/// The current output gain (0.0..=1.0) — the cap until a
/// volume command moves it.
pub fn current_gain() -> f32 {
    f32::from_bits(level_cell().load(Ordering::Relaxed))
}

fn gain_to_pct(g: f32) -> u32 {
    (g * 100.0).round() as u32
}

/// The current level as a percent of full scale (for replies).
pub fn current_level_pct() -> u32 {
    gain_to_pct(current_gain())
}

/// The standing cap as a percent — the ceiling a volume
/// command can never cross.
pub fn cap_level_pct() -> u32 {
    gain_to_pct(output_gain())
}

fn clamp_set_pct(request: u32, cap: u32) -> u32 {
    request.min(cap)
}

fn clamp_step_pct(current: u32, step: i32, cap: u32) -> u32 {
    (current as i32 + step).clamp(0, cap as i32) as u32
}

fn store_level_pct(pct: u32) {
    level_cell().store((pct as f32 / 100.0).to_bits(), Ordering::Relaxed);
}

/// Apply an absolute volume request (percent of full scale),
/// hard-clamped at the cap. Returns (before %, applied %).
pub fn apply_volume_set(request_pct: u32) -> (u32, u32) {
    let before = current_level_pct();
    let applied = clamp_set_pct(request_pct, cap_level_pct());
    store_level_pct(applied);
    (before, applied)
}

/// Apply a relative volume step (signed percentage points),
/// clamped to [0, cap]. Returns (before %, applied %).
pub fn apply_volume_step(step: i32) -> (u32, u32) {
    let before = current_level_pct();
    let applied = clamp_step_pct(before, step, cap_level_pct());
    store_level_pct(applied);
    (before, applied)
}

/// The one-line volume reply: the resulting level, with the
/// before level shown when it changed.
fn volume_reply(before: u32, after: u32) -> String {
    if before == after {
        format!("Volume: {after}%")
    } else {
        format!("Volume: {before}% → {after}%")
    }
}

/// The auto-summon decision, pure so it unit-tests: fire only
/// on a music SESSION start (the playback loop kicking off —
/// never mid-session), while the reference bot is in a voice session,
/// with Janus not already in the channel, and the kill
/// switch on.
pub fn should_summon_janus(session_started: bool, in_voice: bool, janus_present: bool, enabled: bool) -> bool {
    session_started && in_voice && !janus_present && enabled
}

/// The exact summon message the reference bot posts. It must satisfy
/// Janus's conversational matcher (armada-discord-bridge,
/// armada-leg/src/converse.rs): Janus named as a whole word
/// plus a join pattern, and not a question. The channel is
/// named by its DISPLAY name ("VC", "VC 2" — the stored
/// "-voice" suffix stripped, the name people actually see):
/// Janus passes the name through to its Discord landing
/// resolution, and the Discord channels carry exactly those
/// names (the Armada channels are imports of them), so the
/// bridge lands in the counterpart channel. The Armada side
/// needs no name at all — Janus joins the voice channel the
/// SUMMONER (the reference bot) is in, by presence.
pub fn janus_summon_message(channel_display_name: &str) -> String {
    let name = channel_display_name.trim();
    if name.is_empty() {
        "janus join".to_string()
    } else {
        format!("janus join {name}")
    }
}

/// Longest track the reference bot will decode into RAM and play.
pub const MAX_TRACK_SECS: u64 = 1800;
/// How many hits a continuous (genre) request queues.
pub const CONTINUOUS_BATCH: usize = 10;
/// How many tracks a pasted playlist URL queues, in order. A
/// playlist is user-curated, so it gets a bigger cap than a genre
/// batch — but unbounded queueing would let one link hog the queue
/// for hours, so anything past this is trimmed (and the reference bot says so
/// in the ack). Pre-existing cap (50), left unchanged by QoL round 2.
pub const PLAYLIST_MAX_TRACKS: usize = 50;

// ---------------------------------------------------------------------------
// Parsing (pure, unit-tested)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct PlayRequest {
    /// What to resolve: a YouTube URL or a search phrase, in the
    /// case the user typed (video ids are case-sensitive).
    pub target: String,
    /// True for vague genre/mood requests: queue a batch of hits.
    pub continuous: bool,
    /// True for a YouTube playlist URL (carries a `list=`
    /// parameter): queue the whole list, in order.
    pub playlist: bool,
}

/// A volume command for Lyra's own broadcast level (`!vol` and
/// its conversational forms). Percents are of full scale; every
/// change is hard-clamped at the standing cap when applied.
#[derive(Debug, Clone, PartialEq)]
pub enum VolAction {
    /// Report the current level, change nothing.
    Query,
    /// Absolute level in percent (0–100 requested; the cap wins).
    Set(u32),
    /// Relative step in percentage points (signed).
    Step(i32),
}

#[derive(Debug, Clone, PartialEq)]
pub enum MusicCmd {
    Play(PlayRequest),
    Stop,
    Skip,
    Queue,
    /// Remove a QUEUED track by (partial) title — never the one
    /// playing; `!skip` is how you change that. Several matches
    /// park a "which one?" question instead of guessing.
    Remove(String),
    /// Adjust or query Lyra's broadcast volume. Works whether
    /// or not she is in a call — it's her output level, applied
    /// live to whatever is playing.
    Vol(VolAction),
}

/// Single vs continuous, deterministically. Continuous when the
/// target names no specific track:
/// - it starts with "some " / "something " ("some country music",
///   "something chill") — the filler is stripped, the rest is the
///   genre/mood query;
/// - it mentions a playlist or a mix;
/// - it ends with " music" ("country music", "lofi music");
/// - it is a single word ("lofi", "jazz") — a bare genre/mood word.
/// Anything else (a URL, "bohemian rhapsody", an artist + title) is
/// a single track — except a YouTube URL carrying a `list=`
/// parameter, which is a playlist: the whole list, in order.
pub fn classify(raw_target: &str) -> PlayRequest {
    let target = raw_target.trim().trim_end_matches(['.', '!', '?']).trim().to_string();
    let lower = target.to_lowercase();
    if looks_like_url(&target) {
        let playlist = is_playlist_url(&target);
        return PlayRequest { target, continuous: false, playlist };
    }
    for filler in ["some ", "something "] {
        if let Some(rest) = lower.strip_prefix(filler) {
            let query = target[filler.len()..].trim().to_string();
            let _ = rest;
            return PlayRequest { target: query, continuous: true, playlist: false };
        }
    }
    let words: Vec<&str> = lower.split_whitespace().collect();
    // A bare genre/mood word ("lofi", "jazz", "chill") means "keep
    // it rolling"; a bare title word ("Imagine") is one song. The
    // lexicon is the discriminator — anything else single-word is
    // treated as a title.
    const GENRE_WORDS: &[&str] = &[
        "lofi", "jazz", "metal", "country", "blues", "classical", "reggae", "techno", "house",
        "punk", "indie", "folk", "soul", "funk", "disco", "edm", "synthwave", "vaporwave",
        "phonk", "ambient", "chill", "relaxing", "upbeat", "workout", "study", "sleep", "focus",
        "party", "kpop", "rock", "pop", "rap", "hiphop", "electronic", "acoustic", "piano",
        "guitar", "christmas", "halloween", "worship", "gospel", "rnb", "swing", "bluegrass",
    ];
    let continuous = lower.contains("playlist")
        || lower.contains(" mix")
        || lower.ends_with(" music")
        || (words.len() == 1 && GENRE_WORDS.contains(&words[0]));
    PlayRequest { target, continuous, playlist: false }
}

/// Is the URL in `target` a YouTube playlist link? A youtube.com
/// (or music.youtube.com) or youtu.be URL carrying a non-empty
/// `list=` query parameter. A `watch?v=…&list=…` link counts —
/// the whole playlist is queued in order, the video is just one
/// entry in it. Any other host, or a missing/empty list parameter,
/// is not a playlist.
pub fn is_playlist_url(target: &str) -> bool {
    let Some(u) = url_token(target) else {
        return false;
    };
    let Ok(parsed) = url::Url::parse(&u) else {
        return false;
    };
    let host = parsed.host_str().unwrap_or("");
    let is_youtube = host == "youtube.com"
        || host == "youtu.be"
        || host == "music.youtube.com"
        || host.ends_with(".youtube.com")
        || host.ends_with(".youtu.be");
    if !is_youtube {
        return false;
    }
    parsed
        .query_pairs()
        .any(|(k, v)| k == "list" && !v.trim().is_empty())
}

/// The first http(s) URL in `s`, if any.
pub fn looks_like_url(s: &str) -> bool {
    s.split_whitespace().any(|w| w.starts_with("http://") || w.starts_with("https://"))
}

/// Extract the URL token from a target, if it carries one.
fn url_token(target: &str) -> Option<String> {
    target
        .split_whitespace()
        .find(|w| w.starts_with("http://") || w.starts_with("https://"))
        .map(|w| w.trim_end_matches([',', ')', ']', '"']).to_string())
}

/// Parse a music command/request, typed or spoken. Bang forms:
/// `!play <x>`, `!stop`, `!skip`, `!queue`. Natural forms on the
/// vocative-stripped, politeness-stripped text: "play this video
/// <x>", "play this song <x>", "play the video <x>", "play <x>".
/// Starts-with discipline throughout: "I play this video game
/// every day" fires nothing. The "play this video game …" trap is
/// carved out explicitly — after "play this video", a remainder of
/// "game…" is a video GAME, not a video.
pub fn detect_play_command(text: &str) -> Option<MusicCmd> {
    let t = text.trim();
    let lower = t.to_lowercase();
    if lower == "!stop" {
        return Some(MusicCmd::Stop);
    }
    if lower == "!skip" {
        return Some(MusicCmd::Skip);
    }
    if lower == "!queue" {
        return Some(MusicCmd::Queue);
    }
    if lower == "!vol" {
        return Some(MusicCmd::Vol(VolAction::Query));
    }
    if let Some(rest) = lower.strip_prefix("!vol ") {
        // `!vol <0-100>`; a non-numeric argument is a malformed
        // command — fire nothing rather than guess.
        let arg = rest.trim().trim_end_matches('%').trim();
        return arg.parse::<u32>().ok().map(|n| MusicCmd::Vol(VolAction::Set(n)));
    }
    if lower == "!remove" {
        return Some(MusicCmd::Remove(String::new()));
    }
    if lower.starts_with("!remove ") {
        let query = t["!remove ".len()..].trim().trim_end_matches(['.', '!', '?', ',']).trim();
        return Some(MusicCmd::Remove(query.to_string()));
    }
    // Conversational queue views .
    let normalized = crate::web::trigger_normalize(t);
    if matches!(
        normalized.as_str(),
        "what's playing"
            | "what is playing"
            | "what's queued"
            | "show the queue"
            | "what's in the queue"
            | "what's up next"
            | "what is up next"
    ) {
        return Some(MusicCmd::Queue);
    }
    // Conversational removal (QoL round 2, 2026-11-23): "remove
    // <title> from the queue" and siblings — the queue anchor is
    // what makes it a music command and not a random "remove".
    // Politeness is stripped first, so "please remove …" lands too.
    if let Some(q) = remove_query(crate::web::strip_politeness(&normalized)) {
        return Some(MusicCmd::Remove(q));
    }
    // Conversational volume (addressed only — see
    // detect_volume_command). Checked before the play prefixes:
    // its grammar never starts with "play", and play requests
    // like "play it louder" must NOT be eaten by it (they aren't:
    // the volume grammar is whole-message anchored).
    if let Some(cmd) = detect_volume_command(text) {
        return Some(cmd);
    }
    if lower == "!play" {
        return Some(MusicCmd::Play(PlayRequest { target: String::new(), continuous: false, playlist: false }));
    }
    if let Some(rest) = lower.strip_prefix("!play ").map(|_| &t["!play ".len()..]) {
        let target = rest.trim();
        return Some(MusicCmd::Play(classify(target)));
    }

    // Natural forms, matched case-insensitively on the
    // vocative-stripped text; the payload keeps its original case.
    let stripped = web::strip_vocative(t);
    let stripped = stripped.trim_end_matches(|c| matches!(c, '.' | '!' | '?' | ','));
    let s = web::strip_politeness_ci(stripped);
    parse_play_phrase(s)
}

/// The natural "play …" phrase parse: "play this video <x>",
/// "play this song <x>", "play the video <x>", "play <x>".
/// `s` is case-preserved text with any address and politeness
/// already stripped; the payload keeps its original case. The
/// "play this video game …" trap is carved out explicitly —
/// after "play this video", a remainder of "game…" is a video
/// GAME, not a video. Shared by [`detect_play_command`] (the
/// vocative path) and [`detect_addressed_command`] (the
/// @-mention path).
fn parse_play_phrase(s: &str) -> Option<MusicCmd> {
    const PREFIXES: [&str; 6] = [
        "play this video",
        "play this song",
        "play the video",
        "play the song",
        "play this",
        "play",
    ];
    for prefix in PREFIXES {
        let Some(rest) = web::match_phrase_ci(s, prefix) else { continue };
        let target = rest.trim().trim_start_matches(':').trim();
        if target.is_empty() {
            return None;
        }
        if prefix == "play this video" {
            let tl = target.to_lowercase();
            if tl == "game" || tl.starts_with("game ") {
                return None; // a video game, not a video
            }
        }
        return Some(MusicCmd::Play(classify(target)));
    }
    None
}

/// Extract the title from a normalized "remove/take/delete/drop
/// <title> from/off the queue" — None when there's no queue
/// anchor, or no title between the verb and the anchor. The
/// anchor is what keeps a stray "remove me from the list" from
/// ever reaching the music queue.
fn remove_query(normalized: &str) -> Option<String> {
    for verb in ["remove ", "take ", "delete ", "drop "] {
        let Some(rest) = normalized.strip_prefix(verb) else { continue };
        for anchor in [" from the queue", " from queue", " off the queue", " off queue"] {
            if let Some(q) = rest.strip_suffix(anchor) {
                let q = q.trim();
                if !q.is_empty() {
                    return Some(q.to_string());
                }
            }
        }
    }
    None
}

/// Was Lyra addressed by this message? Her established address
/// patterns: the leading vocative ("lyra …", "hey lyra, …" —
/// exactly what [`web::strip_vocative`] removes) or an `@lyra`
/// mention standing on its own (word boundaries on both sides,
/// so "someone@lyra.com" never counts).
fn is_addressed(text: &str) -> bool {
    let t = text.trim();
    if web::strip_vocative(t) != t {
        return true;
    }
    has_lyra_mention(t)
}

/// Does the text carry an `@lyra` mention standing on its own
/// (word boundaries on both sides, so "someone@lyra.com" never
/// counts)?
fn has_lyra_mention(t: &str) -> bool {
    let lower = t.to_lowercase();
    lower.match_indices("@lyra").any(|(i, _)| {
        let before_ok = i == 0 || !lower[..i].chars().last().map_or(false, |c| c.is_alphanumeric());
        let after_ok = lower[i + "@lyra".len()..].chars().next().map_or(true, |c| !c.is_alphanumeric());
        before_ok && after_ok
    })
}

/// The text with standalone `@lyra` mention tokens dropped, so
/// a grammar downstream sees the same shape the vocative
/// pipeline produces.
fn drop_lyra_mention_tokens(text: &str) -> String {
    text.split_whitespace()
        .filter(|w| !w.trim_end_matches([',', ':', '!', '?']).eq_ignore_ascii_case("@lyra"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Conversational volume control (2026-11-24): fires ONLY
/// when Lyra is addressed — unaddressed room chatter must never
/// move her level. The grammar ([`parse_volume_intent`]) is
/// whole-message anchored and deliberately conservative.
pub fn detect_volume_command(text: &str) -> Option<MusicCmd> {
    if !is_addressed(text) {
        return None;
    }
    // Drop @lyra mention tokens so the intent grammar sees the
    // same shape the vocative pipeline produces.
    let cleaned = drop_lyra_mention_tokens(text);
    let normalized = crate::web::trigger_normalize(&cleaned);
    let s = crate::web::strip_politeness(&normalized);
    parse_volume_intent(s).map(MusicCmd::Vol)
}

/// The volume intent grammar on normalized (lowercase,
/// vocative- and politeness-stripped) text. Whole-message
/// shapes only — a sentence merely CONTAINING "up" or "down"
/// matches nothing here.
fn parse_volume_intent(s: &str) -> Option<VolAction> {
    // A trailing "please" is politeness the leading-strip misses.
    let s = s.strip_suffix(" please").unwrap_or(s);
    // Query forms: report the level, change nothing.
    if matches!(
        s,
        "volume"
            | "vol"
            | "volume level"
            | "current volume"
            | "how loud are you"
            | "how loud is it"
            | "what's the volume"
            | "what is the volume"
    ) {
        return Some(VolAction::Query);
    }
    if let Some(n) = parse_absolute_volume(s) {
        return Some(VolAction::Set(n));
    }
    parse_relative_volume(s).map(VolAction::Step)
}

/// Absolute forms: "volume 50", "vol 50%", "set volume to 50",
/// "set the volume to 50", "put it at 60" — a number is only a
/// volume when a volume anchor (or the exact put-it-at shape)
/// carries it; a bare number is never enough.
fn parse_absolute_volume(s: &str) -> Option<u32> {
    let toks: Vec<&str> = s.split_whitespace().collect();
    let at = |i: usize| toks.get(i).copied();
    let num = |t: &str| t.strip_suffix('%').unwrap_or(t).parse::<u32>().ok();
    // "put it at <n>" — the one anchor-free shape the operator named.
    if toks.len() == 4 && at(0) == Some("put") && at(1) == Some("it") && at(2) == Some("at") {
        return num(at(3)?);
    }
    let mut i = 0;
    if at(i) == Some("set") || at(i) == Some("make") {
        i += 1;
    }
    if at(i) == Some("the") {
        i += 1;
    }
    if at(i) != Some("volume") && at(i) != Some("vol") {
        return None;
    }
    i += 1;
    if at(i) == Some("to") || at(i) == Some("at") {
        i += 1;
    }
    let n = num(at(i)?)?;
    if i + 1 == toks.len() {
        Some(n)
    } else {
        None
    }
}

/// Relative forms: a closed set of whole-message phrases.
/// Default step 20 points; "a little" / "a bit" makes it 10.
/// Whole-message anchoring is the false-trigger guard:
/// "turn down for what" matches nothing because the phrase
/// must be ALL there is.
fn parse_relative_volume(s: &str) -> Option<i32> {
    let (body, step) = if let Some(b) = s.strip_suffix(" a little bit") {
        (b, 10)
    } else if let Some(b) = s.strip_suffix(" a little") {
        (b, 10)
    } else if let Some(b) = s.strip_suffix(" a bit") {
        (b, 10)
    } else {
        (s, 20)
    };
    const DOWN: &[&str] = &[
        "turn it down",
        "turn down",
        "turn the volume down",
        "lower it",
        "lower the volume",
        "quieter",
        "make it quieter",
        "volume down",
    ];
    const UP: &[&str] = &[
        "turn it up",
        "turn up",
        "turn the volume up",
        "raise it",
        "raise the volume",
        "louder",
        "make it louder",
        "volume up",
    ];
    if DOWN.contains(&body) {
        Some(-step)
    } else if UP.contains(&body) {
        Some(step)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Addressed conversational layer (2026-11-24, the 17:37 bug)
// ---------------------------------------------------------------------------
//
// the operator typed "@Lyra play country music" in the room and got
// silence: the delivered text carries the mention as a leading
// `nostr:<npub>` token, which no matcher stripped — the message
// never reached the play prefixes, and even `is_addressed`
// didn't know the form. This layer sits over the existing
// command handlers: when a message ADDRESSES Lyra (leading
// self-mention, her vocative, or a standalone `@lyra` token —
// the volume grammar's addressing, plus the wire mention), the
// address is stripped and the remainder is mapped onto the
// very same MusicCmds the `!` forms produce, with identical
// handling and replies. Unaddressed room chatter fires nothing
// here, ever — the pre-existing unaddressed forms in
// [`detect_play_command`] are untouched.

/// Strip a leading self-mention token: the wire form an
/// @-mention arrives in is `nostr:<npub>` standing first (the
/// bare npub is accepted too). It must be HER npub exactly —
/// a mention of anyone else is not an address to Lyra.
fn strip_leading_self_mention<'a>(t: &'a str, bot_npub: &str) -> Option<&'a str> {
    if bot_npub.is_empty() {
        return None;
    }
    for token in [format!("nostr:{bot_npub}"), bot_npub.to_string()] {
        let Some(rest) = t.strip_prefix(&token) else { continue };
        // Boundary after the token: end of message, whitespace,
        // or one separator punctuation mark (",", ":") — the
        // exact-npub match is what carries the safety.
        let rest = match rest.chars().next() {
            None => rest,
            Some(c) if c.is_whitespace() => rest.trim_start(),
            Some(',') | Some(':') => rest[1..].trim_start(),
            Some(_) => continue,
        };
        return Some(rest);
    }
    None
}

/// If Lyra is addressed, the message body with the address
/// stripped (case preserved); None when she isn't addressed.
fn addressed_body(text: &str, bot_npub: &str) -> Option<String> {
    let t = text.trim();
    if let Some(rest) = strip_leading_self_mention(t, bot_npub) {
        return Some(rest.trim().to_string());
    }
    let stripped = web::strip_vocative(t);
    if stripped != t {
        return Some(stripped.trim().to_string());
    }
    if has_lyra_mention(t) {
        return Some(drop_lyra_mention_tokens(t));
    }
    None
}

/// Is this play target actually a volume instruction wearing a
/// "play" costume? "play it louder" was a volume-grammar
/// negative case long before this layer existed: the volume
/// grammar fires nothing on it, and the play matcher must not
/// claim it either and go searching for a song called "it
/// louder". Whole-target anchored, like everything else here.
fn is_volume_shaped(target: &str) -> bool {
    let t = target.trim().to_lowercase();
    let t = t.trim_end_matches(['.', '!', '?', ',']).trim();
    let t = t.strip_suffix(" please").unwrap_or(t);
    if parse_volume_intent(t).is_some() {
        return true;
    }
    let core = [" a little bit", " a little", " a bit"]
        .iter()
        .find_map(|sfx| t.strip_suffix(sfx))
        .unwrap_or(t);
    matches!(
        core,
        "it up" | "it down" | "it louder" | "it quieter" | "up" | "down" | "the volume up" | "the volume down"
    )
}

/// The addressed conversational layer over the music commands.
/// Runs only when [`detect_play_command`] found nothing, so
/// every pre-existing form (bang, vocative, unaddressed
/// natural) keeps its exact behavior; this adds the
/// mention-addressed forms and the addressed bare imperatives
/// ("stop", "next song", "currently playing") that previously
/// existed only as `!` commands. The volume grammar is checked
/// first and keeps priority, with its negative cases intact.
pub fn detect_addressed_command(text: &str, bot_npub: &str) -> Option<MusicCmd> {
    let body = addressed_body(text, bot_npub)?;
    // Volume first (same pipeline as detect_volume_command:
    // normalize, strip politeness, whole-message grammar).
    let normalized = crate::web::trigger_normalize(&body);
    let polite = crate::web::strip_politeness(&normalized);
    if let Some(action) = parse_volume_intent(polite) {
        return Some(MusicCmd::Vol(action));
    }
    // Anchored imperatives and views — the whole (stripped)
    // message must BE the command, never merely contain it.
    match polite {
        "stop" => return Some(MusicCmd::Stop),
        "skip" | "next" | "next song" => return Some(MusicCmd::Skip),
        "queue" | "show the queue" | "currently playing" | "current song" | "what's playing"
        | "what is playing" | "now playing" => return Some(MusicCmd::Queue),
        _ => {}
    }
    // Play: the same natural-phrase parse the vocative path
    // uses, behind the volume-collision guard.
    let body = body.trim_end_matches(|c| matches!(c, '.' | '!' | '?' | ','));
    let s = web::strip_politeness_ci(body);
    match parse_play_phrase(s) {
        Some(MusicCmd::Play(req)) if is_volume_shaped(&req.target) => None,
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Queue state (pure core, unit-tested)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    pub title: String,
    pub duration_secs: u64,
    /// The page to download at play time (webpage_url from yt-dlp).
    pub url: String,
    pub requested_by: String,
}

#[derive(Debug, Default)]
pub struct PlayerState {
    pub current: Option<Track>,
    pub queue: VecDeque<Track>,
}

impl PlayerState {
    /// Enqueue a track; returns its 1-based place in line
    /// (0 = it plays next because nothing is ahead of it but air).
    pub fn enqueue(&mut self, track: Track) -> usize {
        self.queue.push_back(track);
        self.queue.len()
    }

    /// Move the head of the queue into `current` and return it.
    pub fn advance(&mut self) -> Option<Track> {
        self.current = self.queue.pop_front();
        self.current.clone()
    }

    pub fn clear(&mut self) {
        self.current = None;
        self.queue.clear();
    }

    /// Remove queued tracks whose title contains `query`
    /// (case-insensitive, partial). The playing track is never a
    /// candidate. Zero matches → NotFound; one → removed and
    /// returned; several → Ambiguous, nothing removed.
    pub fn remove_matching(&mut self, query: &str) -> RemoveOutcome {
        let q = query.to_lowercase();
        let hits: Vec<usize> = self
            .queue
            .iter()
            .enumerate()
            .filter(|(_, t)| t.title.to_lowercase().contains(&q))
            .map(|(i, _)| i)
            .collect();
        match hits.len() {
            0 => RemoveOutcome::NotFound,
            1 => RemoveOutcome::Removed(self.queue.remove(hits[0]).expect("hit index")),
            _ => RemoveOutcome::Ambiguous(hits.iter().map(|&i| self.queue[i].clone()).collect()),
        }
    }

    /// Remove one queued track by its page URL — the stable
    /// identity a parked disambiguation carries. Returns the
    /// track, or None when it already played or left the queue.
    pub fn remove_by_url(&mut self, url: &str) -> Option<Track> {
        let pos = self.queue.iter().position(|t| t.url == url)?;
        self.queue.remove(pos)
    }
}

/// What a removal by (partial) title found in the QUEUE — the
/// currently playing track is never a candidate (see [`control`]).
#[derive(Debug, Clone, PartialEq)]
pub enum RemoveOutcome {
    /// Nothing queued matches.
    NotFound,
    /// Exactly one queued track matched; it has been removed.
    Removed(Track),
    /// Several queued tracks matched; none removed — the caller
    /// asks which one instead of guessing.
    Ambiguous(Vec<Track>),
}

/// One call's music player: queue + the generation counter that
/// makes skip/stop work (the playback loop snapshots the generation
/// when a track starts; any bump invalidates the playing track).
pub struct MusicPlayer {
    pub state: Mutex<PlayerState>,
    generation: AtomicU64,
    /// A playback loop task is running for this player.
    pub active: AtomicBool,
}

impl MusicPlayer {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(PlayerState::default()),
            generation: AtomicU64::new(0),
            active: AtomicBool::new(false),
        }
    }

    pub fn is_playing(&self) -> bool {
        self.active.load(Ordering::Relaxed) && self.state.lock().unwrap().current.is_some()
    }

    fn bump(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }
}

impl Default for MusicPlayer {
    fn default() -> Self {
        Self::new()
    }
}

/// Get (or create) the music player for a voice channel.
pub fn player_for(ctx: &Ctx, voice_channel_id: &str) -> Arc<MusicPlayer> {
    ctx.voice
        .music
        .lock()
        .unwrap()
        .entry(voice_channel_id.to_string())
        .or_insert_with(|| Arc::new(MusicPlayer::new()))
        .clone()
}

/// Is music playing in this call right now? THE shared state the
/// speech gate reads (voice::speech_allowed) — both transports
/// inherit the operator's no-talk-over-music rule from here.
pub fn music_playing(ctx: &Ctx, voice_channel_id: &str) -> bool {
    ctx.voice
        .music
        .lock()
        .unwrap()
        .get(voice_channel_id)
        .map(|p| p.is_playing())
        .unwrap_or(false)
}

/// Stop a call's player outright (session teardown): queue cleared,
/// generation bumped; the caller hushes the call itself.
pub fn stop_player(ctx: &Ctx, voice_channel_id: &str) {
    if let Some(player) = ctx.voice.music.lock().unwrap().get(voice_channel_id).cloned() {
        player.state.lock().unwrap().clear();
        player.bump();
    }
}

// ---------------------------------------------------------------------------
// yt-dlp resolution
// ---------------------------------------------------------------------------

/// Is yt-dlp runnable on this machine?
pub async fn ytdlp_available() -> bool {
    tokio::process::Command::new("yt-dlp")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .await
        .map(|s| s.success())
        .unwrap_or(false)
}

#[derive(Debug, Clone)]
struct TrackMeta {
    title: String,
    duration_secs: u64,
    url: String,
}

fn meta_from_json(v: &serde_json::Value) -> Option<TrackMeta> {
    let title = v.get("title")?.as_str()?.trim().to_string();
    if title.is_empty() {
        return None;
    }
    let duration_secs = v.get("duration").and_then(|d| d.as_f64()).unwrap_or(0.0) as u64;
    let url = v
        .get("webpage_url")
        .and_then(|u| u.as_str())
        .or_else(|| v.get("url").and_then(|u| u.as_str()))
        .or_else(|| v.get("id").and_then(|i| i.as_str()))
        .map(|u| {
            if u.starts_with("http") {
                u.to_string()
            } else {
                format!("https://www.youtube.com/watch?v={u}")
            }
        })?;
    Some(TrackMeta { title, duration_secs, url })
}

/// Run yt-dlp for metadata JSON and parse every line/object.
async fn ytdlp_meta(args: &[&str]) -> Result<Vec<TrackMeta>> {
    let out = tokio::process::Command::new("yt-dlp")
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()
        .await
        .map_err(|e| anyhow!("couldn't run yt-dlp: {e}"))?;
    if !out.status.success() {
        return Err(anyhow!(
            "yt-dlp: {}",
            String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("failed").trim()
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut metas = Vec::new();
    // -j emits one JSON object per line for searches/playlists, or a
    // single pretty-printed object for one video: try whole-text
    // first, then per-line.
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
        if let Some(m) = meta_from_json(&v) {
            metas.push(m);
        }
    } else {
        for line in text.lines() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                if let Some(m) = meta_from_json(&v) {
                    metas.push(m);
                }
            }
        }
    }
    if metas.is_empty() {
        return Err(anyhow!("yt-dlp found nothing"));
    }
    Ok(metas)
}

/// Resolve a single-track request (URL or specific song) to metadata.
async fn resolve_single(req: &PlayRequest) -> Result<TrackMeta> {
    let target = url_token(&req.target).unwrap_or_else(|| format!("ytsearch1:{}", req.target));
    let metas = ytdlp_meta(&["-j", "--no-playlist", &target]).await?;
    metas.into_iter().next().ok_or_else(|| anyhow!("yt-dlp found nothing"))
}

/// Resolve a continuous (genre/mood) request to a batch of tracks.
async fn resolve_batch(req: &PlayRequest) -> Result<Vec<TrackMeta>> {
    let search = format!("ytsearch{}:{}", CONTINUOUS_BATCH, req.target);
    let metas = ytdlp_meta(&["-j", "--flat-playlist", &search]).await?;
    Ok(metas
        .into_iter()
        .filter(|m| m.duration_secs > 0 && m.duration_secs <= MAX_TRACK_SECS)
        .collect())
}

/// Keep a playlist's entries playable and in order: drop entries
/// with no known duration (deleted/private/upcoming videos carry
/// none) and anything over the per-track cap, then cap the list.
/// Returns the kept entries and whether the list was trimmed.
fn playlist_entries(metas: Vec<TrackMeta>) -> (Vec<TrackMeta>, bool) {
    let kept: Vec<TrackMeta> = metas
        .into_iter()
        .filter(|m| m.duration_secs > 0 && m.duration_secs <= MAX_TRACK_SECS)
        .collect();
    let trimmed = kept.len() > PLAYLIST_MAX_TRACKS;
    let kept = kept.into_iter().take(PLAYLIST_MAX_TRACKS).collect();
    (kept, trimmed)
}

/// Resolve a playlist URL to its entries, in order. `--flat-playlist`
/// fetches only the playlist's entry metadata (title, duration,
/// id) — each entry is enqueued as a Track and downloaded at play
/// time, exactly like a genre batch. A `watch?v=…&list=…` link
/// resolves to the whole list, not the one video.
async fn resolve_playlist(req: &PlayRequest) -> Result<(Vec<TrackMeta>, bool)> {
    let url = url_token(&req.target).ok_or_else(|| anyhow!("no playlist URL in request"))?;
    let metas = ytdlp_meta(&["-j", "--flat-playlist", &url]).await?;
    Ok(playlist_entries(metas))
}

/// Deletes a track's temp download dir when dropped — so the
/// downloaded file is removed on EVERY exit path out of
/// [`download_pcm`]: success (the audio lives on as in-memory PCM;
/// play/skip/stop only ever touch memory after decode), download or
/// decode failure, a panic unwinding the future, or the future being
/// cancelled. A hard process kill can't run a Drop — the leftovers
/// from that are collected by [`sweep_stale_download_dirs`] at the
/// next startup. (2026-11-24: "make sure the videos are
/// deleted after being used.")
struct TempDirGuard(std::path::PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Remove `lyra-music-*` temp dirs left in the system temp dir by a
/// previous run that died mid-download (kill, crash, power loss).
/// Dirs belonging to THIS process are never touched. Returns how
/// many were removed. Called once at startup, before any download
/// of this run can exist.
pub fn sweep_stale_download_dirs() -> usize {
    let mine = format!("lyra-music-{}-", std::process::id());
    let mut removed = 0;
    let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) else {
        return 0;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.starts_with("lyra-music-") && !name.starts_with(&mine)
            && entry.file_type().map(|t| t.is_dir()).unwrap_or(false)
            && std::fs::remove_dir_all(entry.path()).is_ok()
        {
            removed += 1;
        }
    }
    removed
}

/// Download one track's audio and decode it to 48 kHz mono PCM.
async fn download_pcm(track: &Track) -> Result<Vec<i16>> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "lyra-music-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    tokio::fs::create_dir_all(&dir).await?;
    // From here the guard owns cleanup of the downloaded file on
    // every exit path (see TempDirGuard).
    let _guard = TempDirGuard(dir.clone());
    let template = dir.join("track.%(ext)s");
    let result = async {
        let out = tokio::process::Command::new("yt-dlp")
            .args(["-f", "ba/b", "--no-playlist", "-o"])
            .arg(&template)
            .arg(&track.url)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .output()
            .await
            .map_err(|e| anyhow!("couldn't run yt-dlp: {e}"))?;
        if !out.status.success() {
            return Err(anyhow!(
                "yt-dlp download: {}",
                String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("failed").trim()
            ));
        }
        let mut entries = tokio::fs::read_dir(&dir).await?;
        let mut file = None;
        while let Some(e) = entries.next_entry().await? {
            file = Some(e.path());
            break;
        }
        let file = file.ok_or_else(|| anyhow!("yt-dlp produced no file"))?;
        vector_sdk::voice::decode_with_ffmpeg(&file)
            .await
            .map_err(|e| anyhow!("decode: {e}"))
    }
    .await;
    // `_guard` drops here: the temp dir (and the downloaded video
    // file in it) is deleted whether the download/decode above
    // succeeded, failed, or errored.
    result
}

/// "3:45" for a duration in seconds.
pub fn fmt_duration(secs: u64) -> String {
    format!("{}:{:02}", secs / 60, secs % 60)
}

// ---------------------------------------------------------------------------
// Command handling + the playback loop
// ---------------------------------------------------------------------------

/// Volume commands: one short reply line (no-spam rule) showing
/// the resulting level — and the before level when it changed,
/// so a clamped request shows the capped value it landed on.
fn handle_volume(action: VolAction) -> String {
    match action {
        VolAction::Query => format!("Volume: {}%", current_level_pct()),
        VolAction::Set(p) => {
            let (before, applied) = apply_volume_set(p);
            volume_reply(before, applied)
        }
        VolAction::Step(s) => {
            let (before, applied) = apply_volume_step(s);
            volume_reply(before, applied)
        }
    }
}

/// Handle a music command from a text message intercept. The ack is
/// the return value; the caller posts it (and stores the turns).
pub async fn handle_music_command(
    bot: &VectorBot,
    ctx: &Arc<Ctx>,
    cmd: MusicCmd,
    chat_id: &str,
    is_group: bool,
    author: Option<&str>,
) -> String {
    if !voice::enabled() {
        return "Voice is switched off right now (LYRA_VOICE=off) — and the music rides on it.".to_string();
    }
    match cmd {
        MusicCmd::Vol(action) => handle_volume(action),
        MusicCmd::Play(req) => handle_play(bot, ctx, req, chat_id, is_group, author).await,
        MusicCmd::Stop | MusicCmd::Skip | MusicCmd::Queue | MusicCmd::Remove(_) => {
            let Some(shared) = ctx.voice.session_for_text_chat(chat_id) else {
                return "Nothing's playing — I'm not in a call here.".to_string();
            };
            control(bot, ctx, &shared, cmd).await
        }
    }
}

/// Stop/skip/queue against a live session — shared by the text
/// intercept and the voice pipeline's spoken controls.
pub async fn control(bot: &VectorBot, ctx: &Arc<Ctx>, shared: &CallShared, cmd: MusicCmd) -> String {
    let _ = bot;
    let player = player_for(ctx, &shared.voice_channel_id);
    match cmd {
        // Volume is session-independent; handle_music_command
        // normally answers it before dispatch, but control is a
        // shared entry point — answer it here too.
        MusicCmd::Vol(action) => handle_volume(action),
        MusicCmd::Stop => {
            let was = player.is_playing() || !player.state.lock().unwrap().queue.is_empty();
            player.state.lock().unwrap().clear();
            player.bump();
            if let Some(call) = &shared.call {
                call.hush();
            }
            crate::livekit::flush(&shared.voice_channel_id, true);
            if was {
                "⏹️ Stopped — queue's clear.".to_string()
            } else {
                "Nothing's playing.".to_string()
            }
        }
        MusicCmd::Skip => {
            let has = player.is_playing();
            if has {
                player.bump();
                if let Some(call) = &shared.call {
                    call.hush();
                }
                crate::livekit::flush(&shared.voice_channel_id, true);
                "⏭️ Skipped.".to_string()
            } else {
                "Nothing to skip.".to_string()
            }
        }
        MusicCmd::Queue => {
            let state = player.state.lock().unwrap();
            match &state.current {
                None => "Queue's empty — tell me what to play.".to_string(),
                Some(cur) => {
                    let mut out = format!(
                        "🎵 Now playing: **{}** ({})",
                        cur.title,
                        fmt_duration(cur.duration_secs)
                    );
                    if state.queue.is_empty() {
                        out.push_str("\nNothing queued behind it.");
                    } else {
                        out.push_str("\nUp next:");
                        for (i, t) in state.queue.iter().enumerate() {
                            out.push_str(&format!("\n{}. **{}** ({})", i + 1, t.title, fmt_duration(t.duration_secs)));
                        }
                    }
                    out
                }
            }
        }
        MusicCmd::Remove(query) => {
            if query.trim().is_empty() {
                return "Remove what from the queue? Give me part of the title — \"remove bohemian rhapsody from the queue\".".to_string();
            }
            // Decide under the lock, then act: the playing track is
            // never a removal candidate — if the query only matches
            // what's on now, say so (!skip is the way to change
            // it); anything queued is matched by partial title.
            let q = query.to_lowercase();
            let (outcome, queued) = {
                let mut state = player.state.lock().unwrap();
                let playing_only = state
                    .current
                    .as_ref()
                    .map(|c| c.title.to_lowercase().contains(&q))
                    .unwrap_or(false)
                    && !state.queue.iter().any(|t| t.title.to_lowercase().contains(&q));
                if playing_only {
                    let title = state.current.as_ref().unwrap().title.clone();
                    return format!("**{title}** is what's playing right now — I only remove queued songs. !skip moves on to the next one.");
                }
                let outcome = state.remove_matching(&query);
                let queued: Vec<(String, u64)> =
                    state.queue.iter().map(|t| (t.title.clone(), t.duration_secs)).collect();
                (outcome, queued)
            };
            match outcome {
                RemoveOutcome::NotFound => {
                    if queued.is_empty() {
                        "Nothing in the queue matches that — and there's nothing queued behind what's playing.".to_string()
                    } else {
                        let mut out = format!("I don't see anything like \"{query}\" in the queue. What's queued:");
                        for (i, (title, secs)) in queued.iter().enumerate() {
                            out.push_str(&format!("\n{}. **{title}** ({})", i + 1, fmt_duration(*secs)));
                        }
                        out
                    }
                }
                RemoveOutcome::Removed(track) => {
                    format!("🗑️ Removed **{}** from the queue.", track.title)
                }
                RemoveOutcome::Ambiguous(tracks) => {
                    // Park the candidates (title + url) under this
                    // chat so the next message — a number, or more
                    // of the title — resolves it (see
                    // resolve_pending_remove). The question is asked
                    // once; a reply that isn't an answer lets it
                    // lapse.
                    let parked: Vec<(String, String)> =
                        tracks.iter().map(|t| (t.title.clone(), t.url.clone())).collect();
                    {
                        let mut pending = ctx.pending_remove.lock().unwrap();
                        pending.insert(shared.text_chat_id.clone(), parked);
                    }
                    persist_pending_remove(ctx);
                    let mut out = format!("That matches {} queued songs — which one?", tracks.len());
                    for (i, t) in tracks.iter().enumerate() {
                        out.push_str(&format!("\n{}. **{}** ({})", i + 1, t.title, fmt_duration(t.duration_secs)));
                    }
                    out.push_str("\nReply with the number, or more of the title.");
                    out
                }
            }
        }
        MusicCmd::Play(_) => unreachable!("play is handled by handle_play"),
    }
}

/// Snapshot + persist the parked remove map (mirror of the
/// finder's persist_pending in main.rs).
fn persist_pending_remove(ctx: &Ctx) {
    let snap = ctx.pending_remove.lock().unwrap().clone();
    crate::state::save_pending_remove(&ctx.cfg.data_dir, &snap);
}

/// Answer a parked remove question (see the Ambiguous branch of
/// [`control`]): the user's next message in that chat — a number,
/// or more of the title. Returns the reply when this message was
/// an answer to a parked question, None when nothing is parked.
/// When `clear_on_miss` is set (typed chat), a message that isn't
/// an answer lets the question lapse and falls through to normal
/// handling; spoken answers never lapse it — transcription is too
/// noisy to read a miss as a no.
pub fn resolve_pending_remove(ctx: &Arc<Ctx>, chat_id: &str, text: &str, clear_on_miss: bool) -> Option<String> {
    let candidates = ctx.pending_remove.lock().unwrap().get(chat_id).cloned()?;
    let t = text.trim().trim_end_matches(['.', '!', '?', ',']).trim();
    // A bare number is a position answer, never a title search —
    // "0" must not match a title that happens to contain a zero.
    if let Ok(n) = t.parse::<usize>() {
        return match candidates.get(n.wrapping_sub(1)) {
            Some((title, url)) => Some(remove_parked(ctx, chat_id, title, url)),
            None => Some(format!("There's no #{n} — the list runs 1 to {}.", candidates.len())),
        };
    }
    if t.is_empty() {
        if clear_on_miss {
            ctx.pending_remove.lock().unwrap().remove(chat_id);
            persist_pending_remove(ctx);
        }
        return None;
    }
    let q = t.to_lowercase();
    let hits: Vec<(String, String)> = candidates
        .iter()
        .filter(|(title, _)| title.to_lowercase().contains(&q))
        .cloned()
        .collect();
    match hits.len() {
        1 => Some(remove_parked(ctx, chat_id, &hits[0].0, &hits[0].1)),
        0 => {
            if clear_on_miss {
                ctx.pending_remove.lock().unwrap().remove(chat_id);
                persist_pending_remove(ctx);
            }
            None
        }
        _ => {
            // Still ambiguous: narrow the parked list to the hits
            // and ask again.
            {
                let mut pending = ctx.pending_remove.lock().unwrap();
                pending.insert(chat_id.to_string(), hits.clone());
            }
            persist_pending_remove(ctx);
            let mut out = format!("Still {} matches — which one?", hits.len());
            for (i, (title, _)) in hits.iter().enumerate() {
                out.push_str(&format!("\n{}. **{title}**", i + 1));
            }
            out.push_str("\nReply with the number, or more of the title.");
            Some(out)
        }
    }
}

/// Consume a parked remove question and remove the chosen track
/// by URL. The track may already have played by now — that's a
/// plain answer, not an error.
fn remove_parked(ctx: &Arc<Ctx>, chat_id: &str, title: &str, url: &str) -> String {
    ctx.pending_remove.lock().unwrap().remove(chat_id);
    persist_pending_remove(ctx);
    let Some(shared) = ctx.voice.session_for_text_chat(chat_id) else {
        return "That call's over — the queue's gone with it.".to_string();
    };
    let player = player_for(ctx, &shared.voice_channel_id);
    // Bind the result first: the state lock must drop before the
    // player Arc does (the guard borrows from it).
    let removed = player.state.lock().unwrap().remove_by_url(url);
    match removed {
        Some(track) => format!("🗑️ Removed **{}** from the queue.", track.title),
        None => format!("**{title}** already played — nothing to remove."),
    }
}

async fn handle_play(
    bot: &VectorBot,
    ctx: &Arc<Ctx>,
    req: PlayRequest,
    chat_id: &str,
    is_group: bool,
    author: Option<&str>,
) -> String {
    if req.target.is_empty() {
        return "Play what? Give me a YouTube link or a song — \"play bohemian rhapsody\", \"play some country music\".".to_string();
    }
    if !is_group {
        return "Music lives in voice calls — hit me in a server channel and I'll play it there.".to_string();
    }
    // Call gating: join first when needed, but never download for an
    // empty room.
    let shared = match ctx.voice.session_for_text_chat(chat_id) {
        Some(s) => s,
        None => {
            let Some(vc) = voice::find_voice_channel(bot, chat_id).await else {
                return "There's no voice channel in this server I can find — nowhere to play it.".to_string();
            };
            let occupied = bot
                .channel(&vc)
                .voice_members()
                .iter()
                .any(|m| m.npub != ctx.bot_npub);
            if !occupied {
                return "Nobody's in a call — hop in voice first and I'll join you with the music.".to_string();
            }
            match voice::ensure_joined(bot, ctx, chat_id).await {
                Ok(s) => s,
                Err(e) => return e,
            }
        }
    };
    play_into_session(bot, ctx, shared, req, author).await
}

/// A play request from INSIDE the call (spoken): the reference bot is already
/// joined, so this path never touches the join logic. Keeping it
/// join-free also keeps the voice serve loop's call graph acyclic
/// (serve → utterance → music must not reach ensure_joined, whose
/// spawn of serve would close the loop).
pub async fn handle_play_in_call(
    bot: &VectorBot,
    ctx: &Arc<Ctx>,
    shared: &Arc<CallShared>,
    req: PlayRequest,
    author: Option<&str>,
) -> String {
    if req.target.is_empty() {
        return "Play what? Give me a YouTube link or a song — \"play bohemian rhapsody\", \"play some country music\".".to_string();
    }
    play_into_session(bot, ctx, shared.clone(), req, author).await
}

/// Resolve, queue and kick playback into an existing session —
/// the shared core of text and spoken play requests.
async fn play_into_session(
    bot: &VectorBot,
    ctx: &Arc<Ctx>,
    shared: Arc<CallShared>,
    req: PlayRequest,
    author: Option<&str>,
) -> String {
    let _ = bot;
    if !ytdlp_available().await {
        return "yt-dlp isn't installed on my machine yet, so I can't grab YouTube audio — the operator needs to install it first.".to_string();
    }

    // Conflict rule (2026-11-24): if the reference bot is in this call and
    // already playing, Lyra does not double-play over him.
    if !ctx.peer_npub.is_empty() {
        let peer_here_playing = bot.channel(&shared.voice_channel_id).voice_members().iter().any(|m| m.npub == ctx.peer_npub);
        if peer_here_playing {
            // the reference bot counts as "playing" for this rule when he is in the
            // channel at all during Lyra's request is too weak; use his
            // presence + Lyra having no session of her own yet is handled
            // by callers. Here: presence alone blocks only if a the reference bot
            // session is live — approximated by presence, per spec's
            // simple rule, and logged.
            log::info!("🎵 peer bot present in {}; blocking Lyra play (conflict rule)", shared.voice_channel_id);
            return "Another music bot is in this call — I won't play over it. Stop its music first, or ask it.".to_string();
        }
    }
    let requested_by = author.unwrap_or("").to_string();
    let player = player_for(ctx, &shared.voice_channel_id);

    // A playlist URL queues the whole list, in order. If the
    // playlist resolves to nothing usable (empty, or every entry
    // unplayable), fall through to the single-track path below —
    // a `watch?v=…&list=…` link then plays the one video.
    if req.playlist {
        match resolve_playlist(&req).await {
            Ok((metas, trimmed)) if !metas.is_empty() => {
                let first = metas[0].title.clone();
                let total = metas.len();
                let was_playing = player.is_playing();
                {
                    let mut state = player.state.lock().unwrap();
                    for m in metas {
                        state.enqueue(Track {
                            title: m.title,
                            duration_secs: m.duration_secs,
                            url: m.url,
                            requested_by: requested_by.clone(),
                        });
                    }
                }
                ensure_player_loop(bot, ctx, &shared, &player);
                let trim_note = if trimmed {
                    format!(" — trimmed to {PLAYLIST_MAX_TRACKS} tracks, that's my playlist cap")
                } else {
                    String::new()
                };
                if was_playing {
                    return format!("🎵 Queued up {total} tracks from the playlist behind the current song — first in line: **{first}**{trim_note}");
                }
                return format!("🎵 Playlist queued — {total} tracks, starting with **{first}**{trim_note}");
            }
            Ok(_) => warn!("🎵 playlist resolved to nothing playable for {:?}; falling back to single track", req.target),
            Err(e) => warn!("🎵 playlist resolve failed for {:?}: {e}; falling back to single track", req.target),
        }
    }

    if req.continuous {
        match resolve_batch(&req).await {
            Ok(metas) if !metas.is_empty() => {
                let first = metas[0].title.clone();
                let total = metas.len();
                let was_playing = player.is_playing();
                {
                    let mut state = player.state.lock().unwrap();
                    for m in metas {
                        state.enqueue(Track {
                            title: m.title,
                            duration_secs: m.duration_secs,
                            url: m.url,
                            requested_by: requested_by.clone(),
                        });
                    }
                }
                ensure_player_loop(bot, ctx, &shared, &player);
                if was_playing {
                    format!("🎵 Queued up {total} tracks of {} behind the current song — first in line: **{first}**", req.target)
                } else {
                    format!("🎵 Rolling with {} — {total} tracks queued, starting with **{first}**", req.target)
                }
            }
            Ok(_) => format!("Couldn't find any playable tracks for \"{}\" — everything was too long or unavailable.", req.target),
            Err(e) => {
                warn!("🎵 batch resolve failed for {:?}: {e}", req.target);
                format!("Couldn't pull up \"{}\" on YouTube: {e}", req.target)
            }
        }
    } else {
        match resolve_single(&req).await {
            Ok(meta) => {
                if meta.duration_secs > MAX_TRACK_SECS {
                    return format!(
                        "**{}** runs {} — I cap tracks at {} so one video can't eat the whole call (and my RAM).",
                        meta.title,
                        fmt_duration(meta.duration_secs),
                        fmt_duration(MAX_TRACK_SECS)
                    );
                }
                let track = Track {
                    title: meta.title,
                    duration_secs: meta.duration_secs,
                    url: meta.url,
                    requested_by,
                };
                let was_playing = player.is_playing();
                let place = {
                    let mut state = player.state.lock().unwrap();
                    state.enqueue(track.clone())
                };
                ensure_player_loop(bot, ctx, &shared, &player);
                if was_playing {
                    format!("🎵 Queued #{}: **{}** ({})", place, track.title, fmt_duration(track.duration_secs))
                } else {
                    format!("🎵 Coming up: **{}** ({})", track.title, fmt_duration(track.duration_secs))
                }
            }
            Err(e) => {
                warn!("🎵 resolve failed for {:?}: {e}", req.target);
                format!("Couldn't find that on YouTube: {e}")
            }
        }
    }
}

/// Start the playback loop if it isn't already running.
fn ensure_player_loop(bot: &VectorBot, ctx: &Arc<Ctx>, shared: &Arc<CallShared>, player: &Arc<MusicPlayer>) {
    if player.active.swap(true, Ordering::Relaxed) {
        return;
    }
    // A fresh playback loop = a music SESSION start (idle →
    // playing; the loop only (re)starts after the queue last
    // drained). Summon Janus into the call exactly once per
    // session  — spawned so the summon's
    // lookups never delay the first track.
    tokio::spawn(maybe_summon_janus(bot.clone(), shared.clone()));
    tokio::spawn(run_player(bot.clone(), ctx.clone(), shared.clone(), player.clone()));
}

/// Music session start → summon Janus into the call so the
/// Discord side hears the music (the operator, 2026-11-22: "if
/// the reference bot is playing music, the reference bot triggers janus to join the
/// call"). The summon is an ordinary visible chat message in
/// the call's text channel, phrased for Janus's
/// conversational matcher — Janus listens in every community
/// channel, ignores only his OWN messages, and (open summon
/// mode) takes summons from anyone, the reference bot included. the reference bot's
/// own pipeline ignores the message (his `is_mine` early
/// return), so it can never trip his own handlers.
/// Best-effort throughout: every failure is a log line, never
/// a user-facing error — the music is the point, the bridge
/// is a bonus.
async fn maybe_summon_janus(bot: VectorBot, shared: Arc<CallShared>) {
    let janus_present = bot
        .channel(&shared.voice_channel_id)
        .voice_members()
        .iter()
        .any(|m| m.npub == janus_npub());
    // At this point a session has by construction just
    // started and the reference bot is in voice (this runs only from the
    // loop kick inside a live session), so the decision turns
    // on Janus's presence and the kill switch.
    if !should_summon_janus(true, true, janus_present, janus_enabled()) {
        if janus_present {
            info!("🎵 janus is already in {}; no summon needed", shared.voice_channel_id);
        }
        return;
    }
    // The display name of the channel the reference bot is playing in.
    let mut display = String::new();
    for community in bot.communities().await {
        if let Ok(infos) = community.channel_infos() {
            if let Some(info) = infos.iter().find(|c| c.channel_id == shared.voice_channel_id) {
                display = voice::channel_display_name(&info.name);
                break;
            }
        }
    }
    let text = janus_summon_message(&display);
    match bot.channel(&shared.text_chat_id).send(&text).await {
        Ok(_) => info!("🎵 summoned janus into {} with {text:?}", shared.voice_channel_id),
        Err(e) => warn!("🎵 janus summon post failed: {e}"),
    }
}

/// The playback loop: advance the queue, download, play, repeat.
/// A track ends when its queued audio drains, the generation bumps
/// (skip/stop), the session stops, or the call ends. NO-SPAM rule
/// (2026-11-24): no per-track posts into the text chat —
/// track changes are log-only; status is available via !queue.
async fn run_player(_bot: VectorBot, _ctx: Arc<Ctx>, shared: Arc<CallShared>, player: Arc<MusicPlayer>) {
    loop {
        let Some(track) = player.state.lock().unwrap().advance() else {
            player.active.store(false, Ordering::Relaxed);
            info!("🎵 queue drained in {}", shared.voice_channel_id);
            return;
        };
        info!("🎵 now playing {:?} ({}) in {}", track.title, fmt_duration(track.duration_secs), shared.voice_channel_id);
        let gen = player.generation();
        match download_pcm(&track).await {
            Ok(pcm) => {
                if player.generation() == gen && !shared.stop.load(Ordering::Relaxed) {
                    if let Some(call) = &shared.call {
                        // Native leg: the SDK paces the buffer
                        // internally once handed over, so the live
                        // level is applied at hand-off. (The
                        // LiveKit leg applies the SAME level per
                        // frame in its publisher — one level
                        // variable, one scaling stage per leg,
                        // never two in series.)
                        let mut native = pcm.clone();
                        apply_output_gain(&mut native, current_gain());
                        call.say(&native);
                    }
                    // LiveKit fan-out: music rides the same
                    // simulcast as speech (its own buffer, so a
                    // speech hush never touches it and a stop
                    // flush takes it with everything else).
                    crate::livekit::feed(&shared.voice_channel_id, pcm.clone(), true);
                    // When the track counts as finished depends on
                    // the transport: the native leg's queue
                    // draining — or, for a LiveKit-only call (the
                    // leg paces queued PCM out in real time), the
                    // buffer's own duration elapsing.
                    let track_dur = Duration::from_secs_f64(pcm.len() as f64 / 48_000.0);
                    let started = tokio::time::Instant::now();
                    loop {
                        if player.generation() != gen
                            || shared.stop.load(Ordering::Relaxed)
                            || shared.call.as_ref().map(|c| c.ended()).unwrap_or(false)
                        {
                            if let Some(call) = &shared.call {
                                call.hush();
                            }
                            crate::livekit::flush(&shared.voice_channel_id, true);
                            break;
                        }
                        let drained = match &shared.call {
                            Some(call) => call.queued() == Duration::ZERO,
                            None => started.elapsed() >= track_dur,
                        };
                        if drained {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(250)).await;
                    }
                }
            }
            Err(e) => {
                // Log-only (no-spam rule): a failed track in a batch
                // must not spam the text chat; the queue moves on.
                warn!("🎵 download failed for {:?}: {e}", track.title);
            }
        }
        // Clear `current` if it is still this track (a stop may have
        // cleared it already — same thing).
        let mut state = player.state.lock().unwrap();
        if state.current.as_ref().map(|t| t.url == track.url).unwrap_or(false) {
            state.current = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn play_commands_parse() {
        // the operator's exact form.
        assert_eq!(
            detect_play_command("lyra play this video https://youtu.be/dQw4w9WgXcQ"),
            Some(MusicCmd::Play(PlayRequest {
                target: "https://youtu.be/dQw4w9WgXcQ".into(),
                continuous: false,
                playlist: false,
            }))
        );
        assert_eq!(
            detect_play_command("play some lofi beats"),
            Some(MusicCmd::Play(PlayRequest { target: "lofi beats".into(), continuous: true, playlist: false }))
        );
        // Bang forms.
        assert_eq!(
            detect_play_command("!play bohemian rhapsody"),
            Some(MusicCmd::Play(PlayRequest { target: "bohemian rhapsody".into(), continuous: false, playlist: false }))
        );
        assert_eq!(detect_play_command("!stop"), Some(MusicCmd::Stop));
        assert_eq!(detect_play_command("!skip"), Some(MusicCmd::Skip));
        assert_eq!(detect_play_command("!queue"), Some(MusicCmd::Queue));
        // Negatives: statements about the user never fire.
        assert_eq!(detect_play_command("I play this video game every day"), None);
        assert_eq!(detect_play_command("lyra play this video game"), None);
        assert_eq!(detect_play_command("play this video game every day"), None);
        assert_eq!(detect_play_command("we play songs at work"), None);
        // Politeness + vocative.
        assert_eq!(
            detect_play_command("hey lyra, can you play the song Imagine"),
            Some(MusicCmd::Play(PlayRequest { target: "Imagine".into(), continuous: false, playlist: false }))
        );
    }

    #[test]
    fn classify_singles_and_genres() {
        // Spoken genre requests .
        assert_eq!(
            detect_play_command("hey lyra play some country music"),
            Some(MusicCmd::Play(PlayRequest { target: "country music".into(), continuous: true, playlist: false }))
        );
        assert_eq!(
            detect_play_command("lyra play bohemian rhapsody"),
            Some(MusicCmd::Play(PlayRequest { target: "bohemian rhapsody".into(), continuous: false, playlist: false }))
        );
        assert_eq!(
            detect_play_command("play this video https://www.youtube.com/watch?v=abcDEF123_-"),
            Some(MusicCmd::Play(PlayRequest {
                target: "https://www.youtube.com/watch?v=abcDEF123_-".into(),
                continuous: false,
                playlist: false,
            }))
        );
        assert!(classify("lofi").continuous);
        assert!(classify("something chill").continuous);
        assert_eq!(classify("something chill").target, "chill");
        assert!(classify("country music").continuous);
        assert!(classify("a lofi playlist").continuous);
        assert!(!classify("queen bohemian rhapsody").continuous);
        assert!(!classify("https://youtu.be/x").continuous);
    }

    #[test]
    fn remove_commands_parse() {
        // Bang backstop.
        assert_eq!(detect_play_command("!remove bohemian rhapsody"), Some(MusicCmd::Remove("bohemian rhapsody".into())));
        assert_eq!(detect_play_command("  !REMOVE Imagine  "), Some(MusicCmd::Remove("Imagine".into())));
        assert_eq!(detect_play_command("!remove"), Some(MusicCmd::Remove(String::new())));
        // Conversational forms — the queue anchor is required.
        assert_eq!(
            detect_play_command("remove bohemian rhapsody from the queue"),
            Some(MusicCmd::Remove("bohemian rhapsody".into()))
        );
        assert_eq!(
            detect_play_command("lyra, please remove imagine from the queue"),
            Some(MusicCmd::Remove("imagine".into()))
        );
        assert_eq!(
            detect_play_command("take never gonna give you up off the queue"),
            Some(MusicCmd::Remove("never gonna give you up".into()))
        );
        assert_eq!(
            detect_play_command("delete that song from queue"),
            Some(MusicCmd::Remove("that song".into()))
        );
        assert_eq!(
            detect_play_command("drop bohemian rhapsody from the queue."),
            Some(MusicCmd::Remove("bohemian rhapsody".into()))
        );
        // Queue views, including the "up next" phrasing.
        assert_eq!(detect_play_command("what's playing"), Some(MusicCmd::Queue));
        assert_eq!(detect_play_command("what's up next"), Some(MusicCmd::Queue));
        assert_eq!(detect_play_command("lyra what is up next"), Some(MusicCmd::Queue));
        // Negatives: no queue anchor, no title, or not a command.
        assert_eq!(detect_play_command("remove me from the list"), None);
        assert_eq!(detect_play_command("remove the queue"), None);
        assert_eq!(detect_play_command("remove"), None);
        assert_eq!(detect_play_command("I remove songs from the queue every day"), None);
        assert_eq!(detect_play_command("we should remove that song"), None);
        // ...but the anchor anywhere after the verb still counts.
        assert_eq!(
            detect_play_command("hey lyra remove the third song from the queue"),
            Some(MusicCmd::Remove("the third song".into()))
        );
    }

    #[test]
    fn remove_matching_is_partial_case_insensitive_and_queue_only() {
        let track = |n: &str| Track {
            title: n.into(),
            duration_secs: 100,
            url: format!("https://youtu.be/{n}"),
            requested_by: "npubX".into(),
        };
        let mut state = PlayerState::default();
        state.enqueue(track("Bohemian Rhapsody"));
        state.enqueue(track("Imagine"));
        state.enqueue(track("Bohemian Like You"));
        state.enqueue(track("Bohemian Nights"));
        state.advance(); // "Bohemian Rhapsody" is now playing, not queued.
        // Partial, case-insensitive, queued only.
        assert_eq!(state.remove_matching("IMAGINE"), RemoveOutcome::Removed(track("Imagine")));
        // The playing track never matches, even by exact title.
        assert_eq!(state.remove_matching("bohemian rhapsody"), RemoveOutcome::NotFound);
        // Two queued tracks match → ambiguous, in queue order,
        // and nothing is removed.
        assert_eq!(
            state.remove_matching("bohemian"),
            RemoveOutcome::Ambiguous(vec![track("Bohemian Like You"), track("Bohemian Nights")])
        );
        assert_eq!(state.queue.len(), 2);
        // Removing by URL (the parked disambiguation's identity)
        // takes exactly that track; a played or absent URL is None.
        assert_eq!(
            state.remove_by_url("https://youtu.be/Bohemian Like You"),
            Some(track("Bohemian Like You"))
        );
        assert_eq!(state.queue.len(), 1);
        assert_eq!(state.remove_by_url("https://youtu.be/Imagine"), None);
        assert_eq!(state.remove_by_url("https://youtu.be/Bohemian Rhapsody"), None);
    }

    #[test]
    fn queue_behaves_fifo() {
        let track = |n: &str| Track {
            title: n.into(),
            duration_secs: 100,
            url: format!("https://youtu.be/{n}"),
            requested_by: "npubX".into(),
        };
        let mut state = PlayerState::default();
        assert_eq!(state.enqueue(track("a")), 1);
        assert_eq!(state.enqueue(track("b")), 2);
        assert_eq!(state.advance().unwrap().title, "a");
        assert_eq!(state.current.as_ref().unwrap().title, "a");
        assert_eq!(state.enqueue(track("c")), 2);
        assert_eq!(state.advance().unwrap().title, "b");
        assert_eq!(state.advance().unwrap().title, "c");
        assert!(state.advance().is_none());
        state.enqueue(track("d"));
        state.clear();
        assert!(state.current.is_none() && state.queue.is_empty());
    }

    #[test]
    fn durations_format() {
        assert_eq!(fmt_duration(0), "0:00");
        assert_eq!(fmt_duration(65), "1:05");
        assert_eq!(fmt_duration(1800), "30:00");
    }

    #[test]
    fn playlist_urls_detected() {
        // The forms the operator pastes: playlist page, watch+list, short link.
        assert!(is_playlist_url("https://www.youtube.com/playlist?list=PLabc123"));
        assert!(is_playlist_url(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLabc123"
        ));
        assert!(is_playlist_url("https://www.youtube.com/watch?list=PLabc123&v=dQw4w9WgXcQ"));
        assert!(is_playlist_url("https://youtu.be/dQw4w9WgXcQ?list=PLabc123"));
        assert!(is_playlist_url("https://music.youtube.com/playlist?list=PLabc123"));
        assert!(is_playlist_url("https://m.youtube.com/watch?v=dQw4w9WgXcQ&list=PLabc123"));
        // A radio/mix list is still a list.
        assert!(is_playlist_url(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=RDdQw4w9WgXcQ"
        ));
        // Negatives: plain videos, other hosts, empty list value.
        assert!(!is_playlist_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ"));
        assert!(!is_playlist_url("https://youtu.be/dQw4w9WgXcQ"));
        assert!(!is_playlist_url("https://www.youtube.com/playlist?list="));
        assert!(!is_playlist_url("https://example.com/page?list=PLabc123"));
        assert!(!is_playlist_url("https://www.youtube.com/playlist"));
        assert!(!is_playlist_url("bohemian rhapsody"));
        // A `list=` hiding inside another parameter's value is not a list.
        assert!(!is_playlist_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ&q=list%3DPLabc"));
    }

    #[test]
    fn classify_marks_playlist_urls() {
        let pl = classify("https://www.youtube.com/playlist?list=PLabc123");
        assert!(pl.playlist);
        assert!(!pl.continuous);
        assert_eq!(pl.target, "https://www.youtube.com/playlist?list=PLabc123");
        // A watch link carrying a list queues the whole list, not the one video.
        let wl = classify("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLabc123");
        assert!(wl.playlist);
        assert!(!wl.continuous);
        // Plain video URLs stay single.
        assert!(!classify("https://youtu.be/dQw4w9WgXcQ").playlist);
        // Worded "a lofi playlist" is still a continuous search batch, not a URL list.
        let worded = classify("a lofi playlist");
        assert!(worded.continuous);
        assert!(!worded.playlist);
        // The play command carries the flag through.
        assert_eq!(
            detect_play_command("play https://www.youtube.com/playlist?list=PLabc123"),
            Some(MusicCmd::Play(PlayRequest {
                target: "https://www.youtube.com/playlist?list=PLabc123".into(),
                continuous: false,
                playlist: true,
            }))
        );
        assert_eq!(
            detect_play_command("!play https://youtu.be/dQw4w9WgXcQ?list=PLabc123"),
            Some(MusicCmd::Play(PlayRequest {
                target: "https://youtu.be/dQw4w9WgXcQ?list=PLabc123".into(),
                continuous: false,
                playlist: true,
            }))
        );
    }

    #[test]
    fn playlist_entries_keep_order_filter_and_cap() {
        let meta = |title: &str, secs: u64| TrackMeta {
            title: title.into(),
            duration_secs: secs,
            url: format!("https://www.youtube.com/watch?v={title}"),
        };
        // Order is preserved; zero-duration (deleted/private) and
        // over-cap entries drop out.
        let (kept, trimmed) = playlist_entries(vec![
            meta("a", 200),
            meta("gone", 0),
            meta("b", 1800),
            meta("long", 1801),
            meta("c", 60),
        ]);
        assert!(!trimmed);
        assert_eq!(
            kept.iter().map(|m| m.title.as_str()).collect::<Vec<_>>(),
            vec!["a", "b", "c"]
        );
        // Over the cap: first 50 kept, in order, trimmed flag set.
        let big: Vec<TrackMeta> = (0..60).map(|i| meta(&format!("t{i:02}"), 200)).collect();
        let (kept, trimmed) = playlist_entries(big);
        assert!(trimmed);
        assert_eq!(kept.len(), PLAYLIST_MAX_TRACKS);
        assert_eq!(PLAYLIST_MAX_TRACKS, 50);
        assert_eq!(kept.first().unwrap().title, "t00");
        assert_eq!(kept.last().unwrap().title, "t49");
        // Exactly at the cap: no trim note.
        let exact: Vec<TrackMeta> = (0..PLAYLIST_MAX_TRACKS).map(|i| meta(&format!("t{i:02}"), 200)).collect();
        let (kept, trimmed) = playlist_entries(exact);
        assert!(!trimmed);
        assert_eq!(kept.len(), PLAYLIST_MAX_TRACKS);
        // Nothing playable at all.
        let (kept, trimmed) = playlist_entries(vec![meta("gone", 0)]);
        assert!(kept.is_empty());
        assert!(!trimmed);
    }

    #[test]
    fn flat_playlist_entry_parses() {
        // The shape `--flat-playlist -j` emits per line: bare id as
        // url, duration from the playlist page — no webpage_url.
        let v: serde_json::Value = serde_json::from_str(
            r#"{"id":"dQw4w9WgXcQ","title":"Never Gonna Give You Up","duration":213,"url":"dQw4w9WgXcQ"}"#,
        )
        .unwrap();
        let m = meta_from_json(&v).unwrap();
        assert_eq!(m.title, "Never Gonna Give You Up");
        assert_eq!(m.duration_secs, 213);
        assert_eq!(m.url, "https://www.youtube.com/watch?v=dQw4w9WgXcQ");
        // A deleted video: no duration — it parses to 0 and the
        // playlist filter drops it.
        let v: serde_json::Value =
            serde_json::from_str(r#"{"id":"gone1234567","title":"[Deleted video]","url":"gone1234567"}"#)
                .unwrap();
        let m = meta_from_json(&v).unwrap();
        assert_eq!(m.duration_secs, 0);
    }

    // -----------------------------------------------------------------
    // Janus auto-summon 
    // -----------------------------------------------------------------

    #[test]
    fn janus_summon_decision_truth_table() {
        // The one firing case: session start, in voice, Janus
        // absent, switch on.
        assert!(should_summon_janus(true, true, false, true));
        // Mid-session (track 2+, queue additions): the loop
        // never re-kicks, so session_started is false — no fire.
        assert!(!should_summon_janus(false, true, false, true));
        // Not in a voice session: nowhere for Janus to land.
        assert!(!should_summon_janus(true, false, false, true));
        // Janus already in the channel: summoning again would
        // just earn his "session already active" error.
        assert!(!should_summon_janus(true, true, true, true));
        // Kill switch off: never fires.
        assert!(!should_summon_janus(true, true, false, false));
    }

    #[test]
    fn janus_kill_switch_parsing() {
        assert!(janus_enabled_from(None));
        assert!(janus_enabled_from(Some("on")));
        assert!(janus_enabled_from(Some("anything-else")));
        assert!(!janus_enabled_from(Some("off")));
        assert!(!janus_enabled_from(Some("OFF")));
        assert!(!janus_enabled_from(Some("Off")));
    }

    #[test]
    fn output_gain_parsing_and_clamping() {
        // Unset or junk: the default cap, never silence-by-typo.
        assert_eq!(output_gain_from(None), DEFAULT_OUTPUT_GAIN);
        assert_eq!(output_gain_from(Some("")), DEFAULT_OUTPUT_GAIN);
        assert_eq!(output_gain_from(Some("loud")), DEFAULT_OUTPUT_GAIN);
        assert_eq!(output_gain_from(Some("0")), DEFAULT_OUTPUT_GAIN);
        assert_eq!(output_gain_from(Some("-0.5")), DEFAULT_OUTPUT_GAIN);
        assert_eq!(output_gain_from(Some("NaN")), DEFAULT_OUTPUT_GAIN);
        // In range: taken as given (whitespace tolerated).
        assert_eq!(output_gain_from(Some("0.5")), 0.5);
        assert_eq!(output_gain_from(Some(" 0.25 ")), 0.25);
        assert_eq!(output_gain_from(Some("1.0")), 1.0);
        assert_eq!(output_gain_from(Some("1")), 1.0);
        // Above 1.0: clamped — this is a cap, never a boost.
        assert_eq!(output_gain_from(Some("1.5")), 1.0);
        assert_eq!(output_gain_from(Some("2")), 1.0);
    }

    #[test]
    fn output_gain_scales_samples_without_wrapping() {
        let mut pcm = vec![1000, -1000, 0, i16::MAX, i16::MIN];
        apply_output_gain(&mut pcm, 0.8);
        assert_eq!(pcm, vec![800, -800, 0, 26214, -26214]);
        // Full scale stays full scale at unity gain (early-out
        // path leaves the buffer untouched).
        let mut pcm = vec![12345, -23456, i16::MAX, i16::MIN];
        apply_output_gain(&mut pcm, 1.0);
        assert_eq!(pcm, vec![12345, -23456, i16::MAX, i16::MIN]);
        // Half gain on the extremes lands well inside range —
        // no wrap, no sign flip.
        let mut pcm = vec![i16::MAX, i16::MIN];
        apply_output_gain(&mut pcm, 0.5);
        assert_eq!(pcm, vec![16384, -16384]);
    }

    #[test]
    fn bang_vol_parsing() {
        assert_eq!(detect_play_command("!vol"), Some(MusicCmd::Vol(VolAction::Query)));
        assert_eq!(detect_play_command("!vol 50"), Some(MusicCmd::Vol(VolAction::Set(50))));
        assert_eq!(detect_play_command("!vol 50%"), Some(MusicCmd::Vol(VolAction::Set(50))));
        assert_eq!(detect_play_command("!VOL 0"), Some(MusicCmd::Vol(VolAction::Set(0))));
        // Over-100 parses (the cap clamps it when applied).
        assert_eq!(detect_play_command("!vol 150"), Some(MusicCmd::Vol(VolAction::Set(150))));
        // Malformed or lookalike commands fire nothing.
        assert_eq!(detect_play_command("!vol abc"), None);
        assert_eq!(detect_play_command("!vol -5"), None);
        assert_eq!(detect_play_command("!volume 50"), None);
        assert_eq!(detect_play_command("!vol50"), None);
    }

    #[test]
    fn conversational_vol_absolute_forms() {
        let v = |s: &str| detect_volume_command(s);
        assert_eq!(v("@Lyra volume 50"), Some(MusicCmd::Vol(VolAction::Set(50))));
        assert_eq!(v("lyra set volume to 50"), Some(MusicCmd::Vol(VolAction::Set(50))));
        assert_eq!(v("Lyra, vol 50%"), Some(MusicCmd::Vol(VolAction::Set(50))));
        assert_eq!(v("lyra put it at 60"), Some(MusicCmd::Vol(VolAction::Set(60))));
        assert_eq!(v("hey lyra, set the volume to 75"), Some(MusicCmd::Vol(VolAction::Set(75))));
        assert_eq!(v("lyra can you set volume to 30"), Some(MusicCmd::Vol(VolAction::Set(30))));
        assert_eq!(v("lyra volume 100"), Some(MusicCmd::Vol(VolAction::Set(100))));
    }

    #[test]
    fn conversational_vol_relative_steps() {
        let v = |s: &str| detect_volume_command(s);
        assert_eq!(v("lyra turn it down"), Some(MusicCmd::Vol(VolAction::Step(-20))));
        assert_eq!(v("@lyra turn it down a little"), Some(MusicCmd::Vol(VolAction::Step(-10))));
        assert_eq!(v("lyra turn it down a bit"), Some(MusicCmd::Vol(VolAction::Step(-10))));
        assert_eq!(v("lyra quieter"), Some(MusicCmd::Vol(VolAction::Step(-20))));
        assert_eq!(v("lyra lower it"), Some(MusicCmd::Vol(VolAction::Step(-20))));
        assert_eq!(v("hey lyra, louder"), Some(MusicCmd::Vol(VolAction::Step(20))));
        assert_eq!(v("lyra turn it up"), Some(MusicCmd::Vol(VolAction::Step(20))));
        assert_eq!(v("lyra turn it up a little"), Some(MusicCmd::Vol(VolAction::Step(10))));
        assert_eq!(v("lyra could you please turn it down"), Some(MusicCmd::Vol(VolAction::Step(-20))));
    }

    #[test]
    fn conversational_vol_queries() {
        let v = |s: &str| detect_volume_command(s);
        assert_eq!(v("lyra volume?"), Some(MusicCmd::Vol(VolAction::Query)));
        assert_eq!(v("@Lyra how loud are you"), Some(MusicCmd::Vol(VolAction::Query)));
        assert_eq!(v("lyra what's the volume"), Some(MusicCmd::Vol(VolAction::Query)));
        assert_eq!(v("lyra volume"), Some(MusicCmd::Vol(VolAction::Query)));
    }

    #[test]
    fn vol_never_fires_unaddressed() {
        // Room chatter without her name or a mention moves nothing.
        assert_eq!(detect_volume_command("turn it down"), None);
        assert_eq!(detect_volume_command("volume 50"), None);
        assert_eq!(detect_volume_command("someone should turn it down"), None);
        assert_eq!(detect_volume_command("how loud are you"), None);
        assert_eq!(detect_volume_command("quieter"), None);
        // Not an address: her name inside another word / an email.
        assert_eq!(detect_volume_command("lyrical turn it down"), None);
        assert_eq!(detect_volume_command("mail me at someone@lyra.com, turn it down"), None);
    }

    #[test]
    fn vol_no_false_triggers_when_addressed() {
        let v = |s: &str| detect_volume_command(s);
        // The classic: an addressed sentence CONTAINING a volume
        // phrase but not BEING one.
        assert_eq!(v("lyra turn down for what"), None);
        assert_eq!(v("lyra what's the volume of this song"), None);
        assert_eq!(v("lyra download the volume 2 soundtrack"), None);
        assert_eq!(v("lyra turn down the lights"), None);
        assert_eq!(v("lyra play it louder"), None);
        assert_eq!(v("lyra play some loud music"), None);
        // …and the play detector still owns that last shape.
        assert!(matches!(detect_play_command("lyra play it louder"), Some(MusicCmd::Play(_))));
    }

    #[test]
    fn addressed_music_commands_parse() {
        // A stand-in npub (the mention wire form is built from
        // it exactly as the client delivers it).
        const LYRA: &str = "npub1lyra";
        let a = |s: &str| detect_addressed_command(s, LYRA);
        let m = |rest: &str| format!("nostr:{LYRA} {rest}");
        // THE BUG, verbatim (2026-11-24): a user's
        // "@Lyra play country music" arrived mention-prefixed
        // and fired nothing.
        assert_eq!(
            a(&m("play country music")),
            Some(MusicCmd::Play(PlayRequest { target: "country music".into(), continuous: true, playlist: false }))
        );
        // Play mappings: link, plain title, genre — same
        // classification as the ! / vocative forms.
        assert_eq!(
            a(&m("play https://youtu.be/dQw4w9WgXcQ")),
            Some(MusicCmd::Play(PlayRequest {
                target: "https://youtu.be/dQw4w9WgXcQ".into(),
                continuous: false,
                playlist: false,
            }))
        );
        assert_eq!(
            a(&m("play bohemian rhapsody")),
            Some(MusicCmd::Play(PlayRequest { target: "bohemian rhapsody".into(), continuous: false, playlist: false }))
        );
        assert_eq!(
            a("@Lyra play some jazz"),
            Some(MusicCmd::Play(PlayRequest { target: "jazz".into(), continuous: true, playlist: false }))
        );
        assert_eq!(
            a(&m("please play country music")),
            Some(MusicCmd::Play(PlayRequest { target: "country music".into(), continuous: true, playlist: false }))
        );
        // Imperatives that previously existed only as ! forms.
        assert_eq!(a(&m("stop")), Some(MusicCmd::Stop));
        assert_eq!(a("@Lyra stop"), Some(MusicCmd::Stop));
        assert_eq!(a("lyra stop"), Some(MusicCmd::Stop));
        assert_eq!(a(&m("skip")), Some(MusicCmd::Skip));
        assert_eq!(a(&m("next")), Some(MusicCmd::Skip));
        assert_eq!(a(&m("next song")), Some(MusicCmd::Skip));
        assert_eq!(a("@Lyra next song"), Some(MusicCmd::Skip));
        // Queue + currently-playing views.
        assert_eq!(a(&m("queue")), Some(MusicCmd::Queue));
        assert_eq!(a(&m("show the queue")), Some(MusicCmd::Queue));
        assert_eq!(a(&m("currently playing")), Some(MusicCmd::Queue));
        assert_eq!(a(&m("current song")), Some(MusicCmd::Queue));
        assert_eq!(a(&m("what's playing")), Some(MusicCmd::Queue));
        assert_eq!(a(&m("now playing")), Some(MusicCmd::Queue));
        // The volume grammar keeps priority inside the layer —
        // including via the mention form it couldn't see before.
        assert_eq!(a(&m("turn it down")), Some(MusicCmd::Vol(VolAction::Step(-20))));
        assert_eq!(a(&m("volume 50")), Some(MusicCmd::Vol(VolAction::Set(50))));
        assert_eq!(a(&m("volume")), Some(MusicCmd::Vol(VolAction::Query)));
    }

    #[test]
    fn addressed_music_commands_never_misfire() {
        const LYRA: &str = "npub1lyra";
        const PEER: &str = "npub1peerbot";
        let a = |s: &str| detect_addressed_command(s, LYRA);
        let m = |rest: &str| format!("nostr:{LYRA} {rest}");
        // The volume collision: "play it louder" must fire
        // NOTHING through the new matcher — no volume change,
        // and no search for a song called "it louder".
        assert_eq!(a(&m("play it louder")), None);
        assert_eq!(a("@Lyra play it louder"), None);
        assert_eq!(a(&m("play it down a little")), None);
        assert_eq!(a(&m("play louder")), None);
        // Volume negative cases stay negative here too.
        assert_eq!(a(&m("turn down for what")), None);
        assert_eq!(a("lyra turn down for what"), None);
        assert_eq!(a(&m("what's the volume of this song")), None);
        // Unaddressed room chatter fires nothing in this layer,
        // even when the words are exactly a command.
        assert_eq!(a("play country music"), None);
        assert_eq!(a("stop"), None);
        assert_eq!(a("next song"), None);
        assert_eq!(a("what's playing"), None);
        assert_eq!(a("someone said lyra stop"), None);
        assert_eq!(a("lyrical stop"), None);
        // A mention of someone ELSE is not an address to Lyra.
        assert_eq!(a(&format!("nostr:{PEER} play country music")), None);
        assert_eq!(a("nostr:npub1janus stop"), None);
        // Anchoring: a bare mention, or a command buried in a
        // sentence, is not a command.
        assert_eq!(a(&format!("nostr:{LYRA}")), None);
        assert_eq!(a(&m("please stop the music")), None);
        assert_eq!(a(&m("skip this part of the song discussion")), None);
    }

    #[test]
    fn volume_level_state_clamps_at_cap() {
        // Only this test touches the live level cell, so it runs
        // sequentially against itself. Cap under test = the
        // default 80 (LYRA_OUTPUT_GAIN unset in the test env).
        assert_eq!(cap_level_pct(), 80);
        assert_eq!(current_level_pct(), 80); // starts at the cap
        assert_eq!(apply_volume_set(50), (80, 50));
        assert_eq!(current_level_pct(), 50);
        // The headline rule: request 100, land on the cap.
        assert_eq!(apply_volume_set(100), (50, 80));
        assert_eq!(apply_volume_step(-20), (80, 60));
        // A step up from below the cap lands ON it, never past.
        assert_eq!(apply_volume_step(20), (60, 80));
        assert_eq!(apply_volume_step(20), (80, 80)); // already there
        assert_eq!(apply_volume_step(-100), (80, 0));
        assert_eq!(current_gain(), 0.0);
        // Restore the cap for anything else that reads the level.
        assert_eq!(apply_volume_set(80), (0, 80));
    }

    #[test]
    fn volume_reply_shapes() {
        assert_eq!(volume_reply(80, 50), "Volume: 80% → 50%");
        assert_eq!(volume_reply(50, 80), "Volume: 50% → 80%");
        assert_eq!(volume_reply(50, 50), "Volume: 50%");
        // Query replies are just the level line.
        assert_eq!(handle_volume(VolAction::Query), format!("Volume: {}%", current_level_pct()));
    }

    #[test]
    fn janus_summon_message_shape() {
        assert_eq!(janus_summon_message("VC"), "janus join VC");
        assert_eq!(janus_summon_message("VC 2"), "janus join VC 2");
        // Whitespace is trimmed; an unresolvable name degrades
        // to the bare summon (Janus still finds the reference bot by
        // presence and lands Discord by occupancy/default).
        assert_eq!(janus_summon_message("  VC 2  "), "janus join VC 2");
        assert_eq!(janus_summon_message(""), "janus join");
        assert_eq!(janus_summon_message("   "), "janus join");
    }

    // --- Janus matcher conformance --------------------------------
    //
    // The functions below are a faithful TEST-ONLY port of
    // Janus's conversational matcher (armada-discord-bridge,
    // armada-leg/src/converse.rs `parse_conversational`,
    // copied 2026-11-22) and of the named-landing name match
    // (discord-leg/src/resolve.mjs `resolveLanding`, named
    // branch). They exist so the exact strings the reference bot emits
    // are proven against Janus's own rules and his own test
    // cases; if Janus's grammar changes, re-port. Janus's
    // tree is a separate workspace, so his code cannot be a
    // dependency here — this port is the conformance bridge.

    #[derive(Debug, PartialEq)]
    enum JanusCmd {
        Join(Option<String>),
        Leave,
    }

    const JANUS_FILLERS: &[&str] = &["us", "the", "please", "now", "over", "here"];
    const JANUS_QUESTION_STARTERS: &[&str] = &[
        "what", "why", "when", "where", "who", "how", "did", "does", "do", "is", "was", "were",
        "are", "can", "could", "would", "should", "will", "has", "had",
    ];
    // Patterns as word sequences; "" marks a filler slot (F).
    const JANUS_JOIN_PATTERNS: &[&[&str]] = &[
        &["janus", "", "join"],
        &["join", "", "janus"],
        &["janus", "", "bridge"],
        &["bridge", "", "janus"],
        &["janus", "", "connect"],
        &["janus", "start", "", "bridge"],
        &["janus", "hop", "in"],
        &["get", "janus", "in"],
    ];
    const JANUS_LEAVE_PATTERNS: &[&[&str]] = &[
        &["janus", "", "leave"],
        &["janus", "", "stop"],
        &["stop", "", "bridge"],
        &["janus", "", "disconnect"],
        &["janus", "", "hang", "up"],
        &["janus", "go", "away"],
    ];

    fn janus_tokenize(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch.is_alphanumeric() {
                cur.push(ch);
            } else if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        out
    }

    fn janus_match_at(lower: &[String], pat: &[&str], start: usize) -> Option<usize> {
        fn rec(lower: &[String], pat: &[&str], ti: usize, pi: usize) -> Option<usize> {
            if pi == pat.len() {
                return Some(ti);
            }
            if pat[pi].is_empty() {
                let mut end = ti;
                loop {
                    if let Some(r) = rec(lower, pat, end, pi + 1) {
                        return Some(r);
                    }
                    if end < lower.len() && JANUS_FILLERS.contains(&lower[end].as_str()) {
                        end += 1;
                    } else {
                        return None;
                    }
                }
            }
            if ti < lower.len() && lower[ti] == pat[pi] {
                rec(lower, pat, ti + 1, pi + 1)
            } else {
                None
            }
        }
        rec(lower, pat, start, 0)
    }

    fn janus_find(lower: &[String], pat: &[&str]) -> Option<usize> {
        (0..lower.len()).find_map(|start| janus_match_at(lower, pat, start))
    }

    fn janus_extract_named(orig: &[String], lower: &[String], from: usize) -> Option<String> {
        const LEADING: &[&str] = &["to", "into", "in", "on", "the", "channel"];
        let mut lo = from;
        let mut hi = lower.len();
        while lo < hi && (LEADING.contains(&lower[lo].as_str()) || JANUS_FILLERS.contains(&lower[lo].as_str())) {
            lo += 1;
        }
        while hi > lo && JANUS_FILLERS.contains(&lower[hi - 1].as_str()) {
            hi -= 1;
        }
        if lo >= hi {
            None
        } else {
            Some(orig[lo..hi].join(" "))
        }
    }

    fn janus_parse_conversational(text: &str) -> Option<JanusCmd> {
        if text.contains('?') {
            return None;
        }
        let orig = janus_tokenize(text);
        if orig.is_empty() {
            return None;
        }
        let lower: Vec<String> = orig.iter().map(|t| t.to_lowercase()).collect();
        if JANUS_QUESTION_STARTERS.contains(&lower[0].as_str()) {
            return None;
        }
        if !lower.iter().any(|t| t == "janus") {
            return None;
        }
        for pat in JANUS_LEAVE_PATTERNS {
            if janus_find(&lower, pat).is_some() {
                return Some(JanusCmd::Leave);
            }
        }
        for pat in JANUS_JOIN_PATTERNS {
            if let Some(end) = janus_find(&lower, pat) {
                return Some(JanusCmd::Join(janus_extract_named(&orig, &lower, end)));
            }
        }
        None
    }

    /// Port of resolveLanding's named branch: a named landing
    /// matches a channel id or a case-insensitive channel
    /// name; anything else is an error (the summon fails).
    fn janus_named_landing(named: &str, channels: &[(&str, &str)]) -> Option<String> {
        if let Some((id, _)) = channels.iter().find(|(id, _)| *id == named) {
            return Some(id.to_string());
        }
        channels
            .iter()
            .find(|(_, name)| name.eq_ignore_ascii_case(named))
            .map(|(id, _)| id.to_string())
    }

    #[test]
    fn janus_matcher_accepts_lyras_summon_strings() {
        // The exact strings the reference bot emits for this server's two
        // channels, and the bare fallback.
        assert_eq!(
            janus_parse_conversational(&janus_summon_message("VC")),
            Some(JanusCmd::Join(Some("VC".to_string())))
        );
        assert_eq!(
            janus_parse_conversational(&janus_summon_message("VC 2")),
            Some(JanusCmd::Join(Some("VC 2".to_string())))
        );
        assert_eq!(janus_parse_conversational(&janus_summon_message("")), Some(JanusCmd::Join(None)));
    }

    #[test]
    fn janus_port_matches_januss_own_test_cases() {
        // Positives from converse.rs's tests.
        for (text, want) in [
            ("janus join", JanusCmd::Join(None)),
            ("join us janus", JanusCmd::Join(None)),
            ("janus bridge", JanusCmd::Join(None)),
            ("janus connect", JanusCmd::Join(None)),
            ("janus start the bridge", JanusCmd::Join(None)),
            ("get janus in here", JanusCmd::Join(None)),
            ("janus hop in", JanusCmd::Join(None)),
            ("Janus, join!", JanusCmd::Join(None)),
            ("hey janus please join", JanusCmd::Join(None)),
            ("janus join VC 2", JanusCmd::Join(Some("VC 2".to_string()))),
            ("janus bridge to General", JanusCmd::Join(Some("General".to_string()))),
            ("janus leave", JanusCmd::Leave),
            ("janus stop", JanusCmd::Leave),
            ("janus hang up", JanusCmd::Leave),
        ] {
            assert_eq!(janus_parse_conversational(text), Some(want), "must fire: {text:?}");
        }
        // Negatives from converse.rs's tests: never fire.
        for text in [
            "janus is cool",
            "what did janus say",
            "everyone join vc",
            "did janus join the call earlier?",
            "janus join?",
            "can janus join us",
            "janus joined vc earlier",
            "janusx join",
            "someone tell janus to join",
            "janus is the bridge",
            "",
        ] {
            assert_eq!(janus_parse_conversational(text), None, "must not fire: {text:?}");
        }
    }

    #[test]
    fn janus_named_landing_finds_the_discord_counterpart() {
        // The Discord guild's voice channels (ids from
        // the operator's deployment) carry the same names as the
        // Armada channels' display names — the named landing
        // the reference bot steers must resolve, not error (an unmatched
        // name fails the whole summon on Janus's side).
        let discord = [("1546294901975679058", "VC"), ("1546294901975679059", "VC 2")];
        let named_of = |display: &str| match janus_parse_conversational(&janus_summon_message(display)) {
            Some(JanusCmd::Join(Some(n))) => n,
            other => panic!("summon for {display:?} parsed as {other:?}"),
        };
        assert_eq!(
            janus_named_landing(&named_of("VC"), &discord).as_deref(),
            Some("1546294901975679058")
        );
        assert_eq!(
            janus_named_landing(&named_of("VC 2"), &discord).as_deref(),
            Some("1546294901975679059")
        );
        // And the stored Armada names, run through the same
        // display-name stripping the reference bot applies, are what get
        // named — never the raw "-voice" forms (which would
        // extract as "VC voice" and match nothing).
        assert_eq!(janus_summon_message(&voice::channel_display_name("VC-voice")), "janus join VC");
        assert_eq!(janus_summon_message(&voice::channel_display_name("VC 2-voice")), "janus join VC 2");
    }

    #[test]
    fn temp_dir_guard_deletes_download_on_drop_and_on_panic() {
        // the operator (2026-11-24): downloaded videos are deleted after
        // use — on the normal path AND when the worker dies mid-way.
        let base = std::env::temp_dir().join(format!("lyra-guard-test-{}-a", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("track.webm"), b"fake video").unwrap();
        {
            let _guard = TempDirGuard(base.clone());
        }
        assert!(!base.exists(), "guard drop must delete the download dir");

        let base2 = std::env::temp_dir().join(format!("lyra-guard-test-{}-b", std::process::id()));
        let _ = std::fs::remove_dir_all(&base2);
        std::fs::create_dir_all(&base2).unwrap();
        std::fs::write(base2.join("track.webm"), b"fake video").unwrap();
        let b2 = base2.clone();
        let panicked = std::panic::catch_unwind(move || {
            let _guard = TempDirGuard(b2);
            panic!("simulated worker panic");
        });
        assert!(panicked.is_err());
        assert!(!base2.exists(), "guard must delete even when unwinding a panic");
    }

    #[test]
    fn sweep_removes_only_stale_download_dirs() {
        let stale = std::env::temp_dir().join("lyra-music-999999999-sweeptest");
        let _ = std::fs::remove_dir_all(&stale);
        std::fs::create_dir_all(&stale).unwrap();
        std::fs::write(stale.join("track.webm"), b"leftover").unwrap();
        let removed = sweep_stale_download_dirs();
        assert!(removed >= 1, "sweep should report the stale dir it removed");
        assert!(!stale.exists(), "stale download dir must be gone after sweep");
    }
}
