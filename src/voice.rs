//! Voice calls — join/leave handling, call state, and the
//! playback hub for both transports (the SDK/Iroh leg and the
//! LiveKit leg in [`crate::livekit`]).
//!
//! Lyra joins a voice channel ONLY to play music out. She never
//! listens, transcribes, or speaks: the SDK is built without its
//! `whisper` feature, and nothing in this tree records or stores
//! call audio. Join/leave is driven from text — `!join` /
//! `!leave`, or conversationally ("lyra, join the call") — see
//! [`parse_voice_command`] / [`detect_voice_command`].
//!
//! Pieces:
//! - [`CallShared`]: per-call shared state (who is in, whether
//!   music is playing, speaking flags the music layer reads).
//! - [`VoiceHub`]: the live sessions, keyed by channel, plus the
//!   text-chat -> voice-session lookup the music commands use.
//! - Transport selection ([`select_transport`]): the native SDK
//!   call or the LiveKit leg, per channel.
//! - Kill switch: `LYRA_VOICE=off` disables voice entirely (the
//!   music rides on it, so music stops too). `LYRA_ENDPOINT_MS`
//!   tunes the end-of-speech pause the segmenter uses on the
//!   LiveKit leg (default 400 ms, clamped to 100..1900).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use log::{info, warn};
use vector_sdk::{VectorBot, VoiceCall};

use crate::bargein::BargeInDetector;
use crate::music;
use crate::util::now_ms;
use crate::{web, Ctx};

// ---------------------------------------------------------------------------
// Command parsing (pure, unit-tested)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceCmd {
    Join,
    Leave,
}

/// The bang commands: `!join`, `!leave`, `!mute`, `!silence`,
/// `!unmute`, `!unsilence` (exact, case-insensitive).
pub fn parse_voice_command(text: &str) -> Option<VoiceCmd> {
    match text.trim().to_lowercase().as_str() {
        "!join" => Some(VoiceCmd::Join),
        "!leave" => Some(VoiceCmd::Leave),
        _ => None,
    }
}



const JOIN_PHRASES: [&str; 8] = [
    "join the call",
    "join call",
    "join the voice call",
    "join voice",
    "join vc",
    "get in the call",
    "hop in call",
    "join the channel",
];

const LEAVE_PHRASES: [&str; 8] = [
    "leave the call",
    "leave call",
    "leave the voice call",
    "leave voice",
    "leave vc",
    "get out of the call",
    "hop out",
    "disconnect",
];

/// Natural-language join/leave : "hey the reference bot join
/// the call", "can you leave the call". Deterministic starts-with
/// matching on the vocative-stripped, politeness-stripped text —
/// trailing words are fine ("join the call and play some music"
/// joins), but a statement that merely MENTIONS a call ("I might
/// join the call later") never fires, because the phrase must lead.
pub fn detect_voice_command(text: &str) -> Option<VoiceCmd> {
    let normalized = web::trigger_normalize(text);
    let s = web::strip_politeness(&normalized);
    for phrase in JOIN_PHRASES {
        if web::starts_with_phrase(s, phrase) {
            return Some(VoiceCmd::Join);
        }
    }
    for phrase in LEAVE_PHRASES {
        if web::starts_with_phrase(s, phrase) {
            return Some(VoiceCmd::Leave);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------------

/// One live call, shared between the serve task, the text-command
/// intercepts, and the music player.
pub struct CallShared {
    pub voice_channel_id: String,
    /// The text channel the call was summoned from — transcripts,
    /// replies and acks live there, and its memory is the call's.
    pub text_chat_id: String,
    /// The Iroh/native call handle — `None` for a LiveKit-only
    /// call :
    /// their native view isn't Voice, so vector-core's call stack
    /// refuses them outright ("That isn't a voice channel"), but
    /// the call exists as a LiveKit SFU room and the leg hosts it
    /// alone. Every use site tolerates the absence: SDK say/hush/
    /// listen become no-ops and all audio flows through the leg.
    pub call: Option<Arc<VoiceCall>>,
    /// Set by `!leave` / a spoken "leave the call": the serve loop
    /// notices and performs the actual leave (it owns the handle).
    pub stop: AtomicBool,
    /// The silence toggle: while set, the reference bot produces NO speech in
    /// this call — he still listens, transcribes, stores memory and
    /// answers in text, and MUSIC IS UNAFFECTED (the gate is
    /// software, in [`speech_allowed`]; the SDK's set_muted is never
    /// used, because speech and music share the published stream and
    /// an SDK mute would kill the track too). Per-call state on a
    /// fresh CallShared per join: leaving resets it — a fresh join
    /// always starts unmuted.
    pub voice_muted: AtomicBool,
    /// When this call started (unix ms) — the post-call recap reads
    /// this call's stored voice turns from here.
    pub started_ms: u64,
    /// How long the reference bot's speech is expected to keep playing (unix
    /// ms). Set when a TTS chunk starts (its PCM duration + queue
    /// slack); the barge-in detector only listens while this is in
    /// the future, so idle call audio never cuts anything.
    pub speaking_until_ms: AtomicU64,
    /// Set when a barge-in (or a mute) cuts his speech: the
    /// streaming reply loop checks it before every sentence and
    /// abandons the rest. Cleared when a new spoken reply starts.
    pub interrupted: AtomicBool,
    /// The shared onset detector — both legs feed it their raw
    /// 20 ms frames (see [`crate::bargein`]).
    pub bargein: Mutex<BargeInDetector>,
}

impl CallShared {
    /// Is the reference bot's speech playing right now (per the estimate
    /// [`mark_speaking`](Self::mark_speaking) set)?
    pub fn is_speaking(&self) -> bool {
        now_ms() < self.speaking_until_ms.load(Ordering::Relaxed)
    }

    /// Mark speech starting: `pcm_len` samples at 48 kHz, plus
    /// 500 ms of engine-queue slack. `fresh_reply` opens the
    /// 300 ms barge-in grace (the race rule: a user who starts
    /// in the same instant the reference bot does doesn't clip his opening
    /// word — but the onset keeps counting, so a user who keeps
    /// talking cuts him the moment the grace closes).
    pub fn mark_speaking(&self, pcm_len: usize, fresh_reply: bool) {
        let now = now_ms();
        let dur_ms = pcm_len as u64 * 1000 / 48_000;
        self.speaking_until_ms.store(now + dur_ms + 500, Ordering::Relaxed);
        if fresh_reply {
            self.bargein.lock().unwrap().set_grace(now, crate::bargein::GRACE_MS);
        }
    }

    /// One inbound 20 ms frame from either leg. Returns `true`
    /// exactly when it fires a barge-in — the caller logs it;
    /// the hush already happened here. `cut_native` is false
    /// while music is playing: speech and music share the SDK
    /// engine's queue and its hush() would take the track with
    /// it (the LiveKit leg's FlushSpeech is speech-only, so it
    /// always runs).
    pub fn note_inbound_frame(
        &self,
        speaker: Option<&str>,
        is_self: bool,
        pcm: &[i16],
        cut_native: bool,
    ) -> bool {
        if !crate::bargein::enabled() || !self.is_speaking() {
            return false;
        }
        let fired = self
            .bargein
            .lock()
            .unwrap()
            .feed(speaker, is_self, pcm, now_ms());
        if fired {
            self.hush_call(cut_native);
        }
        fired
    }

    /// Cut the reference bot's speech on both transports (barge-in, mute):
    /// the SDK queue (when `cut_native`) and the LiveKit leg's
    /// queued speech go quiet; music is untouched. Also clears
    /// the speaking estimate and flags the reply interrupted so
    /// a streaming reply stops after the current sentence.
    pub fn hush_call(&self, cut_native: bool) {
        if cut_native {
            if let Some(call) = &self.call {
                call.hush();
            }
        }
        crate::livekit::flush(&self.voice_channel_id, false);
        self.speaking_until_ms.store(0, Ordering::Relaxed);
        self.interrupted.store(true, Ordering::Relaxed);
    }
}

/// Everything voice-wide, held in Ctx.
pub struct VoiceHub {
    #[allow(dead_code)]
    data_dir: String,
    /// Live calls by voice channel id.
    pub sessions: Mutex<HashMap<String, Arc<CallShared>>>,
    /// Voice channels with a join in flight (double-join guard).
    joining: Mutex<HashSet<String>>,
    /// Music players by voice channel id (see music.rs).
    pub music: Mutex<HashMap<String, Arc<music::MusicPlayer>>>,
}

impl VoiceHub {
    pub fn new(data_dir: &str) -> Self {
        Self {
            data_dir: data_dir.to_string(),
            sessions: Mutex::new(HashMap::new()),
            joining: Mutex::new(HashSet::new()),
            music: Mutex::new(HashMap::new()),
        }
    }

    /// The session anchored to a text chat, if any.
    pub fn session_for_text_chat(&self, text_chat_id: &str) -> Option<Arc<CallShared>> {
        self.sessions
            .lock()
            .unwrap()
            .values()
            .find(|s| s.text_chat_id == text_chat_id)
            .cloned()
    }

    /// The live call handle for a voice channel — the music step's
    /// way in (feed it via [`play_pcm_to_call`]). `None` when the
    /// call is LiveKit-only (no native handle exists).
    pub fn current_call(&self, voice_channel_id: &str) -> Option<Arc<VoiceCall>> {
        self.sessions.lock().unwrap().get(voice_channel_id).and_then(|s| s.call.clone())
    }

}

/// Voice kill switch (pattern of the reference bot's kill switches).
pub fn enabled() -> bool {
    !std::env::var("LYRA_VOICE").map(|v| v.eq_ignore_ascii_case("off")).unwrap_or(false)
}

/// End-of-speech pause in ms (phase 2, 2026-11-22): how long a
/// speaker must be quiet before their utterance closes.
/// `LYRA_ENDPOINT_MS`, default 400, clamped to 100..1900 (the
/// SDK's own clamp for the Iroh leg; the LiveKit segmenter takes
/// the same value). 800 restores the pre-phase-2 behavior —
/// the fallback if 400 ms splits slow speakers too eagerly.
/// The trade at 400: a speaker who pauses >400 ms mid-sentence
/// gets split into two utterances, each transcribed (and
/// possibly answered) on its own — the same failure mode the
/// 800 ms setting already had, just more likely.
pub fn endpoint_ms() -> u32 {
    std::env::var("LYRA_ENDPOINT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(400)
        .clamp(100, 1900)
}

// ---------------------------------------------------------------------------
// Join / leave
// ---------------------------------------------------------------------------



/// Is this channel a voice channel? The native `view` says so
/// for Vector-born channels — but Discord-imported communities
///  carry voice channels whose view
/// is NOT "voice": their voice-ness lives in the `discord.import`
/// custom metadata (not reachable through ChannelInfo) and in
/// the "-voice" name suffix the import stamps (clients strip it
/// for display: stored "VC-voice" shows as "VC"). So: native
/// view OR the import suffix counts. Pure — unit-tested.
pub fn is_voice_channel(name: &str, view: &str) -> bool {
    view == "voice" || name.trim().to_lowercase().ends_with("-voice")
}

/// Find the voice channel for a text channel: itself when it IS a
/// voice channel, else a voice channel in the same community —
/// one with people in it wins over an empty one.
pub async fn find_voice_channel(bot: &VectorBot, text_chat_id: &str) -> Option<String> {
    for community in bot.communities().await {
        let Ok(infos) = community.channel_infos() else { continue };
        if !infos.iter().any(|c| c.channel_id == text_chat_id) {
            continue;
        }
        if let Some(me) = infos
            .iter()
            .find(|c| c.channel_id == text_chat_id && is_voice_channel(&c.name, &c.view))
        {
            return Some(me.channel_id.clone());
        }
        let voices: Vec<&str> = infos
            .iter()
            .filter(|c| is_voice_channel(&c.name, &c.view))
            .map(|c| c.channel_id.as_str())
            .collect();
        if let Some(occupied) = voices.iter().find(|vc| !bot.channel(**vc).voice_members().is_empty()) {
            return Some(occupied.to_string());
        }
        return voices.first().map(|vc| vc.to_string());
    }
    None
}

/// Join the call for a text chat (spawning its serve loop), or hand
/// back the session already running. Shared by `!join`, the natural
/// trigger, and the music gate ("play" joins first when needed).
/// The Err string is user-facing.
pub async fn ensure_joined(
    bot: &VectorBot,
    ctx: &Arc<Ctx>,
    text_chat_id: &str,
) -> Result<Arc<CallShared>, String> {
    if let Some(existing) = ctx.voice.session_for_text_chat(text_chat_id) {
        return Ok(existing);
    }
    let voice_channel_id = find_voice_channel(bot, text_chat_id)
        .await
        .ok_or_else(|| "I can't find a voice channel in this server — is one set up?".to_string())?;
    ensure_joined_channel(bot, ctx, text_chat_id, &voice_channel_id).await
}

// ---------------------------------------------------------------------------
// Join resolution : a join request typed in ANY
// text channel of the community finds the call worth joining —
// the one the requester is in, above all.
// ---------------------------------------------------------------------------

/// How a channel's stored name reads to users. Discord-imported
/// voice channels store a "-voice" suffix that clients strip for
/// display (stored "VC-voice" shows as "VC") — replies naming a
/// channel use the name people actually see. Pure — unit-tested.
pub fn channel_display_name(stored: &str) -> String {
    let t = stored.trim();
    if t.len() > 6 && t.to_lowercase().ends_with("-voice") {
        t[..t.len() - 6].trim().to_string()
    } else {
        t.to_string()
    }
}

/// One voice channel of a community, as join resolution sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceChannelState {
    pub channel_id: String,
    /// The stored name ("VC-voice"); display goes through
    /// [`channel_display_name`].
    pub name: String,
    /// Humans currently in the call (the reference bot never counts).
    pub human_occupants: usize,
}

/// What a join request should do. Purely computed by
/// [`resolve_join`]; the impure side only gathers inputs and
/// renders these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JoinResolution {
    /// Join this voice channel (id).
    Join(String),
    /// the reference bot is already in a call in this community — the display
    /// name of the channel he's in. No move, no second join.
    AlreadyIn(String),
    /// Several calls are occupied and the requester is in none —
    /// the display names of the occupied channels.
    AskWhich(Vec<String>),
    /// Voice channels exist but nobody is in any of them.
    NobodyInCall,
    /// The community has no voice channels at all.
    NoVoiceChannels,
}

/// The resolution order , first match wins:
/// already in a call here → the requester's own call → the origin
/// channel itself when it IS a voice channel → the single occupied
/// call → ask which (several occupied) → nobody in a call → no
/// voice channels. Pure — unit-tested across the full order.
pub fn resolve_join(
    already_in: Option<&str>,
    requester_channel: Option<&str>,
    origin_channel_id: &str,
    origin_is_voice: bool,
    voice_channels: &[VoiceChannelState],
) -> JoinResolution {
    if let Some(name) = already_in {
        return JoinResolution::AlreadyIn(name.to_string());
    }
    if let Some(ch) = requester_channel {
        return JoinResolution::Join(ch.to_string());
    }
    if origin_is_voice {
        return JoinResolution::Join(origin_channel_id.to_string());
    }
    let occupied: Vec<&VoiceChannelState> =
        voice_channels.iter().filter(|v| v.human_occupants > 0).collect();
    match occupied.len() {
        1 => JoinResolution::Join(occupied[0].channel_id.clone()),
        n if n > 1 => JoinResolution::AskWhich(
            occupied.iter().map(|v| channel_display_name(&v.name)).collect(),
        ),
        _ if voice_channels.is_empty() => JoinResolution::NoVoiceChannels,
        _ => JoinResolution::NobodyInCall,
    }
}

/// Gather the live inputs for [`resolve_join`] in the community
/// that owns `chat_id`.
///
/// Occupancy source: `Channel::voice_members()` — vector-core's
/// folded kind-23313 voice presence for the channel, read on
/// demand (the bot retains nothing extra for this). The fold is
/// transport-agnostic: each member's presence names its
/// transport, and core's `in_call` lists non-Iroh occupants
/// flagged `elsewhere` rather than dropping them — so armada.buzz
/// web (LiveKit) occupants count exactly like Vector-native
/// (Iroh) ones. Freshness is core's: an entry lives 90 s past
/// its last 30 s heartbeat, so a just-emptied channel can read
/// occupied for up to ~90 s. Humans only: the reference bot's own npub is
/// never counted as an occupant and never matches the requester.
async fn resolve_join_for(
    bot: &VectorBot,
    ctx: &Ctx,
    chat_id: &str,
    author: Option<&str>,
) -> JoinResolution {
    for community in bot.communities().await {
        let Ok(infos) = community.channel_infos() else { continue };
        if !infos.iter().any(|c| c.channel_id == chat_id) {
            continue;
        }
        let mut voice_channels = Vec::new();
        let mut requester_channel = None;
        for info in infos.iter().filter(|c| is_voice_channel(&c.name, &c.view)) {
            let members = bot.channel(&info.channel_id).voice_members();
            if let Some(a) = author.filter(|a| *a != ctx.bot_npub) {
                if members.iter().any(|m| m.npub == a) {
                    requester_channel = Some(info.channel_id.clone());
                }
            }
            let human_occupants = members.iter().filter(|m| m.npub != ctx.bot_npub).count();
            voice_channels.push(VoiceChannelState {
                channel_id: info.channel_id.clone(),
                name: info.name.clone(),
                human_occupants,
            });
        }
        let origin_is_voice =
            infos.iter().any(|c| c.channel_id == chat_id && is_voice_channel(&c.name, &c.view));
        let already_in = {
            let sessions = ctx.voice.sessions.lock().unwrap();
            sessions.values().find_map(|s| {
                infos
                    .iter()
                    .find(|c| c.channel_id == s.voice_channel_id)
                    .map(|c| channel_display_name(&c.name))
            })
        };
        return resolve_join(
            already_in.as_deref(),
            requester_channel.as_deref(),
            chat_id,
            origin_is_voice,
            &voice_channels,
        );
    }
    JoinResolution::NoVoiceChannels
}

// ---------------------------------------------------------------------------
// Transport selection: native mesh when core allows it, LiveKit-only
// when the channel's native view bars the native stack.
// ---------------------------------------------------------------------------

/// How the reference bot hosts a call in a channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallTransport {
    /// The native (Iroh) call plus the LiveKit leg alongside —
    /// the simulcast default.
    Dual,
    /// The LiveKit leg alone: the channel's native view is not
    /// Voice (Discord-imported channels), so vector-core's call
    /// stack refuses it ("That isn't a voice channel",
    /// vector-core 0.11.0 calls/voice.rs `join_with`) while the
    /// call lives on as an SFU room the leg can host by itself.
    LiveKitOnly,
}

/// Pick the transport from the channel's native view, as read by
/// [`crate::livekit::keys::channel_native_voice`]. An unreadable
/// view (`None`) keeps the historical behavior: attempt the
/// native join and let its own result decide. Pure — unit-tested.
pub fn select_transport(native_voice: Option<bool>) -> CallTransport {
    match native_voice {
        Some(false) => CallTransport::LiveKitOnly,
        _ => CallTransport::Dual,
    }
}

/// Join the call in a SPECIFIC voice channel (spawning its serve
/// loop), or hand back the session already running for it. The
/// transport is selected by the channel's native view: a channel
/// core can't see as Voice is hosted LiveKit-only rather than
/// refused. The Err string is user-facing.
pub async fn ensure_joined_channel(
    bot: &VectorBot,
    ctx: &Arc<Ctx>,
    text_chat_id: &str,
    voice_channel_id: &str,
) -> Result<Arc<CallShared>, String> {
    if let Some(existing) = ctx.voice.sessions.lock().unwrap().get(voice_channel_id).cloned() {
        return Ok(existing);
    }
    {
        let mut joining = ctx.voice.joining.lock().unwrap();
        if !joining.insert(voice_channel_id.to_string()) {
            return Err("Already halfway in the door — give me a second.".to_string());
        }
    }
    let transport = select_transport(crate::livekit::keys::channel_native_voice(voice_channel_id));
    let joined = match transport {
        CallTransport::Dual => Some(bot.channel(voice_channel_id).join_voice().await),
        CallTransport::LiveKitOnly => {
            info!(
                "🎙️ {voice_channel_id} has no native voice view — hosting the call LiveKit-only"
            );
            None
        }
    };
    ctx.voice.joining.lock().unwrap().remove(voice_channel_id);
    let call = match joined {
        Some(joined) => Some(Arc::new(
            joined.map_err(|e| format!("Couldn't get into the call: {e}"))?,
        )),
        None => None,
    };
    let shared = Arc::new(CallShared {
        voice_channel_id: voice_channel_id.to_string(),
        text_chat_id: text_chat_id.to_string(),
        call,
        stop: AtomicBool::new(false),
        voice_muted: AtomicBool::new(false),
        started_ms: crate::util::now_ms(),
        speaking_until_ms: AtomicU64::new(0),
        interrupted: AtomicBool::new(false),
        bargein: Mutex::new(BargeInDetector::from_env()),
    });
    ctx.voice
        .sessions
        .lock()
        .unwrap()
        .insert(voice_channel_id.to_string(), shared.clone());
    info!("🎙️ joined voice in {} (summoned from {})", shared.voice_channel_id, text_chat_id);
    // The LiveKit leg joins alongside  — and for a LiveKit-only call it IS the call.
    // Fire-and-forget and failure-isolated either way.
    crate::livekit::start_leg(bot.clone(), ctx.clone(), shared.clone());
    tokio::spawn(serve(bot.clone(), ctx.clone(), shared.clone()));
    Ok(shared)
}

/// The `!join` / `!leave` / natural-trigger handler. Returns the
/// (casual, in-voice) text ack; errors read differently from acks.
pub async fn handle_command(
    bot: &VectorBot,
    ctx: &Arc<Ctx>,
    cmd: VoiceCmd,
    chat_id: &str,
    author: Option<&str>,
    is_group: bool,
) -> String {
    if !enabled() {
        return "Voice playback is switched off right now (LYRA_VOICE=off).".to_string();
    }
    match cmd {
        VoiceCmd::Join => {
            if !is_group {
                return "Voice calls live in community channels — say the word in a server channel and I'll hop in.".to_string();
            }
            if ctx.voice.session_for_text_chat(chat_id).is_some() {
                return "Already in here 🎙️ — tell me what to play in text.".to_string();
            }
            // A join asked from ANY channel of the community
            // : resolve which call is worth
            // joining — the requester's own above all — instead
            // of only making sense in a voice channel's own chat.
            match resolve_join_for(bot, ctx, chat_id, author).await {
                JoinResolution::Join(voice_channel_id) => {
                    match ensure_joined_channel(bot, ctx, chat_id, &voice_channel_id).await {
                        Ok(_) => {
                            "🎙️ Hopping in — tell me what to play in text.".to_string()
                        }
                        Err(e) => e,
                    }
                }
                JoinResolution::AlreadyIn(name) => format!(
                    "Already in a call in {name} 🎙️ — I'm there, not here. Say my name in that call and talk to me."
                ),
                JoinResolution::AskWhich(names) => format!(
                    "People are in a few calls right now — {}. Hop into the one you want me in and ask again, and I'll come to you.",
                    names.join(", ")
                ),
                JoinResolution::NobodyInCall => {
                    "Nobody's in a call right now — hop into a voice channel first, then ask me to join."
                        .to_string()
                }
                JoinResolution::NoVoiceChannels => {
                    "I can't find a voice channel in this server — is one set up?".to_string()
                }
            }
        }
        VoiceCmd::Leave => match ctx.voice.session_for_text_chat(chat_id) {
            Some(shared) => {
                shared.stop.store(true, Ordering::Relaxed);
                "👋 Aight, I'm out — holler if you need me back in.".to_string()
            }
            None => "I'm not in a call right now — nothing to leave.".to_string(),
        },
    }
}

/// Ask a session to end (spoken "leave the call"): the serve loop
/// performs the leave itself.
pub fn request_leave(shared: &CallShared) {
    shared.stop.store(true, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// The serve loop — Lyra NEVER listens: no SDK listen(), no transcription.
// The task only holds the session open until leave / call end, then tears
// down the player and both transports.
// ---------------------------------------------------------------------------

async fn serve(bot: VectorBot, ctx: Arc<Ctx>, shared: Arc<CallShared>) {
    loop {
        if shared.stop.load(Ordering::Relaxed) { break; }
        if let Some(call) = &shared.call { if call.ended() { break; } }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    music::stop_player(&ctx, &shared.voice_channel_id);
    crate::livekit::stop_leg(&shared.voice_channel_id);
    if let Some(call) = &shared.call {
        call.hush();
        vector_sdk::vector_core::calls::voice::leave_channel(&shared.voice_channel_id).await;
    }
    ctx.voice.sessions.lock().unwrap().remove(&shared.voice_channel_id);
    info!("🎙️ left voice in {}", shared.voice_channel_id);
    let _ = bot;
}
