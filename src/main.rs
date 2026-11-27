//! Lyra — a music bot for Armada (Nostr / LiveKit) voice rooms.
//!
//! MUSIC ONLY, TEXT ONLY: no LLM brain, no Whisper, no listening or
//! transcription, no TTS. Lyra joins a voice channel only to play
//! audio out (yt-dlp + ffmpeg -> 48 kHz PCM through a VoiceCall /
//! LiveKit pipe). Commands are text: conversational forms + `!`
//! backstops. On a music session start she can summon a voice
//! bridge bot once (see music.rs).

mod bargein;
mod livekit;
mod music;
mod state;
mod util;
mod voice;
mod web;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use env_logger::Env;
use log::{info, warn};
use vector_sdk::nostr::{FromBech32, PublicKey};
use vector_sdk::{BotEvent, IncomingMessage, VectorBot};

pub struct LyraConfig {
    pub data_dir: String,
    /// Received-message log file, cleared daily by the host timer
    /// (2026-11-24: "Log the messages clear daily").
    pub msg_log_path: String,
    pub secret_key: Option<String>,
    pub bot_name: String,
    pub bot_about: String,
    pub bot_avatar: String,
    pub bot_banner: String,
    pub invite_policy: String,
    pub invite_whitelist: Vec<String>,
    /// A peer music bot's npub (conflict rule in music.rs). Empty = rule off.
    pub peer_npub: String,
}

pub struct Ctx {
    pub cfg: LyraConfig,
    pub bot_npub: String,
    pub bot_hex: String,
    pub peer_npub: String,
    pub voice: Arc<voice::VoiceHub>,
    pub pending_remove: Mutex<HashMap<String, Vec<(String, String)>>>,
    pub started_ms: u64,
}

const HELP_TEXT: &str = r#"I'm Lyra 🎵 — the music bot here. Text only: tell me in this channel's chat and I'll play it in the voice call.

• "lyra play <YouTube link>" / !play <link> — play that video's audio
• "play <song name>" / !play <song> — first YouTube hit for it
• "play some country music" / "play lofi" — a genre/mood keeps rolling: I queue a batch of tracks
• YouTube playlist links queue the whole playlist, in order (up to 50 tracks)
• "what's playing" / !queue — what's on and what's next
• "remove <title> from the queue" / !remove <title> — drop a queued song (never the one playing; if several match I'll ask which)
• !skip — next track · !stop — stop and clear the queue
• !vol 50 — set my volume (0–100; I have a hard cap so I can never drown out the call) · "turn it down" / "louder" / "turn it down a little" work too · !vol — see my level
• "join the call" / !join — I hop into voice · "leave the call" / !leave — I'm out

When music starts I pull Janus into the call too, so the Discord side hears it. I don't listen or talk in voice — text is how you drive me."#;

/// UTC timestamp "2026-11-24T20:38:39Z" for a unix-epoch second count
/// (civil-from-days conversion; no chrono dependency in this tree).
fn iso_from_secs(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (hh, mm, ss) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

/// Append one received message to the daily-cleared message log
/// (2026-11-24: "Log the messages clear daily"). The file is
/// truncated daily by lyra-logclear.timer on the host. Best-effort:
/// a log failure must never break message handling.
fn log_message_file(path: &str, chat_id: &str, is_group: bool, author: Option<&str>, text: &str) {
    use std::io::Write;
    let snippet: String = text.chars().take(120).collect::<String>().replace(['\n', '\r'], " ");
    let line = format!(
        "{} chat={} group={} from={} text={}\n",
        iso_from_secs(util::now_secs()),
        chat_id,
        is_group,
        author.unwrap_or("?"),
        snippet
    );
    if let Some(dir) = std::path::Path::new(path).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = f.write_all(line.as_bytes());
    }
}

/// Help trigger (widened 2026-11-24, mirroring the reference bot's help handling):
/// exact !help / !commands anywhere; bare "help" after vocative +
/// politeness stripping — trigger_normalize already strips a leading
/// "lyra", so "lyra help" (and plain "help") counts in groups too.
fn is_help_request(normalized: &str) -> bool {
    let polite = web::strip_politeness(normalized);
    normalized == "!help"
        || normalized == "!commands"
        || polite == "help"
        || matches!(polite, "what can you do" | "what are your commands")
}

fn env_opt(key: &str) -> Option<String> {
    std::env::var(key).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}
fn env_str(key: &str, default: &str) -> String { env_opt(key).unwrap_or_else(|| default.to_string()) }
fn env_list(key: &str) -> Vec<String> {
    env_opt(key).map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()).unwrap_or_default()
}
fn unescape(s: &str) -> String { s.replace("\\n", "\n").replace("\\t", "\t") }

/// Lenient .env loader (a simple hand-rolled pattern):
/// bad lines are skipped, real env vars win.
fn load_env_file() {
    let Ok(contents) = std::fs::read_to_string(".env") else { return };
    for raw in contents.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let Some((key, value)) = line.split_once('=') else { continue };
        let key = key.trim();
        if key.is_empty() || std::env::var_os(key).is_some() { continue; }
        let value = value.trim();
        let value = match value.as_bytes() {
            [b'"', .., b'"'] | [b'\'', .., b'\''] => &value[1..value.len() - 1],
            _ => value,
        };
        std::env::set_var(key, value);
    }
}

fn load_config() -> LyraConfig {
    load_env_file();
    let data_dir = env_str("DATA_DIR", "data");
    // Default message log: <data_dir>/../logs/messages.log — on the
    // reference deployment that is ~/lyra/logs/messages.log.
    // MSG_LOG_PATH overrides.
    let msg_log_path = env_opt("MSG_LOG_PATH").unwrap_or_else(|| {
        let parent = std::path::Path::new(&data_dir)
            .parent()
            .map(|p| p.to_path_buf())
            .filter(|p| !p.as_os_str().is_empty());
        match parent {
            Some(p) => p.join("logs").join("messages.log").to_string_lossy().into_owned(),
            None => format!("{data_dir}/logs/messages.log"),
        }
    });
    LyraConfig {
        data_dir,
        msg_log_path,
        secret_key: env_opt("VECTOR_NSEC").or_else(|| env_opt("VECTOR_SECRET_KEY")),
        bot_name: env_str("BOT_NAME", "Lyra"),
        bot_about: unescape(&env_str("BOT_ABOUT", "Lyra — music bot. Text me a song in a server channel and I'll play it in the voice call.")),
        bot_avatar: env_str("BOT_AVATAR", ""),
        bot_banner: env_str("BOT_BANNER", ""),
        invite_policy: env_str("INVITE_POLICY", "public"),
        invite_whitelist: env_list("INVITE_WHITELIST"),
        peer_npub: env_opt("PEER_BOT_NPUB").or_else(|| env_opt("CHRIS_NPUB")).unwrap_or_default(),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    env_logger::Builder::from_env(Env::default().default_filter_or("info")).init();
    let cfg = load_config();

    // Identity: explicit key wins; otherwise the SDK loads — or, on
    // first run, mints and persists — a stable identity under
    // <data_dir>/identity.nsec. On the reference deployment the key
    // is minted on the host by a first run there and never leaves it.
    let mut builder = VectorBot::builder().data_dir(&cfg.data_dir);
    if let Some(key) = &cfg.secret_key {
        builder = builder.key(key.clone());
    }
    builder = match cfg.invite_policy.to_ascii_lowercase().as_str() {
        "whitelist" => builder.whitelist(cfg.invite_whitelist.clone()),
        "manual" => builder,
        _ => builder.public(),
    };
    let bot = builder.build().await?;
    let bot_npub = bot.npub().to_string();
    info!("🎵 Lyra online as {bot_npub}");

    match bot.update_profile(&cfg.bot_name, &cfg.bot_avatar, &cfg.bot_banner, &cfg.bot_about).await {
        Ok(()) => info!("📇 Published profile as '{}'", cfg.bot_name),
        Err(e) => warn!("Failed to publish profile: {e}"),
    }

    let bot_hex = PublicKey::from_bech32(&bot_npub)?.to_hex();
    let pending0 = state::load_pending_remove(&cfg.data_dir);
    let voice_hub = voice::VoiceHub::new(&cfg.data_dir);
    let ctx = Arc::new(Ctx {
        peer_npub: cfg.peer_npub.clone(),
        cfg,
        bot_npub,
        bot_hex,
        voice: Arc::new(voice_hub),
        pending_remove: Mutex::new(pending0),
        started_ms: util::now_ms(),
    });

    // Daily-cleared received-message log: make sure the file exists
    // from first boot so the host timer has something to truncate.
    if let Some(dir) = std::path::Path::new(&ctx.cfg.msg_log_path).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::OpenOptions::new().create(true).append(true).open(&ctx.cfg.msg_log_path);
    info!("📨 message log: {} (cleared daily)", ctx.cfg.msg_log_path);

    // Collect any temp download dirs a previous run died in the
    // middle of (downloaded videos are deleted after use; a hard
    // kill is the one exit path that can't clean up after itself).
    let swept = music::sweep_stale_download_dirs();
    if swept > 0 {
        info!("🧹 swept {swept} stale music temp dir(s) from a previous run");
    }

    if !music::ytdlp_available().await {
        warn!("🎵 yt-dlp not on PATH — music commands will decline until it's installed");
    } else {
        info!("🎵 yt-dlp present; music ready (text commands only)");
    }
    info!(
        "🔊 output level {}% (standing cap LYRA_OUTPUT_GAIN={:.2}; !vol adjusts it live)",
        music::current_level_pct(),
        music::output_gain()
    );

    info!("Connecting…");
    bot.on_event(move |bot, event| {
        let ctx = ctx.clone();
        async move {
            match event {
                BotEvent::Message(msg) => handle_message(bot, msg, ctx).await,
                BotEvent::Ready { communities } => {
                    info!("✅ Lyra subscribed and listening ({communities} communities)");
                    for community in bot.communities().await {
                        let channels = community.channels().await;
                        info!("🏘  community {} — {} channel(s)", &community.id()[..8.min(community.id().len())], channels.len());
                        for ch in &channels {
                            info!("   #{} ({})", ch.name(), if ch.is_private() { "private" } else { "public" });
                        }
                    }
                }
                _ => {}
            }
        }
    }).await?;
    Ok(())
}

async fn reply(msg: &IncomingMessage, text: &str) {
    let result = if msg.is_group {
        msg.reply(text).await.map(|_| ())
    } else {
        msg.channel().send(text).await.map(|_| ())
    };
    if let Err(e) = result {
        warn!("Failed to send reply to {}: {e}", msg.chat_id);
    }
}

async fn handle_message(bot: VectorBot, msg: IncomingMessage, ctx: Arc<Ctx>) {
    if msg.is_mine() { return; }
    let text = msg.text().trim().to_string();
    if text.is_empty() { return; }
    let chat_id = msg.chat_id.clone();
    let is_group = msg.is_group;
    let author = msg.message.npub.clone();

    // Receipt visibility: journal line + the daily-cleared message log
    // file, so "did she even hear me?" is never a guessing game again.
    info!("📨 {chat_id} (group={is_group}) from {}: {:.80}", author.as_deref().unwrap_or("?"), text);
    log_message_file(&ctx.cfg.msg_log_path, &chat_id, is_group, author.as_deref(), &text);

    // Help — NO-SPAM rule (2026-11-24): in a server channel the
    // full list goes to the author's DMs and the channel gets ONE
    // short line; in a DM the full list replies as before. A failed
    // DM is logged, never a fallback dump into the channel.
    let normalized = web::trigger_normalize(&text);
    if is_help_request(&normalized) {
        if is_group {
            reply(&msg, "I'm Lyra 🎵 — give me a song here and I'll play it in the call. Full command list sent to your DMs.").await;
            match author.as_deref() {
                Some(npub) => {
                    if let Err(e) = bot.dm(npub).send(HELP_TEXT).await {
                        warn!("Failed to DM help list to {npub}: {e}");
                    }
                }
                None => warn!("help requested in {chat_id} but author npub unknown; help DM skipped"),
            }
        } else {
            reply(&msg, HELP_TEXT).await;
        }
        return;
    }

    // Join / leave.
    if let Some(cmd) = voice::parse_voice_command(&text).or_else(|| voice::detect_voice_command(&text)) {
        let r = voice::handle_command(&bot, &ctx, cmd, &chat_id, author.as_deref(), is_group).await;
        info!("🎙️ voice command handled in {chat_id}");
        reply(&msg, &r).await;
        return;
    }

    // Parked remove disambiguation answer.
    if let Some(r) = music::resolve_pending_remove(&ctx, &chat_id, &text, true) {
        reply(&msg, &r).await;
        return;
    }

    // Music commands: the established detector first, then the
    // addressed layer (@-mention forms like "nostr:<npub> play
    // country music" and addressed bare imperatives — 2026-11-24).
    if let Some(cmd) = music::detect_play_command(&text)
        .or_else(|| music::detect_addressed_command(&text, &ctx.bot_npub))
    {
        let r = music::handle_music_command(&bot, &ctx, cmd, &chat_id, is_group, author.as_deref()).await;
        info!("🎵 music command handled in {chat_id}");
        reply(&msg, &r).await;
        return;
    }

    // Everything else: Lyra is not a chat bot. In a DM, nudge once
    // toward the commands; in groups, stay silent.
    if !is_group {
        reply(&msg, "I'm Lyra, the music bot — I only do music. Say !help for my commands, and use me in a server channel to play songs in a voice call.").await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_timestamps_format() {
        assert_eq!(iso_from_secs(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_from_secs(1_735_689_600), "2025-01-01T00:00:00Z");
        assert_eq!(iso_from_secs(1_764_016_719), "2025-11-24T20:38:39Z");
    }

    #[test]
    fn help_trigger_is_wide_but_not_greedy() {
        let n = |s: &str| web::trigger_normalize(s);
        assert!(is_help_request(&n("!help")));
        assert!(is_help_request(&n("!commands")));
        assert!(is_help_request(&n("help")));
        assert!(is_help_request(&n("Lyra help")));
        assert!(is_help_request(&n("hey lyra, help!")));
        assert!(is_help_request(&n("what can you do")));
        assert!(!is_help_request(&n("play help by the beatles")));
        assert!(!is_help_request(&n("help me play a song")));
        assert!(!is_help_request(&n("play some country music")));
    }
}
