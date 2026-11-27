//! The LiveKit leg of Lyra's voice: a second, independent
//! transport for the same calls the Iroh leg serves, for
//! members whose clients speak LiveKit (Armada web) instead of
//! the native mesh. the operator's call (2026-11-21): simulcast to
//! BOTH transports from the start — "solve the solution ahead
//! of time and ensure vector users can also call the reference bot too."
//!
//! Shape of the leg:
//! - [`keys`] resolves the channel's CORD-07 key set from
//!   the reference bot's existing community membership (the vendored core
//!   exposes everything through the SDK facade — see keys.rs).
//! - [`broker`] runs the §2 grant flow against a broker
//!   (default `https://av.armada.buzz`, chosen by the §5
//!   rendezvous when live presence names others).
//! - [`presence`] heartbeats the reference bot's brokered presence —
//!   without it he is connected but silently inaudible — and
//!   observes everyone else's, building the identity map.
//! - [`room`] runs the WebRTC session: publish Lyra's music +
//!   music (one fan-out stream, E2EE per [`cryptor`]), receive
//!   everyone else, transcribe, and feed the SAME transcript
//!   pipeline the Iroh leg uses.
//! - [`dedupe`] guarantees a human audible on both legs is
//!   stored and answered once.
//!
//! Failure isolation is absolute: the leg is spawned per call,
//! every error is logged and ends (or retries) the LEG only,
//! and `LYRA_LIVEKIT=off` disables it entirely.

pub mod broker;
pub mod cryptor;
pub mod dedupe;
pub mod keys;
pub mod presence;
pub mod room;
pub mod segment;
pub mod signal;

use log::{info, warn};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::sync::mpsc;
use vector_sdk::nostr::PublicKey;
use vector_sdk::VectorBot;

use crate::voice::CallShared;
use crate::Ctx;

use dedupe::UtteranceDedupe;
use presence::ObservedRoom;

/// One outbound item for a session's publisher.
pub enum OutItem {
    /// A whole PCM buffer (48 kHz mono) to play, tagged so a
    /// speech hush can drop speech without touching music.
    Pcm { pcm: Vec<i16>, music: bool },
    /// Drop queued speech (the mute hush); music keeps playing.
    FlushSpeech,
    /// Drop everything queued (stop / skip / leave).
    FlushAll,
}

/// Live state for one channel's LiveKit leg.
pub struct LkSession {
    pub stop: Arc<AtomicBool>,
    pub dedupe: Arc<Mutex<UtteranceDedupe>>,
    /// Presence observation for this channel: the identity map
    /// (member↔SFU identity, the dedupe substrate) + the broker
    /// origins live presence names (the rendezvous record).
    pub observed: Arc<ObservedRoom>,
    out_tx: mpsc::UnboundedSender<OutItem>,
}

fn sessions() -> &'static Mutex<HashMap<String, Arc<LkSession>>> {
    static SESSIONS: OnceLock<Mutex<HashMap<String, Arc<LkSession>>>> = OnceLock::new();
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn session_for(channel: &str) -> Option<Arc<LkSession>> {
    sessions().lock().unwrap().get(channel).cloned()
}

/// The kill switch: `LYRA_LIVEKIT=off` → Iroh-only mode.
pub fn enabled() -> bool {
    std::env::var("LYRA_LIVEKIT").map(|v| v.trim().to_lowercase() != "off").unwrap_or(true)
}

/// Start the leg for a call that just came up (called from
/// `voice::ensure_joined` right after the Iroh session is
/// registered). Fire-and-forget: the supervisor task owns the
/// leg's whole lifecycle and can only ever hurt itself.
pub fn start_leg(bot: VectorBot, ctx: Arc<Ctx>, shared: Arc<CallShared>) {
    if !enabled() {
        return;
    }
    let channel = shared.voice_channel_id.clone();
    let (out_tx, out_rx) = mpsc::unbounded_channel::<OutItem>();
    let session = Arc::new(LkSession {
        stop: Arc::new(AtomicBool::new(false)),
        dedupe: Arc::new(Mutex::new(UtteranceDedupe::new())),
        observed: Arc::new(ObservedRoom::new()),
        out_tx,
    });
    {
        let mut map = sessions().lock().unwrap();
        if map.contains_key(&channel) {
            return; // a leg is already running for this call
        }
        map.insert(channel.clone(), Arc::clone(&session));
    }
    info!("🎙️ [livekit] leg starting for voice in {channel}");
    tokio::spawn(supervise(bot, ctx, shared, session, out_rx));
}

/// The cross-transport dedupe for a channel's call, when a
/// LiveKit session exists for it. The Iroh path consults the
/// same instance (via voice::process_transcript), which is what
/// makes a both-legs speaker land exactly once.
pub fn dedupe_for(channel: &str) -> Option<Arc<Mutex<UtteranceDedupe>>> {
    session_for(channel).map(|s| Arc::clone(&s.dedupe))
}

/// Stop a channel's leg (called from the Iroh serve teardown —
/// leaving the call leaves both transports).
pub fn stop_leg(channel: &str) {
    if let Some(session) = sessions().lock().unwrap().remove(channel) {
        session.stop.store(true, Ordering::Relaxed);
        info!("🎙️ [livekit] leg stopping for voice in {channel}");
    }
}

/// Fan-out: hand a PCM buffer to the channel's LiveKit leg, if
/// one is live. Speech gate decisions were already made by the
/// caller — this only forwards.
pub fn feed(channel: &str, pcm: Vec<i16>, music: bool) {
    if let Some(session) = session_for(channel) {
        let _ = session.out_tx.send(OutItem::Pcm { pcm, music });
    }
}

/// Flush queued outbound audio on the LiveKit leg (the twin of
/// the Iroh leg's `flush_outbound`).
pub fn flush(channel: &str, all: bool) {
    if let Some(session) = session_for(channel) {
        let _ = session.out_tx.send(if all { OutItem::FlushAll } else { OutItem::FlushSpeech });
    }
}

/// The supervisor: connect → run → (rekey: rejoin at once |
/// failure: back off, give up after 3 | stopped: exit). Owns
/// the per-attempt side tasks (presence heartbeat + observer +
/// mute mirror) and the outbound relay into the live room.
async fn supervise(
    bot: VectorBot,
    ctx: Arc<Ctx>,
    shared: Arc<CallShared>,
    session: Arc<LkSession>,
    mut out_rx: mpsc::UnboundedReceiver<OutItem>,
) {
    let channel = shared.voice_channel_id.clone();
    let author = PublicKey::from_hex(&ctx.bot_hex).ok();

    // Relay: the session queue is created once, rooms come and
    // go (rekeys) — forward into whichever room is live.
    let room_slot: Arc<Mutex<Option<mpsc::UnboundedSender<OutItem>>>> = Arc::new(Mutex::new(None));
    {
        let room_slot = Arc::clone(&room_slot);
        let stop = Arc::clone(&session.stop);
        tokio::spawn(async move {
            while let Some(item) = out_rx.recv().await {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let target = room_slot.lock().unwrap().clone();
                if let Some(tx) = target {
                    let _ = tx.send(item);
                }
            }
        });
    }

    let mut failures = 0u32;
    while !session.stop.load(Ordering::Relaxed) {
        let keys = match keys::resolve_channel_keys(&channel) {
            Ok(k) => Arc::new(k),
            Err(e) => {
                warn!("🎙️ [livekit] cannot resolve channel keys for {channel}: {e:#}");
                failures += 1;
                if failures >= 3 || !backoff(&session).await {
                    break;
                }
                continue;
            }
        };

        // Rendezvous (§5): learn who is live from presence, then
        // pick; nobody observed → our default broker.
        {
            let transport = vector_sdk::vector_core::community::transport::LiveTransport::new();
            let _ = presence::observe_once(&transport, &keys, &session.observed).await;
        }
        let observed_brokers = session.observed.brokers.lock().unwrap().clone();
        let broker_origin = broker::pick_broker(
            &room_bytes(&keys.room),
            &observed_brokers,
            &broker::default_broker(),
        );
        if !broker::probe_broker(&broker_origin).await {
            warn!("🎙️ [livekit] broker {broker_origin} did not answer the probe; trying the grant anyway");
        }
        let grant = match broker::fetch_grant(&keys.voice_keys, &broker_origin, &keys.room).await {
            Ok(g) => g,
            Err(e) => {
                warn!("🎙️ [livekit] grant from {broker_origin} failed: {e:#}");
                failures += 1;
                if failures >= 3 || !backoff(&session).await {
                    break;
                }
                continue;
            }
        };
        info!("🎙️ [livekit] grant ok from {broker_origin}: identity {}", grant.identity);

        // Per-attempt side tasks: presence heartbeat (the
        // audibility load-bearer), presence observer, and a
        // mirror of the call's mute flag for the heartbeat.
        let mut side_tasks = Vec::new();
        if let Some(author) = author {
            let muted_flag = Arc::new(AtomicBool::new(shared.voice_muted.load(Ordering::Relaxed)));
            {
                let muted_flag = Arc::clone(&muted_flag);
                let shared = Arc::clone(&shared);
                let stop = Arc::clone(&session.stop);
                side_tasks.push(tokio::spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        muted_flag.store(shared.voice_muted.load(Ordering::Relaxed), Ordering::Relaxed);
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    }
                }));
            }
            side_tasks.push(tokio::spawn(presence::run_heartbeat(
                Arc::clone(&keys),
                author,
                grant.identity.clone(),
                broker_origin.clone(),
                muted_flag,
                Arc::clone(&session.stop),
            )));
        } else {
            warn!("🎙️ [livekit] bot pubkey unparsable — presence heartbeat cannot run; the leg will be inaudible");
        }
        side_tasks.push(tokio::spawn(presence::run_observer(
            Arc::clone(&keys),
            Arc::clone(&session.observed),
            Arc::clone(&session.stop),
        )));

        let (room_tx, room_rx) = mpsc::unbounded_channel::<OutItem>();
        *room_slot.lock().unwrap() = Some(room_tx);
        let end = room::run_room(
            bot.clone(),
            Arc::clone(&ctx),
            Arc::clone(&shared),
            Arc::clone(&keys),
            grant.url.clone(),
            grant.token.clone(),
            grant.identity.clone(),
            Arc::clone(&session),
            room_rx,
        )
        .await;
        *room_slot.lock().unwrap() = None;
        for task in side_tasks {
            task.abort();
        }

        match end {
            room::RoomEnd::Stopped => break,
            room::RoomEnd::Rekey => {
                failures = 0;
                info!("🎙️ [livekit] rejoining after rekey");
            }
            room::RoomEnd::Failed(e) => {
                warn!("🎙️ [livekit] room session failed: {e:#}");
                failures += 1;
                if failures >= 3 {
                    warn!("🎙️ [livekit] giving up on the LiveKit leg for {channel} after {failures} failures (Iroh leg unaffected)");
                    break;
                }
                if !backoff(&session).await {
                    break;
                }
            }
        }
    }
    sessions().lock().unwrap().remove(&channel);
    info!("🎙️ [livekit] leg ended for voice in {channel}");
}

/// ~5 s between retries, in slices so a stop lands promptly.
/// Returns false when the leg was stopped during the wait.
async fn backoff(session: &LkSession) -> bool {
    for _ in 0..20 {
        if session.stop.load(Ordering::Relaxed) {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    !session.stop.load(Ordering::Relaxed)
}

/// The room name is the voice key's x-only pubkey hex; the §5
/// hash wants the raw 32 bytes.
fn room_bytes(room_hex: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bytes = room_hex.as_bytes();
    if bytes.len() == 64 {
        for i in 0..32 {
            let hi = (bytes[2 * i] as char).to_digit(16);
            let lo = (bytes[2 * i + 1] as char).to_digit(16);
            if let (Some(hi), Some(lo)) = (hi, lo) {
                out[i] = ((hi << 4) | lo) as u8;
            }
        }
    }
    out
}
