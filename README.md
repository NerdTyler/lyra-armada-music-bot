# Lyra — a music bot for Armada voice rooms

Lyra is a music bot for **Armada** — the Nostr-based chat platform
whose voice channels run on a LiveKit SFU with end-to-end-encrypted
frames (plus a native SDK/Iroh transport). She lives in a community's
text channels, takes song requests as ordinary chat messages, joins
the voice call, and plays the music. That's all she does: **music
only, text only** — no LLM, no transcription, no listening, no TTS.
She joins voice for one reason: to play audio out.

Audio comes from YouTube via `yt-dlp` + `ffmpeg`, decoded to 48 kHz
PCM and published into the call. Downloaded files are **deleted
after use** (a temp dir per track, swept on startup in case a run
died mid-track).

## Features

- **Play anything three ways.** A YouTube link plays that video's
  audio; a song name plays the first YouTube hit; a genre or mood
  ("play some country music", "play lofi") queues a rolling batch
  of tracks. YouTube playlist links queue the whole playlist, in
  order, up to **50 tracks**.
- **Queue controls.** `!queue` shows what's on and what's next,
  `!skip` moves on, `!stop` stops and clears, and `!remove <title>`
  drops a queued song (never the one playing; if several match she
  asks which).
- **Conversational commands.** Address her and talk like a person:
  "@Lyra play country music", "lyra skip", "what's playing". The
  matchers are deliberately tight — a message must be addressed to
  her and carry a clear intent — so ordinary room chatter never
  fires a command. The `!` forms stay as backstops.
- **A standing output cap.** Lyra broadcasts at
  `LYRA_OUTPUT_GAIN` (default 0.80) so she can never drown out
  people talking. `!vol 50` sets her level live, mid-track;
  "turn it down" / "louder" / "turn it down a little" step it;
  every path is hard-clamped at the cap — the cap is a ceiling,
  never a boost.
- **Bridge auto-summon.** When a music session starts, Lyra can
  summon a voice bridge bot (e.g. Janus, the Discord↔Armada bridge)
  into the call once per session, so listeners on the other platform
  hear the music too. Set `JANUS_NPUB` to enable the presence check;
  `LYRA_JANUS=off` disables the summon.
- **Conflict rule.** If a peer music bot (`PEER_BOT_NPUB`) is
  already playing in the call, Lyra won't double-play over it.
- **Quiet in channels.** Per-track "now playing" posts are not
  spammed into chat — status lives behind `!queue`. In a group
  channel, `!help` answers with one short line and sends the full
  command list to the requester's DMs.
- **Receipt logging.** Every message she receives is journaled and
  appended to a message log file (the host clears it daily), so
  "did she even hear me?" is never a guessing game.

## Commands

| Say | Or type | She does |
| --- | --- | --- |
| "lyra play \<link\>" | `!play <link>` | play that video's audio |
| "play \<song name\>" | `!play <song>` | first YouTube hit for it |
| "play some country music" | `!play lofi` | queue a genre/mood batch |
| — | `!play <playlist link>` | queue the playlist (up to 50) |
| "what's playing" | `!queue` | what's on and what's next |
| "skip" | `!skip` | next track |
| "stop" | `!stop` | stop and clear the queue |
| "remove \<title\> from the queue" | `!remove <title>` | drop a queued song |
| "turn it down" / "louder" | `!vol 50` | step or set her volume (cap-clamped) |
| — | `!vol` | report her current level |
| "join the call" | `!join` | hop into voice |
| "leave the call" | `!leave` | leave voice |
| "lyra help" | `!help` | command list (by DM in group channels) |

## Setup

Requirements: a Rust toolchain, and `yt-dlp` + `ffmpeg` on `PATH`
at runtime.

```sh
cargo build --release
cp lyra.env.example lyra.env   # fill in your values; chmod 600
./target/release/lyra-music-bot
```

Configuration is entirely environment variables (a `./lyra.env`
file is loaded if present; real environment wins). See
[`lyra.env.example`](lyra.env.example) for the full list. The
important ones:

- **Identity.** Set `VECTOR_NSEC` (or `VECTOR_SECRET_KEY`) to run
  as an existing Nostr identity, or leave both unset: on first run
  the SDK mints a stable identity and persists it as
  `<DATA_DIR>/identity.nsec`. **That file is a private key** — it
  lives only on the host, never in this repo.
- `DATA_DIR` — SDK state dir (default `./data`).
- `INVITE_POLICY` — `public` (auto-accept community invites),
  `whitelist` (with `INVITE_WHITELIST`), or `manual`.
- `BOT_NAME` / `BOT_ABOUT` / `BOT_AVATAR` / `BOT_BANNER` — the
  profile she publishes.
- `LYRA_OUTPUT_GAIN` — the standing cap, in (0, 1]; default 0.80.
- `JANUS_NPUB`, `PEER_BOT_NPUB` — other bots' public npubs for the
  auto-summon and conflict rules. Both optional.

Run her under systemd (`EnvironmentFile=` pointing at your env
file) or any supervisor; she is a single long-lived process.

## Notes

- YouTube audio via yt-dlp is a terms-of-service gray area; Lyra is
  built for small, private communities.
- A few `CHRIS_*` environment names are still honored as legacy
  aliases for the corresponding `LYRA_*` / `PEER_BOT_NPUB`
  variables, from the codebase Lyra was forked from. The primary
  names are the documented ones.

## License

MIT — see [LICENSE](LICENSE).
