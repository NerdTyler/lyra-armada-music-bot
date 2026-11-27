//! Text-trigger helpers for Lyra, forked from the reference bot's web.rs (only the
//! deterministic trigger helpers the music/voice detectors use).

/// after the name: "christopher" never strips.
pub fn strip_vocative(s: &str) -> &str {
    let t = s.trim_start();
    if let Some(r) = strip_bot_name(t) {
        return r;
    }
    for lead in ["hey ", "ok ", "okay ", "yo "] {
        if let Some(rest) = strip_prefix_ci(t, lead) {
            if let Some(r) = strip_bot_name(rest) {
                return r;
            }
        }
    }
    t
}


/// join the call later") never fire a trigger meant for the bot.
pub fn trigger_normalize(text: &str) -> String {
    let stripped = strip_vocative(text.trim());
    let lower = stripped.trim().to_lowercase();
    lower.trim_end_matches(|c| matches!(c, '.' | '!' | '?' | ',' | ' ')).to_string()
}


/// reduce to "join the call".
pub fn strip_politeness(normalized: &str) -> &str {
    let mut s = normalized;
    loop {
        let mut stripped = false;
        for prefix in ["can you ", "could you ", "would you ", "will you ", "please "] {
            if let Some(rest) = s.strip_prefix(prefix) {
                s = rest;
                stripped = true;
                break;
            }
        }
        if !stripped {
            return s;
        }
    }
}


/// match. Both inputs are expected pre-normalized (lowercase).
pub fn starts_with_phrase(text: &str, phrase: &str) -> bool {
    if text == phrase {
        return true;
    }
    match text.strip_prefix(phrase) {
        Some(rest) => rest.chars().next().map_or(true, |c| !c.is_alphanumeric()),
        None => false,
    }
}


/// non-ASCII lead-in simply never matches.
pub fn match_phrase_ci<'a>(text: &'a str, phrase: &str) -> Option<&'a str> {
    let head = text.get(..phrase.len())?;
    if !head.eq_ignore_ascii_case(phrase) {
        return None;
    }
    let rest = &text[phrase.len()..];
    // A phrase that itself ends in a non-alphanumeric (usually a
    // trailing space) already carries its word boundary.
    if phrase.ends_with(|c: char| !c.is_alphanumeric()) {
        return Some(rest);
    }
    match rest.chars().next() {
        None => Some(rest),
        Some(c) if !c.is_alphanumeric() => Some(rest),
        Some(_) => None,
    }
}


/// [`strip_politeness`] for case-preserved text (see [`match_phrase_ci`]).
pub fn strip_politeness_ci(s: &str) -> &str {
    let mut s = s;
    loop {
        let mut stripped = false;
        for prefix in ["can you ", "could you ", "would you ", "will you ", "please "] {
            if let Some(rest) = strip_prefix_ci(s, prefix) {
                s = rest;
                stripped = true;
                break;
            }
        }
        if !stripped {
            return s;
        }
    }
}


/// Case-insensitive prefix strip that slices the ORIGINAL text.
/// Char-safe: a prefix whose byte length lands inside a multi-byte
/// char (e.g. a 3-byte lead like "yo " against a leading '🔊', 4
/// bytes) simply doesn't match — it must never slice there (that
/// panicked a worker thread on Janus's "🔊 Bridged: ..." message,
/// 2026-11-24).
fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        Some(s[prefix.len()..].trim_start())
    } else {
        None
    }
}



fn strip_bot_name(s: &str) -> Option<&str> {
    // Check the boundary on the RAW remainder — strip_prefix_ci would
    // eat the separating space before we could see it.
    if !s.get(..4).map_or(false, |p| p.eq_ignore_ascii_case("lyra")) {
        return None;
    }
    let rest = &s[4..];
    match rest.as_bytes().first().copied() {
        None => Some(rest),
        Some(b',') | Some(b':') | Some(b'!') => Some(rest[1..].trim_start()),
        Some(c) if c.is_ascii_whitespace() => Some(rest.trim_start()),
        _ => None,
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emoji_leading_text_never_panics() {
        // Regression (2026-11-24): Janus's "🔊 Bridged: ..." message
        // panicked a tokio worker in strip_prefix_ci — the 3-byte
        // leads ("yo ", "ok ") sliced inside the 4-byte emoji.
        let msg = "🔊 Bridged: VC ↔ VC";
        assert_eq!(strip_vocative(msg), msg);
        assert_eq!(trigger_normalize(msg), "🔊 bridged: vc ↔ vc");
        assert_eq!(strip_politeness_ci(msg), msg);
    }

    #[test]
    fn vocative_still_strips() {
        assert_eq!(strip_vocative("yo lyra play something"), "play something");
        assert_eq!(strip_vocative("hey lyra, play something"), "play something");
        assert_eq!(strip_vocative("lyra play something"), "play something");
    }
}
