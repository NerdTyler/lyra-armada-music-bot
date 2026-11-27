//! Persistence for Lyra's parked remove disambiguations.
use std::collections::HashMap;
use std::path::PathBuf;
fn file(data_dir: &str, name: &str) -> PathBuf { PathBuf::from(data_dir).join(name) }
pub fn load_pending_remove(data_dir: &str) -> HashMap<String, Vec<(String, String)>> {
    std::fs::read_to_string(file(data_dir, "pending_remove.json"))
        .ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}
pub fn save_pending_remove(data_dir: &str, map: &HashMap<String, Vec<(String, String)>>) {
    if let Ok(t) = serde_json::to_string(map) { let _ = std::fs::write(file(data_dir, "pending_remove.json"), t); }
}
