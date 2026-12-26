//! On-disk storage: one folder per meeting (meeting.json + audio.wav), plus settings.json.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use crate::asr::Backend;
use crate::summarize::{LocalOptions, Provider, Template};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Chunk {
    pub start_s: f64,
    pub end_s: f64,
    pub text: String,
    /// "" when clean; "repetition"/"truncated" when the text is partial.
    #[serde(default)]
    pub flag: String,
    /// Speaker number (1-based, arrival order) when diarization ran.
    #[serde(default)]
    pub speaker: Option<u32>,
    /// Text was corrected by hand.
    #[serde(default)]
    pub edited: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatMsg {
    /// "user" or "assistant"
    pub role: String,
    pub text: String,
    pub created: DateTime<Local>,
    #[serde(default)]
    pub provider: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Output {
    pub id: String,
    pub template_id: String,
    pub template_name: String,
    pub provider: String,
    pub created: DateTime<Local>,
    pub text: String,
}

/// A break in a recording: no audio was captured (laptop asleep, microphone lost), the user
/// paused, or two recordings were joined there.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Gap {
    /// Position in the audio where it happened.
    pub at_s: f64,
    /// Real time that went unrecorded (0 when unknown, e.g. between joined files).
    pub missing_s: f64,
    #[serde(default)]
    pub kind: GapKind,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GapKind {
    /// Audio was lost: the laptop slept or the microphone stopped.
    #[default]
    Lost,
    /// The user paused the recording.
    Paused,
    /// The next of several joined recordings starts here.
    Joined,
    /// A part was cut out of the recording here.
    Cut,
}

impl Gap {
    pub fn lost(at_s: f64, missing_s: f64) -> Self {
        Gap { at_s, missing_s, kind: GapKind::Lost }
    }

    /// How the transcript marks it, e.g. "(recording paused for 03:05)".
    pub fn label(&self) -> String {
        match self.kind {
            GapKind::Lost => format!("(recording gap: {} not recorded)", fmt_ts(self.missing_s)),
            GapKind::Paused => format!("(recording paused for {})", fmt_ts(self.missing_s)),
            GapKind::Joined if self.missing_s >= 1.0 => format!("(next recording part, {} later)", fmt_ts(self.missing_s)),
            GapKind::Joined => "(next recording part)".into(),
            GapKind::Cut => format!("(part cut out: {})", fmt_ts(self.missing_s)),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// The microphone is recording into `recording.wav`.
    Recording,
    /// Audio saved, waiting for TRANSCRIBE (automatic transcription is off, or a join).
    Recorded,
    Transcribing,
    Ready,
    Failed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Meeting {
    pub id: String,
    pub title: String,
    pub created: DateTime<Local>,
    pub source: String,
    pub duration_s: f64,
    pub language: String,
    pub status: Status,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub transcribe_secs: Option<f64>,
    #[serde(default)]
    pub chunks: Vec<Chunk>,
    #[serde(default)]
    pub outputs: Vec<Output>,
    /// Names given to speaker numbers.
    #[serde(default)]
    pub speakers: BTreeMap<u32, String>,
    #[serde(default)]
    pub chat: Vec<ChatMsg>,
    /// The user's own notes, typed in Mahdar or imported. "[mm:ss]" marks a time in the recording.
    #[serde(default)]
    pub notes: String,
    /// Parts of a recording that were not captured.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gaps: Vec<Gap>,
    /// Seconds cut out by trimming (0 = never trimmed). The original audio is kept until
    /// RESTORE ORIGINAL or the meeting is deleted.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub trimmed_s: f64,
    /// Out of the Library list (shown under ARCHIVED); nothing else changes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub archived: bool,
}

impl Meeting {
    pub fn speaker_name(&self, n: u32) -> String {
        self.speakers.get(&n).cloned().unwrap_or_else(|| format!("Speaker {n}"))
    }

    /// Transcript for the minutes writer: "[mm:ss] Speaker: text" per line.
    pub fn transcript_text(&self) -> String {
        self.transcript_between(0.0, f64::INFINITY)
    }

    /// Transcript lines that overlap `from_s..to_s`, in the same format. A break in the
    /// recording (gap, pause, join) is marked before the line it falls in, or the next one.
    pub fn transcript_between(&self, from_s: f64, to_s: f64) -> String {
        let mut lines = Vec::new();
        let mut prev_end = f64::NEG_INFINITY;
        for c in &self.chunks {
            let after = std::mem::replace(&mut prev_end, c.end_s);
            if c.end_s <= from_s || c.start_s >= to_s {
                continue;
            }
            for g in self.gaps.iter().filter(|g| g.at_s >= after && g.at_s < c.end_s) {
                lines.push(format!("[{}] {}", fmt_ts(g.at_s), g.label()));
            }
            let t = crate::asr::clean_text(&c.text);
            if t.is_empty() {
                continue;
            }
            lines.push(match c.speaker {
                Some(n) => format!("[{}] {}: {}", fmt_ts(c.start_s), self.speaker_name(n), t),
                None => format!("[{}] {}", fmt_ts(c.start_s), t),
            });
        }
        lines.join("\n")
    }
}

pub fn fmt_ts(s: f64) -> String {
    let s = s as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
    } else {
        format!("{:02}:{:02}", s / 60, s % 60)
    }
}

/// Short summary for the sidebar.
#[derive(Clone, Debug, Serialize)]
pub struct MeetingSummary {
    pub id: String,
    pub title: String,
    pub created: DateTime<Local>,
    pub duration_s: f64,
    pub status: Status,
    pub n_outputs: usize,
    pub archived: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub model_path: String,
    pub backend: Backend,
    pub language: String,
    pub output_language: String,
    #[serde(deserialize_with = "crate::summarize::provider_or_local")]
    pub provider: Provider,
    #[serde(default)]
    pub custom_templates: Vec<Template>,
    /// Folder to auto-import new recordings from (e.g. the phone's iCloud folder).
    #[serde(default)]
    pub watch_folder: Option<String>,
    /// Names and terms, one per line, given to the minutes writer for correct spelling.
    #[serde(default)]
    pub glossary: String,
    /// Detect speakers when transcribing (needs the diarizer model).
    #[serde(default = "yes")]
    pub speakers: bool,
    #[serde(default)]
    pub diarizer_path: String,
    /// Mahdar Remote: serve the phone UI/API on the network (token-protected).
    #[serde(default)]
    pub remote_enabled: bool,
    #[serde(default = "default_port")]
    pub remote_port: u16,
    #[serde(default)]
    pub remote_token: String,
    /// Watchdog: restart Mahdar after a crash and start it at Windows login.
    #[serde(default)]
    pub watchdog: bool,
    /// Engine for the Brain (tagging and questions across meetings); None = same as `provider`.
    #[serde(default, deserialize_with = "crate::summarize::provider_or_none")]
    pub brain_provider: Option<Provider>,
    /// Output preselected in a meeting's output panel.
    #[serde(default = "default_template")]
    pub default_template: String,
    /// Output written automatically when a transcription finishes; empty = none.
    #[serde(default)]
    pub auto_output: String,
    /// Add each newly transcribed meeting to the Brain.
    #[serde(default)]
    pub auto_index: bool,
    #[serde(default)]
    pub local: LocalOptions,
    /// Download new versions in the background and offer to install them.
    #[serde(default = "yes")]
    pub auto_update: bool,
    /// Transcribe a recording as soon as it stops. Off: it is saved as Recorded and waits for
    /// TRANSCRIBE (to join parts first, or to keep the laptop free).
    #[serde(default = "yes")]
    pub auto_transcribe: bool,
    /// Start recordings in stealth: the recording looks like a plain notes page, and the
    /// taskbar shows nothing (no REC badge or title).
    #[serde(default)]
    pub stealth_recording: bool,
    /// Record the laptop's own sound too (the other side of an online meeting), mixed with the
    /// microphone. Windows only.
    #[serde(default = "yes")]
    pub record_laptop: bool,
    /// The one-time changes of defaults this file has had (see [`Store::load_settings`]).
    #[serde(default)]
    pub settings_rev: u32,
}

/// Bumped when a default changes in a way saved settings should follow once.
pub const SETTINGS_REV: u32 = 1;

impl Settings {
    /// The engine the Brain uses.
    pub fn brain_engine(&self) -> Provider {
        self.brain_provider.clone().unwrap_or_else(|| self.provider.clone())
    }
}

fn default_port() -> u16 {
    8787
}

fn default_template() -> String {
    "mom".into()
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

fn yes() -> bool {
    true
}

impl Settings {
    pub fn defaults(data_dir: &Path) -> Self {
        Settings {
            model_path: data_dir.join("models").join(crate::MODEL_FILE).to_string_lossy().into_owned(),
            backend: Backend::Vulkan,
            language: "ar".into(),
            output_language: "en".into(),
            provider: Provider::local_default(),
            custom_templates: Vec::new(),
            watch_folder: None,
            glossary: String::new(),
            speakers: true,
            diarizer_path: String::new(),
            remote_enabled: false,
            remote_port: default_port(),
            remote_token: String::new(),
            watchdog: false,
            brain_provider: None,
            default_template: default_template(),
            auto_output: String::new(),
            auto_index: false,
            local: LocalOptions::default(),
            auto_update: true,
            auto_transcribe: true,
            stealth_recording: false,
            record_laptop: true,
            settings_rev: SETTINGS_REV,
        }
    }
}

/// Claude API spend in USD, as priced by Mahdar from each response's token counts.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Spend {
    pub total: f64,
    pub days: BTreeMap<String, f64>,
}

impl Spend {
    pub fn today(&self) -> f64 {
        self.days.get(&chrono::Local::now().format("%Y-%m-%d").to_string()).copied().unwrap_or(0.0)
    }
    pub fn this_month(&self) -> f64 {
        let month = chrono::Local::now().format("%Y-%m").to_string();
        self.days.iter().filter(|(d, _)| d.starts_with(&month)).map(|(_, v)| v).sum()
    }
}

/// Whether `id` can name a meeting. Mahdar makes ids like "20261125-103000-1a2b3c": ASCII
/// letters, digits, '-' and '_'. Anything else (empty, ".", "..", a path) is refused, so an id
/// from the phone or the window can never reach outside the meetings folder.
pub fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn check_id(id: &str) -> Result<()> {
    ensure!(valid_id(id), "not a meeting id: {id:?}");
    Ok(())
}

/// Write a file so that a crash or power cut leaves either the old contents or the new ones,
/// never a part of them: write a temporary file beside it, flush it to disk, then rename it
/// over the old one. Each write uses its own temporary name, so two saves can't mix.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", uuid::Uuid::new_v4().simple()));
    let written = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        // Antivirus or the search indexer can hold the old file for a moment on Windows.
        let mut tries = 0;
        loop {
            match fs::rename(&tmp, path) {
                Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied && tries < 5 => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(50 * tries));
                }
                r => return r,
            }
        }
    })();
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written.with_context(|| format!("could not save {}", path.display()))
}

/// Settings from `settings.json` when the whole file doesn't parse (a newer version wrote a
/// value this one doesn't know, or the file was edited by hand): every field that still reads
/// is kept, the others get their defaults.
fn settings_field_by_field(defaults: Settings, file: &serde_json::Value) -> Settings {
    let (Ok(serde_json::Value::Object(mut base)), Some(fields)) = (serde_json::to_value(&defaults), file.as_object()) else {
        return defaults;
    };
    for (k, v) in fields {
        let mut trial = base.clone();
        trial.insert(k.clone(), v.clone());
        if serde_json::from_value::<Settings>(serde_json::Value::Object(trial.clone())).is_ok() {
            base = trial;
        }
    }
    serde_json::from_value(serde_json::Value::Object(base)).unwrap_or(defaults)
}

pub struct Store {
    root: PathBuf,
    /// One lock per meeting being changed (see [`Store::edit_meeting`]).
    edits: Mutex<std::collections::HashMap<String, Arc<Mutex<()>>>>,
}

impl Store {
    pub fn new(root: PathBuf) -> Result<Self> {
        fs::create_dir_all(root.join("meetings"))?;
        Ok(Store { root, edits: Default::default() })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// A meeting's folder. An id that isn't one (see [`valid_id`]) gets a folder name no meeting
    /// can have, so every path made from an id stays inside `meetings`.
    pub fn meeting_dir(&self, id: &str) -> PathBuf {
        self.root.join("meetings").join(if valid_id(id) { id } else { ".invalid" })
    }

    pub fn audio_path(&self, id: &str) -> PathBuf {
        self.meeting_dir(id).join("audio.wav")
    }

    /// The audio as it was before the first trim.
    pub fn original_audio_path(&self, id: &str) -> PathBuf {
        self.meeting_dir(id).join("audio-original.wav")
    }

    /// Transcript, gaps and notes as they were before the first trim.
    pub fn trim_backup_path(&self, id: &str) -> PathBuf {
        self.meeting_dir(id).join("trim-backup.json")
    }

    /// The meeting as it was just before RESTORE ORIGINAL, in case something in it is missed.
    pub fn before_restore_path(&self, id: &str) -> PathBuf {
        self.meeting_dir(id).join("before-restore.json")
    }

    /// Where recordings sent from the phone are saved before they are imported.
    pub fn uploads_dir(&self) -> PathBuf {
        self.root.join("uploads")
    }

    /// The phone's original recording this meeting was made from, if it came from the phone. Only
    /// a file directly in the uploads folder counts: an imported file of the user's own never does.
    fn upload_of(&self, m: &Meeting) -> Option<PathBuf> {
        let p = PathBuf::from(&m.source);
        (p.parent() == Some(self.uploads_dir().as_path()) && p.file_name().is_some()).then_some(p)
    }

    /// The microphone recording as it is written (see `audio::read_spool`); removed once
    /// `audio.wav` is saved.
    pub fn recording_path(&self, id: &str) -> PathBuf {
        self.meeting_dir(id).join("recording.wav")
    }

    pub fn save_meeting(&self, m: &Meeting) -> Result<()> {
        check_id(&m.id)?;
        let dir = self.meeting_dir(&m.id);
        fs::create_dir_all(&dir)?;
        write_atomic(&dir.join("meeting.json"), &serde_json::to_vec_pretty(m)?)
    }

    fn edit_lock(&self, id: &str) -> Arc<Mutex<()>> {
        self.edits.lock().unwrap_or_else(|e| e.into_inner()).entry(id.to_string()).or_default().clone()
    }

    /// Change a saved meeting: load it, apply `change`, save it, with no other change to the same
    /// meeting in between. Loading and saving separately can lose work: notes saved while a
    /// transcription finishes would put back the meeting without its transcript. Keep `change`
    /// short, and don't edit or delete the same meeting inside it (it would wait for itself).
    /// Nothing is saved when `change` fails.
    pub fn edit_meeting<T>(&self, id: &str, change: impl FnOnce(&mut Meeting) -> Result<T>) -> Result<T> {
        check_id(id)?;
        let lock = self.edit_lock(id);
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut m = self.load_meeting(id)?;
        let out = change(&mut m)?;
        self.save_meeting(&m)?;
        Ok(out)
    }

    pub fn load_meeting(&self, id: &str) -> Result<Meeting> {
        check_id(id)?;
        let p = self.meeting_dir(id).join("meeting.json");
        let bytes = fs::read(&p).with_context(|| format!("meeting {id} not found"))?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub fn list_meetings(&self) -> Result<Vec<MeetingSummary>> {
        let mut out = Vec::new();
        for entry in fs::read_dir(self.root.join("meetings"))? {
            let id = entry?.file_name().to_string_lossy().into_owned();
            if let Ok(m) = self.load_meeting(&id) {
                out.push(MeetingSummary {
                    id: m.id,
                    title: m.title,
                    created: m.created,
                    duration_s: m.duration_s,
                    status: m.status,
                    n_outputs: m.outputs.len(),
                    archived: m.archived,
                });
            }
        }
        out.sort_by(|a, b| b.created.cmp(&a.created));
        Ok(out)
    }

    /// Delete a meeting and everything recorded for it, including the original the phone sent
    /// (kept outside the meeting's folder). If that one can't be deleted, nothing is, so a
    /// recording is never left behind unnoticed.
    pub fn delete_meeting(&self, id: &str) -> Result<()> {
        check_id(id)?;
        let lock = self.edit_lock(id);
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(upload) = self.load_meeting(id).ok().and_then(|m| self.upload_of(&m)) {
            match fs::remove_file(&upload) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    return Err(e).context("could not delete the recording the phone sent (it may still be in use: try again in a moment)");
                }
                _ => {}
            }
        }
        let dir = self.meeting_dir(id);
        if dir.exists() {
            fs::remove_dir_all(dir)?;
        }
        Ok(())
    }

    /// Settings from `settings.json`, or the defaults on first run. A file that can't be read
    /// as a whole is copied to `settings.broken-<hash>.json` first (it is about to be saved
    /// over), and the fields that still read are kept.
    pub fn load_settings(&self) -> Settings {
        let path = self.root.join("settings.json");
        let defaults = || Settings::defaults(&self.root);
        let mut s = match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_else(|e| {
                let kept = match self.keep_broken_settings(&bytes) {
                    Ok(name) => format!("a copy is in {name}"),
                    Err(e) => format!("no copy could be kept: {e:#}"),
                };
                crate::log::warn("settings", format!("settings.json didn't read ({e}); {kept}"));
                match serde_json::from_slice::<serde_json::Value>(&bytes) {
                    Ok(v) => settings_field_by_field(defaults(), &v),
                    Err(_) => defaults(),
                }
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => defaults(),
            Err(e) => {
                crate::log::warn("settings", format!("could not read settings.json ({e}); using the defaults"));
                defaults()
            }
        };
        if s.diarizer_path.is_empty() {
            s.diarizer_path = self.root.join("models").join(crate::DIARIZER_FILE).to_string_lossy().into_owned();
        }
        // Rev 1: the laptop's sound is recorded by default. It shipped off a day earlier
        // (v0.2.4), so a saved "off" from before is the old default, not a choice. Applied once:
        // the next save keeps the rev, and whatever is chosen after it.
        if s.settings_rev < 1 {
            s.record_laptop = true;
        }
        s.settings_rev = SETTINGS_REV;
        s
    }

    /// Copy an unreadable settings file aside, once per distinct content. Returns its name.
    fn keep_broken_settings(&self, bytes: &[u8]) -> Result<String> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut h);
        let name = format!("settings.broken-{:016x}.json", h.finish());
        let p = self.root.join(&name);
        if !p.exists() {
            write_atomic(&p, bytes)?;
        }
        Ok(name)
    }

    /// Files the folder watcher has already seen, keyed by "path|size|mtime".
    pub fn load_seen(&self) -> std::collections::HashSet<String> {
        fs::read(self.root.join("watched.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    pub fn save_seen(&self, seen: &std::collections::HashSet<String>) -> Result<()> {
        write_atomic(&self.root.join("watched.json"), &serde_json::to_vec(seen)?)
    }

    /// Add a Claude API charge to `usage.json` (per day and total).
    pub fn add_spend(&self, usd: f64) -> Result<()> {
        let mut s = self.spend();
        let day = chrono::Local::now().format("%Y-%m-%d").to_string();
        *s.days.entry(day).or_default() += usd;
        s.total += usd;
        write_atomic(&self.root.join("usage.json"), &serde_json::to_vec_pretty(&s)?)
    }

    pub fn spend(&self) -> Spend {
        fs::read(self.root.join("usage.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    pub fn save_settings(&self, s: &Settings) -> Result<()> {
        write_atomic(&self.root.join("settings.json"), &serde_json::to_vec_pretty(s)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root() -> PathBuf {
        let d = std::env::temp_dir().join(format!("mahdar-store-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn meeting(id: &str) -> Meeting {
        serde_json::from_str(&format!(
            r#"{{"id":"{id}","title":"T","created":"2026-10-01T10:00:00+03:00","source":"a.m4a","duration_s":1,"language":"ar","status":"ready"}}"#
        ))
        .unwrap()
    }

    #[test]
    fn ids_cant_leave_the_meetings_folder() {
        let root = temp_root();
        let store = Store::new(root.join("data")).unwrap();
        store.save_settings(&Settings::defaults(store.root())).unwrap();
        fs::write(root.join("outside.txt"), "keep me").unwrap();
        let real = "20261125-103000-1a2b3c";
        store.save_meeting(&meeting(real)).unwrap();
        assert!(valid_id(real) && valid_id("custom_1"));
        for bad in ["", ".", "..", "../..", "..\\..", "a/b", "a\\b", "C:\\x", "\\\\host\\share", "x y", "ü"] {
            assert!(!valid_id(bad), "{bad:?}");
            assert!(store.delete_meeting(bad).is_err(), "{bad:?}");
            assert!(store.load_meeting(bad).is_err(), "{bad:?}");
            assert!(store.save_meeting(&meeting(&bad.replace('\\', "\\\\"))).is_err(), "{bad:?}");
            assert!(store.meeting_dir(bad).starts_with(store.root().join("meetings")), "{bad:?}");
            assert_eq!(store.audio_path(bad), store.root().join("meetings").join(".invalid").join("audio.wav"));
        }
        // Nothing outside the meeting was touched.
        assert!(root.join("outside.txt").is_file() && store.root().join("settings.json").is_file());
        assert_eq!(store.list_meetings().unwrap().len(), 1);
        store.delete_meeting(real).unwrap();
        assert!(store.list_meetings().unwrap().is_empty() && store.root().join("meetings").is_dir());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn edits_at_the_same_time_all_stay() {
        let root = temp_root();
        let store = Store::new(root.clone()).unwrap();
        let id = "20261125-103000-1a2b3c";
        let mut m = meeting(id);
        m.status = Status::Transcribing;
        store.save_meeting(&m).unwrap();
        // Notes are typed while the transcription finishes and the phone renames speakers.
        std::thread::scope(|s| {
            s.spawn(|| (0..25).for_each(|i| store.edit_meeting(id, |m| Ok(m.notes = format!("note {i}"))).unwrap()));
            s.spawn(|| (0..25).for_each(|i| store.edit_meeting(id, |m| Ok(m.speakers.insert(i, format!("S{i}")))).map(|_| ()).unwrap()));
            s.spawn(|| {
                store
                    .edit_meeting(id, |m| {
                        m.chunks.push(Chunk { start_s: 0.0, end_s: 1.0, text: "hi".into(), flag: String::new(), speaker: None, edited: false });
                        m.status = Status::Ready;
                        Ok(())
                    })
                    .unwrap()
            });
        });
        let m = store.load_meeting(id).unwrap();
        assert_eq!((m.notes.as_str(), m.speakers.len(), m.chunks.len(), m.status), ("note 24", 25, 1, Status::Ready));
        // A change that fails saves nothing.
        assert!(store.edit_meeting(id, |m| -> Result<()> { m.notes.clear(); anyhow::bail!("no") }).is_err());
        assert_eq!(store.load_meeting(id).unwrap().notes, "note 24");
        // A deleted meeting doesn't come back.
        store.delete_meeting(id).unwrap();
        assert!(store.edit_meeting(id, |_| Ok(())).is_err() && !store.meeting_dir(id).exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn deleting_a_meeting_deletes_what_the_phone_sent() {
        let root = temp_root();
        let store = Store::new(root.join("data")).unwrap();
        fs::create_dir_all(store.uploads_dir()).unwrap();
        let (sent, other, mine) = (store.uploads_dir().join("a.m4a"), store.uploads_dir().join("b.m4a"), root.join("mine.m4a"));
        for p in [&sent, &other, &mine] {
            fs::write(p, "audio").unwrap();
        }
        let add = |id: &str, source: String| {
            let mut m = meeting(id);
            m.source = source;
            store.save_meeting(&m).unwrap();
        };
        add("phone", sent.display().to_string());
        add("import", mine.display().to_string());
        add("sneaky", store.uploads_dir().join("..").join("..").join("mine.m4a").display().to_string());
        add("mic", "microphone".into());
        for id in ["phone", "import", "sneaky", "mic"] {
            store.delete_meeting(id).unwrap();
            assert!(!store.meeting_dir(id).exists());
        }
        assert!(!sent.exists(), "the phone's original goes with its meeting");
        assert!(other.exists() && mine.exists(), "other uploads and the user's own files stay");
        // The original is already gone: the meeting can still be deleted.
        add("phone", sent.display().to_string());
        store.delete_meeting("phone").unwrap();
        // It can't be deleted (here: not a file): say so, and keep the meeting.
        fs::create_dir_all(sent.join("x")).unwrap();
        add("phone", sent.display().to_string());
        assert!(store.delete_meeting("phone").is_err() && store.load_meeting("phone").is_ok());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn saves_leave_no_temporary_files() {
        let root = temp_root();
        let store = Store::new(root.clone()).unwrap();
        let id = "20261125-103000-1a2b3c";
        for _ in 0..3 {
            store.save_meeting(&meeting(id)).unwrap();
            store.save_settings(&Settings::defaults(&root)).unwrap();
            store.add_spend(0.5).unwrap();
        }
        assert_eq!(store.spend().total, 1.5);
        for dir in [root.clone(), store.meeting_dir(id)] {
            let names: Vec<String> = fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
            assert!(names.iter().all(|n| !n.ends_with(".tmp")), "{names:?}");
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn unreadable_settings_are_kept_and_what_reads_survives() {
        let root = temp_root();
        let store = Store::new(root.clone()).unwrap();
        let mut s = Settings::defaults(&root);
        s.glossary = "Mahdar\nمحضر".into();
        s.remote_token = "tok".into();
        s.watch_folder = Some("D:/calls".into());
        store.save_settings(&s).unwrap();
        // A newer version wrote a backend this one doesn't know.
        let text = fs::read_to_string(root.join("settings.json")).unwrap().replace(r#""backend": "vulkan""#, r#""backend": "npu""#);
        assert!(text.contains("npu"));
        fs::write(root.join("settings.json"), &text).unwrap();
        let back = store.load_settings();
        assert_eq!((back.glossary.as_str(), back.remote_token.as_str()), ("Mahdar\nمحضر", "tok"));
        assert_eq!(back.watch_folder.as_deref(), Some("D:/calls"));
        let broken: Vec<PathBuf> = fs::read_dir(&root)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("settings.broken-"))
            .collect();
        assert_eq!(broken.len(), 1);
        assert_eq!(fs::read_to_string(&broken[0]).unwrap(), text);
        // Reading it again doesn't make another copy.
        store.load_settings();
        assert_eq!(fs::read_dir(&root).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with("settings.broken-")).count(), 1);
        // Cut off mid-write (older versions): the defaults, with the file kept.
        fs::write(root.join("settings.json"), &text[..text.len() / 2]).unwrap();
        assert!(store.load_settings().glossary.is_empty());
        assert_eq!(fs::read_dir(&root).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with("settings.broken-")).count(), 2);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn old_settings_get_new_defaults() {
        let old = r#"{"model_path":"m.gguf","backend":"vulkan","language":"ar","output_language":"en",
            "provider":{"kind":"local","base_url":"http://127.0.0.1:11434/v1","model":"gemma4-it:12b"}}"#;
        let s: Settings = serde_json::from_str(old).unwrap();
        assert_eq!(s.default_template, "mom");
        assert!(s.auto_output.is_empty() && !s.auto_index);
        assert_eq!((s.local.temperature, s.local.context, s.local.autostart, s.local.timeout_min), (0.2, 65_536, true, 30));
        let partial: Settings = serde_json::from_str(&old.replace("}}", r#"},"local":{"temperature":0.5}}"#)).unwrap();
        assert_eq!((partial.local.temperature, partial.local.timeout_min), (0.5, 30));
    }

    #[test]
    fn laptop_sound_turns_on_once_then_follows_the_choice() {
        let root = temp_root();
        let store = Store::new(root.clone()).unwrap();
        assert!(store.load_settings().record_laptop, "first run");
        // Saved by v0.2.4, where it was off by default.
        let mut old = serde_json::to_value(Settings::defaults(&root)).unwrap();
        old["record_laptop"] = false.into();
        old.as_object_mut().unwrap().remove("settings_rev");
        fs::write(root.join("settings.json"), serde_json::to_vec(&old).unwrap()).unwrap();
        let mut s = store.load_settings();
        assert!(s.record_laptop && s.settings_rev == SETTINGS_REV);
        // Turned off after that: it stays off.
        s.record_laptop = false;
        store.save_settings(&s).unwrap();
        assert!(!store.load_settings().record_laptop);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn old_meetings_have_empty_notes_and_windows_work() {
        let old = r#"{"id":"x","title":"T","created":"2026-10-01T10:00:00+03:00","source":"a.m4a","duration_s":300,
            "language":"ar","status":"ready","chunks":[
            {"start_s":0,"end_s":100,"text":"hello"},{"start_s":100,"end_s":200,"text":"price is 40","speaker":1},
            {"start_s":200,"end_s":300,"text":"bye"}]}"#;
        let m: Meeting = serde_json::from_str(old).unwrap();
        assert!(m.notes.is_empty());
        assert_eq!(m.transcript_between(120.0, 150.0), "[01:40] Speaker 1: price is 40");
        assert_eq!(m.transcript_between(90.0, 210.0).lines().count(), 3);
        assert_eq!(m.transcript_text().lines().count(), 3);
        let mut m = m;
        m.gaps.push(Gap::lost(150.0, 185.0));
        assert_eq!(m.transcript_between(120.0, 150.0), "[02:30] (recording gap: 03:05 not recorded)\n[01:40] Speaker 1: price is 40");
        // Pauses and joins; one that falls between two lines goes before the next line.
        m.chunks[2].start_s = 210.0;
        m.gaps.push(Gap { at_s: 205.0, missing_s: 0.0, kind: GapKind::Joined });
        m.gaps.push(Gap { at_s: 20.0, missing_s: 65.0, kind: GapKind::Paused });
        assert_eq!(
            m.transcript_text(),
            "[00:20] (recording paused for 01:05)\n[00:00] hello\n[02:30] (recording gap: 03:05 not recorded)\n\
             [01:40] Speaker 1: price is 40\n[03:25] (next recording part)\n[03:30] bye"
        );
        // Old meetings: gaps without a kind were lost audio.
        let g: Gap = serde_json::from_str(r#"{"at_s":1,"missing_s":2}"#).unwrap();
        assert_eq!(g.kind, GapKind::Lost);
    }
}
