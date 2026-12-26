mod brain;
mod remote;
mod taskbar;
mod watch;
pub mod watchdog;
mod update;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use anyhow::Context;
use chrono::Local;
use mahdar_core::audio::{self, Recorder};
use mahdar_core::{join, log, trim};
use mahdar_core::store::{fmt_ts, ChatMsg, Meeting, MeetingSummary, Output, Settings, Status, Store};
use mahdar_core::summarize::{self, Provider, Template};
use mahdar_core::{Backend, Engine};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};

pub(crate) struct AppState {
    pub(crate) store: Store,
    native_dir: PathBuf,
    engine: Mutex<Option<Engine>>,
    /// Where the speech engine runs once loaded ("Vulkan", "CPU"), readable while a
    /// transcription holds `engine`.
    engine_backend: Mutex<Option<String>>,
    /// Settings changed the model or backend while the engine was busy: reload it on next use.
    engine_stale: AtomicBool,
    /// Speaker diarizer (Sortformer), loaded on first use.
    diarizer: Mutex<Option<Engine>>,
    diarizer_stale: AtomicBool,
    /// The recording in progress, and its meeting id.
    recorder: Mutex<Option<(Recorder, String)>>,
    /// The recording is in stealth: the taskbar doesn't show it.
    pub(crate) stealth: AtomicBool,
    /// Unfinished recordings found at startup, for the UI to announce once.
    recovered: Mutex<Vec<String>>,
    /// FastFlowLM server started by Mahdar; stopped when the app exits.
    flm: Mutex<Option<std::process::Child>>,
    /// Mahdar Remote server task (phone access), when enabled.
    remote: Mutex<Option<tauri::async_runtime::JoinHandle<()>>>,
    /// Latest progress per meeting (also sent as events), so the phone can poll it.
    pub(crate) progress: Mutex<std::collections::HashMap<String, Progress>>,
    /// Phone server state for the Monitor, e.g. "listening on port 8787".
    pub(crate) remote_state: Mutex<String>,
    started: chrono::DateTime<Local>,
    /// Mahdar Brain: index, embedder, indexing flag.
    pub(crate) brain: brain::BrainState,
    /// Auto-update: status and the downloaded update.
    pub(crate) update: update::UpdateState,
}

type CmdResult<T> = Result<T, String>;

fn err<E: std::fmt::Display>(e: E) -> String {
    format!("{e:#}")
}

#[derive(Serialize, Clone)]
pub(crate) struct Progress {
    id: String,
    stage: String,
    done: usize,
    total: usize,
}

#[derive(Serialize)]
struct EngineStatus {
    model_path: String,
    model_present: bool,
    model_bytes_expected: u64,
    loaded_backend: Option<String>,
    ffmpeg: bool,
    data_dir: String,
    diarizer_present: bool,
}

/// Record and broadcast a job's progress.
fn report(app: &AppHandle, p: Progress) {
    app.state::<AppState>().progress.lock().unwrap().insert(p.id.clone(), p.clone());
    let _ = app.emit("progress", p);
}

fn clear_progress(app: &AppHandle, id: &str) {
    app.state::<AppState>().progress.lock().unwrap().remove(id);
}

/// Run a writing job (minutes or a question) in the background for the phone.
/// Progress shows "writing" until it ends; a failure stays visible as "failed: …" for 2 minutes.
pub(crate) fn spawn_job(app: &AppHandle, id: &str, job: impl FnOnce(&AppHandle) -> CmdResult<()> + Send + 'static) {
    report(app, Progress { id: id.to_string(), stage: "writing".into(), done: 0, total: 0 });
    let (app, id) = (app.clone(), id.to_string());
    std::thread::spawn(move || {
        if let Err(e) = job(&app) {
            let stage = format!("failed: {e}");
            report(&app, Progress { id: id.clone(), stage: stage.clone(), done: 0, total: 0 });
            std::thread::sleep(std::time::Duration::from_secs(120));
            let state = app.state::<AppState>();
            let mut map = state.progress.lock().unwrap();
            if map.get(&id).map(|p| p.stage == stage).unwrap_or(false) {
                map.remove(&id);
            }
        } else {
            clear_progress(&app, &id);
        }
        let _ = app.emit("meeting-updated", id);
    });
}

/// Whether ffmpeg runs. Checked once: installing it needs a restart of Mahdar anyway.
fn has_ffmpeg() -> bool {
    static FFMPEG: OnceLock<bool> = OnceLock::new();
    *FFMPEG.get_or_init(|| which("ffmpeg"))
}

fn which(cmd: &str) -> bool {
    let mut c = std::process::Command::new(cmd);
    c.arg("-version").stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    c.status().is_ok()
}

// ---------- settings & status ----------

#[tauri::command]
fn get_settings(state: State<AppState>) -> Settings {
    state.store.load_settings()
}

#[tauri::command]
fn save_settings(app: AppHandle, state: State<AppState>, settings: Settings) -> CmdResult<()> {
    let old = state.store.load_settings();
    let remote_changed = (old.remote_enabled, old.remote_port, &old.remote_token)
        != (settings.remote_enabled, settings.remote_port, &settings.remote_token);
    // Reload on next use. A transcription can hold an engine for minutes: never wait for it here
    // (this runs on the window's thread), mark it stale instead.
    if old.model_path != settings.model_path || old.backend != settings.backend {
        match state.engine.try_lock() {
            Ok(mut g) => *g = None,
            Err(_) => state.engine_stale.store(true, Ordering::Relaxed),
        }
        *state.engine_backend.lock().unwrap() = None;
    }
    if old.diarizer_path != settings.diarizer_path || old.backend != settings.backend {
        match state.diarizer.try_lock() {
            Ok(mut g) => *g = None,
            Err(_) => state.diarizer_stale.store(true, Ordering::Relaxed),
        }
    }
    state.store.save_settings(&settings).map_err(err)?;
    if old.provider.label() != settings.provider.label() {
        log::info("settings", format!("minutes writer: {}", settings.provider.label()));
    }
    if remote_changed {
        restart_remote(&app);
    }
    if old.watchdog != settings.watchdog {
        log::info("settings", format!("watchdog turned {}", if settings.watchdog { "on" } else { "off" }));
        watchdog::sync(state.store.root(), settings.watchdog);
    }
    Ok(())
}

// ---------- Claude API key ----------

#[derive(Serialize)]
struct ApiKeyStatus {
    /// Masked key, e.g. "sk-ant-…WXYZ"; empty when none.
    masked: String,
    /// "Mahdar", "Mizan" (shared from Mizan's Settings) or "environment".
    source: String,
}

// Commands that touch the Credential Manager, the network or other programs are async: plain
// commands run on the window's thread, and the window freezes until they return.

#[tauri::command]
async fn api_key_status() -> CmdResult<ApiKeyStatus> {
    tauri::async_runtime::spawn_blocking(|| match mahdar_core::secrets::anthropic_key() {
        Some((k, src)) => ApiKeyStatus { masked: mahdar_core::secrets::mask(&k), source: src.into() },
        None => ApiKeyStatus { masked: String::new(), source: String::new() },
    })
    .await
    .map_err(err)
}

#[tauri::command]
async fn api_key_save(key: String) -> CmdResult<String> {
    let key = key.trim().to_string();
    if !key.starts_with("sk-ant-") {
        return Err("that doesn't look like a Claude API key (they start with sk-ant-)".into());
    }
    // Check it before saving, so a typo isn't stored.
    let k = key.clone();
    let msg = tauri::async_runtime::spawn_blocking(move || summarize::test_api_key(&k)).await.map_err(err)?.map_err(err)?;
    mahdar_core::secrets::set_anthropic_key(&key).map_err(err)?;
    log::info("settings", format!("Claude API key saved ({})", mahdar_core::secrets::mask(&key)));
    Ok(msg)
}

#[tauri::command]
async fn api_key_test() -> CmdResult<String> {
    let (k, _) = mahdar_core::secrets::anthropic_key().ok_or("no key saved")?;
    tauri::async_runtime::spawn_blocking(move || summarize::test_api_key(&k)).await.map_err(err)?.map_err(err)
}

#[tauri::command]
fn api_key_delete() -> CmdResult<()> {
    mahdar_core::secrets::delete_anthropic_key().map_err(err)?;
    log::info("settings", "Claude API key removed from Mahdar");
    Ok(())
}

/// Files copied in Explorer (Ctrl+C), for PASTE / Ctrl+V on the library screen.
#[tauri::command]
fn clipboard_files() -> CmdResult<Vec<String>> {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::DataExchange::{CloseClipboard, GetClipboardData, OpenClipboard};
        use windows_sys::Win32::UI::Shell::DragQueryFileW;
        const CF_HDROP: u32 = 15;
        // Another app may hold the clipboard for a moment.
        let mut opened = false;
        for _ in 0..5 {
            if OpenClipboard(std::ptr::null_mut()) != 0 {
                opened = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(30));
        }
        if !opened {
            return Err("the clipboard is busy, try again".into());
        }
        let h = GetClipboardData(CF_HDROP);
        let mut out = Vec::new();
        if !h.is_null() {
            let n = DragQueryFileW(h, u32::MAX, std::ptr::null_mut(), 0);
            for i in 0..n {
                let len = DragQueryFileW(h, i, std::ptr::null_mut(), 0);
                let mut buf = vec![0u16; len as usize + 1];
                let got = DragQueryFileW(h, i, buf.as_mut_ptr(), buf.len() as u32);
                out.push(String::from_utf16_lossy(&buf[..got as usize]));
            }
        }
        CloseClipboard();
        Ok(out)
    }
    #[cfg(not(windows))]
    Ok(Vec::new())
}

// ---------- Monitor ----------

#[derive(Serialize)]
pub(crate) struct JobInfo {
    id: String,
    title: String,
    stage: String,
    done: usize,
    total: usize,
}

#[derive(Serialize)]
pub(crate) struct Monitor {
    version: &'static str,
    pid: u32,
    started: String,
    uptime_s: i64,
    speech: String,
    speakers: String,
    writer: String,
    local_server: bool,
    remote: String,
    jobs: Vec<JobInfo>,
    api_key: String,
    spend_today: f64,
    spend_month: f64,
    spend_total: f64,
    watchdog: watchdog::Status,
    log: Vec<log::Line>,
}

/// Everything the Monitor screens show (desktop and phone).
pub(crate) fn monitor(app: &AppHandle, lines: usize) -> Monitor {
    let state = app.state::<AppState>();
    let s = state.store.load_settings();
    // try_lock: a transcription holds the engine for minutes; the Monitor must not wait for it.
    let speech = match state.engine.try_lock() {
        Ok(g) => g.as_ref().map(|e| format!("loaded on {}", e.backend_name())).unwrap_or_else(|| "not loaded (loads on first use)".into()),
        Err(_) => "busy".into(),
    };
    let speakers = if !s.speakers {
        "off".into()
    } else {
        match state.diarizer.try_lock() {
            Ok(g) if g.is_some() => "loaded".into(),
            Ok(_) => "not loaded".into(),
            Err(_) => "busy".into(),
        }
    };
    let local_server = state.flm.lock().unwrap().as_mut().map(|c| matches!(c.try_wait(), Ok(None))).unwrap_or(false);
    let jobs = state
        .progress
        .lock()
        .unwrap()
        .values()
        .map(|p| JobInfo {
            id: p.id.clone(),
            title: match p.id.as_str() {
                brain::INDEX_JOB => "Brain · indexing".into(),
                id if id == brain::ASK_JOB || id.starts_with(&format!("{}:", brain::ASK_JOB)) => "Brain · question".into(),
                "brain-tag" => "Brain · tagging".into(),
                id => match id.strip_suffix("#note") {
                    Some(mid) => state.store.load_meeting(mid).map(|m| format!("{} · note", m.title)).unwrap_or_else(|_| p.id.clone()),
                    None => state.store.load_meeting(id).map(|m| m.title).unwrap_or_else(|_| p.id.clone()),
                },
            },
            stage: p.stage.clone(),
            done: p.done,
            total: p.total,
        })
        .collect();
    let api_key = match mahdar_core::secrets::anthropic_key() {
        Some((k, src)) => format!("{} · saved in {src}", mahdar_core::secrets::mask(&k)),
        None => "none".into(),
    };
    let spend = state.store.spend();
    Monitor {
        version: env!("CARGO_PKG_VERSION"),
        pid: std::process::id(),
        started: state.started.to_rfc3339(),
        uptime_s: (Local::now() - state.started).num_seconds(),
        speech,
        speakers,
        writer: s.provider.label(),
        local_server,
        remote: if s.remote_enabled { state.remote_state.lock().unwrap().clone() } else { "off".into() },
        jobs,
        api_key,
        spend_today: spend.today(),
        spend_month: spend.this_month(),
        spend_total: spend.total,
        watchdog: watchdog::status(state.store.root(), s.watchdog),
        log: log::tail(lines),
    }
}

#[tauri::command]
async fn monitor_snapshot(app: AppHandle) -> CmdResult<Monitor> {
    tauri::async_runtime::spawn_blocking(move || monitor(&app, 400)).await.map_err(err)
}

#[tauri::command]
fn open_data_folder(state: State<AppState>) -> CmdResult<()> {
    std::process::Command::new("explorer").arg(state.store.root()).spawn().map_err(err)?;
    Ok(())
}

#[tauri::command]
fn open_log_folder(state: State<AppState>) -> CmdResult<()> {
    let dir = log::log_dir(state.store.root());
    std::process::Command::new("explorer").arg(dir).spawn().map_err(err)?;
    Ok(())
}

// ---------- storage: where everything is ----------

/// One place Mahdar keeps something, for Settings → Storage.
#[derive(Serialize)]
struct Place {
    key: String,
    label: String,
    path: String,
    /// Bytes on disk (a folder: everything in it).
    bytes: u64,
    /// e.g. "34 meetings"
    detail: String,
    exists: bool,
    /// A file (OPEN shows it in its folder) rather than a folder.
    file: bool,
}

/// Bytes and files under `p` (a file: itself).
fn disk_use(p: &Path) -> (u64, usize) {
    let Ok(meta) = std::fs::symlink_metadata(p) else { return (0, 0) };
    if meta.is_file() {
        return (meta.len(), 1);
    }
    if !meta.is_dir() {
        return (0, 0);
    }
    let mut total = (0, 0);
    for e in std::fs::read_dir(p).into_iter().flatten().flatten() {
        let (b, n) = disk_use(&e.path());
        total.0 += b;
        total.1 += n;
    }
    total
}

/// Where a place is, from its key. Only these (and a meeting's own folder) can be opened.
fn place_path(state: &AppState, key: &str) -> Option<PathBuf> {
    let root = state.store.root();
    let s = state.store.load_settings();
    Some(match key {
        "data" => root.to_path_buf(),
        "meetings" => root.join("meetings"),
        "uploads" => state.store.uploads_dir(),
        "models" => root.join("models"),
        "speech" => PathBuf::from(&s.model_path),
        "diarizer" => PathBuf::from(&s.diarizer_path),
        "search" => mahdar_brain::embed::model_dir(&root.join("models")),
        "brain" => root.join("brain.db"),
        "settings" => root.join("settings.json"),
        "logs" => log::log_dir(root),
        "watch" => PathBuf::from(s.watch_folder?),
        _ => {
            let id = key.strip_prefix("meeting:")?;
            mahdar_core::store::valid_id(id).then(|| state.store.meeting_dir(id))?
        }
    })
}

fn places(state: &AppState) -> Vec<Place> {
    let s = state.store.load_settings();
    let meetings = state.store.list_meetings().map(|m| m.len()).unwrap_or(0);
    let mut keys: Vec<(&str, &str)> = vec![
        ("data", "All of Mahdar's data"),
        ("meetings", "Meetings: audio, transcripts, notes, outputs, chats"),
        ("uploads", "Phone recordings as they were sent: deleted with their meeting"),
        ("models", "Models folder: speech, speakers, Brain search"),
        ("speech", "Speech model in use"),
        ("diarizer", "Speaker model"),
        ("search", "Brain search model"),
        ("brain", "Brain index: search, people and topics, to-dos, questions"),
        ("settings", "Settings"),
        ("logs", "Activity log"),
    ];
    if s.watch_folder.is_some() {
        keys.push(("watch", "Watch folder: new recordings are imported from here"));
    }
    keys.into_iter()
        .filter_map(|(key, label)| {
            let path = place_path(state, key)?;
            let (mut bytes, files) = disk_use(&path);
            if key == "brain" {
                // SQLite keeps recent changes beside the file.
                for ext in ["db-wal", "db-shm"] {
                    bytes += disk_use(&path.with_extension(ext)).0;
                }
            }
            let detail = match key {
                "meetings" => format!("{meetings} meeting{}", if meetings == 1 { "" } else { "s" }),
                "uploads" | "models" | "logs" | "watch" | "data" | "search" => format!("{files} file{}", if files == 1 { "" } else { "s" }),
                _ => String::new(),
            };
            let file = matches!(key, "speech" | "diarizer" | "brain" | "settings");
            Some(Place { key: key.into(), label: label.into(), exists: path.exists(), path: path.to_string_lossy().into_owned(), bytes, detail, file })
        })
        .collect()
}

/// Every place Mahdar keeps something, with sizes. Async: sizes walk the folders.
#[tauri::command]
async fn storage_info(app: AppHandle) -> CmdResult<Vec<Place>> {
    tauri::async_runtime::spawn_blocking(move || places(&app.state::<AppState>())).await.map_err(err)
}

/// Show a place in File Explorer: a folder opened, a file selected in its folder.
#[tauri::command]
fn open_place(state: State<AppState>, key: String) -> CmdResult<()> {
    let p = place_path(&state, &key).ok_or_else(|| format!("unknown place {key:?}"))?;
    if p.is_file() {
        std::process::Command::new("explorer").arg("/select,").arg(&p).spawn().map_err(err)?;
    } else if p.is_dir() {
        std::process::Command::new("explorer").arg(&p).spawn().map_err(err)?;
    } else if let Some(dir) = p.parent().filter(|d| d.is_dir()) {
        // Not there (yet): show where it would be.
        std::process::Command::new("explorer").arg(dir).spawn().map_err(err)?;
    } else {
        return Err(format!("{} doesn't exist yet", p.display()));
    }
    Ok(())
}

#[derive(Serialize)]
struct ModelFile {
    path: String,
    bytes: u64,
}

/// Speech model files to pick from: the GGUFs in the models folder (not the speaker model),
/// plus the one in use wherever it is.
#[tauri::command]
fn speech_models(state: State<AppState>) -> Vec<ModelFile> {
    let s = state.store.load_settings();
    let mut out: Vec<ModelFile> = std::fs::read_dir(state.store.root().join("models"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .filter(|p| p.file_name().is_some_and(|n| n != mahdar_core::DIARIZER_FILE && !n.to_string_lossy().to_lowercase().starts_with("diar")))
        .map(|p| ModelFile { bytes: disk_use(&p).0, path: p.to_string_lossy().into_owned() })
        .collect();
    if !out.iter().any(|m| m.path == s.model_path) {
        out.push(ModelFile { bytes: disk_use(Path::new(&s.model_path)).0, path: s.model_path });
    }
    out.sort_by_key(|m| m.path.to_lowercase());
    out
}

/// The models a local OpenAI-compatible server offers (FastFlowLM, Ollama…). Errors when nothing answers.
#[tauri::command]
async fn local_models(base_url: String) -> CmdResult<Vec<String>> {
    tauri::async_runtime::spawn_blocking(move || -> CmdResult<Vec<String>> {
        let url = format!("{}/models", base_url.trim().trim_end_matches('/'));
        let v: serde_json::Value = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(3))
            .build()
            .map_err(err)?
            .get(&url)
            .send()
            .and_then(|r| r.error_for_status())
            .and_then(|r| r.text())
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .ok_or_else(|| format!("nothing answers at {}", base_url.trim()))?;
        let mut ids: Vec<String> = v["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str().map(String::from)).collect();
        ids.sort();
        ids.dedup();
        Ok(ids)
    })
    .await
    .map_err(err)?
}

// ---------- Mahdar Remote (phone) ----------

fn new_token() -> String {
    use rand::Rng;
    rand::thread_rng().sample_iter(&rand::distributions::Alphanumeric).take(24).map(char::from).collect()
}

/// Stop the phone server and start it again if enabled (creating a token on first use).
fn restart_remote(app: &AppHandle) {
    let state = app.state::<AppState>();
    if let Some(h) = state.remote.lock().unwrap().take() {
        h.abort();
    }
    let mut s = state.store.load_settings();
    if !s.remote_enabled {
        return;
    }
    if s.remote_token.is_empty() {
        s.remote_token = new_token();
        let _ = state.store.save_settings(&s);
    }
    *state.remote.lock().unwrap() = Some(remote::start(app.clone(), s.remote_port, s.remote_token.clone()));
}

#[derive(Serialize)]
struct RemoteInfo {
    enabled: bool,
    port: u16,
    /// (kind, url) for each reachable address: "wifi", "tailscale", "https"
    urls: Vec<(String, String)>,
    /// Best URL for the phone, with the token (encoded in the QR code).
    pair_url: String,
    qr_svg: String,
}

/// Phone addresses and QR code. Async: finding the addresses runs PowerShell and Tailscale.
#[tauri::command]
async fn remote_info(app: AppHandle) -> CmdResult<RemoteInfo> {
    tauri::async_runtime::spawn_blocking(move || remote_info_now(&app.state::<AppState>())).await.map_err(err)
}

fn remote_info_now(state: &AppState) -> RemoteInfo {
    let s = state.store.load_settings();
    let (addrs, dns) = remote::addresses();
    let mut urls: Vec<(String, String)> = addrs
        .into_iter()
        .map(|(kind, ip)| {
            let ip_only = ip.split_whitespace().next().unwrap_or("").to_string();
            (kind, format!("http://{ip_only}:{}", s.remote_port))
        })
        .collect();
    if let Some(d) = dns {
        urls.insert(0, ("https".into(), format!("https://{d}")));
    }
    let best = urls
        .iter()
        .find(|(k, _)| k == "https")
        .or_else(|| urls.iter().find(|(k, _)| k == "tailscale"))
        .or_else(|| urls.first())
        .map(|(_, u)| u.clone())
        .unwrap_or_default();
    let pair_url = if best.is_empty() || s.remote_token.is_empty() { String::new() } else { format!("{best}/?t={}", s.remote_token) };
    RemoteInfo { enabled: s.remote_enabled, port: s.remote_port, qr_svg: remote::qr_svg(&pair_url), urls, pair_url }
}

#[tauri::command]
fn remote_new_token(app: AppHandle, state: State<AppState>) -> CmdResult<()> {
    let mut s = state.store.load_settings();
    s.remote_token = new_token();
    state.store.save_settings(&s).map_err(err)?;
    log::info("phone", "new pairing code made; phones must scan the QR code again");
    restart_remote(&app);
    Ok(())
}

#[tauri::command]
async fn remote_setup_https(app: AppHandle) -> CmdResult<String> {
    let port = app.state::<AppState>().store.load_settings().remote_port;
    tauri::async_runtime::spawn_blocking(move || remote::setup_https(port)).await.map_err(err)?
}

/// Never waits: a transcription holds the engine for minutes, and this runs on the window's
/// thread (the Library and Settings call it).
#[tauri::command]
fn engine_status(state: State<AppState>) -> EngineStatus {
    let s = state.store.load_settings();
    let loaded_backend = state.engine_backend.lock().unwrap().clone();
    EngineStatus {
        model_present: Path::new(&s.model_path).is_file(),
        model_path: s.model_path,
        model_bytes_expected: mahdar_core::MODEL_BYTES,
        loaded_backend,
        ffmpeg: has_ffmpeg(),
        data_dir: state.store.root().to_string_lossy().into_owned(),
        diarizer_present: Path::new(&s.diarizer_path).is_file(),
    }
}

/// Download the speech model (default) or the speaker model (`which` = "diarizer").
#[tauri::command]
fn download_model(app: AppHandle, state: State<AppState>, which: Option<String>) -> CmdResult<()> {
    let s = state.store.load_settings();
    let (url, dest, bytes) = if which.as_deref() == Some("diarizer") {
        (mahdar_core::DIARIZER_URL, PathBuf::from(s.diarizer_path), 236_606_560u64)
    } else {
        (mahdar_core::MODEL_URL, PathBuf::from(s.model_path), mahdar_core::MODEL_BYTES)
    };
    std::thread::spawn(move || {
        let mut last = 0u64;
        let res = mahdar_core::download(url, &dest, bytes, |done, total| {
            if done - last > 4 << 20 || done == total {
                last = done;
                let _ = app.emit("model-download", (done, total));
            }
        });
        let _ = app.emit("model-download-done", res.err().map(err));
    });
    Ok(())
}

// ---------- meetings ----------

#[tauri::command]
async fn list_meetings(app: AppHandle) -> CmdResult<Vec<MeetingSummary>> {
    // Reads every meeting file: off the window's thread.
    tauri::async_runtime::spawn_blocking(move || app.state::<AppState>().store.list_meetings().map_err(err)).await.map_err(err)?
}

#[tauri::command]
fn get_meeting(state: State<AppState>, id: String) -> CmdResult<Meeting> {
    state.store.load_meeting(&id).map_err(err)
}

#[tauri::command]
fn rename_meeting(state: State<AppState>, id: String, title: String) -> CmdResult<()> {
    state.store.edit_meeting(&id, |m| Ok(m.title = title.trim().to_string())).map_err(err)
}

#[tauri::command]
fn delete_meeting(app: AppHandle, state: State<AppState>, id: String) -> CmdResult<()> {
    if state.recorder.lock().unwrap().as_ref().is_some_and(|(_, rid)| *rid == id) {
        return Err("this meeting is still recording: stop it first".into());
    }
    state.store.delete_meeting(&id).map_err(err)?;
    brain::forget(&app, &id);
    Ok(())
}

#[tauri::command]
fn audio_path(state: State<AppState>, id: String) -> String {
    state.store.audio_path(&id).to_string_lossy().into_owned()
}

#[tauri::command]
fn save_text_file(path: String, text: String) -> CmdResult<()> {
    std::fs::write(path, text).map_err(err)
}

fn new_meeting(state: &AppState, title: String, source: String) -> CmdResult<Meeting> {
    let s = state.store.load_settings();
    let m = Meeting {
        id: format!("{}-{}", Local::now().format("%Y%m%d-%H%M%S"), &uuid::Uuid::new_v4().to_string()[..6]),
        title,
        created: Local::now(),
        source,
        duration_s: 0.0,
        language: s.language,
        status: Status::Transcribing,
        error: None,
        transcribe_secs: None,
        chunks: Vec::new(),
        outputs: Vec::new(),
        speakers: Default::default(),
        chat: Vec::new(),
        notes: String::new(),
        gaps: Vec::new(),
        trimmed_s: 0.0,
        archived: false,
    };
    state.store.save_meeting(&m).map_err(err)?;
    Ok(m)
}

fn load_engine(state: &AppState, model: &Path, backend: Backend) -> anyhow::Result<Engine> {
    match Engine::load(&state.native_dir, model, backend) {
        Ok(e) => Ok(e),
        Err(e) if backend != Backend::Cpu => {
            log::warn("speech", format!("GPU load failed for {} ({e:#}); using the CPU", model.display()));
            Engine::load(&state.native_dir, model, Backend::Cpu)
        }
        Err(e) => Err(e),
    }
}

/// Lock the speech engine, loading the model first if needed (GPU with CPU fallback).
fn loaded_engine(state: &AppState) -> anyhow::Result<std::sync::MutexGuard<'_, Option<Engine>>> {
    let mut guard = state.engine.lock().unwrap();
    if state.engine_stale.swap(false, Ordering::Relaxed) {
        *guard = None;
    }
    if guard.is_none() {
        let s = state.store.load_settings();
        let model = PathBuf::from(&s.model_path);
        if !model.is_file() {
            anyhow::bail!("speech model not found at {}. Open Settings to download it.", model.display());
        }
        let engine = load_engine(state, &model, s.backend)?;
        *state.engine_backend.lock().unwrap() = Some(engine.backend_name().to_string());
        *guard = Some(engine);
    }
    Ok(guard)
}

/// Lock the speaker diarizer, loading it if needed. None when speakers are off or the model is missing.
fn loaded_diarizer(state: &AppState) -> anyhow::Result<Option<std::sync::MutexGuard<'_, Option<Engine>>>> {
    let s = state.store.load_settings();
    let path = PathBuf::from(&s.diarizer_path);
    if !s.speakers || !path.is_file() {
        return Ok(None);
    }
    let mut guard = state.diarizer.lock().unwrap();
    if state.diarizer_stale.swap(false, Ordering::Relaxed) {
        *guard = None;
    }
    if guard.is_none() {
        *guard = Some(load_engine(state, &path, s.backend)?);
    }
    Ok(Some(guard))
}

/// Where a transcription's audio comes from.
pub(crate) enum Input {
    /// An audio or video file, decoded with ffmpeg.
    File(PathBuf),
    /// A microphone recording spool (deleted once `audio.wav` is saved).
    Spool(PathBuf),
    /// A meeting's own `audio.wav` (16 kHz mono), read without ffmpeg.
    Wav(PathBuf),
    /// Several recordings joined in this order. The meetings they came from are removed once
    /// the joined audio is saved.
    Join(Vec<JoinPart>),
}

pub(crate) struct JoinPart {
    input: Input,
    info: join::Part,
    /// The meeting this part came from (none for a file).
    from: Option<String>,
}

impl Input {
    /// The audio of a meeting that isn't recording: a leftover spool first (it is only deleted
    /// once `audio.wav` is complete), then `audio.wav`, then the original file.
    fn of_meeting(store: &Store, m: &Meeting) -> Input {
        let (audio, spool) = (store.audio_path(&m.id), store.recording_path(&m.id));
        if spool.is_file() {
            Input::Spool(spool)
        } else if audio.is_file() {
            Input::Wav(audio)
        } else {
            Input::File(PathBuf::from(&m.source))
        }
    }

    /// 16 kHz mono PCM.
    fn pcm(&self) -> anyhow::Result<Vec<f32>> {
        match self {
            Input::File(p) => audio::decode_to_pcm(p),
            Input::Spool(p) => audio::read_spool(p),
            Input::Wav(p) => audio::read_wav(p),
            Input::Join(_) => anyhow::bail!("a join can't contain a join"),
        }
    }
}

/// Background job: get the PCM (decode a file, read a recording, or join several), save
/// audio.wav, then (when `transcribe`) detect speakers and transcribe. Without `transcribe` the
/// meeting is left Recorded, waiting for TRANSCRIBE.
fn spawn_transcription(app: AppHandle, id: String, input: Input, transcribe: bool) {
    std::thread::spawn(move || {
        let state = app.state::<AppState>();
        let emit = |stage: &str, done: usize, total: usize| {
            report(&app, Progress { id: id.clone(), stage: stage.into(), done, total });
        };
        let title = state.store.load_meeting(&id).map(|m| m.title).unwrap_or_default();
        let t0 = Instant::now();
        if transcribe {
            log::info("transcribe", format!("started \u{201c}{title}\u{201d}"));
        }
        let run = || -> anyhow::Result<bool> {
            emit(if transcribe { "decoding" } else { "saving audio" }, 0, 0);
            let (pcm, joined) = match &input {
                Input::Join(parts) => {
                    let mut all = Vec::new();
                    let mut infos = Vec::new();
                    for (i, part) in parts.iter().enumerate() {
                        emit("joining", i, parts.len());
                        let pcm = part.input.pcm().map_err(|e| e.context(format!("\u{201c}{}\u{201d}", part.info.title)))?;
                        infos.push(join::Part { duration_s: pcm.len() as f64 / audio::SAMPLE_RATE as f64, ..part.info.clone() });
                        all.extend(pcm);
                    }
                    (all, Some(join::merge(&infos)))
                }
                single => (single.pcm()?, None),
            };
            anyhow::ensure!(!pcm.is_empty(), "no audio was recorded");
            // Write the audio first, then publish the duration: the UI loads the player once duration > 0.
            audio::write_wav(&state.store.audio_path(&id), &pcm)?;
            if let Input::Spool(path) = &input {
                let _ = std::fs::remove_file(path);
            }
            // Phone copy in the background, so playback on the phone starts instantly.
            let wav = state.store.audio_path(&id);
            std::thread::spawn(move || {
                let _ = audio::phone_copy(&wav);
            });
            let m = state.store.edit_meeting(&id, |m| {
                m.duration_s = pcm.len() as f64 / audio::SAMPLE_RATE as f64;
                if let Some((gaps, notes)) = joined {
                    m.gaps = gaps;
                    if !notes.is_empty() {
                        m.notes = notes;
                    }
                }
                if !transcribe {
                    m.status = Status::Recorded;
                }
                Ok(m.clone())
            })?;
            let _ = app.emit("meeting-audio", id.clone());
            if let Input::Join(parts) = &input {
                // Everything the parts held (audio, notes, gaps) is in the joined meeting now.
                for pid in parts.iter().filter_map(|p| p.from.as_deref()) {
                    if busy(&state, pid).is_none() {
                        if let Err(e) = state.store.delete_meeting(pid) {
                            log::warn("record", format!("a joined part is still in the Library: {e:#}"));
                            continue;
                        }
                        brain::forget(&app, pid);
                        let _ = app.emit("meeting-updated", pid.to_string());
                    }
                }
                log::info("record", format!("joined {} parts into \u{201c}{title}\u{201d} ({})", parts.len(), fmt_ts(m.duration_s)));
            }
            if !transcribe {
                log::info("record", format!("saved \u{201c}{title}\u{201d} ({}); waiting for TRANSCRIBE", fmt_ts(m.duration_s)));
                return Ok(false);
            }

            // Speakers first, so transcription chunks follow speaker turns.
            let spans = match loaded_diarizer(&state)? {
                Some(mut d) => {
                    emit("detecting speakers", 0, 0);
                    let turns = d.as_mut().unwrap().diarize(&pcm)?;
                    mahdar_core::speaker_spans(&pcm, &turns)
                }
                None => mahdar_core::plain_spans(&pcm),
            };

            emit("loading model", 0, 0);
            let mut guard = loaded_engine(&state)?;
            let engine = guard.as_mut().unwrap();
            let (chunks, secs) = mahdar_core::transcribe_spans(engine, &pcm, &spans, &m.language, |done, total, _| {
                emit("transcribing", done, total)
            })?;
            drop(guard);

            let unclear = chunks.iter().filter(|c| !c.flag.is_empty()).count();
            log::info(
                "transcribe",
                format!(
                    "done \u{201c}{title}\u{201d}: {} of audio in {} · {} lines{}{}",
                    fmt_ts(m.duration_s),
                    fmt_ts(t0.elapsed().as_secs_f64()),
                    chunks.len(),
                    if unclear > 0 { format!(" · {unclear} unclear") } else { String::new() },
                    if chunks.iter().any(|c| c.speaker.is_some()) { " · with speakers" } else { "" }
                ),
            );
            // Into the meeting as it is now: its title or notes may have been edited meanwhile.
            state.store.edit_meeting(&id, |m| {
                if !chunks.iter().any(|c| c.speaker.is_some()) {
                    m.speakers.clear();
                }
                m.chunks = chunks;
                m.transcribe_secs = Some(secs);
                m.status = Status::Ready;
                Ok(())
            })?;
            Ok(true)
        };
        let transcribed = match run() {
            Ok(t) => t,
            Err(e) => {
                log::error("transcribe", format!("failed \u{201c}{title}\u{201d}: {e:#}"));
                let _ = state.store.edit_meeting(&id, |m| {
                    m.status = Status::Failed;
                    m.error = Some(format!("{e:#}"));
                    Ok(())
                });
                false
            }
        };
        clear_progress(&app, &id);
        let _ = app.emit("meeting-updated", id.clone());
        taskbar::flash(&app);
        if transcribed {
            after_transcription(&app, &id);
        }
    });
}

/// Why a meeting can't be changed right now (recording, transcribing, or another job on it).
fn busy(state: &AppState, id: &str) -> Option<&'static str> {
    if state.recorder.lock().unwrap().as_ref().is_some_and(|(_, rid)| rid == id) {
        return Some("is still recording");
    }
    if state.progress.lock().unwrap().contains_key(id) {
        return Some("is busy");
    }
    match state.store.load_meeting(id).map(|m| m.status) {
        Ok(Status::Recording) => Some("is still recording"),
        Ok(Status::Transcribing) => Some("is being transcribed"),
        _ => None,
    }
}

/// Settings → Automation: write an output and/or add the meeting to the Brain once its
/// transcript is ready. Failures are logged; the transcript itself is already saved.
fn after_transcription(app: &AppHandle, id: &str) {
    let s = app.state::<AppState>().store.load_settings();
    if !s.auto_output.is_empty() {
        if let Err(e) = do_generate(app, id, &s.auto_output) {
            log::warn("writer", format!("automatic output skipped: {e}"));
        }
    }
    if s.auto_index {
        if let Err(e) = brain::start_index(app, Some(vec![id.to_string()])) {
            log::warn("brain", format!("automatic indexing skipped: {e}"));
        }
    }
}

/// Create a meeting for an audio file and start transcribing it.
pub(crate) fn import_path(app: &AppHandle, p: &Path) -> CmdResult<String> {
    let state = app.state::<AppState>();
    let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    // Phone shortcuts often reuse names like "input.m4a": title those by date instead.
    let lower = stem.to_lowercase();
    let generic = ["", "input", "input_audio", "audio", "recording"].contains(&lower.as_str()) || lower.starts_with("new recording");
    let title = if generic {
        let when: chrono::DateTime<Local> =
            std::fs::metadata(p).and_then(|m| m.modified()).map(Into::into).unwrap_or_else(|_| Local::now());
        format!("Recording {}", when.format("%d %b %Y %H:%M"))
    } else {
        stem
    };
    let mut m = new_meeting(&state, title, p.display().to_string())?;
    // Dated by the file, as a join is: a recording imported later (watch folder, a phone's voice
    // memo) goes on the day it was made, in the calendar and the list.
    if let Ok(t) = std::fs::metadata(p).and_then(|x| x.modified()) {
        let t: chrono::DateTime<Local> = t.into();
        if t < m.created && chrono::Datelike::year(&t) >= 2000 {
            m.created = t;
            state.store.save_meeting(&m).map_err(err)?;
        }
    }
    let size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    log::info(
        "import",
        format!("{} ({:.1} MB) → \u{201c}{}\u{201d}", p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), size as f64 / 1e6, m.title),
    );
    spawn_transcription(app.clone(), m.id.clone(), Input::File(p.to_path_buf()), true);
    Ok(m.id)
}

/// Several files as one meeting: joined in the order of their dates (then names), transcribed.
#[tauri::command]
fn import_joined(app: AppHandle, paths: Vec<String>) -> CmdResult<String> {
    let state = app.state::<AppState>();
    if paths.len() < 2 {
        return Err("choose at least two files to join".into());
    }
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = paths
        .iter()
        .map(|p| (std::fs::metadata(p).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), PathBuf::from(p)))
        .collect();
    files.sort();
    let name = |p: &Path| p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let title = format!("{} + {} more", name(&files[0].1), files.len() - 1);
    let mut m = new_meeting(&state, title, format!("{} files joined", files.len()))?;
    if let Some(first) = files.first().map(|(t, _)| *t).filter(|t| *t > std::time::UNIX_EPOCH) {
        m.created = first.into();
        state.store.save_meeting(&m).map_err(err)?;
    }
    log::info("import", format!("joining {} files \u{2192} \u{201c}{}\u{201d}", files.len(), m.title));
    let parts = files
        .into_iter()
        .map(|(_, p)| JoinPart { info: join::Part { title: name(&p), ..Default::default() }, input: Input::File(p), from: None })
        .collect();
    spawn_transcription(app.clone(), m.id.clone(), Input::Join(parts), true);
    Ok(m.id)
}

/// Join meetings (in recording order) into a new one, before transcribing it. The parts are
/// removed once the joined audio is saved. Transcribes at once when Settings say to.
#[tauri::command]
fn join_meetings(app: AppHandle, ids: Vec<String>) -> CmdResult<String> {
    let state = app.state::<AppState>();
    if ids.len() < 2 {
        return Err("choose at least two meetings to join".into());
    }
    let mut parts = Vec::new();
    for id in &ids {
        let m = state.store.load_meeting(id).map_err(err)?;
        if let Some(why) = busy(&state, id) {
            return Err(format!("\u{201c}{}\u{201d} {why}", m.title));
        }
        parts.push(m);
    }
    parts.sort_by_key(|m| m.created);
    let title = parts[0].title.clone();
    let mut m = new_meeting(&state, title, format!("{} recordings joined", parts.len()))?;
    m.created = parts[0].created;
    m.language = parts[0].language.clone();
    let transcribe = state.store.load_settings().auto_transcribe;
    state.store.save_meeting(&m).map_err(err)?;
    log::info("record", format!("joining {} recordings \u{2192} \u{201c}{}\u{201d}", parts.len(), m.title));
    let parts = parts
        .into_iter()
        .map(|p| JoinPart {
            input: Input::of_meeting(&state.store, &p),
            info: join::Part { title: p.title.clone(), created: Some(p.created), duration_s: p.duration_s, gaps: p.gaps.clone(), notes: p.notes.clone() },
            from: Some(p.id),
        })
        .collect();
    spawn_transcription(app.clone(), m.id.clone(), Input::Join(parts), transcribe);
    Ok(m.id)
}

#[tauri::command]
fn import_audio(app: AppHandle, path: String) -> CmdResult<String> {
    import_path(&app, Path::new(&path))
}

#[tauri::command]
fn retranscribe(app: AppHandle, id: String) -> CmdResult<()> {
    start_retranscribe(app, id)
}

/// Transcribe a meeting again (speakers + text) with the current settings.
pub(crate) fn start_retranscribe(app: AppHandle, id: String) -> CmdResult<()> {
    let input = {
        let state = app.state::<AppState>();
        let language = state.store.load_settings().language;
        state
            .store
            .edit_meeting(&id, |m| {
                anyhow::ensure!(m.status != Status::Recording, "this meeting is still recording");
                let input = Input::of_meeting(&state.store, m);
                m.status = Status::Transcribing;
                m.error = None;
                m.language = language;
                Ok(input)
            })
            .map_err(err)?
    };
    spawn_transcription(app, id, input, true);
    Ok(())
}

/// Re-run unclear parts (all flagged chunks when `indices` is None) on smaller pieces.
#[tauri::command]
fn retry_chunks(app: AppHandle, id: String, indices: Option<Vec<usize>>) -> CmdResult<()> {
    start_retry(app, id, indices)
}

/// Re-run chosen chunks, or all flagged ones, on smaller pieces in the background.
pub(crate) fn start_retry(app: AppHandle, id: String, indices: Option<Vec<usize>>) -> CmdResult<()> {
    let indices = {
        let m = app.state::<AppState>().store.load_meeting(&id).map_err(err)?;
        indices.unwrap_or_else(|| (0..m.chunks.len()).filter(|&i| !m.chunks[i].flag.is_empty()).collect())
    };
    if indices.is_empty() {
        return Err("nothing to re-run".into());
    }
    std::thread::spawn(move || {
        let state = app.state::<AppState>();
        let emit = |done: usize, total: usize| {
            report(&app, Progress { id: id.clone(), stage: "retrying".into(), done, total });
        };
        emit(0, indices.len());
        let run = || -> anyhow::Result<usize> {
            let pcm = audio::read_wav(&state.store.audio_path(&id))?;
            let mut guard = loaded_engine(&state)?;
            let mut m = state.store.load_meeting(&id)?;
            let fixed = mahdar_core::retry_chunks(guard.as_mut().unwrap(), &pcm, &mut m.chunks, &indices, &m.language, emit)?;
            drop(guard);
            // Merge into the meeting as it is now, so a rename or new output made meanwhile isn't lost.
            state.store.edit_meeting(&id, |latest| {
                for &i in &indices {
                    if let (Some(dst), Some(src)) = (latest.chunks.get_mut(i), m.chunks.get(i)) {
                        dst.text = src.text.clone();
                        dst.flag = src.flag.clone();
                    }
                }
                Ok(())
            })?;
            Ok(fixed)
        };
        let msg = match run() {
            Ok(fixed) => format!("{fixed} of {} part{} now clean", indices.len(), if indices.len() > 1 { "s" } else { "" }),
            Err(e) => format!("re-run failed: {e:#}"),
        };
        log::info("transcribe", format!("re-run in {id}: {msg}"));
        let _ = app.emit("retry-done", (id.clone(), msg));
        clear_progress(&app, &id);
        let _ = app.emit("meeting-updated", id.clone());
    });
    Ok(())
}

// ---------- editing ----------

#[tauri::command]
fn update_chunk(state: State<AppState>, id: String, index: usize, text: String) -> CmdResult<()> {
    edit_line(&state.store, &id, index, &text).map_err(err)
}

#[tauri::command]
fn set_speaker_name(state: State<AppState>, id: String, speaker: u32, name: String) -> CmdResult<()> {
    name_speaker(&state.store, &id, speaker, &name).map_err(err)
}

/// Change the speaker of one line (fixes a wrong label).
#[tauri::command]
fn set_chunk_speaker(state: State<AppState>, id: String, index: usize, speaker: Option<u32>) -> CmdResult<()> {
    set_line_speaker(&state.store, &id, index, speaker).map_err(err)
}

// The same edits come from the window and from the phone.

pub(crate) fn edit_line(store: &Store, id: &str, index: usize, text: &str) -> anyhow::Result<()> {
    store.edit_meeting(id, |m| {
        let c = m.chunks.get_mut(index).context("no such line")?;
        c.text = text.trim().to_string();
        c.edited = true;
        c.flag.clear();
        Ok(())
    })
}

/// Name a speaker; an empty name goes back to "Speaker n".
pub(crate) fn name_speaker(store: &Store, id: &str, speaker: u32, name: &str) -> anyhow::Result<()> {
    store.edit_meeting(id, |m| {
        match name.trim() {
            "" => m.speakers.remove(&speaker),
            name => m.speakers.insert(speaker, name.to_string()),
        };
        Ok(())
    })
}

pub(crate) fn set_line_speaker(store: &Store, id: &str, index: usize, speaker: Option<u32>) -> anyhow::Result<()> {
    store.edit_meeting(id, |m| {
        m.chunks.get_mut(index).context("no such line")?.speaker = speaker;
        Ok(())
    })
}

/// Export an output, or the transcript when `output_id` is None, as .docx.
#[tauri::command]
fn export_docx(state: State<AppState>, id: String, output_id: Option<String>, path: String) -> CmdResult<()> {
    let m = state.store.load_meeting(&id).map_err(err)?;
    let date = m.created.format("%d %B %Y").to_string();
    let bytes = match output_id {
        Some(oid) => {
            let o = m.outputs.iter().find(|o| o.id == oid).ok_or("output not found")?;
            mahdar_core::export::markdown_to_docx(&m.title, &format!("{} · {date}", o.template_name), &o.text)
        }
        None => {
            let lines: Vec<(String, String, String)> = m
                .chunks
                .iter()
                .map(|c| (c, mahdar_core::asr::clean_text(&c.text)))
                .filter(|(_, t)| !t.is_empty())
                .map(|(c, t)| (fmt_ts(c.start_s), c.speaker.map(|n| m.speaker_name(n)).unwrap_or_default(), t))
                .collect();
            mahdar_core::export::transcript_to_docx(&m.title, &format!("Transcript · {date}"), &lines)
        }
    }
    .map_err(err)?;
    std::fs::write(path, bytes).map_err(err)
}

/// The transcript (plain text, Markdown, subtitles) or the whole meeting, as text to copy or save.
#[tauri::command]
fn meeting_text(state: State<AppState>, id: String, format: mahdar_core::text_export::TextFormat) -> CmdResult<String> {
    let m = state.store.load_meeting(&id).map_err(err)?;
    Ok(mahdar_core::text_export::render(&m, format))
}

/// Save a copy of the meeting's audio (as it plays in Mahdar: trimmed, joined) to `path`.
#[tauri::command]
async fn export_audio(app: AppHandle, id: String, path: String) -> CmdResult<()> {
    // Recordings can be hundreds of MB: copied off the window's thread.
    tauri::async_runtime::spawn_blocking(move || {
        let src = app.state::<AppState>().store.audio_path(&id);
        if !src.is_file() {
            return Err("this meeting's audio isn't ready yet".to_string());
        }
        std::fs::copy(&src, &path).map(|_| ()).map_err(err)
    })
    .await
    .map_err(err)?
}

// ---------- writing (outputs and questions) ----------

/// Send a prompt to the configured writer, starting the local server if needed.
/// `what` names the job in the log, e.g. "Minutes of Meeting for “<title>”".
/// Returns (text, provider label).
pub(crate) fn write_with_provider(app: &AppHandle, id: &str, what: &str, prompt: &str, reuse: bool) -> CmdResult<(String, String)> {
    let provider = app.state::<AppState>().store.load_settings().provider;
    write_with(app, &provider, id, what, prompt, reuse)
}

/// Like [`write_with_provider`], with an explicit engine (the Brain has its own setting).
pub(crate) fn write_with(app: &AppHandle, provider: &Provider, id: &str, what: &str, prompt: &str, reuse: bool) -> CmdResult<(String, String)> {
    let state = app.state::<AppState>();
    let local = state.store.load_settings().local;
    let label = provider.label();
    log::info("writer", format!("{what} · {label} · {} k chars", prompt.chars().count() / 1000));
    let t0 = Instant::now();
    if let Provider::Local { base_url, model } = provider {
        let child = summarize::ensure_local_server(base_url, model, &local, || {
            log::info("writer", format!("starting local model {model}"));
            report(app, Progress { id: id.to_string(), stage: "starting local model".into(), done: 0, total: 0 });
            let _ = app.emit("gen-stage", (id.to_string(), "starting local model"));
        })
        .map_err(|e| {
            clear_progress(app, id);
            log::error("writer", format!("{what}: {e:#}"));
            err(e)
        })?;
        if let Some(c) = child {
            if let Some(mut old) = state.flm.lock().unwrap().replace(c) {
                let _ = old.kill();
            }
        }
        let _ = app.emit("gen-stage", (id.to_string(), "writing"));
    }
    report(app, Progress { id: id.to_string(), stage: "writing".into(), done: 0, total: 0 });
    let res = summarize::generate(provider, prompt, reuse, &local);
    clear_progress(app, id);
    let reply = res.map_err(|e| {
        log::error("writer", format!("{what} failed after {} s: {e:#}", t0.elapsed().as_secs()));
        err(e)
    })?;
    let cost = match reply.cost_usd {
        Some(usd) => {
            let _ = state.store.add_spend(usd);
            format!(" · ${usd:.3} · {}", reply.usage)
        }
        None => String::new(),
    };
    log::info("writer", format!("{what} done in {} s{cost}", t0.elapsed().as_secs()));
    Ok((reply.text, label))
}

#[tauri::command]
fn list_templates(state: State<AppState>) -> Vec<Template> {
    let mut t = summarize::builtin_templates();
    t.extend(state.store.load_settings().custom_templates);
    t
}

#[tauri::command]
async fn generate_output(app: AppHandle, id: String, template_id: String) -> CmdResult<Output> {
    tauri::async_runtime::spawn_blocking(move || do_generate(&app, &id, &template_id)).await.map_err(err)?
}

/// Write an output for a meeting (blocking). Shared by the desktop UI and Mahdar Remote.
pub(crate) fn do_generate(app: &AppHandle, id: &str, template_id: &str) -> CmdResult<Output> {
    let (app, id, template_id) = (app.clone(), id.to_string(), template_id.to_string());
    {
        let state = app.state::<AppState>();
        let settings = state.store.load_settings();
        let template = summarize::builtin_templates()
            .into_iter()
            .chain(settings.custom_templates.clone())
            .find(|t| t.id == template_id)
            .ok_or("template not found")?;
        let m = state.store.load_meeting(&id).map_err(err)?;
        if m.chunks.is_empty() {
            return Err("this meeting has no transcript yet".to_string());
        }
        let prompt =
            summarize::build_prompt(&template, &settings.output_language, &m.title, &m.transcript_text(), &settings.glossary, &m.notes);
        let what = format!("{} for \u{201c}{}\u{201d}", template.name, m.title);
        let (text, provider) = write_with_provider(&app, &id, &what, &prompt, false)?;
        let out = Output {
            id: uuid::Uuid::new_v4().to_string(),
            template_id: template.id,
            template_name: template.name,
            provider,
            created: Local::now(),
            text,
        };
        // Into the meeting as it is now: it may have changed while the model was writing.
        state.store.edit_meeting(&id, |m| Ok(m.outputs.insert(0, out.clone()))).map_err(err)?;
        let _ = app.emit("meeting-updated", id.clone());
        Ok(out)
    }
}

#[tauri::command]
fn delete_output(state: State<AppState>, id: String, output_id: String) -> CmdResult<()> {
    state.store.edit_meeting(&id, |m| Ok(m.outputs.retain(|o| o.id != output_id))).map_err(err)
}

#[tauri::command]
async fn ask_meeting(app: AppHandle, id: String, question: String) -> CmdResult<ChatMsg> {
    tauri::async_runtime::spawn_blocking(move || do_ask(&app, &id, &question)).await.map_err(err)?
}

/// Answer a question about a meeting (blocking). Shared by the desktop UI and Mahdar Remote.
pub(crate) fn do_ask(app: &AppHandle, id: &str, question: &str) -> CmdResult<ChatMsg> {
    let (app, id, question) = (app.clone(), id.to_string(), question.to_string());
    {
        let state = app.state::<AppState>();
        let settings = state.store.load_settings();
        let m = state.store.load_meeting(&id).map_err(err)?;
        if m.chunks.is_empty() {
            return Err("this meeting has no transcript yet".to_string());
        }
        let history: Vec<(String, String)> =
            m.chat.iter().rev().take(10).rev().map(|c| (c.role.clone(), c.text.clone())).collect();
        let prompt =
            summarize::build_question(&m.title, &m.transcript_text(), &settings.glossary, &m.notes, &history, question.trim());
        let what = format!("question about \u{201c}{}\u{201d}", m.title);
        let (text, provider) = write_with_provider(&app, &id, &what, &prompt, true)?;
        let q = ChatMsg { role: "user".into(), text: question.trim().into(), created: Local::now(), provider: String::new() };
        let a = ChatMsg { role: "assistant".into(), text, created: Local::now(), provider };
        state.store.edit_meeting(&id, |m| Ok(m.chat.extend([q, a.clone()]))).map_err(err)?;
        Ok(a)
    }
}

#[tauri::command]
fn clear_chat(state: State<AppState>, id: String) -> CmdResult<()> {
    state.store.edit_meeting(&id, |m| Ok(m.chat.clear())).map_err(err)
}

// ---------- notes ----------

#[tauri::command]
fn save_notes(state: State<AppState>, id: String, notes: String) -> CmdResult<()> {
    state.store.edit_meeting(&id, |m| Ok(m.notes = notes)).map_err(err)
}

#[tauri::command]
fn read_notes_file(path: String) -> CmdResult<String> {
    mahdar_core::notes::read_file(Path::new(&path)).map_err(err)
}

/// Seconds of transcript either side of a note's time that the fill-in sees.
const FILL_WINDOW_S: f64 = 180.0;

#[tauri::command]
async fn fill_note(app: AppHandle, id: String, at: f64, note: String) -> CmdResult<String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let settings = state.store.load_settings();
        let m = state.store.load_meeting(&id).map_err(err)?;
        let excerpt = m.transcript_between(at - FILL_WINDOW_S, at + FILL_WINDOW_S);
        if excerpt.is_empty() {
            return Err(format!("nothing was transcribed around {}", fmt_ts(at)));
        }
        let prompt = summarize::build_fill(&m.title, &excerpt, &settings.glossary, at, &note);
        let what = format!("note at {} in \u{201c}{}\u{201d}", fmt_ts(at), m.title);
        // Own job id, so the OUTPUTS timeline doesn't show this as an output being written.
        write_with_provider(&app, &format!("{id}#note"), &what, &prompt, false).map(|(text, _)| text.trim().to_string())
    })
    .await
    .map_err(err)?
}

// ---------- recording ----------

/// Start recording into a new meeting, written to disk as it goes. Returns the meeting id.
/// `stealth`: the taskbar doesn't show it (see [`set_stealth`]).
#[tauri::command]
fn start_recording(app: AppHandle, state: State<AppState>, title: Option<String>, stealth: Option<bool>) -> CmdResult<String> {
    let mut rec = state.recorder.lock().unwrap();
    if rec.is_some() {
        return Err("already recording".into());
    }
    let mut m = new_meeting(&state, recording_title(title), "microphone".into())?;
    m.status = Status::Recording;
    state.store.save_meeting(&m).map_err(err)?;
    // Gaps (laptop asleep, microphone lost) go into the meeting as they happen, so a crash keeps them too.
    let (h, gid) = (app.clone(), m.id.clone());
    let on_gap = move |g: &audio::Gap| {
        let _ = h.state::<AppState>().store.edit_meeting(&gid, |m| Ok(m.gaps.push(g.clone())));
    };
    let with_laptop = state.store.load_settings().record_laptop;
    match Recorder::start(&state.store.recording_path(&m.id), with_laptop, on_gap) {
        Ok(r) => {
            let stealth = stealth.unwrap_or(false);
            state.stealth.store(stealth, Ordering::Relaxed);
            log::info("record", format!("recording \u{201c}{}\u{201d}{}", m.title, if stealth { " (stealth)" } else { "" }));
            *rec = Some((r, m.id.clone()));
            Ok(m.id)
        }
        Err(e) => {
            let _ = state.store.delete_meeting(&m.id);
            Err(err(e))
        }
    }
}

fn recording_title(title: Option<String>) -> String {
    title
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| format!("Recording {}", Local::now().format("%d %b %Y %H:%M")))
}

#[derive(Serialize)]
struct RecordingLevel {
    /// Peak level 0..1.
    level: f32,
    /// Seconds of audio recorded (gaps and pauses not included).
    seconds: f64,
    gaps: Vec<audio::Gap>,
    paused: bool,
    /// Whether the laptop's sound is recorded too, and its level 0..1.
    laptop: audio::Laptop,
    laptop_level: f32,
    /// The microphone hears the laptop's speakers: headphones would give a cleaner recording.
    echo: bool,
    /// Why recording stopped by itself (e.g. the disk is full); None while it is running.
    failed: Option<String>,
}

#[tauri::command]
fn recording_level(state: State<AppState>) -> Option<RecordingLevel> {
    state.recorder.lock().unwrap().as_ref().map(|(r, _)| {
        let (laptop, laptop_level) = r.laptop();
        RecordingLevel { level: r.level(), seconds: r.seconds(), gaps: r.gaps(), paused: r.is_paused(), laptop, laptop_level, echo: r.speakers_echo(), failed: r.failure() }
    })
}

// ---------- archive ----------

/// Move meetings to the archive (out of the Library list) or back. Returns how many changed.
#[tauri::command]
fn set_archived(state: State<AppState>, ids: Vec<String>, archived: bool) -> CmdResult<usize> {
    // Refuse first, so a mixed selection doesn't half-happen.
    for id in &ids {
        if let Some(why) = busy(&state, id) {
            let title = state.store.load_meeting(id).map(|m| m.title).unwrap_or_default();
            return Err(format!("\u{201c}{title}\u{201d} {why}"));
        }
    }
    let mut changed = 0;
    for id in &ids {
        let was = state.store.edit_meeting(id, |m| Ok(std::mem::replace(&mut m.archived, archived))).map_err(err)?;
        changed += usize::from(was != archived);
    }
    log::info("library", format!("{} {changed} meeting{}", if archived { "archived" } else { "unarchived" }, if changed == 1 { "" } else { "s" }));
    Ok(changed)
}

// ---------- trimming ----------

/// The meeting's waveform as `n` peaks (0..1), for the trim editor.
#[tauri::command]
async fn audio_peaks(app: AppHandle, id: String, n: usize) -> CmdResult<Vec<f32>> {
    tauri::async_runtime::spawn_blocking(move || {
        let pcm = audio::read_wav(&app.state::<AppState>().store.audio_path(&id)).map_err(err)?;
        Ok(audio::peaks(&pcm, n.clamp(10, 4000)))
    })
    .await
    .map_err(err)?
}

/// Cut parts (start, end, or the middle) out of a meeting's audio. The transcript, gaps and
/// note stamps follow. The first trim keeps the original audio and transcript for RESTORE ORIGINAL.
#[tauri::command]
async fn trim_meeting(app: AppHandle, id: String, cuts: Vec<(f64, f64)>) -> CmdResult<()> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        if let Some(why) = busy(&state, &id) {
            return Err(format!("this meeting {why}"));
        }
        let wav = state.store.audio_path(&id);
        let pcm = audio::read_wav(&wav).map_err(|e| format!("no audio to trim: {e:#}"))?;
        let duration = pcm.len() as f64 / audio::SAMPLE_RATE as f64;
        let cuts = trim::normalize(&cuts, duration);
        let removed: f64 = cuts.iter().map(|(a, b)| b - a).sum();
        if cuts.is_empty() {
            return Err("nothing to cut".into());
        }
        if duration - removed < 1.0 {
            return Err("that would cut the whole recording".into());
        }
        let (original, backup_path) = (state.store.original_audio_path(&id), state.store.trim_backup_path(&id));
        let kept = match std::fs::read(&backup_path) {
            Ok(b) => Some(serde_json::from_slice::<trim::Backup>(&b).map_err(err)?),
            Err(_) => {
                // First trim: keep the original audio (and, below, what the meeting had).
                std::fs::copy(&wav, &original).map_err(err)?;
                None
            }
        };
        // Write next to it, then swap, so a failure leaves the old audio in place.
        let next = wav.with_file_name("audio.trimmed.wav");
        audio::write_wav(&next, &trim::pcm(&pcm, audio::SAMPLE_RATE, &cuts)).map_err(err)?;
        // The slow part is done: cut the meeting as it is now, so notes or a title saved
        // meanwhile (from the phone) stay.
        let m = state
            .store
            .edit_meeting(&id, |m| {
                let mut backup = kept.unwrap_or_else(|| trim::Backup::of(m));
                backup.take_new_transcript(m);
                backup.add_trim(&cuts);
                m.duration_s = duration;
                trim::apply(m, &cuts);
                backup.notes_after = m.notes.clone();
                mahdar_core::store::write_atomic(&backup_path, &serde_json::to_vec(&backup)?)?;
                replace_file(&next, &wav).context("could not replace the audio")?;
                Ok(m.clone())
            })
            .map_err(|e| {
                let _ = std::fs::remove_file(&next);
                err(e)
            })?;
        log::info("trim", format!("\u{201c}{}\u{201d}: cut {} in {} part{} \u{2192} {}", m.title, fmt_ts(removed), cuts.len(), if cuts.len() == 1 { "" } else { "s" }, fmt_ts(m.duration_s)));
        refresh_phone_copy(&wav);
        let _ = app.emit("meeting-audio", id.clone());
        let _ = app.emit("meeting-updated", id);
        Ok(())
    })
    .await
    .map_err(err)?
}

/// Undo every trim: the original audio, transcript and gaps come back (and the notes, unless
/// they were edited since). A transcript made after the trim is kept, moved to the original's times.
#[tauri::command]
async fn restore_original(app: AppHandle, id: String) -> CmdResult<()> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        if let Some(why) = busy(&state, &id) {
            return Err(format!("this meeting {why}"));
        }
        let (wav, original, backup_path) = (state.store.audio_path(&id), state.store.original_audio_path(&id), state.store.trim_backup_path(&id));
        let backup: trim::Backup = std::fs::read(&backup_path)
            .map_err(|_| "the original isn't kept for this meeting".to_string())
            .and_then(|b| serde_json::from_slice(&b).map_err(err))?;
        if !original.is_file() {
            return Err("the original audio is missing".into());
        }
        let m = state
            .store
            .edit_meeting(&id, |m| {
                mahdar_core::store::write_atomic(&state.store.before_restore_path(&id), &serde_json::to_vec_pretty(m)?)?;
                replace_file(&original, &wav).context("could not put the original back")?;
                backup.restore(m);
                Ok(m.clone())
            })
            .map_err(err)?;
        let _ = std::fs::remove_file(&backup_path);
        log::info("trim", format!("\u{201c}{}\u{201d}: original restored ({})", m.title, fmt_ts(m.duration_s)));
        refresh_phone_copy(&wav);
        let _ = app.emit("meeting-audio", id.clone());
        let _ = app.emit("meeting-updated", id);
        Ok(())
    })
    .await
    .map_err(err)?
}

/// Move `from` over `to`. The player may still hold `to` open for a moment: retry briefly.
fn replace_file(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut tries = 0;
    loop {
        match std::fs::rename(from, to) {
            Err(e) if tries < 10 => {
                tries += 1;
                log::warn("trim", format!("audio busy ({e}); retrying"));
                std::thread::sleep(std::time::Duration::from_millis(300));
            }
            r => return r,
        }
    }
}

/// Make the phone's copy again after the audio changed (in the background).
fn refresh_phone_copy(wav: &Path) {
    let _ = std::fs::remove_file(wav.with_file_name("audio-phone.m4a"));
    let wav = wav.to_path_buf();
    std::thread::spawn(move || {
        let _ = audio::phone_copy(&wav);
    });
}

/// Pause (the microphone closes; the laptop may sleep) or resume the recording.
#[tauri::command]
fn pause_recording(state: State<AppState>, paused: bool) -> CmdResult<()> {
    let rec = state.recorder.lock().unwrap();
    let (r, _) = rec.as_ref().ok_or("not recording")?;
    r.set_paused(paused);
    Ok(())
}

/// Stealth on or off for the recording in progress: on, the Windows taskbar shows no REC badge
/// and the window title no "● REC" (the screen side is the UI's).
#[tauri::command]
fn set_stealth(state: State<AppState>, on: bool) {
    state.stealth.store(on, Ordering::Relaxed);
}

#[tauri::command]
fn stop_recording(app: AppHandle, state: State<AppState>, title: Option<String>, notes: Option<String>) -> CmdResult<String> {
    let (rec, id) = state.recorder.lock().unwrap().take().ok_or("not recording")?;
    state.stealth.store(false, Ordering::Relaxed);
    let stopped = rec.stop();
    let m = state
        .store
        .edit_meeting(&id, |m| {
            if title.as_deref().is_some_and(|t| !t.trim().is_empty()) {
                m.title = recording_title(title);
            }
            if let Some(n) = notes.filter(|n| !n.trim().is_empty()) {
                m.notes = n;
            }
            m.status = Status::Transcribing;
            Ok(m.clone())
        })
        .map_err(err)?;
    let spool = state.store.recording_path(&id);
    if let Err(e) = stopped {
        // The spool is still good up to its last checkpoint: transcribe what was saved.
        log::error("record", format!("\u{201c}{}\u{201d}: recorder failed: {e:#}", m.title));
    }
    log::info("record", format!("recorded {} \u{2192} \u{201c}{}\u{201d}", fmt_ts(audio::spool_seconds(&spool)), m.title));
    let transcribe = state.store.load_settings().auto_transcribe;
    spawn_transcription(app, id.clone(), Input::Spool(spool), transcribe);
    Ok(id)
}

/// Titles of unfinished recordings recovered at startup (each is returned once).
#[tauri::command]
fn take_recovered(state: State<AppState>) -> Vec<String> {
    std::mem::take(&mut *state.recovered.lock().unwrap())
}

fn native_dir(app: &AppHandle) -> PathBuf {
    let bundled = app.path().resource_dir().map(|d| d.join("native")).ok();
    match bundled {
        Some(d) if d.join("transcribe.dll").is_file() => d,
        _ => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("native"),
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        // First, so a second launch (a double-click on the shortcut, or the watchdog misreading
        // a running app as crashed) exits before setup: there it would take this instance's
        // live recording for a crashed one, recover it and delete the file still being written.
        // It brings this window to the front instead.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            log::info("app", "Mahdar was started again; showing this window instead");
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.unminimize();
                let _ = w.show();
                let _ = w.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| {
            let data_dir = app.path().app_data_dir()?;
            log::init(&data_dir);
            let recovered = std::env::args().any(|a| a == "--recovered");
            log::info(
                "app",
                format!("Mahdar {} started (pid {}){}", env!("CARGO_PKG_VERSION"), std::process::id(), if recovered { " by the watchdog after a crash" } else { "" }),
            );
            watchdog::write_app_file(&data_dir);
            let store = Store::new(data_dir)?;
            let s = store.load_settings();
            store.save_settings(&s)?;
            // Jobs don't survive a restart: mark interrupted transcriptions as failed (re-transcribe
            // fixes them), or, after a crash restart by the watchdog, start them again.
            let mut resume = Vec::new();
            // Recordings cut off by a crash, power loss or forced restart: keep what reached the disk.
            let mut recover = Vec::new();
            for summary in store.list_meetings()? {
                if summary.status == Status::Recording {
                    let Ok(mut m) = store.load_meeting(&summary.id) else { continue };
                    let secs = audio::spool_seconds(&store.recording_path(&m.id));
                    if secs >= 1.0 {
                        log::warn("record", format!("recovering unfinished recording \u{201c}{}\u{201d} ({})", m.title, fmt_ts(secs)));
                        m.status = Status::Transcribing;
                        recover.push((m.id.clone(), format!("{} ({})", m.title, fmt_ts(secs))));
                    } else {
                        log::warn("record", format!("\u{201c}{}\u{201d} stopped before any audio was saved", m.title));
                        m.status = Status::Failed;
                        m.error = Some("Mahdar stopped before any audio was saved.".into());
                    }
                    store.save_meeting(&m)?;
                } else if summary.status == Status::Transcribing {
                    if recovered {
                        log::warn("app", format!("resuming interrupted transcription \u{201c}{}\u{201d}", summary.title));
                        resume.push(summary.id.clone());
                    } else if let Ok(mut m) = store.load_meeting(&summary.id) {
                        log::warn("app", format!("\u{201c}{}\u{201d} was interrupted while transcribing", m.title));
                        m.status = Status::Failed;
                        m.error = Some("Mahdar was closed while transcribing. Use Re-transcribe.".into());
                        store.save_meeting(&m)?;
                    }
                }
            }
            let watchdog_on = s.watchdog;
            let native_dir = native_dir(app.handle());
            app.manage(AppState {
                store,
                native_dir,
                engine: Mutex::new(None),
                engine_backend: Mutex::new(None),
                engine_stale: AtomicBool::new(false),
                diarizer: Mutex::new(None),
                diarizer_stale: AtomicBool::new(false),
                recorder: Mutex::new(None),
                stealth: AtomicBool::new(false),
                recovered: Mutex::new(recover.iter().map(|(_, t)| t.clone()).collect()),
                flm: Mutex::new(None),
                remote: Mutex::new(None),
                progress: Mutex::new(Default::default()),
                remote_state: Mutex::new("starting".into()),
                brain: Default::default(),
                update: Default::default(),
                started: Local::now(),
            });
            for id in resume {
                let _ = start_retranscribe(app.handle().clone(), id);
            }
            for (id, _) in recover {
                let spool = app.state::<AppState>().store.recording_path(&id);
                spawn_transcription(app.handle().clone(), id, Input::Spool(spool), s.auto_transcribe);
            }
            if watchdog_on {
                watchdog::sync(&app.path().app_data_dir()?, true);
            }
            watch::spawn(app.handle().clone());
            // Make phone copies for meetings that don't have one yet (one at a time, in the background).
            let h = app.handle().clone();
            std::thread::spawn(move || {
                let state = h.state::<AppState>();
                for m in state.store.list_meetings().unwrap_or_default() {
                    let wav = state.store.audio_path(&m.id);
                    if wav.is_file() {
                        let _ = audio::phone_copy(&wav);
                    }
                }
            });
            restart_remote(app.handle());
            update::spawn(app.handle().clone());
            taskbar::spawn(app.handle().clone());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            save_settings,
            engine_status,
            download_model,
            list_meetings,
            get_meeting,
            rename_meeting,
            delete_meeting,
            audio_path,
            save_text_file,
            import_audio,
            clipboard_files,
            retranscribe,
            retry_chunks,
            update_chunk,
            set_speaker_name,
            set_chunk_speaker,
            export_docx,
            meeting_text,
            export_audio,
            start_recording,
            recording_level,
            stop_recording,
            pause_recording,
            set_stealth,
            audio_peaks,
            set_archived,
            trim_meeting,
            restore_original,
            join_meetings,
            import_joined,
            list_templates,
            generate_output,
            delete_output,
            ask_meeting,
            clear_chat,
            save_notes,
            read_notes_file,
            fill_note,
            take_recovered,
            remote_info,
            remote_new_token,
            remote_setup_https,
            api_key_status,
            api_key_save,
            api_key_test,
            api_key_delete,
            monitor_snapshot,
            brain::brain_status,
            brain::brain_index,
            brain::brain_entities,
            brain::brain_entity,
            brain::brain_ask,
            brain::brain_asks,
            brain::todo_list,
            brain::todo_add,
            brain::todo_edit,
            brain::todo_done,
            brain::todo_remove,
            brain::brain_brief,
            storage_info,
            open_place,
            speech_models,
            local_models,
            brain::brain_thread,
            brain::brain_delete_thread,
            open_log_folder,
            open_data_folder,
            update::update_status,
            update::update_check,
            update::update_install,
            update::update_open_releases,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Mahdar")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                let state = app.state::<AppState>();
                if let Some(mut child) = state.flm.lock().unwrap().take() {
                    let _ = child.kill();
                }
                // A normal close: the watchdog must not restart Mahdar.
                watchdog::remove_app_file(state.store.root());
                log::info("app", "Mahdar closed");
                update::install_on_exit(app);
            }
        });
}
