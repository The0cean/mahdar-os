//! Mahdar Brain in the app: indexing meetings on demand, questions across meetings, and
//! people/organisation/topic pages. The index lives in `<data>/brain.db`; the embedding model
//! in `<data>/models` (downloaded on first use). See the `mahdar-brain` crate.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use mahdar_brain::{ask, embed, tags, text, AskRow, Brain, Brief, Doc, EntityPage, EntityRow, Filter, Todo};
use mahdar_core::log;
use mahdar_core::store::{Meeting, Status};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};

use crate::{clear_progress, err, report, AppState, CmdResult, Progress};

/// Progress key of the indexing job (shown in Monitor and polled by the phone).
pub const INDEX_JOB: &str = "brain-index";
/// Progress key of a question across meetings (phone jobs).
pub const ASK_JOB: &str = "brain-ask";
/// Excerpts sent with a question.
const TOP_K: usize = 20;

#[derive(Default)]
pub struct BrainState {
    db: Mutex<Option<Arc<Brain>>>,
    embedder: Mutex<Option<embed::Embedder>>,
    busy: AtomicBool,
    /// Questions from the phone: ticket → how it went (the last few).
    tickets: Mutex<(u64, std::collections::BTreeMap<u64, Ticket>)>,
}

#[derive(Clone)]
enum Ticket {
    Running,
    Done(AskRow),
    Failed(String),
}

/// A phone question as the phone polls it.
#[derive(Serialize)]
pub struct TicketView {
    /// "running" | "done" | "failed" | "unknown"
    pub state: &'static str,
    pub stage: Option<String>,
    pub row: Option<AskRow>,
    pub error: Option<String>,
}

impl BrainState {
    /// Indexing is running.
    pub(crate) fn is_busy(&self) -> bool {
        self.busy.load(Ordering::SeqCst)
    }
}

fn models_root(app: &AppHandle) -> PathBuf {
    app.state::<AppState>().store.root().join("models")
}

fn db(app: &AppHandle) -> anyhow::Result<Arc<Brain>> {
    let state = app.state::<AppState>();
    let mut g = state.brain.db.lock().unwrap();
    if g.is_none() {
        *g = Some(Arc::new(Brain::open(&state.store.root().join("brain.db"))?));
    }
    Ok(g.as_ref().unwrap().clone())
}

/// Download the embedding model if it isn't there yet, reporting progress under `job`.
fn ensure_model(app: &AppHandle, job: &str) -> anyhow::Result<()> {
    let root = models_root(app);
    if embed::model_present(&root) {
        return Ok(());
    }
    log::info("brain", format!("downloading the search model ({}, {} MB)", embed::MODEL_NAME, embed::model_bytes() / 1_000_000));
    let dir = embed::model_dir(&root);
    let total = embed::model_bytes();
    let mut before = 0u64;
    for (url, name, bytes) in embed::model_files() {
        let dest = dir.join(name);
        if !dest.is_file() {
            let mut last = 0u64;
            mahdar_core::download(&url, &dest, bytes, |done, _| {
                if done - last > 4 << 20 {
                    last = done;
                    report(app, Progress { id: job.into(), stage: "downloading search model".into(), done: ((before + done) >> 20) as usize, total: (total >> 20) as usize });
                }
            })?;
        }
        before += bytes;
    }
    log::info("brain", "search model ready");
    for old in embed::OLD_MODEL_DIRS {
        let dir = root.join(old);
        if dir.is_dir() {
            match std::fs::remove_dir_all(&dir) {
                Ok(()) => log::info("brain", format!("removed the previous search model ({old})")),
                Err(e) => log::warn("brain", format!("could not remove the previous search model {}: {e}", dir.display())),
            }
        }
    }
    Ok(())
}

/// Lock the embedder, loading it first if needed.
fn with_embedder<T>(app: &AppHandle, job: &str, f: impl FnOnce(&mut embed::Embedder) -> anyhow::Result<T>) -> anyhow::Result<T> {
    ensure_model(app, job)?;
    let state = app.state::<AppState>();
    let mut g = state.brain.embedder.lock().unwrap();
    if g.is_none() {
        *g = Some(embed::Embedder::load(&models_root(app))?);
    }
    f(g.as_mut().unwrap())
}

fn lines(m: &Meeting) -> Vec<text::Line> {
    m.chunks
        .iter()
        .map(|c| text::Line {
            start_s: c.start_s,
            end_s: c.end_s,
            speaker: c.speaker.map(|n| m.speaker_name(n)),
            text: mahdar_core::asr::clean_text(&c.text),
        })
        .collect()
}

fn transcript_hash(m: &Meeting) -> String {
    text::hash(&m.transcript_text())
}

/// Index one meeting: passages + embeddings (local), then tags (writer). A tagging failure
/// leaves the search index in place and is recorded, so the meeting shows "not tagged".
fn index_meeting(app: &AppHandle, id: &str) -> anyhow::Result<bool> {
    let state = app.state::<AppState>();
    let m = state.store.load_meeting(id)?;
    anyhow::ensure!(m.status == Status::Ready && !m.chunks.is_empty(), "“{}” has no transcript yet", m.title);
    let brain = db(app)?;
    let t0 = std::time::Instant::now();
    let passages = text::passages(&lines(&m));
    let texts: Vec<String> = passages.iter().map(|p| p.text.clone()).collect();
    let embeddings = with_embedder(app, INDEX_JOB, |e| e.passages(&texts))?;
    let doc = Doc { id: m.id.clone(), title: m.title.clone(), created: m.created.to_rfc3339(), hash: transcript_hash(&m) };
    brain.index(&doc, &passages, &embeddings)?;
    log::info("brain", format!("indexed “{}”: {} passages in {:.1} s", m.title, passages.len(), t0.elapsed().as_secs_f64()));

    let settings = state.store.load_settings();
    let prompt = tags::prompt(&m.title, &m.created.format("%A %d %b %Y").to_string(), &m.transcript_text(), &settings.glossary, &brain.entities_all()?);
    let what = format!("Brain tags for “{}”", m.title);
    let tagged = crate::write_with(app, &settings.brain_engine(), "brain-tag", &what, &prompt, false)
        .map_err(anyhow::Error::msg)
        .and_then(|(reply, _)| tags::parse(&reply))
        .and_then(|t| {
            let n = t.entities.len();
            brain.set_tags(&m.id, &t)?;
            log::info("brain", format!("tagged “{}”: {n} entities, {} decisions, {} actions", m.title, t.decisions.len(), t.actions.len()));
            Ok(())
        });
    if let Err(e) = tagged {
        log::warn("brain", format!("“{}” is searchable but not tagged: {e:#}", m.title));
        brain.set_tag_error(&m.id, &format!("{e:#}"))?;
        return Ok(false);
    }
    Ok(true)
}

/// Give a meeting's passages vectors from the current search model (they were made by the
/// model of an earlier version). Its tags are kept: the writer isn't asked again.
fn refresh_meeting(app: &AppHandle, id: &str) -> anyhow::Result<()> {
    let brain = db(app)?;
    let todo = brain.stale_passages(id)?;
    let texts: Vec<String> = todo.iter().map(|(_, t)| t.clone()).collect();
    let vectors = with_embedder(app, INDEX_JOB, |e| e.passages(&texts))?;
    brain.set_embeddings(&todo.iter().map(|(id, _)| *id).zip(vectors).collect::<Vec<_>>())?;
    Ok(())
}

/// Where each meeting stands in the Brain. `stale`: its search vectors are from an earlier model.
fn meeting_state(m_hash: &str, idx: Option<&mahdar_brain::IndexedDoc>, stale: bool) -> &'static str {
    match idx {
        None => "not_indexed",
        Some(d) if d.transcript_hash != m_hash => "out_of_date",
        Some(d) if !d.tagged => "untagged",
        Some(_) if stale => "refresh",
        Some(_) => "indexed",
    }
}

#[derive(Serialize)]
pub struct BrainStatus {
    pub meetings: usize,
    pub indexed: usize,
    pub out_of_date: usize,
    pub untagged: usize,
    /// Indexed and tagged, but searched by meaning with an earlier model's vectors: updating
    /// them is local and quick (no writer).
    pub refresh: usize,
    pub busy: bool,
    pub model_present: bool,
    pub model: String,
    pub model_mb: u64,
    /// meeting id → "indexed" | "refresh" | "untagged" | "out_of_date" | "not_indexed" (ready meetings only)
    pub states: HashMap<String, String>,
}

pub fn status(app: &AppHandle) -> anyhow::Result<BrainStatus> {
    let state = app.state::<AppState>();
    let brain = db(app)?;
    let ready: Vec<Meeting> = state
        .store
        .list_meetings()?
        .into_iter()
        .filter(|s| s.status == Status::Ready)
        .filter_map(|s| state.store.load_meeting(&s.id).ok())
        .filter(|m| !m.chunks.is_empty())
        .collect();
    brain.sync_titles(&ready.iter().map(|m| (m.id.clone(), m.title.clone())).collect::<Vec<_>>())?;
    let idx: HashMap<String, mahdar_brain::IndexedDoc> = brain.indexed()?.into_iter().map(|d| (d.meeting_id.clone(), d)).collect();
    let stale = brain.stale_docs()?;
    let mut states = HashMap::new();
    for m in &ready {
        states.insert(m.id.clone(), meeting_state(&transcript_hash(m), idx.get(&m.id), stale.contains(&m.id)).to_string());
    }
    let count = |s: &str| states.values().filter(|v| v.as_str() == s).count();
    Ok(BrainStatus {
        meetings: ready.len(),
        indexed: count("indexed") + count("untagged") + count("refresh"),
        out_of_date: count("out_of_date"),
        untagged: count("untagged"),
        refresh: count("refresh"),
        busy: state.brain.busy.load(Ordering::SeqCst),
        model_present: embed::model_present(&models_root(app)),
        model: embed::MODEL_NAME.into(),
        model_mb: embed::model_bytes() / 1_000_000,
        states,
    })
}

/// Index the given meetings, or every ready meeting that isn't indexed, is out of date or
/// isn't tagged yet, or whose search vectors are from an earlier model. Runs in the
/// background; progress under [`INDEX_JOB`].
pub fn start_index(app: &AppHandle, ids: Option<Vec<String>>) -> CmdResult<usize> {
    let st = status(app).map_err(err)?;
    let targets: Vec<(String, bool)> = match ids {
        Some(ids) => ids.into_iter().filter(|id| st.states.contains_key(id)).collect::<Vec<_>>(),
        None => st.states.iter().filter(|(_, s)| s.as_str() != "indexed").map(|(id, _)| id.clone()).collect(),
    }
    .into_iter()
    .map(|id| {
        let refresh = st.states.get(&id).is_some_and(|s| s == "refresh");
        (id, refresh)
    })
    .collect();
    if targets.is_empty() {
        return Err("nothing to index: every transcribed meeting is already in the Brain".into());
    }
    let state = app.state::<AppState>();
    if state.brain.busy.swap(true, Ordering::SeqCst) {
        return Err("the Brain is already indexing".into());
    }
    let n = targets.len();
    log::info("brain", format!("indexing {n} meeting{}", if n == 1 { "" } else { "s" }));
    let app = app.clone();
    std::thread::spawn(move || {
        let state = app.state::<AppState>();
        let (mut ok, mut failed) = (0, 0);
        for (i, (id, refresh)) in targets.iter().enumerate() {
            let title = state.store.load_meeting(id).map(|m| m.title).unwrap_or_default();
            let stage = if *refresh { format!("updating search for “{title}”") } else { format!("indexing “{title}”") };
            report(&app, Progress { id: INDEX_JOB.into(), stage, done: i, total: n });
            let res = if *refresh { refresh_meeting(&app, id) } else { index_meeting(&app, id).map(|_| ()) };
            match res {
                Ok(_) => ok += 1,
                Err(e) => {
                    failed += 1;
                    log::error("brain", format!("could not index “{title}”: {e:#}"));
                }
            }
            let _ = app.emit("brain-updated", ());
        }
        clear_progress(&app, INDEX_JOB);
        state.brain.busy.store(false, Ordering::SeqCst);
        log::info("brain", format!("indexing finished: {ok} done{}", if failed > 0 { format!(", {failed} failed") } else { String::new() }));
        let _ = app.emit("brain-updated", ());
    });
    Ok(n)
}

#[derive(Deserialize, Default)]
pub struct AskBody {
    pub question: String,
    #[serde(default)]
    pub entity: Option<String>,
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub to: Option<String>,
    /// Follow up this conversation (id of its first question).
    #[serde(default)]
    pub thread: Option<i64>,
}

/// Earlier turns sent with a follow-up.
const HISTORY: usize = 6;

/// Answer a question from the best excerpts across all indexed meetings (blocking). With a
/// thread, earlier questions and answers go along, so follow-ups like "what do you think?" work.
/// Progress shows under `job`.
pub fn ask(app: &AppHandle, b: &AskBody, job: &str) -> CmdResult<AskRow> {
    let res = ask_inner(app, b, job);
    clear_progress(app, job);
    res
}

fn ask_inner(app: &AppHandle, b: &AskBody, job: &str) -> CmdResult<AskRow> {
    let q = b.question.trim();
    if q.is_empty() {
        return Err("type a question".into());
    }
    report(app, Progress { id: job.into(), stage: "searching your meetings".into(), done: 0, total: 0 });
    let brain = db(app).map_err(err)?;
    if brain.indexed().map_err(err)?.is_empty() {
        return Err("nothing is indexed yet: press INDEX ALL in Brain first".into());
    }
    let history: Vec<(String, String)> = match b.thread {
        Some(t) => {
            let rows = brain.thread(t).map_err(err)?;
            if rows.is_empty() {
                return Err("that conversation was deleted: ask it as a new question".into());
            }
            let skip = rows.len().saturating_sub(HISTORY);
            rows.into_iter().skip(skip).map(|r| (r.question, r.answer)).collect()
        }
        None => Vec::new(),
    };
    // A follow-up ("and the deadline?", "what do you think?") is searched together with the
    // question before it, so it finds the same meetings.
    let search_q = match history.last() {
        Some((prev, _)) => format!("{prev}\n{q}"),
        None => q.to_string(),
    };
    // Without the search model (offline before its first download, or it won't load) the
    // question still gets an answer from keyword search.
    let qv = match with_embedder(app, job, |e| e.query(&search_q)) {
        Ok(v) => Some(v),
        Err(e) => {
            log::warn("brain", format!("meaning search unavailable, using keywords only: {e:#}"));
            None
        }
    };
    let filter = Filter { entity: b.entity.clone().filter(|s| !s.is_empty()), from: b.from.clone(), to: b.to.clone() };
    let hits = brain.search(&search_q, qv.as_deref(), &filter, TOP_K).map_err(err)?;
    if hits.is_empty() {
        return Err(if filter.entity.is_some() || filter.from.is_some() || filter.to.is_some() {
            "no indexed meeting matches that filter".into()
        } else {
            "nothing in your meetings matches that: try other words".into()
        });
    }
    let meetings = hits.iter().map(|h| &h.doc_id).collect::<std::collections::HashSet<_>>().len();
    let what = format!(
        "Brain question over {} excerpts from {meetings} meeting{}{}",
        hits.len(),
        if meetings == 1 { "" } else { "s" },
        if qv.is_none() { " (keywords only)" } else { "" }
    );
    let engine = app.state::<crate::AppState>().store.load_settings().brain_engine();
    let today = chrono::Local::now().format("%Y-%m-%d (%A)").to_string();
    // Open to-dos go along, so "what do I still owe Sara?" knows what was ticked off.
    let todos = brain.todos().unwrap_or_else(|e| {
        log::warn("brain", format!("to-dos left out of the question: {e:#}"));
        Vec::new()
    });
    let (reply, provider) = crate::write_with(app, &engine, job, &what, &ask::prompt(q, &hits, &todos, &history, &today), false)?;
    if reply.trim().is_empty() {
        log::warn("brain", format!("{provider} returned an empty answer"));
        return Err(format!("{provider} returned an empty answer: ask again"));
    }
    let (answer, cites) = ask::cite(reply.trim(), &hits);
    let scope = match &filter.entity {
        Some(k) => brain.entity_page(k).ok().flatten().map(|p| p.entity.name).unwrap_or_default(),
        None => String::new(),
    };
    let id = brain.save_ask(q, &answer, &cites, &provider, &scope, b.thread).map_err(err)?;
    let thread = b.thread.unwrap_or(id);
    Ok(AskRow { id, question: q.into(), answer, citations: cites, provider, scope, created: chrono::Local::now().to_rfc3339(), thread })
}

/// Start a phone question in the background; the phone polls [`ask_result`] with the ticket.
/// Each question has its own progress key, so two at once (phone and laptop) don't mix.
pub fn start_ask(app: &AppHandle, b: AskBody) -> u64 {
    let state = app.state::<AppState>();
    let t = {
        let mut g = state.brain.tickets.lock().unwrap();
        g.0 += 1;
        let t = g.0;
        g.1.insert(t, Ticket::Running);
        while g.1.len() > 20 {
            g.1.pop_first();
        }
        t
    };
    let app = app.clone();
    std::thread::spawn(move || {
        let job = format!("{ASK_JOB}:{t}");
        let done = match ask(&app, &b, &job) {
            Ok(row) => Ticket::Done(row),
            Err(e) => Ticket::Failed(e),
        };
        app.state::<AppState>().brain.tickets.lock().unwrap().1.insert(t, done);
    });
    t
}

pub fn ask_result(app: &AppHandle, t: u64) -> TicketView {
    let state = app.state::<AppState>();
    let ticket = state.brain.tickets.lock().unwrap().1.get(&t).cloned();
    let view = |state, stage, row, error| TicketView { state, stage, row, error };
    match ticket {
        None => view("unknown", None, None, Some("that question is no longer known: Mahdar may have restarted".into())),
        Some(Ticket::Running) => {
            let stage = state.progress.lock().unwrap().get(&format!("{ASK_JOB}:{t}")).map(|p| p.stage.clone());
            view("running", stage, None, None)
        }
        Some(Ticket::Done(row)) => view("done", None, Some(row), None),
        Some(Ticket::Failed(e)) => view("failed", None, None, Some(e)),
    }
}

pub fn entities(app: &AppHandle) -> CmdResult<Vec<EntityRow>> {
    db(app).and_then(|b| b.entities()).map_err(err)
}

pub fn entity(app: &AppHandle, key: &str) -> CmdResult<EntityPage> {
    db(app).and_then(|b| b.entity_page(key)).map_err(err)?.ok_or_else(|| "not found".to_string())
}

/// A conversation's questions and answers, oldest first.
pub fn thread(app: &AppHandle, thread: i64) -> CmdResult<Vec<AskRow>> {
    db(app).and_then(|b| b.thread(thread)).map_err(err)
}

pub fn asks(app: &AppHandle) -> CmdResult<Vec<AskRow>> {
    db(app).and_then(|b| b.asks(60)).map_err(err)
}

/// A deleted meeting leaves the Brain too.
pub fn forget(app: &AppHandle, id: &str) {
    if let Ok(b) = db(app) {
        if let Err(e) = b.remove(id) {
            log::warn("brain", format!("could not remove {id} from the Brain: {e:#}"));
        }
    }
}

// ---------- to-do list ----------

/// Every to-do (open first). See [`mahdar_brain::todos`].
pub fn todos(app: &AppHandle) -> CmdResult<Vec<Todo>> {
    db(app).and_then(|b| b.todos()).map_err(err)
}

/// A change to the to-do list, then tell every window.
fn todo_change<T>(app: &AppHandle, f: impl FnOnce(&Brain) -> anyhow::Result<T>) -> CmdResult<T> {
    let out = db(app).and_then(|b| f(&b)).map_err(err)?;
    let _ = app.emit("todos-updated", ());
    Ok(out)
}

pub fn add_todo(app: &AppHandle, text: &str, owner: &str, due_date: &str) -> CmdResult<Todo> {
    todo_change(app, |b| b.add_todo(text, owner, due_date))
}

pub fn edit_todo(app: &AppHandle, id: i64, text: &str, owner: &str, due_date: &str) -> CmdResult<Todo> {
    todo_change(app, |b| b.edit_todo(id, text, owner, due_date))
}

pub fn set_todo_done(app: &AppHandle, id: i64, done: bool) -> CmdResult<Todo> {
    todo_change(app, |b| b.set_todo_done(id, done))
}

pub fn remove_todo(app: &AppHandle, id: i64) -> CmdResult<()> {
    todo_change(app, |b| b.remove_todo(id))
}

// ---------- Tauri commands ----------

#[tauri::command]
pub async fn brain_status(app: AppHandle) -> CmdResult<BrainStatus> {
    tauri::async_runtime::spawn_blocking(move || status(&app).map_err(err)).await.map_err(err)?
}

#[tauri::command]
pub fn brain_index(app: AppHandle, ids: Option<Vec<String>>) -> CmdResult<usize> {
    start_index(&app, ids)
}

#[tauri::command]
pub fn brain_entities(app: AppHandle) -> CmdResult<Vec<EntityRow>> {
    entities(&app)
}

#[tauri::command]
pub fn brain_entity(app: AppHandle, key: String) -> CmdResult<EntityPage> {
    entity(&app, &key)
}

#[tauri::command]
pub async fn brain_ask(app: AppHandle, question: String, entity: Option<String>, thread: Option<i64>) -> CmdResult<AskRow> {
    tauri::async_runtime::spawn_blocking(move || ask(&app, &AskBody { question, entity, thread, ..Default::default() }, ASK_JOB)).await.map_err(err)?
}

#[tauri::command]
pub fn brain_thread(app: AppHandle, thread: i64) -> CmdResult<Vec<AskRow>> {
    self::thread(&app, thread)
}

#[tauri::command]
pub fn brain_delete_thread(app: AppHandle, thread: i64) -> CmdResult<()> {
    db(&app).and_then(|b| b.delete_thread(thread)).map_err(err)
}

#[tauri::command]
pub fn brain_asks(app: AppHandle) -> CmdResult<Vec<AskRow>> {
    asks(&app)
}

#[tauri::command]
pub fn todo_list(app: AppHandle) -> CmdResult<Vec<Todo>> {
    todos(&app)
}

#[tauri::command]
pub fn todo_add(app: AppHandle, text: String, owner: String, due_date: String) -> CmdResult<Todo> {
    add_todo(&app, &text, &owner, &due_date)
}

#[tauri::command]
pub fn todo_edit(app: AppHandle, id: i64, text: String, owner: String, due_date: String) -> CmdResult<Todo> {
    edit_todo(&app, id, &text, &owner, &due_date)
}

#[tauri::command]
pub fn todo_done(app: AppHandle, id: i64, done: bool) -> CmdResult<Todo> {
    set_todo_done(&app, id, done)
}

#[tauri::command]
pub fn todo_remove(app: AppHandle, id: i64) -> CmdResult<()> {
    remove_todo(&app, id)
}

/// "Since last time" for a meeting called `title`: earlier related meetings and their open
/// to-dos. `exclude`: the meeting being recorded. Empty when the Brain knows nothing yet.
#[tauri::command]
pub fn brain_brief(app: AppHandle, title: String, exclude: Option<String>) -> CmdResult<Brief> {
    db(&app).and_then(|b| b.brief(&title, exclude.as_deref())).map_err(err)
}
