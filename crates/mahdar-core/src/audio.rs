//! Audio decoding (via ffmpeg), quiet-point chunking, and microphone recording.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};

pub use crate::store::{Gap, GapKind};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

pub const SAMPLE_RATE: usize = 16_000;

/// Chunk bounds for the ASR model. Short chunks avoid decode loops
/// (measured on Cohere Arabic: 6-minute chunks looped, 15-30 s chunks rarely do).
pub const MIN_CHUNK_S: usize = 15;
pub const MAX_CHUNK_S: usize = 30;

#[cfg(windows)]
fn hide_window(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}
#[cfg(not(windows))]
fn hide_window(_: &mut Command) {}

/// Decode any audio/video file ffmpeg understands to 16 kHz mono f32 PCM.
pub fn decode_to_pcm(path: &Path) -> Result<Vec<f32>> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-ac", "1", "-ar", &SAMPLE_RATE.to_string(), "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_window(&mut cmd);
    let mut child = cmd
        .spawn()
        .context("ffmpeg not found. Install it (winget install Gyan.FFmpeg) and restart Mahdar")?;
    let mut bytes = Vec::new();
    child.stdout.take().unwrap().read_to_end(&mut bytes)?;
    let mut err = String::new();
    child.stderr.take().unwrap().read_to_string(&mut err)?;
    if !child.wait()?.success() {
        bail!("ffmpeg could not decode {}: {}", path.display(), err.trim());
    }
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// Sample indices where to cut: the quietest 0.5 s inside each MIN..MAX window.
pub fn split_points(pcm: &[f32]) -> Vec<usize> {
    let frame = SAMPLE_RATE / 20; // 50 ms
    let n_frames = pcm.len() / frame;
    let rms: Vec<f32> = (0..n_frames)
        .map(|i| {
            let f = &pcm[i * frame..(i + 1) * frame];
            (f.iter().map(|s| s * s).sum::<f32>() / frame as f32).sqrt()
        })
        .collect();
    // 0.5 s moving average
    let win = 10usize;
    let mut smooth = vec![0f32; n_frames];
    let mut acc = 0f32;
    for i in 0..n_frames {
        acc += rms[i];
        if i >= win {
            acc -= rms[i - win];
        }
        smooth[i.saturating_sub(win / 2)] = acc / win.min(i + 1) as f32;
    }

    let mut cuts = vec![0usize];
    let mut start = 0usize;
    while (pcm.len() - start) / SAMPLE_RATE > MAX_CHUNK_S {
        let lo = (start + MIN_CHUNK_S * SAMPLE_RATE) / frame;
        let hi = ((start + MAX_CHUNK_S * SAMPLE_RATE) / frame).min(n_frames);
        let best = (lo..hi)
            .min_by(|&a, &b| smooth[a].partial_cmp(&smooth[b]).unwrap())
            .unwrap_or(lo);
        start = best * frame;
        cuts.push(start);
    }
    cuts.push(pcm.len());
    cuts
}

/// Sample index of the quietest 0.5 s window whose centre lies in `lo..hi`.
pub fn quiet_point(pcm: &[f32], lo: usize, hi: usize) -> usize {
    let frame = SAMPLE_RATE / 20; // 50 ms
    let win = SAMPLE_RATE / 2;
    let energy = |c: usize| -> f32 {
        let a = c.saturating_sub(win / 2);
        let b = (c + win / 2).min(pcm.len());
        pcm[a..b].iter().map(|s| s * s).sum::<f32>()
    };
    let mut best = (lo + hi) / 2;
    let mut best_e = f32::MAX;
    let mut c = lo;
    while c < hi.min(pcm.len()) {
        let e = energy(c);
        if e < best_e {
            best_e = e;
            best = c;
        }
        c += frame;
    }
    best
}

/// Loudest sample in each of `n` equal slices, 0..1: a waveform to draw.
pub fn peaks(pcm: &[f32], n: usize) -> Vec<f32> {
    if pcm.is_empty() || n == 0 {
        return Vec::new();
    }
    (0..n)
        .map(|i| {
            let (a, b) = (i * pcm.len() / n, ((i + 1) * pcm.len() / n).max(i * pcm.len() / n + 1).min(pcm.len()));
            pcm[a..b].iter().fold(0f32, |m, s| m.max(s.abs()))
        })
        .collect()
}

/// Read a WAV written by `write_wav` back into f32 PCM.
pub fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("could not open {}", path.display()))?;
    let spec = r.spec();
    if spec.sample_rate as usize != SAMPLE_RATE || spec.channels != 1 || spec.bits_per_sample != 16 {
        bail!("unexpected WAV format in {}", path.display());
    }
    Ok(r.samples::<i16>().map(|s| s.map(|v| v as f32 / i16::MAX as f32)).collect::<Result<_, _>>()?)
}

/// Compressed copy of a meeting's WAV for phones (AAC 32 kbps mono, ~14 MB/hour),
/// next to it as `audio-phone.m4a`. Re-made only when the WAV is newer.
pub fn phone_copy(wav: &Path) -> Result<std::path::PathBuf> {
    let m4a = wav.with_file_name("audio-phone.m4a");
    let fresh = match (std::fs::metadata(wav).and_then(|m| m.modified()), std::fs::metadata(&m4a).and_then(|m| m.modified())) {
        (Ok(w), Ok(m)) => m >= w,
        _ => false,
    };
    if fresh {
        return Ok(m4a);
    }
    let tmp = m4a.with_extension("part.m4a");
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-y", "-i"])
        .arg(wav)
        .args(["-ac", "1", "-c:a", "aac", "-b:a", "32k", "-movflags", "+faststart"])
        .arg(&tmp)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    hide_window(&mut cmd);
    if !cmd.status().context("ffmpeg not found")?.success() {
        let _ = std::fs::remove_file(&tmp);
        bail!("ffmpeg could not compress {}", wav.display());
    }
    std::fs::rename(&tmp, &m4a)?;
    Ok(m4a)
}

/// Write 16 kHz mono PCM to a 16-bit WAV.
pub fn write_wav(path: &Path, pcm: &[f32]) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec)?;
    for &s in pcm {
        w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    w.finalize()?;
    Ok(())
}

/// The recording as it is written: mono 16-bit WAV at the microphone's own rate. The header is
/// rewritten every few seconds, so after a crash or power loss the file is valid up to that point.
struct Spool {
    w: hound::WavWriter<std::io::BufWriter<std::fs::File>>,
    unflushed: usize,
    rate: usize,
}

/// Seconds of audio between header rewrites: at most this much is lost if the laptop dies.
const SPOOL_CHECKPOINT_S: usize = 3;

impl Spool {
    fn create(path: &Path, rate: u32) -> Result<Self> {
        let spec = hound::WavSpec { channels: 1, sample_rate: rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let w = hound::WavWriter::create(path, spec).with_context(|| format!("could not create {}", path.display()))?;
        Ok(Spool { w, unflushed: 0, rate: rate as usize })
    }

    fn push(&mut self, samples: &[f32]) -> Result<()> {
        for &s in samples {
            self.w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
        }
        self.unflushed += samples.len();
        if self.unflushed >= self.rate * SPOOL_CHECKPOINT_S {
            self.checkpoint()?;
        }
        Ok(())
    }

    /// Make everything written so far survive a crash.
    fn checkpoint(&mut self) -> Result<()> {
        self.w.flush()?;
        self.unflushed = 0;
        Ok(())
    }

    fn finish(self) -> Result<()> {
        self.w.finalize()?;
        Ok(())
    }
}

/// Read a recording spool (complete, or cut short by a crash) as 16 kHz mono PCM.
pub fn read_spool(path: &Path) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("could not open {}", path.display()))?;
    let rate = r.spec().sample_rate as usize;
    // A crash can leave a partly written last sample: keep everything before it.
    let pcm: Vec<f32> = r.samples::<i16>().map_while(|s| s.ok()).map(|v| v as f32 / i16::MAX as f32).collect();
    Ok(resample_linear(&pcm, rate, SAMPLE_RATE))
}

/// Seconds of audio in a recording spool, without reading it.
pub fn spool_seconds(path: &Path) -> f64 {
    hound::WavReader::open(path).map(|r| r.duration() as f64 / r.spec().sample_rate.max(1) as f64).unwrap_or(0.0)
}

/// A pause in capture shorter than this is jitter, not a gap.
const GAP_MIN_S: f64 = 2.0;
/// Reopen the microphone after this long without audio (or at once when it reports an error).
const REOPEN_AFTER_S: f64 = 3.0;

/// Finds gaps in a recording: stretches of wall-clock time with no audio from the microphone,
/// e.g. while the laptop slept or after the microphone was lost.
#[derive(Default)]
struct GapTracker {
    /// (position in the recording where audio stopped, seconds missing so far)
    stall: Option<(f64, f64)>,
}

#[derive(Debug, PartialEq)]
enum Tick {
    Ok,
    /// Audio flowing again after a real gap.
    Gap(Gap),
    /// No audio for a while: the microphone should be reopened.
    Stalled,
}

impl GapTracker {
    /// One check: `wall_s` of real time passed and `got_s` of audio arrived; the recording is
    /// now `position_s` long. `failed`: the microphone reported an error.
    fn tick(&mut self, wall_s: f64, got_s: f64, position_s: f64, failed: bool) -> Tick {
        if !failed && got_s >= wall_s * 0.5 {
            return match self.stall.take() {
                Some((at_s, missing_s)) if missing_s >= GAP_MIN_S => Tick::Gap(Gap::lost(at_s, missing_s)),
                _ => Tick::Ok,
            };
        }
        let stall = self.stall.get_or_insert((position_s, 0.0));
        stall.1 += (wall_s - got_s).max(0.0);
        if failed || stall.1 >= REOPEN_AFTER_S {
            Tick::Stalled
        } else {
            Tick::Ok
        }
    }
}

/// Keeps Windows from sleeping on its own while held (closing the lid still follows the power settings).
struct StayAwake;

impl StayAwake {
    fn new() -> Self {
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS, ES_SYSTEM_REQUIRED};
            SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
        }
        StayAwake
    }
}

impl Drop for StayAwake {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS};
            SetThreadExecutionState(ES_CONTINUOUS);
        }
    }
}

/// What the microphone callbacks share with the recorder thread.
#[derive(Clone)]
struct Capture {
    buf: Arc<Mutex<Vec<f32>>>,
    level: Arc<Mutex<f32>>,
    failed: Arc<std::sync::atomic::AtomicBool>,
}

/// Open the default microphone, feeding mono samples into `cap.buf`. Returns the stream and its rate.
fn open_mic(cap: &Capture) -> Result<(cpal::Stream, u32)> {
    let device = cpal::default_host()
        .default_input_device()
        .ok_or_else(|| anyhow!("no microphone found"))?;
    let config = device.default_input_config()?;
    open_input(&device, config, cap, "microphone")
}

/// The laptop's own sound, what its speakers or headphones play (the other side of an online
/// meeting): a WASAPI loopback stream, i.e. an input stream on the default output device.
/// Windows only. Returns the stream, its rate and the device's name.
fn open_loopback(cap: &Capture) -> Result<(cpal::Stream, u32, String)> {
    if !cfg!(windows) {
        bail!("recording the laptop's sound needs Windows");
    }
    let device = cpal::default_host()
        .default_output_device()
        .ok_or_else(|| anyhow!("no speakers or headphones found"))?;
    let name = device.name().unwrap_or_default();
    let config = device.default_output_config()?;
    let (stream, rate) = open_input(&device, config, cap, "laptop sound")?;
    Ok((stream, rate, name))
}

/// The default output device's name, to notice a switch (headphones plugged in).
fn output_name() -> Option<String> {
    cpal::default_host().default_output_device().and_then(|d| d.name().ok())
}

/// Capture from `device` with `config` into `cap`, mixed down to mono. `what` names it in the log.
fn open_input(device: &cpal::Device, config: cpal::SupportedStreamConfig, cap: &Capture, what: &'static str) -> Result<(cpal::Stream, u32)> {
    let rate = config.sample_rate().0;
    let channels = config.channels() as usize;
    let (buf, level, failed) = (cap.buf.clone(), cap.level.clone(), cap.failed.clone());
    let push = move |mono: &mut dyn Iterator<Item = f32>| {
        let mut b = buf.lock().unwrap();
        let before = b.len();
        b.extend(mono);
        let new = &b[before..];
        if !new.is_empty() {
            *level.lock().unwrap() = new.iter().fold(0f32, |m, s| m.max(s.abs()));
        }
    };
    let err_fn = move |e| {
        crate::log::warn("record", format!("{what} error: {e}"));
        failed.store(true, std::sync::atomic::Ordering::Relaxed);
    };
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &config.into(),
            move |d: &[f32], _: &_| push(&mut d.chunks(channels).map(|f| f.iter().sum::<f32>() / channels as f32)),
            err_fn,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_input_stream(
            &config.into(),
            move |d: &[i16], _: &_| {
                push(&mut d.chunks(channels).map(|f| f.iter().map(|&s| s as f32 / i16::MAX as f32).sum::<f32>() / channels as f32))
            },
            err_fn,
            None,
        )?,
        other => bail!("unsupported {what} sample format {other:?}"),
    };
    stream.play()?;
    Ok((stream, rate))
}

/// The laptop's sound ahead of the microphone that is kept for the next round, at most.
const LAPTOP_SLACK_S: f64 = 0.2;

/// Add the laptop's sound to the microphone's, sample for sample. The microphone sets the pace:
/// what the laptop hasn't delivered yet (it sends nothing while silent) counts as silence, and
/// what is left over beyond `slack` samples is dropped, so the two clocks can't drift apart.
fn mix_in(mic: &mut [f32], pending: &mut Vec<f32>, slack: usize) {
    let n = mic.len().min(pending.len());
    for (m, s) in mic.iter_mut().zip(pending.drain(..n)) {
        *m = (*m + s).clamp(-1.0, 1.0);
    }
    if pending.len() > slack {
        let extra = pending.len() - slack;
        pending.drain(..extra);
    }
}

/// Notices the microphone hearing the laptop's speakers. While the other side of a call talks,
/// the microphone's loudness then rises and falls with the laptop's, a moment later; with
/// headphones it doesn't (the microphone hears only the room). Through speakers the call is
/// recorded twice, a fraction of a second apart, which muddles the transcript.
struct EchoMeter {
    /// Samples in one frame (100 ms).
    frame: usize,
    /// Sums of squares (microphone, laptop) and samples in the frame being filled.
    acc: (f64, f64, usize),
    /// (microphone dB, laptop dB) per frame, oldest first, at most [`ECHO_WINDOW`].
    frames: std::collections::VecDeque<(f32, f32)>,
    heard: bool,
}

/// Frames looked at: the last minute.
const ECHO_WINDOW: usize = 600;
/// The laptop must have played for this many frames (10 s) before deciding.
const ECHO_MIN_ACTIVE: usize = 100;
/// A frame where the laptop plays something.
const LAPTOP_ON_DB: f32 = -45.0;
/// How closely the microphone must follow the laptop: correlation of their loudness.
const ECHO_CORR: f64 = 0.6;
/// The microphone hears the speakers up to this many frames late (and the two streams arrive
/// up to [`LAPTOP_SLACK_S`] apart, either way).
const ECHO_LAGS: i64 = 4;

impl EchoMeter {
    fn new(rate: usize) -> Self {
        EchoMeter { frame: (rate / 10).max(1), acc: (0.0, 0.0, 0), frames: Default::default(), heard: false }
    }

    /// Start over (another output device: headphones plugged in).
    fn reset(&mut self) {
        self.acc = (0.0, 0.0, 0);
        self.frames.clear();
        self.heard = false;
    }

    /// The microphone's samples and the laptop's played at the same time; `laptop` may be
    /// shorter (it sends nothing while silent). Returns true when echo is first heard.
    fn feed(&mut self, mic: &[f32], laptop: &[f32]) -> bool {
        let db = |sum: f64, n: usize| (10.0 * (sum / n as f64 + 1e-10).log10()) as f32;
        for (i, m) in mic.iter().enumerate() {
            let l = laptop.get(i).copied().unwrap_or(0.0);
            self.acc.0 += (m * m) as f64;
            self.acc.1 += (l * l) as f64;
            self.acc.2 += 1;
            if self.acc.2 == self.frame {
                self.frames.push_back((db(self.acc.0, self.frame), db(self.acc.1, self.frame)));
                if self.frames.len() > ECHO_WINDOW {
                    self.frames.pop_front();
                }
                self.acc = (0.0, 0.0, 0);
            }
        }
        if self.heard || !self.check() {
            return false;
        }
        self.heard = true;
        true
    }

    /// Whether, over the window, the microphone's loudness follows the laptop's while it plays.
    fn check(&self) -> bool {
        let f: Vec<(f32, f32)> = self.frames.iter().copied().collect();
        let active: Vec<usize> = (0..f.len()).filter(|&i| f[i].1 > LAPTOP_ON_DB).collect();
        if active.len() < ECHO_MIN_ACTIVE {
            return false;
        }
        (-ECHO_LAGS..=ECHO_LAGS).any(|lag| {
            let pairs: Vec<(f64, f64)> = active
                .iter()
                .filter_map(|&i| f.get(usize::try_from(i as i64 + lag).ok()?).map(|m| (m.0 as f64, f[i].1 as f64)))
                .collect();
            pairs.len() >= ECHO_MIN_ACTIVE && correlation(&pairs) > ECHO_CORR
        })
    }
}

/// Pearson correlation of (x, y) pairs; 0 when either doesn't vary.
fn correlation(p: &[(f64, f64)]) -> f64 {
    let n = p.len() as f64;
    let (mx, my) = (p.iter().map(|q| q.0).sum::<f64>() / n, p.iter().map(|q| q.1).sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in p {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx).powi(2);
        syy += (y - my).powi(2);
    }
    if sxx < 1e-9 || syy < 1e-9 {
        0.0
    } else {
        sxy / (sxx * syy).sqrt()
    }
}

/// Whether the laptop's sound is being recorded too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Laptop {
    /// Not asked for: microphone only.
    Off,
    On,
    /// Asked for, but it couldn't be opened (no output device, not Windows): microphone only.
    Unavailable,
}

/// Microphone recorder. Runs the cpal stream on its own thread (cpal streams are not Send on
/// Windows) and writes the audio to a spool file as it arrives. While recording it keeps Windows
/// awake, reopens the microphone if it stops delivering audio (e.g. after sleep), and reports
/// the gaps that leaves. While paused the microphone is closed and Windows may sleep.
pub struct Recorder {
    cmd_tx: mpsc::Sender<Cmd>,
    thread: std::thread::JoinHandle<Result<()>>,
    level: Arc<Mutex<f32>>,
    /// Seconds of audio in the spool, as f64 bits.
    seconds: Arc<std::sync::atomic::AtomicU64>,
    gaps: Arc<Mutex<Vec<Gap>>>,
    paused: Arc<std::sync::atomic::AtomicBool>,
    laptop_level: Arc<Mutex<f32>>,
    /// [`Laptop`] as 0 / 1 / 2.
    laptop: Arc<std::sync::atomic::AtomicU8>,
    echo: Arc<std::sync::atomic::AtomicBool>,
    /// Why recording stopped by itself, if it did.
    failed: Failure,
}

/// Why a thread ended early; empty while all is well.
type Failure = Arc<Mutex<Option<String>>>;

/// Run the recorder's work, leaving the reason in `failure` if it ends in an error or a panic.
fn watched(failure: &Failure, work: impl FnOnce() -> Result<()>) -> Result<()> {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| Err(anyhow!("the recorder crashed")));
    if let Err(e) = &r {
        *failure.lock().unwrap_or_else(|p| p.into_inner()) = Some(format!("{e:#}"));
    }
    r
}

enum Cmd {
    Stop,
    Pause(bool),
}

impl Recorder {
    /// Start recording into `spool` (see [`read_spool`]). `on_gap` is called from the recorder
    /// thread when audio resumes after a gap or a pause. `with_laptop`: mix in the laptop's own
    /// sound too (online meetings), when it can be opened.
    pub fn start(spool: &Path, with_laptop: bool, on_gap: impl Fn(&Gap) + Send + 'static) -> Result<Self> {
        use std::sync::atomic::Ordering::Relaxed;
        let (cmd_tx, cmd_rx) = mpsc::channel::<Cmd>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
        let cap = Capture { buf: Default::default(), level: Default::default(), failed: Default::default() };
        let level = cap.level.clone();
        let seconds = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let seconds_w = seconds.clone();
        let gaps = Arc::new(Mutex::new(Vec::new()));
        let gaps_w = gaps.clone();
        let paused = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let paused_w = paused.clone();
        let sys = Capture { buf: Default::default(), level: Default::default(), failed: Default::default() };
        let laptop_level = sys.level.clone();
        let laptop = Arc::new(std::sync::atomic::AtomicU8::new(Laptop::Off as u8));
        let laptop_w = laptop.clone();
        let echo = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let echo_w = echo.clone();
        let spool = spool.to_path_buf();
        let failed = Failure::default();
        let failed_w = failed.clone();

        let work = move || -> Result<()> {
            let opened = open_mic(&cap).and_then(|(stream, rate)| Ok((stream, rate, Spool::create(&spool, rate)?)));
            let (stream, mut mic_rate, mut file) = match opened {
                Ok(x) => {
                    let _ = ready_tx.send(Ok(()));
                    x
                }
                Err(e) => {
                    let msg = e.to_string();
                    let _ = ready_tx.send(Err(e));
                    return Err(anyhow!(msg));
                }
            };
            // Held while recording; dropped (Windows may sleep) while paused.
            let mut _awake = Some(StayAwake::new());
            let mut stream = Some(stream);
            // The laptop's sound: its stream, rate and device, and what arrived ahead of the microphone.
            let mut sys_stream: Option<(cpal::Stream, u32, String)> = None;
            let mut sys_pending: Vec<f32> = Vec::new();
            let open_sys = |sys_stream: &mut Option<(cpal::Stream, u32, String)>, why: &str| {
                drop(sys_stream.take());
                sys.buf.lock().unwrap().clear();
                sys.failed.store(false, Relaxed);
                match open_loopback(&sys) {
                    Ok(x) => {
                        crate::log::info("record", format!("recording the laptop's sound too ({}){why}", x.2));
                        *sys_stream = Some(x);
                        laptop_w.store(Laptop::On as u8, Relaxed);
                    }
                    Err(e) => {
                        crate::log::warn("record", format!("can't record the laptop's sound, microphone only: {e:#}"));
                        laptop_w.store(Laptop::Unavailable as u8, Relaxed);
                    }
                }
            };
            if with_laptop {
                open_sys(&mut sys_stream, "");
            }
            let mut ticks = 0u64;
            let mut echo_meter = EchoMeter::new(file.rate);
            let mut written = 0usize;
            let mut tracker = GapTracker::default();
            // Wall-clock time, so time spent asleep counts.
            let mut last = std::time::SystemTime::now();
            let mut next_reopen = 0.0f64;
            // Some(real seconds so far) while paused.
            let mut paused_for: Option<f64> = None;
            // Move the captured audio to disk twice a second (or at once on a command) until told to stop.
            loop {
                let (stop, pause) = match cmd_rx.recv_timeout(std::time::Duration::from_millis(500)) {
                    Err(mpsc::RecvTimeoutError::Timeout) => (false, None),
                    Ok(Cmd::Pause(p)) => (false, Some(p)),
                    Ok(Cmd::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => (true, None),
                };
                if stop {
                    drop(stream.take()); // ends the callbacks, so the buffer is final
                    drop(sys_stream.take());
                }
                let samples = std::mem::take(&mut *cap.buf.lock().unwrap());
                let now = std::time::SystemTime::now();
                let wall_s = now.duration_since(last).map(|d| d.as_secs_f64()).unwrap_or(0.0);
                last = now;
                let got_s = samples.len() as f64 / mic_rate as f64;
                if let Some(p) = paused_for.as_mut() {
                    *p += wall_s; // nothing is captured while paused
                } else {
                    let mut samples =
                        if mic_rate as usize == file.rate { samples } else { resample_linear(&samples, mic_rate as usize, file.rate) };
                    let sys_got = std::mem::take(&mut *sys.buf.lock().unwrap());
                    if sys_got.is_empty() {
                        *sys.level.lock().unwrap() = 0.0; // silent: the meter drops
                    }
                    if let Some((_, rate, _)) = &sys_stream {
                        let rate = *rate as usize;
                        sys_pending.extend(if rate == file.rate { sys_got } else { resample_linear(&sys_got, rate, file.rate) });
                        let n = samples.len().min(sys_pending.len());
                        if echo_meter.feed(&samples, &sys_pending[..n]) {
                            echo_w.store(true, Relaxed);
                            crate::log::info("record", "the microphone hears the laptop's speakers: headphones would give a cleaner recording");
                        }
                        mix_in(&mut samples, &mut sys_pending, (LAPTOP_SLACK_S * file.rate as f64) as usize);
                    }
                    if let Err(e) = file.push(&samples) {
                        crate::log::error("record", format!("recording stopped at {}: could not write to the disk: {e:#}", crate::store::fmt_ts(written as f64 / file.rate as f64)));
                        return Err(e.context("could not write the recording to the disk (is it full?)"));
                    }
                    written += samples.len();
                    seconds_w.store((written as f64 / file.rate as f64).to_bits(), Relaxed);
                }
                if stop {
                    return file.finish();
                }
                let position_s = written as f64 / file.rate as f64;

                if pause == Some(true) && paused_for.is_none() {
                    // Close the microphone and let Windows sleep until RESUME.
                    file.checkpoint()?;
                    drop(stream.take());
                    drop(sys_stream.take());
                    sys_pending.clear();
                    *sys.level.lock().unwrap() = 0.0;
                    cap.buf.lock().unwrap().clear();
                    *cap.level.lock().unwrap() = 0.0;
                    _awake = None;
                    paused_for = Some(0.0);
                    paused_w.store(true, Relaxed);
                    crate::log::info("record", format!("paused at {}", crate::store::fmt_ts(position_s)));
                    continue;
                }
                if pause == Some(false) {
                    if let Some(missing_s) = paused_for.take() {
                        let gap = Gap { at_s: position_s, missing_s, kind: GapKind::Paused };
                        crate::log::info("record", format!("resumed after {}", crate::store::fmt_ts(missing_s)));
                        on_gap(&gap);
                        gaps_w.lock().unwrap().push(gap);
                        _awake = Some(StayAwake::new());
                        tracker = GapTracker::default();
                        next_reopen = 0.0;
                        cap.failed.store(false, Relaxed);
                        match open_mic(&cap) {
                            Ok((s, rate)) => {
                                stream = Some(s);
                                mic_rate = rate;
                            }
                            // No audio arrives, so the stall check below keeps retrying.
                            Err(e) => crate::log::warn("record", format!("microphone not back after the pause: {e:#}")),
                        }
                        if with_laptop {
                            open_sys(&mut sys_stream, "");
                        }
                        paused_w.store(false, Relaxed);
                        continue;
                    }
                }
                if paused_for.is_some() {
                    continue;
                }
                // Every 5 s: follow a switch of speakers/headphones, or retry after an error.
                ticks += 1;
                if with_laptop && ticks.is_multiple_of(10) {
                    let failed = sys.failed.load(Relaxed);
                    let now_out = output_name();
                    let switched = now_out.is_some() && sys_stream.as_ref().map(|s| Some(&s.2) != now_out.as_ref()).unwrap_or(true);
                    if failed || switched {
                        open_sys(&mut sys_stream, if failed { " after an error" } else { ", output changed" });
                    }
                    if switched {
                        echo_meter.reset();
                        echo_w.store(false, Relaxed);
                    }
                }
                match tracker.tick(wall_s, got_s, position_s, cap.failed.swap(false, Relaxed)) {
                    Tick::Ok => next_reopen = 0.0,
                    Tick::Gap(gap) => {
                        crate::log::warn("record", format!("{} not recorded at {}", crate::store::fmt_ts(gap.missing_s), crate::store::fmt_ts(gap.at_s)));
                        on_gap(&gap);
                        gaps_w.lock().unwrap().push(gap);
                        next_reopen = 0.0;
                    }
                    Tick::Stalled => {
                        // Retry every 2 s until a microphone answers; audio resumes into the same file.
                        let stalled_s = tracker.stall.map(|s| s.1).unwrap_or(0.0);
                        if stalled_s >= next_reopen {
                            next_reopen = stalled_s + 2.0;
                            drop(stream.take());
                            cap.buf.lock().unwrap().clear();
                            match open_mic(&cap) {
                                Ok((s, rate)) => {
                                    crate::log::info("record", format!("microphone reopened after {stalled_s:.0} s without audio"));
                                    stream = Some(s);
                                    mic_rate = rate;
                                }
                                Err(e) => crate::log::warn("record", format!("microphone not back yet: {e:#}")),
                            }
                        }
                    }
                }
            }
        };
        let thread = std::thread::spawn(move || watched(&failed_w, work));

        ready_rx.recv().map_err(|_| anyhow!("recorder thread died"))??;
        Ok(Recorder { cmd_tx, thread, level, seconds, gaps, paused, laptop_level, laptop, echo, failed })
    }

    /// Why recording stopped by itself (e.g. the disk is full); None while it is running. What
    /// was written before stays in the spool.
    pub fn failure(&self) -> Option<String> {
        self.failed.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// The microphone hears the laptop's speakers (see [`EchoMeter`]): headphones would help.
    pub fn speakers_echo(&self) -> bool {
        self.echo.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Pause (closes the microphone) or resume. Resuming leaves a pause marker in the recording.
    pub fn set_paused(&self, paused: bool) {
        let _ = self.cmd_tx.send(Cmd::Pause(paused));
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Latest peak level 0..1, for a live meter.
    pub fn level(&self) -> f32 {
        *self.level.lock().unwrap()
    }

    /// Whether the laptop's sound is recorded too, and its latest peak level 0..1.
    pub fn laptop(&self) -> (Laptop, f32) {
        let state = match self.laptop.load(std::sync::atomic::Ordering::Relaxed) {
            1 => Laptop::On,
            2 => Laptop::Unavailable,
            _ => Laptop::Off,
        };
        (state, *self.laptop_level.lock().unwrap())
    }

    /// Length of the recording so far, in seconds of audio (gaps not included).
    pub fn seconds(&self) -> f64 {
        f64::from_bits(self.seconds.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Gaps so far: where audio stopped, and for how long.
    pub fn gaps(&self) -> Vec<Gap> {
        self.gaps.lock().unwrap().clone()
    }

    /// Stop and close the spool file.
    pub fn stop(self) -> Result<()> {
        let _ = self.cmd_tx.send(Cmd::Stop);
        self.thread.join().map_err(|_| anyhow!("recorder thread panicked"))?
    }
}

/// Simple linear resampler; adequate for speech going into ASR.
fn resample_linear(input: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let n_out = (input.len() as f64 / ratio) as usize;
    (0..n_out)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos as usize;
            let frac = (pos - idx as f64) as f32;
            let a = input[idx];
            let b = *input.get(idx + 1).unwrap_or(&a);
            a + (b - a) * frac
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recorder_that_stops_by_itself_says_why() {
        let f = Failure::default();
        assert!(watched(&f, || Ok(())).is_ok() && f.lock().unwrap().is_none());
        assert!(watched(&f, || Err(anyhow!("no space left").context("could not write the recording"))).is_err());
        assert_eq!(f.lock().unwrap().as_deref(), Some("could not write the recording: no space left"));
        let f = Failure::default();
        assert!(watched(&f, || panic!("boom")).is_err());
        assert_eq!(f.lock().unwrap().as_deref(), Some("the recorder crashed"));
    }

    /// /dev/full refuses every write, as a full disk does.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_full_disk_is_an_error() {
        let r = Spool::create(Path::new("/dev/full"), 16_000).and_then(|mut s| s.push(&vec![0.1; 16_000 * SPOOL_CHECKPOINT_S]));
        assert!(format!("{:#}", r.unwrap_err()).to_lowercase().contains("space"));
    }


    #[test]
    fn laptop_sound_is_mixed_at_the_microphones_pace() {
        // Both deliver: added, clipped to full scale.
        let mut mic = vec![0.1, 0.2, 0.9];
        let mut pending = vec![0.1, -0.2, 0.5, 0.7];
        mix_in(&mut mic, &mut pending, 10);
        assert_eq!(mic.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>(), vec![0.2, 0.0, 1.0]);
        assert_eq!(pending, vec![0.7]); // ahead of the microphone: kept for the next round

        // The laptop silent (nothing delivered): the microphone as is.
        let mut mic = vec![0.3, 0.3];
        let mut none = Vec::new();
        mix_in(&mut mic, &mut none, 10);
        assert_eq!(mic, vec![0.3, 0.3]);

        // The laptop runs ahead (or the microphone stalled): only `slack` is kept, the newest.
        let mut mic = vec![0.0; 2];
        let mut pending: Vec<f32> = (0..10).map(|i| i as f32 / 100.0).collect();
        mix_in(&mut mic, &mut pending, 3);
        assert_eq!(mic, vec![0.0, 0.01]);
        assert_eq!(pending, vec![0.07, 0.08, 0.09]);
    }

    /// Speech-like test audio: noise whose loudness changes every 100 ms, silent a third of the time.
    fn speechy(seconds: usize, rate: usize, seed: u64) -> Vec<f32> {
        let mut x = seed;
        let mut rnd = move || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let mut out = Vec::with_capacity(seconds * rate);
        for _ in 0..seconds * 10 {
            let amp = if rnd() < -0.33 { 0.0 } else { 0.02 + 0.4 * rnd().abs() };
            out.extend((0..rate / 10).map(|_| amp * rnd()));
        }
        out
    }

    /// Feed half a second at a time, as the recorder does.
    fn heard(mic: &[f32], laptop: &[f32], rate: usize) -> bool {
        let mut m = EchoMeter::new(rate);
        let mut any = false;
        for (a, b) in mic.chunks(rate / 2).zip(laptop.chunks(rate / 2)) {
            any |= m.feed(a, b);
        }
        any && m.heard
    }

    #[test]
    fn echo_from_the_speakers_is_noticed() {
        let rate = 16_000;
        let call = speechy(40, rate, 1);
        // Speakers: the microphone hears the call 150 ms late, quieter, plus the room and the user.
        let me = speechy(40, rate, 2);
        let delay = rate * 15 / 100;
        let speakers: Vec<f32> = (0..call.len()).map(|i| 0.3 * if i >= delay { call[i - delay] } else { 0.0 } + 0.05 * me[i]).collect();
        assert!(heard(&speakers, &call, rate));
        // Headphones: the microphone hears only the user.
        assert!(!heard(&me, &call, rate));
        // The laptop silent: nothing to decide.
        assert!(!heard(&me, &[], rate));
        // Too short to tell.
        assert!(!heard(&speakers[..rate * 5], &call[..rate * 5], rate));
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("mahdar-audio-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("recording.wav")
    }

    #[test]
    fn spool_survives_a_crash_up_to_the_last_checkpoint() {
        let path = tmp("crash");
        let mut s = Spool::create(&path, 48_000).unwrap();
        let second = vec![0.25f32; 48_000];
        for _ in 0..4 {
            s.push(&second).unwrap(); // checkpoint after 3 s
        }
        // Power cut: nothing after the last checkpoint reaches the disk.
        std::mem::forget(s);
        assert_eq!(spool_seconds(&path), 3.0);
        let pcm = read_spool(&path).unwrap();
        assert_eq!(pcm.len(), 3 * SAMPLE_RATE);
        assert!((pcm[100] - 0.25).abs() < 1e-3);
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn gaps_are_found_after_sleep_and_mic_loss() {
        let mut t = GapTracker::default();
        // Normal capture, with jitter.
        assert_eq!(t.tick(0.5, 0.5, 10.0, false), Tick::Ok);
        assert_eq!(t.tick(0.5, 0.2, 10.2, false), Tick::Ok);
        assert_eq!(t.tick(0.5, 0.8, 11.0, false), Tick::Ok);
        // Laptop asleep for 3 minutes: one long tick with no audio, then audio again.
        assert_eq!(t.tick(180.0, 0.1, 11.1, false), Tick::Stalled);
        assert_eq!(t.tick(0.5, 0.5, 11.6, false), Tick::Gap(Gap::lost(11.1, 179.9)));
        // Microphone goes quiet: reopen after 3 s, gap reported once audio is back.
        for i in 0..5 {
            assert_eq!(t.tick(0.5, 0.0, 20.0, false), Tick::Ok, "tick {i}");
        }
        assert_eq!(t.tick(0.5, 0.0, 20.0, false), Tick::Stalled);
        assert_eq!(t.tick(0.5, 0.5, 20.5, false), Tick::Gap(Gap::lost(20.0, 3.0)));
        // An error reopens at once; a short hiccup is not a gap.
        assert_eq!(t.tick(0.5, 0.4, 30.0, true), Tick::Stalled);
        assert_eq!(t.tick(0.5, 0.5, 30.5, false), Tick::Ok);
    }

    #[test]
    fn finished_spool_has_everything() {
        let path = tmp("done");
        let mut s = Spool::create(&path, 44_100).unwrap();
        s.push(&vec![0.0f32; 44_100 / 2]).unwrap();
        s.finish().unwrap();
        assert_eq!(spool_seconds(&path), 0.5);
        assert_eq!(read_spool(&path).unwrap().len(), SAMPLE_RATE / 2);
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}
