# Mahdar (محضر)

Mahdar is a desktop app that turns Arabic and English meetings into transcripts, minutes, notes and action items. Transcription runs on this laptop.

- **Speech to text**: [Cohere Transcribe Arabic](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026) (Apache 2.0), Q8_0 GGUF, run through [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT) on the Radeon GPU (Vulkan) or the CPU. On the Ryzen AI 9 HX 370 / Radeon 890M, 30 minutes of meeting audio takes about 1.5 minutes.
- **Minutes and notes**: written by a local OpenAI-compatible server such as FastFlowLM (`flm serve gemma4-it:12b`), which keeps everything on the laptop. Optional cloud writers: the Claude API with your own key, Claude Code (`claude -p`) or Cursor (`agent -p`) with your own login.
- **Audio**: record from the microphone, or import m4a/mp3/wav/etc. Importing needs `ffmpeg` on PATH. Recordings are saved to disk as they go (with notes typed in the recording window), so a crash, restart or power loss loses at most the last few seconds: the next time Mahdar starts, it recovers the recording and transcribes it. While recording, Windows is kept from going to sleep on its own (closing the lid still sleeps). If the laptop does sleep or the microphone drops out, Mahdar reopens the microphone, keeps recording into the same meeting, and marks the gap in the transcript.
- **Pause, transcribe later, join**: PAUSE turns the microphone off until RESUME (the transcript marks the pause). With Settings › Automation › A1 off, a stopped recording is saved as RECORDED and waits for TRANSCRIBE. To make one meeting from several recordings, tick them in the Library and press JOIN INTO ONE: they are joined in recording order, with their notes, and the seams are marked. Dropping several files at once offers the same.
- **Trim**: TRIM in a meeting opens the waveform. Set where it should start and end (START HERE / END HERE while listening, or type the times), drag across parts in the middle to cut them too, and listen to the result: playback skips what will be cut. A transcribed meeting keeps its transcript (lines in cut parts are dropped, the rest move to their new times, and a cut in the middle is marked). The original stays until you press RESTORE ORIGINAL. A transcript made after a trim is kept when you restore, with its lines moved back to their times in the original.
- **Archive**: ARCHIVE (in a meeting, or for the meetings ticked in the Library) moves meetings out of the Library list into ARCHIVED, where UNARCHIVE brings them back. Nothing is deleted, archived meetings stay searchable in the Brain, and the phone list leaves them out.
- **Taskbar**: the Mahdar button on the Windows taskbar shows a red dot while recording (amber pause badge while paused), a progress bar while transcribing or writing, and flashes when a transcription is done while you're in another window. The window title says the same, e.g. `● REC 12:34 · Transcribing 42% · Mahdar`.
- **Online meetings**: the laptop's sound is recorded too (✓ LAPTOP SOUND next to RECORD, or Settings → Automation → A5, on by default), so the other side of a Teams, Zoom, Meet or WhatsApp call is mixed with your microphone. It works with headphones, follows a switch of speakers or headphones mid-call, and shows its own level meter while recording. In a room it adds nothing but the laptop's own sounds. When the microphone hears the call through the speakers too, the recording screen suggests headphones for a cleaner transcript.
- **Mark a moment**: ★ MARK (or Ctrl+B) while recording adds a note at that moment, flagged as important; type why after the star. The minutes give starred notes weight. In stealth it is a plain ★ on a note line.
- **Stealth**: while recording, ◐ STEALTH (or Ctrl+Shift+H) turns the recording screen into a plain notes page: no timer, level meter or red dot, nothing on the taskbar or in the window title, and the notes' time stamps are kept out of sight (still saved with the meeting). Settings → Automation → A4 starts every recording that way. Windows still shows its own microphone icon while the microphone is in use.
- **To-do**: // 03 To-do gathers the action items of every meeting the Brain has read, with who, when it's due (worked out as a date where the meeting said "next Thursday") and a link to the moment it was said, grouped into overdue, today, the next 7 days and later. Tick them off, edit them, remove them or add your own; that sticks when a meeting is read again. The Brain's answers know what is still open, the phone has a TO-DO tab, and the tab counts what's open (red when something is overdue).
- **Calendar**: LIST / CALENDAR above the meetings shows them on a month grid, with to-dos on their due day.
- **Since last time**: type a title next to RECORD (or in the recording card) and Mahdar shows the last meeting on the same subject, by its title or by a person or organisation it names, with what is still open from it. Tick items off as they come up.
- **Export**: EXPORT ▾ above the transcript copies it (as plain text or as Markdown) or saves it as Markdown, Word, PDF, plain text or subtitles (.srt); COPY EVERYTHING / EVERYTHING · .md give the whole meeting (notes, every output, the transcript) in one go, and AUDIO · .wav saves the recording as it plays (trims and joins included). Notes have their own COPY.

## Install

Download `Mahdar_<version>_x64-setup.exe` from the [Releases](https://github.com/The0cean/mahdar-os/releases) page and run it. It installs for the current user and doesn't need admin rights. On first run, click DOWNLOAD to fetch the speech model from Hugging Face.

After that Mahdar updates itself: new versions download in the background from this repo's Releases and install when you click **UPDATE READY · RESTART** or close Mahdar (never while recording, transcribing or writing). Turn it off in Settings › System.

## Features

- **Speakers**: [NVIDIA Streaming Sortformer 4spk v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) (NVIDIA Open Model License) runs first, up to 4 speakers, and transcription chunks follow the speaker turns. Click a label to rename the speaker or reassign the line. The names are used in the minutes.
- **Watch folder**: new recordings in a chosen folder are imported automatically. Files already there when the folder is chosen are skipped.
- **Edit**: double-click a line to correct it. A names & terms glossary is passed to the minutes writer and to Ask.
- **Notes**: your own notes per meeting, typed in the NOTES tab, imported from .txt/.md/.docx, or taken while recording (each line gets the recording time). Every output and answer builds on them, and the **Enhanced notes** output keeps your structure and fills it in from the transcript. Mark a time with `[08:12]`, `@8` or `min 8` to get a link and the transcript around it. Add `?` or "missed" for something you didn't catch, then press FILL IN to get it answered under your note. Press **M** while listening to start a note at that moment.
- **Outputs**: Minutes of Meeting, Notes, Action items, Enhanced notes and a **Follow-up email** to the participants (subject line, recap, decisions, action items), plus your own output types.
- **Ask**: Q&A about a meeting. Answers cite clickable `[mm:ss]` timestamps. You can also ask what it thinks or what it suggests.
- **Brain**: questions across all meetings, as conversations: follow up, or ask for its view and suggestions. Search runs on the laptop (keywords plus meaning, with Google's EmbeddingGemma, a 219 MB download on first use), and only the best ~20 excerpts are sent to the writer.
- **Export**: Word (.docx) for outputs and the transcript, PDF through the print dialog, and Markdown.
- **Unclear parts**: FIX UNCLEAR, or ↻ on a single line, re-runs that audio in smaller pieces.
- **Writers**: a local OpenAI-compatible server (the default; FastFlowLM is started automatically when it isn't already running), the Claude API (bring your own key, kept in Windows Credential Manager; spend is shown in Monitor), Claude Code (`claude -p`) or Cursor (`agent -p`).

## Layout

| Path | What |
|---|---|
| `crates/mahdar-core` | Shared Rust core: audio decode and chunking, transcribe.cpp FFI (`asr.rs`), summaries, storage. The mobile app and MCP server will reuse it. |
| `src-tauri` | Tauri 2 desktop shell and commands. `native/` holds `transcribe.dll` and the ggml backends (v0.3.1, CPU + Vulkan). |
| `src`, `index.html` | UI (TypeScript + Vite). |

Data is stored in `%APPDATA%\com.mahdar.app\`: `settings.json` and `meetings\<id>\{meeting.json,audio.wav}`. Settings → Storage lists every place Mahdar keeps something (meetings, models, the Brain index, settings, the log, the watch folder) with its full path and size, and opens it in File Explorer; EXPORT ▾ → OPEN MEETING FOLDER opens one meeting's.

## Develop

```bash
npm install
npx tauri dev           # run with hot reload
npx tauri build         # installer in target/release/bundle/nsis/
cargo run -p mahdar-core --example transcribe -- <native_dir> <model.gguf> <audio> [seconds]
```

## Releasing

```bash
node tools/bump.mjs 0.2.1          # package.json, Cargo.toml, tauri.conf.json, lock files
git commit -am "v0.2.1" && git tag v0.2.1
git push && git push origin v0.2.1
```

The tag runs `.github/workflows/windows-installer.yml`. It builds the installer, signs it with the update key (repository secret `TAURI_SIGNING_PRIVATE_KEY`), and publishes a release with the installer, its `.sig`, and `latest.json`. The release notes are the commit subjects since the previous tag. Installed copies read `releases/latest/download/latest.json` and only install files that verify against the public key in `src-tauri/tauri.conf.json`. Keep the private key safe. Without it, no update can reach installed copies, and replacing it means everyone reinstalls once by hand.

## Notes

- Audio is cut into 15–30 s chunks at quiet points. Long chunks make the model loop. Chunks where it still loops are kept, flagged ⚠, and contain partial text.
- The model needs a language hint and has no auto-detect. "Arabic" is the default and handles mixed meetings best, but writes English terms in Arabic script.

## License

MIT. See [LICENSE](LICENSE). The speech and speaker models are downloaded separately and keep their own licenses (Apache 2.0 and the NVIDIA Open Model License).
