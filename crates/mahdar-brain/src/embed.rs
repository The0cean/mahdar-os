//! Local sentence embeddings (meaning search). Runs on the CPU with ONNX Runtime; nothing
//! leaves the machine.
//!
//! Model: Google's EmbeddingGemma-300m, 4-bit (onnx-community's ONNX export, 219 MB with its tokenizer). Trained
//! on 100+ languages, Arabic and English in one vector space, 768 dimensions. It replaced
//! multilingual-e5-base int8 (295 MB): better on multilingual retrieval benchmarks at a smaller
//! download. The 4-bit build quantizes weights only, so a passage gets the same vector whatever
//! it is batched with (the int8 build quantizes activations per batch, which would make queries
//! and passages drift apart).
//!
//! Passages store which model made their vector ([`MODEL_ID`]); vectors from another model are
//! left out of meaning search until they are made again.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use fastembed::{InitOptionsUserDefined, OutputKey, Pooling, TextEmbedding, TokenizerFiles, UserDefinedEmbeddingModel};

pub const MODEL_NAME: &str = "EmbeddingGemma-300m (4-bit)";
pub const MODEL_DIR: &str = "embeddinggemma-300m-q4";
/// Stored with every passage vector.
pub const MODEL_ID: &str = MODEL_DIR;
/// Model folders of earlier versions, removed once the current model is in place.
pub const OLD_MODEL_DIRS: &[&str] = &["multilingual-e5-base-int8"];
/// What every vector stored before passages recorded their model was made with.
pub const LEGACY_MODEL_ID: &str = "multilingual-e5-base-int8";
pub const DIM: usize = 768;
const REPO: &str = "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/main";
/// The graph refers to its weights by this name.
const WEIGHTS: &str = "model_q4.onnx_data";
/// EmbeddingGemma's retrieval prompts (from its model card).
const QUERY_PREFIX: &str = "task: search result | query: ";
const PASSAGE_PREFIX: &str = "title: none | text: ";

/// Files to download: (URL, file name in the model folder, expected bytes).
pub fn model_files() -> Vec<(String, &'static str, u64)> {
    vec![
        (format!("{REPO}/onnx/model_q4.onnx"), "model_q4.onnx", 519_322),
        (format!("{REPO}/onnx/{WEIGHTS}"), WEIGHTS, 196_725_760),
        (format!("{REPO}/tokenizer.json"), "tokenizer.json", 20_323_312),
        (format!("{REPO}/config.json"), "config.json", 1_765),
        (format!("{REPO}/special_tokens_map.json"), "special_tokens_map.json", 662),
        (format!("{REPO}/tokenizer_config.json"), "tokenizer_config.json", 1_156_830),
    ]
}

pub fn model_dir(models_root: &Path) -> PathBuf {
    models_root.join(MODEL_DIR)
}

/// Total download size in bytes.
pub fn model_bytes() -> u64 {
    model_files().iter().map(|f| f.2).sum()
}

pub fn model_present(models_root: &Path) -> bool {
    let dir = model_dir(models_root);
    model_files().iter().all(|(_, f, _)| dir.join(f).is_file())
}

pub struct Embedder {
    model: TextEmbedding,
}

impl Embedder {
    pub fn load(models_root: &Path) -> Result<Self> {
        let dir = model_dir(models_root);
        let read = |f: &str| std::fs::read(dir.join(f)).with_context(|| format!("embedding model file {f} missing in {}", dir.display()));
        let tokenizer = TokenizerFiles {
            tokenizer_file: read("tokenizer.json")?,
            config_file: read("config.json")?,
            special_tokens_map_file: read("special_tokens_map.json")?,
            tokenizer_config_file: read("tokenizer_config.json")?,
        };
        let mut model = UserDefinedEmbeddingModel::new(read("model_q4.onnx")?, tokenizer)
            .with_external_initializer(WEIGHTS.to_string(), read(WEIGHTS)?)
            .with_pooling(Pooling::Mean);
        // The graph pools and projects itself; take its sentence vector, not the token states.
        model.output_key = Some(OutputKey::ByName("sentence_embedding"));
        // Passages are ≤ 60 s of speech (~150–250 tokens); the model takes up to 2048.
        let opts = InitOptionsUserDefined::new().with_max_length(512);
        let model = TextEmbedding::try_new_from_user_defined(model, opts).context("could not load the embedding model")?;
        Ok(Embedder { model })
    }

    fn run(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let mut out = self.model.embed(texts, Some(32)).context("embedding failed")?;
        for v in &mut out {
            normalize(v);
        }
        Ok(out)
    }

    pub fn passages(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.run(texts.iter().map(|t| format!("{PASSAGE_PREFIX}{t}")).collect())
    }

    pub fn query(&mut self, q: &str) -> Result<Vec<f32>> {
        Ok(self.run(vec![format!("{QUERY_PREFIX}{q}")])?.remove(0))
    }
}

pub fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn from_blob(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the real model when `MAHDAR_TEST_MODELS` names a models folder holding it (Windows
    /// CI downloads it there); skipped otherwise.
    fn real_model() -> Option<Embedder> {
        let root = std::env::var_os("MAHDAR_TEST_MODELS")?;
        Some(Embedder::load(Path::new(&root)).expect("the embedding model should load"))
    }

    #[test]
    fn real_model_finds_meaning_across_arabic_and_english() {
        let Some(mut e) = real_model() else { return eprintln!("skipped: MAHDAR_TEST_MODELS not set") };
        let passages: Vec<String> = [
            "Speaker 1: الميزانية للربع القادم ستكون أقل بعشرين بالمئة بسبب تأخر التمويل",
            "Speaker 2: We agreed to hire two more engineers for the mobile app before March",
            "Speaker 1: العميل اشتكى من تأخر التسليم وطلب خصم على الفاتورة",
            "Speaker 3: The server outage last night was caused by an expired certificate",
            "Speaker 2: رح نعمل اجتماع مع الوزارة يوم الأحد عشان نعرض الخطة",
            "Speaker 1: Marketing wants more money for the summer campaign",
        ]
        .map(String::from)
        .to_vec();
        let questions = [
            ("Why will next quarter's budget be smaller?", 0),
            ("متى سنوظف مهندسين جدد؟", 1),
            ("What did the customer complain about?", 2),
            ("شو سبب انقطاع السيرفر؟", 3),
            ("When is the meeting with the ministry?", 4),
        ];
        let t0 = std::time::Instant::now();
        let pv = e.passages(&passages).unwrap();
        eprintln!("{} passages in {:.2} s", pv.len(), t0.elapsed().as_secs_f64());
        assert!(pv.iter().all(|v| v.len() == DIM));
        let mut right = 0;
        for (q, want) in questions {
            let qv = e.query(q).unwrap();
            let scores: Vec<f32> = pv.iter().map(|p| dot(&qv, p)).collect();
            let best = (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap();
            eprintln!("{q:?} → passage {best} (want {want}) scores {scores:.3?}");
            right += usize::from(best == want);
        }
        // A model that loaded wrong ranks at chance (~1 in 6).
        assert!(right >= 4, "only {right} of 5 questions found their passage");
    }

    #[test]
    fn real_model_gives_a_passage_the_same_vector_alone_or_in_a_batch() {
        let Some(mut e) = real_model() else { return eprintln!("skipped: MAHDAR_TEST_MODELS not set") };
        let alone = e.passages(&["Speaker 1: نراجع العقد الأسبوع الجاي".to_string()]).unwrap().remove(0);
        let batch: Vec<String> = ["Speaker 2: a much longer line about something else entirely, to change the padding and the batch", "Speaker 1: نراجع العقد الأسبوع الجاي"]
            .map(String::from)
            .to_vec();
        let together = e.passages(&batch).unwrap().remove(1);
        let same = dot(&alone, &together);
        assert!(same > 0.999, "cosine {same}");
    }
}
