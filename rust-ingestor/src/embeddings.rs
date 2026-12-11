use anyhow::{anyhow, Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tracing::warn;

use crate::config::EmbeddingConfig;

pub enum Embedder {
    Cassette {
        model_name: String,
        dimensions: usize,
        directory: PathBuf,
        live: Option<Box<Embedder>>,
    },
    LocalFastEmbed {
        model: Mutex<TextEmbedding>,
        model_name: String,
        batch_size: usize,
    },
    Ollama {
        client: reqwest::Client,
        api_base: String,
        model_name: String,
    },
    OpenAICompatible {
        client: reqwest::Client,
        endpoint_url: String,
        api_key: Option<String>,
        model_name: String,
        dimensions: usize,
        send_azure_header: bool,
        request_base64: AtomicBool,
        sem: Arc<Semaphore>,
    },
    LiteLLMProxy {
        client: reqwest::Client,
        url: String,
        model_name: String,
    },
    Mock {
        model_name: String,
        dimensions: usize,
    },
}

fn resolve_azure_embeddings_url(raw_base: &str) -> String {
    let base = raw_base.trim().trim_end_matches('/');
    if base.ends_with("/embeddings") {
        base.to_string()
    } else if base.contains("services.ai.azure.com") && !base.contains("/models") {
        format!("{}/models/embeddings", base)
    } else {
        format!("{}/embeddings", base)
    }
}

fn sanitize_embed_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return " ".to_string();
    }
    trimmed.chars().take(1500).collect()
}

fn build_http_client(http1_only: bool) -> Result<reqwest::Client> {
    let builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(150))
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .pool_max_idle_per_host(16);
    Ok(if http1_only { builder.http1_only() } else { builder }.build()?)
}

impl Embedder {
    pub fn from_config(cfg: &EmbeddingConfig) -> Result<Self> {
        let llm_mode = env::var("LLM_REPLAY_MODE").unwrap_or_else(|_| "off".into());
        let mode = env::var("EMBEDDING_REPLAY_MODE").ok().filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| llm_mode.clone());
        if llm_mode.trim().eq_ignore_ascii_case("replay") && !mode.trim().eq_ignore_ascii_case("replay") {
            return Err(anyhow!("LLM replay requires embedding replay"));
        }
        match mode.trim().to_ascii_lowercase().as_str() {
            "off" | "" => Self::from_live_config(cfg),
            "record" | "replay" => {
                let endpoint = match cfg.provider.as_str() {
                    "azure_foundry" | "openai_compatible" => openai_endpoint(cfg),
                    "litellm" => format!(
                        "{}\n{}",
                        cfg.internal_embed_url.as_deref().unwrap_or("http://api:8000/internal/embed"),
                        cfg.api_base.as_deref().unwrap_or_default(),
                    ),
                    "ollama" => ollama_endpoint(cfg),
                    _ => String::new(),
                };
                let namespace = serde_json::to_vec(&(
                    &cfg.provider, endpoint, &cfg.model, cfg.dimensions,
                ))?;
                let directory = PathBuf::from(
                    env::var("EMBEDDING_REPLAY_DIR").ok().filter(|v| !v.is_empty())
                        .or_else(|| env::var("LLM_REPLAY_DIR").ok().filter(|v| !v.is_empty()))
                        .unwrap_or_else(|| "/cassettes".into()),
                ).join("embeddings-v1").join("rust").join(hex::encode(Sha256::digest(namespace)));
                let live = (mode.trim().eq_ignore_ascii_case("record"))
                    .then(|| Self::from_live_config(cfg).map(Box::new))
                    .transpose()?;
                Ok(Self::Cassette {
                    model_name: cfg.model.clone(),
                    dimensions: cfg.dimensions,
                    directory,
                    live,
                })
            }
            _ => Err(anyhow!("Unsupported embedding replay mode: {}", mode)),
        }
    }

    fn from_live_config(cfg: &EmbeddingConfig) -> Result<Self> {
        match cfg.provider.as_str() {
            "local_fastembed" => {
                let model_enum = map_fastembed_model(&cfg.model);
                let cache_dir = PathBuf::from(&cfg.cache_dir);
                std::fs::create_dir_all(&cache_dir).ok();
                let model = TextEmbedding::try_new(
                    InitOptions::new(model_enum)
                        .with_cache_dir(cache_dir)
                        .with_show_download_progress(false),
                )
                .context("Failed to initialize fastembed TextEmbedding")?;
                Ok(Self::LocalFastEmbed {
                    model: Mutex::new(model),
                    model_name: cfg.model.clone(),
                    batch_size: cfg.batch_size.max(1),
                })
            }
            "ollama" => {
                Ok(Self::Ollama {
                    client: build_http_client(false)?,
                    api_base: ollama_endpoint(cfg),
                    model_name: cfg.model.clone(),
                })
            }
            "azure_foundry" | "openai_compatible" => {
                let is_azure = cfg.provider == "azure_foundry";
                let endpoint_url = openai_endpoint(cfg);
                let send_azure_header = is_azure || endpoint_url.contains("azure.com");
                let api_key = cfg
                    .api_key_env
                    .as_deref()
                    .and_then(|k| env::var(k).ok())
                    .filter(|s| !s.is_empty())
                    .or_else(|| env::var("AZURE_AI_API_KEY").ok().filter(|s| !s.is_empty()))
                    .or_else(|| env::var("OPENAI_API_KEY").ok().filter(|s| !s.is_empty()));
                Ok(Self::OpenAICompatible {
                    client: build_http_client(matches!(
                        env::var("EMBEDDING_HTTP2").unwrap_or_default().to_ascii_lowercase().as_str(),
                        "false" | "0" | "no"
                    ))?,
                    endpoint_url,
                    api_key,
                    model_name: cfg.model.clone(),
                    dimensions: cfg.dimensions,
                    send_azure_header,
                    request_base64: AtomicBool::new(
                        env::var("EMBEDDING_ENCODING").is_ok_and(|v| v.eq_ignore_ascii_case("base64"))
                    ),
                    sem: Arc::new(Semaphore::new(cfg.concurrency.max(1))),
                })
            }
            "litellm" => {
                let url = cfg
                    .internal_embed_url
                    .clone()
                    .unwrap_or_else(|| "http://api:8000/internal/embed".to_string());
                Ok(Self::LiteLLMProxy {
                    client: build_http_client(false)?,
                    url,
                    model_name: cfg.model.clone(),
                })
            }
            "mock" => Ok(Self::Mock {
                model_name: cfg.model.clone(),
                dimensions: cfg.dimensions,
            }),
            other => Err(anyhow!("Unsupported embedding provider: {}", other)),
        }
    }

    pub fn model_name(&self) -> &str {
        match self {
            Self::LocalFastEmbed { model_name, .. }
            | Self::Ollama { model_name, .. }
            | Self::OpenAICompatible { model_name, .. }
            | Self::LiteLLMProxy { model_name, .. }
            | Self::Cassette { model_name, .. }
            | Self::Mock { model_name, .. } => model_name,
        }
    }

    pub async fn embed_all_concurrent(
        self: &Arc<Self>,
        texts: &[String],
        batch_size: usize,
        concurrency: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let bsize = batch_size.max(1);
        let chunks: Vec<Vec<String>> = texts.chunks(bsize).map(|c| c.to_vec()).collect();
        let num_chunks = chunks.len();

        let backend = match &**self {
            Self::Cassette { live: Some(live), .. } => live.as_ref(),
            _ => self.as_ref(),
        };
        if matches!(backend, Self::LocalFastEmbed { .. }) || num_chunks <= 1 {
            let mut all_vecs = Vec::with_capacity(texts.len());
            for ch in chunks {
                all_vecs.extend(self.embed_batch(&ch).await?);
            }
            return Ok(all_vecs);
        }

        let sem = match backend {
            Self::OpenAICompatible { sem, .. } => Arc::clone(sem),
            _ => Arc::new(Semaphore::new(concurrency.max(1))),
        };
        let mut join_set = JoinSet::new();
        for (idx, chunk) in chunks.into_iter().enumerate() {
            let emb = Arc::clone(self);
            let permit_sem = Arc::clone(&sem);
            join_set.spawn(async move {
                let _permit = permit_sem
                    .acquire_owned()
                    .await
                    .map_err(|e| anyhow!("Semaphore closed: {}", e))?;
                let vecs = emb.embed_batch(&chunk).await?;
                Ok::<(usize, Vec<Vec<f32>>), anyhow::Error>((idx, vecs))
            });
        }

        let mut ordered: Vec<Option<Vec<Vec<f32>>>> = vec![None; num_chunks];
        while let Some(joined) = join_set.join_next().await {
            let (idx, vecs) = joined??;
            ordered[idx] = Some(vecs);
        }

        let mut all_vecs = Vec::with_capacity(texts.len());
        for slot in ordered {
            all_vecs.extend(slot.ok_or_else(|| anyhow!("Missing embedding chunk"))?);
        }
        Ok(all_vecs)
    }

    pub async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let Self::Cassette { directory, dimensions, live, .. } = self else {
            return self.embed_live_batch(texts).await;
        };
        let paths: Vec<_> = texts.iter().map(|text| directory.join(format!(
            "{}.json", hex::encode(Sha256::digest(text.as_bytes()))
        ))).collect();
        let mut vectors = Vec::with_capacity(paths.len());
        let mut missing = Vec::new();
        for (i, path) in paths.iter().enumerate() {
            let vector = read_vector(path, *dimensions)?;
            if vector.is_none() {
                if live.is_none() {
                    return Err(anyhow!("Embedding replay miss: {}", path.display()));
                }
                missing.push(i);
            }
            vectors.push(vector);
        }
        if let Some(live) = live.as_ref().filter(|_| !missing.is_empty()) {
            let inputs: Vec<_> = missing.iter().map(|&i| texts[i].clone()).collect();
            let fetched = live.embed_live_batch(&inputs).await?;
            if fetched.len() != inputs.len() || fetched.iter().any(|v| !valid_vector(v, *dimensions)) {
                return Err(anyhow!("Embedding backend returned invalid vectors; no cassette entries written"));
            }
            fs::create_dir_all(directory)?;
            for (i, vector) in missing.into_iter().zip(fetched) {
                vectors[i] = Some(publish_vector(&paths[i], vector, *dimensions)?);
            }
        }
        vectors.into_iter().map(|v| v.context("Missing embedding vector")).collect()
    }

    async fn embed_live_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Cassette { .. } => unreachable!("cassette is not a live backend"),
            Self::LocalFastEmbed {
                model,
                batch_size,
                ..
            } => {
                let guard = model.lock().map_err(|e| anyhow!("Mutex poisoned: {}", e))?;
                let out = guard.embed(texts.to_vec(), Some(*batch_size))?;
                Ok(out)
            }
            Self::Ollama {
                client,
                api_base,
                model_name,
            } => {
                #[derive(Serialize)]
                struct OllamaReq<'a> {
                    model: &'a str,
                    input: &'a [String],
                }
                #[derive(Deserialize)]
                struct OllamaResp {
                    embeddings: Vec<Vec<f32>>,
                }
                let resp: OllamaResp = client
                    .post(api_base)
                    .json(&OllamaReq {
                        model: model_name,
                        input: texts,
                    })
                    .send()
                    .await?
                    .error_for_status()?
                    .json()
                    .await?;
                Ok(resp.embeddings)
            }
            Self::OpenAICompatible {
                client,
                endpoint_url,
                api_key,
                model_name,
                dimensions,
                send_azure_header,
                request_base64,
                ..
            } => {
                #[derive(Serialize)]
                struct OpenAIReq<'a> {
                    model: &'a str,
                    input: &'a [String],
                    dimensions: usize,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    encoding_format: Option<&'static str>,
                }
                let sanitized: Vec<String> = texts.iter().map(|t| sanitize_embed_text(t)).collect();
                let mut last_err: Option<anyhow::Error> = None;
                let backoffs = [500_u64, 1500, 3000, 6000, 10000];
                for attempt in 0..5 {
                    let base64 = request_base64.load(Ordering::Relaxed);
                    let mut req = client.post(endpoint_url).json(&OpenAIReq {
                        model: model_name,
                        input: &sanitized,
                        dimensions: *dimensions,
                        encoding_format: base64.then_some("base64"),
                    });
                    if let Some(key) = api_key {
                        req = req.bearer_auth(key);
                        if *send_azure_header {
                            req = req.header("api-key", key);
                        }
                    }
                    match req.send().await {
                        Ok(resp) => {
                            let status = resp.status();
                            if status.is_success() {
                                match resp.bytes().await {
                                     Ok(bytes) => match decode_embeddings(&bytes, texts.len(), *dimensions) {
                                         Ok(vectors) => return Ok(vectors),
                                        Err(e) => {
                                            let preview = String::from_utf8_lossy(&bytes[..bytes.len().min(200)]);
                                            let err = anyhow!("Embedding JSON decode error: {} (body={})", e, preview);
                                            warn!("Attempt {} failed: {}", attempt + 1, err);
                                            if attempt == 4 {
                                                return Err(err);
                                            }
                                            last_err = Some(err);
                                        }
                                    },
                                    Err(e) => {
                                        let err = anyhow!("Embedding body stream error: {}", e);
                                        warn!("Attempt {} failed: {}", attempt + 1, err);
                                        if attempt == 4 {
                                            return Err(err);
                                        }
                                        last_err = Some(err);
                                    }
                                }
                            } else {
                                let body = resp.text().await.unwrap_or_default();
                                if base64 && matches!(status.as_u16(), 400 | 415 | 422) {
                                    let lower = body.to_ascii_lowercase();
                                    if lower.contains("encoding_format") || lower.contains("base64") {
                                        request_base64.store(false, Ordering::Relaxed);
                                        if attempt < 4 {
                                            continue;
                                        }
                                    }
                                }
                                let retryable =
                                    status.as_u16() == 429 || status.is_server_error();
                                let preview: String = body.chars().take(300).collect();
                                let err = anyhow!("Embedding HTTP {}: {}", status, preview);
                                warn!("Attempt {} failed: {}", attempt + 1, err);
                                if !retryable || attempt == 4 {
                                    return Err(err);
                                }
                                last_err = Some(err);
                            }
                        }
                        Err(e) => {
                            let err = anyhow!("Embedding transport error: {}", e);
                            warn!("Attempt {} failed: {}", attempt + 1, err);
                            if attempt == 4 {
                                return Err(err);
                            }
                            last_err = Some(err);
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(backoffs[attempt])).await;
                }
                Err(last_err.unwrap_or_else(|| anyhow!("Embedding failed after retries")))
            }
            Self::LiteLLMProxy { client, url, .. } => {
                #[derive(Serialize)]
                struct ProxyReq<'a> {
                    texts: &'a [String],
                }
                #[derive(Deserialize)]
                struct ProxyResp {
                    embeddings: Vec<Vec<f32>>,
                }
                let resp: ProxyResp = client
                    .post(url)
                    .json(&ProxyReq { texts })
                    .send()
                    .await?
                    .error_for_status()?
                    .json()
                    .await?;
                Ok(resp.embeddings)
            }
            Self::Mock { dimensions, .. } => Ok(texts
                .iter()
                .map(|t| deterministic_mock_vector(t, *dimensions))
                .collect()),
        }
    }
}

fn openai_endpoint(cfg: &EmbeddingConfig) -> String {
    let is_azure = cfg.provider == "azure_foundry";
    let raw_base = cfg.api_base.clone()
        .or_else(|| is_azure.then(|| env::var("AZURE_AI_ENDPOINT").ok()).flatten())
        .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
    if is_azure {
        resolve_azure_embeddings_url(&raw_base)
    } else {
        format!("{}/embeddings", raw_base.trim_end_matches('/'))
    }
}

fn ollama_endpoint(cfg: &EmbeddingConfig) -> String {
    let base = cfg.api_base.as_deref().unwrap_or("http://host.docker.internal:11434");
    format!("{}/api/embed", base.trim_end_matches('/'))
}

fn valid_vector(vector: &[f32], dimensions: usize) -> bool {
    !vector.is_empty() && (dimensions == 0 || vector.len() == dimensions)
        && vector.iter().all(|v| v.is_finite())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WireVector {
    Floats(Vec<f32>),
    Base64(String),
}

fn decode_embeddings(bytes: &[u8], count: usize, dimensions: usize) -> Result<Vec<Vec<f32>>> {
    #[derive(Deserialize)]
    struct Item {
        embedding: WireVector,
        index: Option<usize>,
    }
    #[derive(Deserialize)]
    struct Response {
        data: Vec<Item>,
    }
    let mut items = serde_json::from_slice::<Response>(bytes)?.data;
    items.sort_by_key(|item| item.index);
    if items.len() != count || (items.iter().any(|item| item.index.is_some())
        && items.iter().enumerate().any(|(i, item)| item.index != Some(i)))
    {
        return Err(anyhow!("Invalid embedding response indices or count"));
    }
    items.into_iter().map(|item| {
        let vector = match item.embedding {
            WireVector::Floats(vector) => vector,
            WireVector::Base64(text) => {
                let bytes = BASE64.decode(text)?;
                if bytes.len() % 4 != 0 {
                    return Err(anyhow!("Invalid base64 embedding byte length"));
                }
                bytes.chunks_exact(4).map(|word| f32::from_le_bytes(word.try_into().unwrap())).collect()
            }
        };
        if !valid_vector(&vector, dimensions) {
            return Err(anyhow!("Invalid embedding dimensions or components"));
        }
        Ok(vector)
    }).collect()
}

fn read_vector(path: &Path, dimensions: usize) -> Result<Option<Vec<f32>>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    let vector: Vec<f32> = serde_json::from_slice(&bytes)?;
    if !valid_vector(&vector, dimensions) {
        return Err(anyhow!("Invalid embedding cassette vector: {}", path.display()));
    }
    Ok(Some(vector))
}

fn publish_vector(path: &Path, vector: Vec<f32>, dimensions: usize) -> Result<Vec<f32>> {
    let tmp = path.with_file_name(format!(".tmp-{}", uuid::Uuid::new_v4()));
    let mut file = fs::File::create_new(&tmp)?;
    let result = (|| {
        file.write_all(&serde_json::to_vec(&vector)?)?;
        drop(file);
        match fs::hard_link(&tmp, path) {
            Ok(()) => Ok(vector),
            Err(err) if err.kind() == ErrorKind::AlreadyExists =>
                read_vector(path, dimensions)?.context("Embedding cassette vanished during recording"),
            Err(err) => Err(err.into()),
        }
    })();
    let _ = fs::remove_file(tmp);
    result
}

fn map_fastembed_model(name: &str) -> EmbeddingModel {
    match name.trim() {
        "BAAI/bge-base-en-v1.5" => EmbeddingModel::BGEBaseENV15,
        "BAAI/bge-large-en-v1.5" => EmbeddingModel::BGELargeENV15,
        "sentence-transformers/all-MiniLM-L6-v2" => EmbeddingModel::AllMiniLML6V2,
        _ => EmbeddingModel::BGESmallENV15,
    }
}

fn deterministic_mock_vector(text: &str, dimensions: usize) -> Vec<f32> {
    let mut vec = vec![0.0_f32; dimensions];
    for token in text.to_lowercase().split_whitespace() {
        let mut hasher = Sha256::new();
        hasher.update(token.as_bytes());
        let hash = hasher.finalize();
        let idx = usize::from(u16::from_le_bytes([hash[0], hash[1]])) % dimensions;
        let sign = if hash[2] % 2 == 0 { 1.0 } else { -1.0 };
        vec[idx] += sign;
    }
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut vec {
            *v /= norm;
        }
    } else if !vec.is_empty() {
        vec[0] = 1.0;
    }
    vec
}

pub fn vector_to_pg_literal(vec: &[f32]) -> String {
    let inner: Vec<String> = vec.iter().map(|v| format!("{:.6}", v)).collect();
    format!("[{}]", inner.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cassette_replays_ordered_vectors_and_fails_on_missing_text() {
        let root = std::env::temp_dir().join(format!("vouch-cassette-{}", uuid::Uuid::new_v4()));
        let record = Embedder::Cassette {
            model_name: "mock".into(),
            dimensions: 8,
            directory: root.clone(),
            live: Some(Box::new(Embedder::Mock { model_name: "mock".into(), dimensions: 8 })),
        };
        let texts = vec!["first text".into(), "second text".into()];
        let forward = record.embed_batch(&texts).await.unwrap();
        let replay = Embedder::Cassette {
            model_name: "mock".into(),
            dimensions: 8,
            directory: root.clone(),
            live: None,
        };
        let reversed = [texts[1].clone(), texts[0].clone(), texts[1].clone()];
        let backward = replay.embed_batch(&reversed).await.unwrap();
        let miss = replay.embed_batch(&["absent".into()]).await.unwrap_err();
        fs::remove_dir_all(root).unwrap();
        assert_eq!(backward, [forward[1].clone(), forward[0].clone(), forward[1].clone()]);
        assert!(miss.to_string().contains("Embedding replay miss"));
    }

    #[test]
    fn both_wire_encodings_produce_identical_pg_vectors() {
        let values = [0.125_f32, -0.375, 0.75];
        let encoded = BASE64.encode(values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let f32_json = serde_json::json!({"data": [{"index": 0, "embedding": values}]});
        let base64_json = serde_json::json!({"data": [{"index": 0, "embedding": encoded}]});
        let floats = decode_embeddings(f32_json.to_string().as_bytes(), 1, 3).unwrap();
        let decoded = decode_embeddings(base64_json.to_string().as_bytes(), 1, 3).unwrap();
        assert_eq!(floats, decoded);
        assert_eq!(vector_to_pg_literal(&floats[0]), vector_to_pg_literal(&decoded[0]));
        assert!(decode_embeddings(base64_json.to_string().as_bytes(), 1, 2).is_err());
        assert!(decode_embeddings(br#"{"data":[{"index":1,"embedding":"AQID"}]}"#, 1, 3).is_err());
        assert!(decode_embeddings(br#"{"data":[{"index":0,"embedding":"AQID"}]}"#, 1, 3).is_err());
    }

    #[tokio::test]
    async fn mock_embedder_produces_normalized_384_vectors() {
        let cfg = EmbeddingConfig {
            provider: "mock".to_string(),
            model: "BAAI/bge-small-en-v1.5".to_string(),
            dimensions: 384,
            batch_size: 32,
            concurrency: 4,
            cache_dir: "/tmp".to_string(),
            api_base: None,
            api_key_env: None,
            internal_embed_url: None,
        };
        let embedder = Arc::new(Embedder::from_config(&cfg).unwrap());
        let out = embedder
            .embed_all_concurrent(
                &[
                    "consolidated revenue and gross profit".to_string(),
                    "disbursement schedule tranche A".to_string(),
                ],
                1,
                2,
            )
            .await
            .unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].len(), 384);
        let pg = vector_to_pg_literal(&out[0]);
        assert!(pg.starts_with('[') && pg.ends_with(']'));
        assert_eq!(
            resolve_azure_embeddings_url("https://data-extraction-dev.openai.azure.com/openai/v1"),
            "https://data-extraction-dev.openai.azure.com/openai/v1/embeddings"
        );
        assert_eq!(
            resolve_azure_embeddings_url("https://data-extraction-dev.services.ai.azure.com"),
            "https://data-extraction-dev.services.ai.azure.com/models/embeddings"
        );
    }

    // Same golden vector as python-pipeline/tests/test_embeddings.py, so node vectors written
    // here and probe vectors from Python's DeterministicMockEmbedder share one space.
    #[test]
    fn mock_vector_matches_python_mock_embedder_at_1536_dims() {
        let vec = deterministic_mock_vector("Revenue Gross Profit NET income", 1536);
        assert_eq!(vec.len(), 1536);
        let w = 1.0 / 5.0_f32.sqrt();
        let expected = [(311, w), (617, w), (1490, w), (160, -w), (768, w)];
        for (idx, val) in expected {
            assert!((vec[idx] - val).abs() < 1e-6, "index {} = {}", idx, vec[idx]);
        }
        let nonzero = vec.iter().filter(|v| **v != 0.0).count();
        assert_eq!(nonzero, expected.len());
    }
}
