use anyhow::{anyhow, Context, Result};
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::env;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tracing::warn;

use crate::config::EmbeddingConfig;

pub enum Embedder {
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

fn build_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(150))
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .pool_max_idle_per_host(16)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

impl Embedder {
    pub fn from_config(cfg: &EmbeddingConfig) -> Result<Self> {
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
                let api_base = cfg
                    .api_base
                    .clone()
                    .unwrap_or_else(|| "http://host.docker.internal:11434".to_string());
                Ok(Self::Ollama {
                    client: build_http_client(),
                    api_base: api_base.trim_end_matches('/').to_string(),
                    model_name: cfg.model.clone(),
                })
            }
            "azure_foundry" | "openai_compatible" => {
                let is_azure = cfg.provider == "azure_foundry";
                let raw_base = cfg
                    .api_base
                    .clone()
                    .or_else(|| {
                        if is_azure {
                            env::var("AZURE_AI_ENDPOINT").ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
                let endpoint_url = if is_azure {
                    resolve_azure_embeddings_url(&raw_base)
                } else {
                    format!("{}/embeddings", raw_base.trim_end_matches('/'))
                };
                let api_key = cfg
                    .api_key_env
                    .as_deref()
                    .and_then(|k| env::var(k).ok())
                    .filter(|s| !s.is_empty())
                    .or_else(|| env::var("AZURE_AI_API_KEY").ok().filter(|s| !s.is_empty()))
                    .or_else(|| env::var("OPENAI_API_KEY").ok().filter(|s| !s.is_empty()));
                Ok(Self::OpenAICompatible {
                    client: build_http_client(),
                    endpoint_url,
                    api_key,
                    model_name: cfg.model.clone(),
                    dimensions: cfg.dimensions,
                    send_azure_header: is_azure || raw_base.contains("azure.com"),
                    sem: Arc::new(Semaphore::new(cfg.concurrency.max(1))),
                })
            }
            "litellm" => {
                let url = cfg
                    .internal_embed_url
                    .clone()
                    .unwrap_or_else(|| "http://api:8000/internal/embed".to_string());
                Ok(Self::LiteLLMProxy {
                    client: build_http_client(),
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

        if matches!(&**self, Self::LocalFastEmbed { .. }) || num_chunks <= 1 {
            let mut all_vecs = Vec::with_capacity(texts.len());
            for ch in chunks {
                all_vecs.extend(self.embed_batch(&ch).await?);
            }
            return Ok(all_vecs);
        }

        let sem = match &**self {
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
        match self {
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
                    .post(format!("{}/api/embed", api_base))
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
                ..
            } => {
                #[derive(Serialize)]
                struct OpenAIReq<'a> {
                    model: &'a str,
                    input: &'a [String],
                    dimensions: usize,
                }
                #[derive(Deserialize)]
                struct OpenAIResp {
                    data: Vec<OpenAIItem>,
                }
                #[derive(Deserialize)]
                struct OpenAIItem {
                    embedding: Vec<f32>,
                    #[serde(default)]
                    index: usize,
                }
                let sanitized: Vec<String> = texts.iter().map(|t| sanitize_embed_text(t)).collect();
                let mut last_err: Option<anyhow::Error> = None;
                let backoffs = [500_u64, 1500, 3000, 6000, 10000];
                for attempt in 0..5 {
                    let mut req = client.post(endpoint_url).json(&OpenAIReq {
                        model: model_name,
                        input: &sanitized,
                        dimensions: *dimensions,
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
                                    Ok(bytes) => match serde_json::from_slice::<OpenAIResp>(&bytes) {
                                        Ok(mut parsed) => {
                                            parsed.data.sort_by_key(|item| item.index);
                                            return Ok(parsed.data.into_iter().map(|d| d.embedding).collect());
                                        }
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
                                let retryable =
                                    status.as_u16() == 429 || status.is_server_error();
                                let err = anyhow!("Embedding HTTP {}: {}", status, &body[..body.len().min(300)]);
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
