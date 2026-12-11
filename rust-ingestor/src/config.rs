use anyhow::{Context, Result};
use serde::Deserialize;
use std::env;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelsYaml {
    pub embeddings: EmbeddingConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingConfig {
    pub provider: String,
    pub model: String,
    pub dimensions: usize,
    pub batch_size: usize,
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
    pub cache_dir: String,
    pub api_base: Option<String>,
    pub api_key_env: Option<String>,
    pub internal_embed_url: Option<String>,
}

fn default_concurrency() -> usize {
    8
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub database_url: String,
    pub workers: usize,
    /// Documents in flight at once. Parsing is CPU-bound and limited to `workers` at a time;
    /// a document waiting on the embedding API no longer holds a parse slot.
    pub max_docs_in_flight: usize,
    pub rendered_pages_dir: String,
    pub embeddings: EmbeddingConfig,
}

impl AppConfig {
    pub fn load(workers_override: Option<usize>) -> Result<Self> {
        let config_path = env::var("VOUCH_CONFIG_PATH")
            .unwrap_or_else(|_| "/app/config/models.yaml".to_string());

        let mut embeddings = if Path::new(&config_path).exists() {
            let raw = fs::read_to_string(&config_path)
                .with_context(|| format!("Failed to read config file {}", config_path))?;
            let parsed: ModelsYaml = serde_yaml::from_str(&raw)
                .with_context(|| format!("Failed to parse YAML {}", config_path))?;
            parsed.embeddings
        } else {
            EmbeddingConfig {
                provider: "local_fastembed".to_string(),
                model: "BAAI/bge-small-en-v1.5".to_string(),
                dimensions: 384,
                batch_size: 64,
                concurrency: 8,
                cache_dir: "/models/fastembed".to_string(),
                api_base: None,
                api_key_env: None,
                internal_embed_url: Some("http://api:8000/internal/embed".to_string()),
            }
        };

        if let Ok(v) = env::var("EMBEDDING_PROVIDER") {
            if !v.trim().is_empty() {
                embeddings.provider = v.trim().to_string();
            }
        }
        if let Ok(v) = env::var("EMBEDDING_MODEL") {
            if !v.trim().is_empty() {
                embeddings.model = v.trim().to_string();
            }
        }
        if let Ok(v) = env::var("EMBEDDING_DIMENSIONS") {
            if let Ok(dim) = v.trim().parse::<usize>() {
                embeddings.dimensions = dim;
            }
        }
        if let Ok(v) = env::var("EMBEDDING_CACHE_DIR") {
            if !v.trim().is_empty() {
                embeddings.cache_dir = v.trim().to_string();
            }
        }
        if let Ok(v) = env::var("EMBEDDING_API_BASE") {
            if !v.trim().is_empty() {
                embeddings.api_base = Some(v.trim().to_string());
            }
        } else if embeddings.api_base.is_none() && embeddings.provider == "azure_foundry" {
            if let Ok(v) = env::var("AZURE_AI_ENDPOINT") {
                if !v.trim().is_empty() {
                    embeddings.api_base = Some(v.trim().to_string());
                }
            }
        }
        if let Ok(v) = env::var("EMBEDDING_API_KEY_ENV") {
            if !v.trim().is_empty() {
                embeddings.api_key_env = Some(v.trim().to_string());
            }
        }
        embeddings.concurrency = embeddings.concurrency.max(1);

        let database_url = env::var("DATABASE_URL")
            .unwrap_or_else(|_| "postgres://vouch:vouch_dev_password@localhost:5435/vouch".to_string());

        let workers = workers_override.unwrap_or_else(|| {
            env::var("RUST_INGESTOR_WORKERS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&w| w > 0)
                .unwrap_or(8)
        });

        let data_dir = env::var("VOUCH_DATA_DIR").unwrap_or_else(|_| "/data".to_string());
        let rendered_pages_dir = format!("{}/rendered_pages", data_dir.trim_end_matches('/'));

        let max_docs_in_flight = env::var("RUST_INGESTOR_MAX_DOCS_IN_FLIGHT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&w| w > 0)
            .unwrap_or(workers * 4);

        Ok(Self {
            database_url,
            workers,
            max_docs_in_flight,
            rendered_pages_dir,
            embeddings,
        })
    }
}
