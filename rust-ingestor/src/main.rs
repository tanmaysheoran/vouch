mod config;
mod db;
mod embeddings;
mod filter;
mod graph;
mod parser;

use anyhow::Result;
use clap::{Parser, Subcommand};
use sqlx::postgres::PgPoolOptions;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tracing::{error, info, warn};
use uuid::Uuid;
use walkdir::WalkDir;

use config::AppConfig;
use db::{
    claim_pending_documents, enqueue_file_if_new, mark_document_failed, record_stage_timings,
    recover_stale_locks, save_parsed_document, ClaimedDocument,
};
use embeddings::Embedder;
use graph::{build_document_graph, DocumentEdge, DocumentNode};
use parser::parse_pdf_document;

#[derive(Parser, Debug)]
#[command(name = "vouch-ingestor", about = "Parallel financial PDF ingestor")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Continuously watch inbox directory and process pending documents via SKIP LOCKED
    Daemon {
        #[arg(long, default_value = "/data/inbox")]
        watch_dir: String,
        #[arg(long)]
        workers: Option<usize>,
        #[arg(long, default_value_t = 1000)]
        poll_interval_ms: u64,
    },
    /// One-shot parallel ingestion of all PDFs/images in a directory
    Ingest {
        #[arg(long)]
        input_dir: String,
        #[arg(long)]
        workers: Option<usize>,
    },
}

struct ParsedBatchItem {
    page_count: usize,
    nodes: Vec<DocumentNode>,
    edges: Vec<DocumentEdge>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            std::env::var("RUST_LOG")
                .unwrap_or_else(|_| "vouch_ingestor=info,pdf_oxide=error".to_string()),
        )
        .init();

    let cli = Cli::parse();
    let (workers_opt, is_daemon, dir_path, poll_ms) = match cli.command {
        Commands::Daemon {
            watch_dir,
            workers,
            poll_interval_ms,
        } => (workers, true, watch_dir, poll_interval_ms),
        Commands::Ingest { input_dir, workers } => (workers, false, input_dir, 0),
    };

    let cfg = Arc::new(AppConfig::load(workers_opt)?);
    rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.workers)
        .build_global()
        .ok();

    info!(
        "Starting vouch-ingestor (workers={}, embedding_provider={}, model={}, dims={}, batch_size={}, emb_concurrency={})",
        cfg.workers,
        cfg.embeddings.provider,
        cfg.embeddings.model,
        cfg.embeddings.dimensions,
        cfg.embeddings.batch_size,
        cfg.embeddings.concurrency
    );

    let pool = PgPoolOptions::new()
        .max_connections((cfg.workers as u32 * 3).max(16))
        .connect(&cfg.database_url)
        .await?;

    let embedder = Arc::new(Embedder::from_config(&cfg.embeddings)?);
    let parse_slots = Arc::new(Semaphore::new(cfg.workers.max(1)));
    let worker_id = format!("rust-ingestor-{}", Uuid::new_v4());

    if is_daemon {
        std::fs::create_dir_all(&dir_path).ok();
        let mut tick_count: u64 = 0;
        let mut active: JoinSet<()> = JoinSet::new();
        let mut seen_files: HashMap<PathBuf, (u64, Option<SystemTime>)> = HashMap::new();
        loop {
            while let Some(res) = active.try_join_next() {
                if let Err(e) = res {
                    error!("Document task panicked: {}", e);
                }
            }

            if tick_count % 30 == 0 {
                if let Err(e) = recover_stale_locks(&pool).await {
                    warn!("Stale lock recovery error: {}", e);
                }
            }
            tick_count += 1;

            if let Err(e) = scan_directory_and_enqueue(&pool, Path::new(&dir_path), &mut seen_files).await {
                warn!("Inbox scan error: {}", e);
            }

            let available = cfg.max_docs_in_flight.saturating_sub(active.len());
            if available > 0 {
                let claimed = claim_pending_documents(&pool, &worker_id, available as i64).await?;
                for doc in claimed {
                    let pool_c = pool.clone();
                    let emb_c = Arc::clone(&embedder);
                    let cfg_c = Arc::clone(&cfg);
                    let slots_c = Arc::clone(&parse_slots);
                    active.spawn(async move {
                        process_single_document(pool_c, emb_c, cfg_c, slots_c, doc).await;
                    });
                }
            }

            if active.is_empty() {
                tokio::time::sleep(Duration::from_millis(poll_ms)).await;
            } else {
                tokio::select! {
                    _ = active.join_next() => {}
                    _ = tokio::time::sleep(Duration::from_millis(poll_ms)) => {}
                }
            }
        }
    } else {
        let batch_id: Uuid = sqlx::query_scalar(
            "INSERT INTO staging.batches (source_type, source_ref) VALUES ('directory', $1) RETURNING batch_id",
        )
        .bind(&dir_path)
        .fetch_one(&pool)
        .await?;

        let enqueued = scan_directory_with_batch(&pool, Path::new(&dir_path), Some(batch_id), None).await?;
        sqlx::query("UPDATE staging.batches SET total_files = $2 WHERE batch_id = $1")
            .bind(batch_id)
            .bind(enqueued as i32)
            .execute(&pool)
            .await?;

        let mut active: JoinSet<()> = JoinSet::new();
        loop {
            while let Some(res) = active.try_join_next() {
                if let Err(e) = res {
                    error!("Document task panicked: {}", e);
                }
            }
            let available = cfg.max_docs_in_flight.saturating_sub(active.len());
            if available > 0 {
                let claimed = claim_pending_documents(&pool, &worker_id, available as i64).await?;
                for doc in claimed {
                    let pool_c = pool.clone();
                    let emb_c = Arc::clone(&embedder);
                    let cfg_c = Arc::clone(&cfg);
                    let slots_c = Arc::clone(&parse_slots);
                    active.spawn(async move {
                        process_single_document(pool_c, emb_c, cfg_c, slots_c, doc).await;
                    });
                }
            }
            if active.is_empty() {
                break;
            }
            let _ = active.join_next().await;
        }
        info!("One-shot ingestion finished for {}", dir_path);
    }

    Ok(())
}

async fn scan_directory_and_enqueue(
    pool: &sqlx::PgPool,
    dir: &Path,
    seen: &mut HashMap<PathBuf, (u64, Option<SystemTime>)>,
) -> Result<usize> {
    scan_directory_with_batch(pool, dir, None, Some(seen)).await
}

fn is_supported_ingest_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "pdf" | "png" | "jpg" | "jpeg" | "webp"
            )
        })
        .unwrap_or(false)
}

/// Enqueues new files. With `seen`, a file already looked at with the same size and modification
/// time is skipped instead of being read and hashed again on every poll.
async fn scan_directory_with_batch(
    pool: &sqlx::PgPool,
    dir: &Path,
    batch_id: Option<Uuid>,
    mut seen: Option<&mut HashMap<PathBuf, (u64, Option<SystemTime>)>>,
) -> Result<usize> {
    if !dir.exists() {
        return Ok(0);
    }
    let files: Vec<PathBuf> = WalkDir::new(dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file() && is_supported_ingest_file(e.path()))
        .map(|e| e.into_path())
        .collect();

    let mut count = 0;
    for path in files {
        let stamp = std::fs::metadata(&path).map(|m| (m.len(), m.modified().ok())).ok();
        if let (Some(seen_map), Some(st)) = (seen.as_deref_mut(), stamp) {
            if seen_map.get(&path) == Some(&st) {
                continue;
            }
        }
        match enqueue_file_if_new(pool, &path, batch_id).await {
            Ok(Some(_)) => count += 1,
            Ok(None) => {}
            Err(_) => continue, // e.g. still being written; look again next poll
        }
        if let (Some(seen_map), Some(st)) = (seen.as_deref_mut(), stamp) {
            seen_map.insert(path, st);
        }
    }
    Ok(count)
}

async fn process_single_document(
    pool: sqlx::PgPool,
    embedder: Arc<Embedder>,
    cfg: Arc<AppConfig>,
    parse_slots: Arc<Semaphore>,
    doc: ClaimedDocument,
) {
    let t_total = Instant::now();
    let started_at = chrono::Utc::now();
    let doc_id = doc.doc_id;
    let file_path = doc.file_path.clone();
    let filename = doc.filename.clone();
    let rendered_dir = cfg.rendered_pages_dir.clone();

    let t_slot = Instant::now();
    let parse_permit = parse_slots.acquire_owned().await.expect("parse semaphore closed");
    let parse_slot_wait_ms = t_slot.elapsed().as_millis();
    let t_parse = Instant::now();
    let parse_join = tokio::task::spawn_blocking(move || {
        let parsed = parse_pdf_document(doc_id, Path::new(&file_path), &rendered_dir)?;
        let (nodes, edges) = build_document_graph(parsed.pages);
        Ok::<ParsedBatchItem, anyhow::Error>(ParsedBatchItem {
            page_count: parsed.page_count,
            nodes,
            edges,
        })
    })
    .await;
    let parse_ms = t_parse.elapsed().as_millis();
    drop(parse_permit); // embedding waits on the API, not the CPU: free the parse slot

    let item = match parse_join {
        Ok(Ok(item)) => item,
        Ok(Err(e)) => {
            let msg = format!("PDF parse error for {}: {}", filename, e);
            error!("{}", msg);
            let _ = mark_document_failed(&pool, doc_id, &msg).await;
            return;
        }
        Err(e) => {
            let msg = format!("Parse task join error for {}: {}", filename, e);
            error!("{}", msg);
            let _ = mark_document_failed(&pool, doc_id, &msg).await;
            return;
        }
    };

    // Collect texts to embed (proxy_text for tables/image_figures, raw_content for prose/footnotes)
    let mut embed_indices = Vec::new();
    let mut embed_texts = Vec::new();
    for (idx, node) in item.nodes.iter().enumerate() {
        let candidate = match node.node_type {
            "table" | "image_figure" => node.proxy_text.trim(),
            "prose_snippet" | "footnote" => node.raw_content.trim(),
            _ => "",
        };
        if !candidate.is_empty() {
            embed_indices.push(idx);
            embed_texts.push(candidate.to_string());
        }
    }
    // Identical texts (repeated headers, footers, boilerplate) are embedded once.
    let mut unique_texts: Vec<String> = Vec::new();
    let mut unique_pos: HashMap<String, usize> = HashMap::new();
    let text_slot: Vec<usize> = embed_texts
        .iter()
        .map(|t| {
            *unique_pos.entry(t.clone()).or_insert_with(|| {
                unique_texts.push(t.clone());
                unique_texts.len() - 1
            })
        })
        .collect();

    let t_emb = Instant::now();
    let mut node_embeddings: Vec<Option<Vec<f32>>> = vec![None; item.nodes.len()];
    if !embed_texts.is_empty() {
        match embedder
            .embed_all_concurrent(
                &unique_texts,
                cfg.embeddings.batch_size,
                cfg.embeddings.concurrency,
            )
            .await
        {
            Ok(unique_vecs) => {
                for (pos, slot) in embed_indices.into_iter().zip(text_slot.iter()) {
                    node_embeddings[pos] = Some(unique_vecs[*slot].clone());
                }
            }
            Err(e) => {
                let msg = format!("Embedding error for {}: {}", filename, e);
                error!("{}", msg);
                let _ = mark_document_failed(&pool, doc_id, &msg).await;
                return;
            }
        }
    }
    let embed_ms = t_emb.elapsed().as_millis();

    let t_db = Instant::now();
    if let Err(e) = save_parsed_document(
        &pool,
        doc_id,
        item.page_count,
        &item.nodes,
        &node_embeddings,
        embedder.model_name(),
        &item.edges,
    )
    .await
    {
        let msg = format!("DB save error for {}: {}", filename, e);
        error!("{}", msg);
        let _ = mark_document_failed(&pool, doc_id, &msg).await;
    } else {
        let db_ms = t_db.elapsed().as_millis();
        let total_ms = t_total.elapsed().as_millis();
        let timings = serde_json::json!({
            "started_at": started_at.to_rfc3339(),
            "finished_at": chrono::Utc::now().to_rfc3339(),
            "pages": item.page_count,
            "nodes": item.nodes.len(),
            "edges": item.edges.len(),
            "embedded": embed_texts.len(),
            "embedded_unique": unique_texts.len(),
            "parse_slot_wait_ms": parse_slot_wait_ms as u64,
            "parse_ms": parse_ms as u64,
            "embed_ms": embed_ms as u64,
            "db_ms": db_ms as u64,
            "total_ms": total_ms as u64,
        });
        if let Err(e) = record_stage_timings(&pool, doc_id, &timings).await {
            warn!("Could not record stage timings for {}: {}", filename, e);
        }
        info!(
            "Parsed {} (doc_id={}, pages={}, nodes={}, edges={}, embedded={}, parse_ms={}, embed_ms={}, db_ms={}, total_ms={})",
            filename,
            doc_id,
            item.page_count,
            item.nodes.len(),
            item.edges.len(),
            embed_texts.len(),
            parse_ms,
            embed_ms,
            db_ms,
            total_ms
        );
    }
}
