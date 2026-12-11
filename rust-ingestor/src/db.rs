use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use sqlx::{PgPool, Row};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use uuid::Uuid;

use crate::embeddings::vector_to_pg_literal;
use crate::graph::{DocumentEdge, DocumentNode};

#[derive(Debug, Clone)]
pub struct ClaimedDocument {
    pub doc_id: Uuid,
    pub filename: String,
    pub file_path: String,
}

pub fn compute_file_sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)
        .with_context(|| format!("Failed to open {} for hashing", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub async fn enqueue_file_if_new(
    pool: &PgPool,
    file_path: &Path,
    batch_id: Option<Uuid>,
) -> Result<Option<Uuid>> {
    let file_hash = compute_file_sha256(file_path)?;
    let filename = file_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("document.pdf")
        .to_string();
    let path_str = file_path.to_string_lossy().to_string();

    let maybe_id: Option<Uuid> = sqlx::query_scalar(
        r#"
        INSERT INTO staging.documents (batch_id, file_hash, filename, file_path, status)
        VALUES ($1, $2, $3, $4, 'pending')
        ON CONFLICT (file_hash) DO NOTHING
        RETURNING doc_id
        "#,
    )
    .bind(batch_id)
    .bind(&file_hash)
    .bind(&filename)
    .bind(&path_str)
    .fetch_optional(pool)
    .await?;

    Ok(maybe_id)
}

pub async fn recover_stale_locks(pool: &PgPool) -> Result<u64> {
    let res = sqlx::query(
        r#"
        UPDATE staging.documents
        SET status = 'pending', worker_id = NULL, locked_at = NULL, updated_at = now()
        WHERE status = 'ingesting'
          AND locked_at < now() - interval '15 minutes'
        "#,
    )
    .execute(pool)
    .await?;
    Ok(res.rows_affected())
}

pub async fn claim_pending_documents(
    pool: &PgPool,
    worker_id: &str,
    limit: i64,
) -> Result<Vec<ClaimedDocument>> {
    let rows = sqlx::query(
        r#"
        UPDATE staging.documents
        SET status = 'ingesting',
            worker_id = $1,
            locked_at = now(),
            attempt_count = attempt_count + 1,
            updated_at = now()
        WHERE doc_id IN (
            SELECT doc_id
            FROM staging.documents
            WHERE status = 'pending'
            ORDER BY created_at ASC
            FOR UPDATE SKIP LOCKED
            LIMIT $2
        )
        RETURNING doc_id, filename, file_path
        "#,
    )
    .bind(worker_id)
    .bind(limit)
    .fetch_all(pool)
    .await?;

    Ok(rows
        .into_iter()
        .map(|r| ClaimedDocument {
            doc_id: r.get("doc_id"),
            filename: r.get("filename"),
            file_path: r.get("file_path"),
        })
        .collect())
}

pub async fn save_parsed_document(
    pool: &PgPool,
    doc_id: Uuid,
    page_count: usize,
    nodes: &[DocumentNode],
    embeddings: &[Option<Vec<f32>>],
    embedding_model: &str,
    edges: &[DocumentEdge],
) -> Result<()> {
    let mut tx = pool.begin().await?;

    // Clear prior nodes/edges if retrying a crashed document
    sqlx::query("DELETE FROM staging.edges WHERE doc_id = $1")
        .bind(doc_id)
        .execute(&mut *tx)
        .await?;
    sqlx::query("DELETE FROM staging.nodes WHERE doc_id = $1")
        .bind(doc_id)
        .execute(&mut *tx)
        .await?;

    // reading_order: the position in which the parser emitted the node, so readers can order
    // a document's nodes by page and reading order instead of by random UUID or insert time
    for chunk in nodes
        .iter()
        .zip(embeddings.iter())
        .enumerate()
        .collect::<Vec<_>>()
        .chunks(500)
    {
        let mut node_ids: Vec<Uuid> = Vec::with_capacity(chunk.len());
        let mut doc_ids: Vec<Uuid> = Vec::with_capacity(chunk.len());
        let mut page_nums: Vec<i32> = Vec::with_capacity(chunk.len());
        let mut node_types: Vec<String> = Vec::with_capacity(chunk.len());
        let mut parent_ids: Vec<Option<Uuid>> = Vec::with_capacity(chunk.len());
        let mut section_paths: Vec<Option<String>> = Vec::with_capacity(chunk.len());
        let mut raw_contents: Vec<String> = Vec::with_capacity(chunk.len());
        let mut proxy_texts: Vec<String> = Vec::with_capacity(chunk.len());
        let mut numbers_arr: Vec<serde_json::Value> = Vec::with_capacity(chunk.len());
        let mut emb_literals: Vec<Option<String>> = Vec::with_capacity(chunk.len());
        let mut emb_models: Vec<String> = Vec::with_capacity(chunk.len());
        let mut image_paths: Vec<Option<String>> = Vec::with_capacity(chunk.len());
        let mut orders: Vec<i32> = Vec::with_capacity(chunk.len());

        for (order, (node, emb_opt)) in chunk {
            orders.push(*order as i32);
            node_ids.push(node.node_id);
            doc_ids.push(doc_id);
            page_nums.push(node.page_num as i32);
            node_types.push(node.node_type.to_string());
            parent_ids.push(node.parent_node_id);
            section_paths.push(node.section_path.clone());
            raw_contents.push(node.raw_content.clone());
            proxy_texts.push(node.proxy_text.clone());
            numbers_arr.push(serde_json::to_value(&node.extracted_numbers)?);
            emb_literals.push(emb_opt.as_ref().map(|v| vector_to_pg_literal(v)));
            emb_models.push(embedding_model.to_string());
            image_paths.push(node.image_path.clone());
        }

        sqlx::query(
            r#"
            INSERT INTO staging.nodes (
                node_id, doc_id, page_num, node_type, parent_node_id, section_path,
                raw_content, proxy_text, extracted_numbers, embedding, embedding_model, image_path,
                reading_order
            )
            SELECT
                u.node_id, u.doc_id, u.page_num, u.node_type, u.parent_node_id, u.section_path,
                u.raw_content, u.proxy_text, u.extracted_numbers, u.emb_txt::vector, u.embedding_model, u.image_path,
                u.reading_order
            FROM UNNEST(
                $1::uuid[], $2::uuid[], $3::int4[], $4::text[], $5::uuid[], $6::text[],
                $7::text[], $8::text[], $9::jsonb[], $10::text[], $11::text[], $12::text[], $13::int4[]
            ) AS u(
                node_id, doc_id, page_num, node_type, parent_node_id, section_path,
                raw_content, proxy_text, extracted_numbers, emb_txt, embedding_model, image_path, reading_order
            )
            "#,
        )
        .bind(&node_ids)
        .bind(&doc_ids)
        .bind(&page_nums)
        .bind(&node_types)
        .bind(&parent_ids)
        .bind(&section_paths)
        .bind(&raw_contents)
        .bind(&proxy_texts)
        .bind(&numbers_arr)
        .bind(&emb_literals)
        .bind(&emb_models)
        .bind(&image_paths)
        .bind(&orders)
        .execute(&mut *tx)
        .await?;
    }

    for edge_chunk in edges.chunks(500) {
        let mut doc_ids: Vec<Uuid> = Vec::with_capacity(edge_chunk.len());
        let mut src_ids: Vec<Uuid> = Vec::with_capacity(edge_chunk.len());
        let mut dst_ids: Vec<Uuid> = Vec::with_capacity(edge_chunk.len());
        let mut etypes: Vec<String> = Vec::with_capacity(edge_chunk.len());
        let mut metas: Vec<serde_json::Value> = Vec::with_capacity(edge_chunk.len());

        for edge in edge_chunk {
            doc_ids.push(doc_id);
            src_ids.push(edge.source_node_id);
            dst_ids.push(edge.target_node_id);
            etypes.push(edge.edge_type.to_string());
            metas.push(edge.metadata.clone());
        }

        sqlx::query(
            r#"
            INSERT INTO staging.edges (doc_id, source_node_id, target_node_id, edge_type, metadata)
            SELECT u.doc_id, u.source_node_id, u.target_node_id, u.edge_type, u.metadata
            FROM UNNEST($1::uuid[], $2::uuid[], $3::uuid[], $4::text[], $5::jsonb[])
                AS u(doc_id, source_node_id, target_node_id, edge_type, metadata)
            "#,
        )
        .bind(&doc_ids)
        .bind(&src_ids)
        .bind(&dst_ids)
        .bind(&etypes)
        .bind(&metas)
        .execute(&mut *tx)
        .await?;
    }

    sqlx::query(
        r#"
        UPDATE staging.documents
        SET status = 'parsed',
            page_count = $2,
            worker_id = NULL,
            locked_at = NULL,
            error_log = NULL,
            updated_at = now()
        WHERE doc_id = $1
        "#,
    )
    .bind(doc_id)
    .bind(page_count as i32)
    .execute(&mut *tx)
    .await?;

    tx.commit().await?;
    Ok(())
}

pub async fn record_stage_timings(
    pool: &PgPool,
    doc_id: Uuid,
    timings: &serde_json::Value,
) -> Result<()> {
    sqlx::query(
        r#"
        UPDATE staging.documents
        SET stage_timings = COALESCE(stage_timings, '{}'::jsonb) || jsonb_build_object('rust', $2::jsonb)
        WHERE doc_id = $1
        "#,
    )
    .bind(doc_id)
    .bind(timings)
    .execute(pool)
    .await?;
    Ok(())
}

pub async fn mark_document_failed(pool: &PgPool, doc_id: Uuid, err: &str) -> Result<()> {
    sqlx::query(
        r#"
        UPDATE staging.documents
        SET status = 'failed',
            worker_id = NULL,
            locked_at = NULL,
            error_log = $2,
            updated_at = now()
        WHERE doc_id = $1
        "#,
    )
    .bind(doc_id)
    .bind(err)
    .execute(pool)
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn sha256_hash_is_deterministic_and_sensitive_to_content() {
        let dir = std::env::temp_dir();
        let p1 = dir.join("vouch_hash_test_1.bin");
        let p2 = dir.join("vouch_hash_test_2.bin");

        {
            let mut f1 = File::create(&p1).unwrap();
            f1.write_all(b"PDF-CONTENT-A").unwrap();
            let mut f2 = File::create(&p2).unwrap();
            f2.write_all(b"PDF-CONTENT-B").unwrap();
        }

        let h1a = compute_file_sha256(&p1).unwrap();
        let h1b = compute_file_sha256(&p1).unwrap();
        let h2 = compute_file_sha256(&p2).unwrap();

        assert_eq!(h1a, h1b);
        assert_ne!(h1a, h2);
        assert_eq!(h1a.len(), 64);

        let _ = std::fs::remove_file(p1);
        let _ = std::fs::remove_file(p2);
    }
}
