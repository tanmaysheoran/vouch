# syntax=docker/dockerfile:1

FROM rust:1.100.1-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake \
    g++ \
    pkg-config \
    libssl-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cache dependency compilation first
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src && echo "fn main() { println!(\"placeholder\"); }" > src/main.rs
RUN cargo build --release --locked && rm -rf src

# Copy actual source and build release + test binaries
COPY src ./src
RUN touch src/main.rs && cargo build --release --locked

FROM builder AS test
CMD ["cargo", "test", "--locked", "--", "--nocapture"]

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libssl3 \
    libstdc++6 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/target/release/vouch-ingestor /usr/local/bin/vouch-ingestor

# Copy any shared onnxruntime libs built by ort/fastembed if present
RUN mkdir -p /usr/local/lib/vouch /data/inbox /data/uploads /data/rendered_pages /models/fastembed
COPY --from=builder /app/target/release/ /tmp/release_libs/
RUN find /tmp/release_libs -maxdepth 3 -name "*.so*" -exec cp -a {} /usr/local/lib/vouch/ \; || true \
    && rm -rf /tmp/release_libs \
    && ldconfig /usr/local/lib/vouch

ENV LD_LIBRARY_PATH=/usr/local/lib/vouch
RUN /usr/local/bin/vouch-ingestor --help

CMD ["vouch-ingestor", "daemon", "--watch-dir", "/data/inbox", "--workers", "4"]
