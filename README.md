---
title: My Screener Backtest Engine
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# My Screener — 15-Year US & India Backtest Engine

FastAPI + NumPy vectorized backtest engine backed by Cloudflare R2 Parquet files.

## Required Environment Variables / Secrets
- `R2_ACCOUNT_ID`: Your Cloudflare Account ID
- `R2_ACCESS_KEY_ID`: Cloudflare R2 S3 API Access Key ID
- `R2_SECRET_ACCESS_KEY`: Cloudflare R2 S3 API Secret Access Key
- `R2_BUCKET_NAME`: R2 bucket name (default: `my-screener-data`)
