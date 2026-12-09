import json
from datetime import datetime, timezone
from typing import Dict, Any

class TradeBookSaveRequest(BaseModel):
    rows: List[Dict[str, Any]] = Field(default_factory=list)

def _tb_r2_client():
    return boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )

@app.get("/api/tradebook/{market}")
def get_tradebook(market: str):
    mkt = "india" if market.lower() in ("india", "in") else "us"
    key = f"tradebook/{mkt}.json"
    try:
        s3 = _tb_r2_client()
        obj = s3.get_object(Bucket=os.environ["R2_BUCKET_NAME"], Key=key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except Exception:
        return {"market": mkt, "rows": [], "updated_at": None}

@app.post("/api/tradebook/{market}")
def save_tradebook(market: str, req: TradeBookSaveRequest):
    mkt = "india" if market.lower() in ("india", "in") else "us"
    now_iso = datetime.now(timezone.utc).isoformat()
    payload = {"market": mkt, "rows": req.rows, "updated_at": now_iso}
    key = f"tradebook/{mkt}.json"
    backup_key = f"tradebook/{mkt}_backup.json"
    bucket = os.environ["R2_BUCKET_NAME"]
    try:
        s3 = _tb_r2_client()
        if len(req.rows) > 0:
            try:
                old_obj = s3.get_object(Bucket=bucket, Key=key)
                s3.put_object(
                    Bucket=bucket,
                    Key=backup_key,
                    Body=old_obj["Body"].read(),
                    ContentType="application/json",
                )
            except Exception:
                pass
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(payload).encode("utf-8"),
            ContentType="application/json",
        )
        return {"status": "saved", "market": mkt, "count": len(req.rows), "updated_at": now_iso}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save tradebook to R2: {exc}")
