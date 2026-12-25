import math
import json
import resource
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal, Optional, List
from groq import Groq, RateLimitError
from psycopg2.pool import ThreadedConnectionPool
from dotenv import load_dotenv
from embeddings import OnnxEmbedder

# Load environment variables
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    database_url: str = ""
    groq_api_key: str = ""
    # Gates /api/usage; empty disables the endpoint entirely
    admin_key: str = ""
    # Groq doesn't expose a daily token limit in headers, so it's configured here
    daily_token_limit: int = 200_000


settings = Settings()

# Runtime resources initialized in FastAPI lifespan (keeps module import side-effect free)
embedding_model: OnnxEmbedder | None = None
db_pool: ThreadedConnectionPool | None = None
groq_client: Groq | None = None


def _rss_mb() -> float:
    """Current process RSS in MiB (Linux /proc/self/status, fallback to ru_maxrss)."""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024.0


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global embedding_model, db_pool, groq_client, _usage_executor

    if not settings.database_url.strip():
        raise RuntimeError("DATABASE_URL must be set and non-empty.")
    if not settings.groq_api_key.strip():
        raise RuntimeError("GROQ_API_KEY must be set and non-empty.")

    if embedding_model is None:
        # Load ONNX embedding model once at startup (~90MB weights, no PyTorch)
        print(f"Loading local ONNX all-MiniLM-L6-v2 embedding model... (rss={_rss_mb():.1f}MB)")
        embedding_model = OnnxEmbedder()
        embedding_model.encode("warmup")
        print(f"ONNX embedding model ready. (rss={_rss_mb():.1f}MB)")

    if db_pool is None:
        # psycopg2 is synchronous; FastAPI runs sync (`def`) endpoints on a background thread pool.
        db_pool = ThreadedConnectionPool(
            1,
            10,
            dsn=settings.database_url,
            keepalives=1,
            keepalives_idle=30,
            keepalives_interval=10,
            keepalives_count=5,
        )
        print("Database connection pool initialized successfully with keepalives.")

    if groq_client is None:
        groq_client = Groq(api_key=settings.groq_api_key)

    if _usage_executor is None:
        _usage_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="usage-log"
        )

    ensure_usage_table()
    try:
        yield
    finally:
        if _usage_executor is not None:
            _usage_executor.shutdown(wait=True)
            _usage_executor = None
        if db_pool is not None:
            db_pool.closeall()
            db_pool = None


app = FastAPI(title="Fragrance Recommender API", lifespan=lifespan)

# Configure CORS for Vercel frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For MVP. Adjust to Vercel domain in production.
    allow_credentials=False,  # Wildcard origins do not permit credentials
    allow_methods=["*"],
    allow_headers=["*"],
)


def _return_conn(conn, *, failed: bool = False) -> None:
    """Return a connection to the pool, rolling back on error and discarding broken ones."""
    if conn is None:
        return
    closed = getattr(conn, "closed", 0)
    broken = isinstance(closed, int) and closed != 0
    if failed and not broken:
        try:
            conn.rollback()
        except Exception:
            broken = True
    if broken:
        db_pool.putconn(conn, close=True)
    else:
        db_pool.putconn(conn)

USAGE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS usage_log (
    id BIGSERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    stage TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    latency_ms INTEGER,
    limit_requests INTEGER,
    remaining_requests INTEGER,
    limit_tokens INTEGER,
    remaining_tokens INTEGER
);
CREATE INDEX IF NOT EXISTS usage_log_ts_idx ON usage_log (ts);
"""


def ensure_usage_table() -> None:
    """Idempotently create usage_log so deploys need no manual migration."""
    conn = None
    failed = False
    try:
        conn = db_pool.getconn()
        with conn.cursor() as cur:
            cur.execute(USAGE_TABLE_SQL)
        conn.commit()
    except Exception as e:
        failed = True
        print(f"[usage] could not ensure usage_log table: {e}")
    finally:
        _return_conn(conn, failed=failed)


# Pydantic schemas
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class RecommendRequest(BaseModel):
    description: str = Field(..., min_length=1, max_length=1000)
    gender: Optional[Literal["women", "men", "unisex"]] = None
    history: Optional[List[ChatMessage]] = Field(default_factory=list, max_length=50)


class FragranceMatch(BaseModel):
    name: str
    brand: str
    gender: Optional[str]
    rating: Optional[float]
    rating_count: Optional[int]
    year: Optional[int]
    top_notes: Optional[str]
    middle_notes: Optional[str]
    base_notes: Optional[str]
    main_accords: Optional[str]
    url: Optional[str]
    match_score: Optional[float]
    popularity_score: Optional[float]


POPULARITY_ANCHOR = math.log1p(50_000)


def _build_conditions(
    gender: str | None,
    brand_filter: str | None,
    exclude_name: str | None,
) -> tuple[list, list]:
    """Return (conditions, params) for the pgvector WHERE clause."""
    conditions: list = []
    params: list = []
    if gender:
        conditions.append("LOWER(gender) = LOWER(%s)")
        params.append(gender)
    if brand_filter and brand_filter.strip():
        normalized_brand = brand_filter.replace("-", " ").strip()
        conditions.append("LOWER(REPLACE(brand, '-', ' ')) LIKE LOWER(%s)")
        params.append(f"%{normalized_brand}%")
    if exclude_name and exclude_name.strip():
        normalized_name = exclude_name.replace("-", " ").strip()
        conditions.append("LOWER(REPLACE(name, '-', ' ')) NOT LIKE LOWER(%s)")
        params.append(f"%{normalized_name}%")
    return conditions, params


def _score_and_rank(rows: list) -> list:
    """Re-rank DB rows: 50% similarity + 35% log-popularity + 15% rating."""
    scored = []
    for row in rows:
        similarity = max(0.0, 1 - row[11])
        popularity = min(math.log1p(row[4] or 0) / POPULARITY_ANCHOR, 1.0)
        quality = (float(row[3]) / 5.0) if row[3] is not None else 0
        score = 0.50 * similarity + 0.35 * popularity + 0.15 * quality
        scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def get_query_embedding(query_text: str) -> List[float]:
    t0 = time.monotonic()
    try:
        vector = embedding_model.encode(query_text).tolist()
        elapsed = round((time.monotonic() - t0) * 1000)
        print(f"[embed] {elapsed}ms")
        return vector
    except Exception as e:
        elapsed = round((time.monotonic() - t0) * 1000)
        print(f"[embed] {elapsed}ms | FAILED ({e})")
        raise HTTPException(
            status_code=500, detail="Failed to generate query embedding."
        )


@app.get("/api/health")
def health_check():
    # Verify DB pool is healthy
    db_status = "unconfigured"
    if db_pool:
        conn = None
        failed = False
        try:
            conn = db_pool.getconn()
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                cur.fetchone()
            db_status = "healthy"
        except Exception as e:
            failed = True
            print(f"[health] db check failed: {e}")
            db_status = "error"
        finally:
            _return_conn(conn, failed=failed)

    return {
        "status": "healthy" if db_status == "healthy" else "degraded",
        "database": db_status,
        "groq": "configured" if groq_client else "unconfigured",
        "local_embeddings": "loaded" if embedding_model else "unloaded",
    }


REWRITE_MODEL = "openai/gpt-oss-20b"
RECOMMEND_MODEL = "openai/gpt-oss-120b"

# Single worker keeps usage inserts off the request path without piling up connections
_usage_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="usage-log")


def _int_header(headers, name: str) -> int | None:
    try:
        return int(headers.get(name))
    except (TypeError, ValueError):
        return None


def _insert_usage(row: tuple) -> None:
    conn = None
    failed = False
    try:
        conn = db_pool.getconn()
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO usage_log
                    (stage, model, prompt_tokens, completion_tokens, latency_ms,
                     limit_requests, remaining_requests, limit_tokens, remaining_tokens)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                row,
            )
        conn.commit()
    except Exception as e:
        failed = True
        print(f"[usage] insert failed: {e}")
    finally:
        _return_conn(conn, failed=failed)


def record_usage(stage: str, model: str, usage, latency_ms: int, headers) -> None:
    """Fire-and-forget: log token usage plus Groq's rate-limit headers. Never raises."""
    try:
        row = (
            stage,
            model,
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            latency_ms,
            _int_header(headers, "x-ratelimit-limit-requests"),
            _int_header(headers, "x-ratelimit-remaining-requests"),
            _int_header(headers, "x-ratelimit-limit-tokens"),
            _int_header(headers, "x-ratelimit-remaining-tokens"),
        )
        _usage_executor.submit(_insert_usage, row)
    except Exception as e:
        print(f"[usage] record failed: {e}")


def _usage_summary(cur) -> dict:
    """Aggregate usage_log for the dashboard: rolling 24h per model, latest limits, last 7 days."""
    cur.execute(
        """
        SELECT model, COUNT(*), COALESCE(SUM(prompt_tokens), 0),
               COALESCE(SUM(completion_tokens), 0), COALESCE(AVG(latency_ms), 0)
        FROM usage_log WHERE ts > now() - interval '24 hours' GROUP BY model
        """
    )
    models = {
        r[0]: {
            "model": r[0],
            "requests_24h": r[1],
            "prompt_tokens_24h": int(r[2]),
            "completion_tokens_24h": int(r[3]),
            "tokens_24h": int(r[2]) + int(r[3]),
            "avg_latency_ms": round(float(r[4])),
            "limit_requests": None,
            "remaining_requests": None,
            "limit_tokens": None,
            "remaining_tokens": None,
            "limits_as_of": None,
        }
        for r in cur.fetchall()
    }

    cur.execute(
        """
        SELECT DISTINCT ON (model) model, ts, limit_requests, remaining_requests,
               limit_tokens, remaining_tokens
        FROM usage_log
        WHERE limit_requests IS NOT NULL AND ts > now() - interval '24 hours'
        ORDER BY model, ts DESC
        """
    )
    for r in cur.fetchall():
        entry = models.setdefault(
            r[0],
            {
                "model": r[0],
                "requests_24h": 0,
                "prompt_tokens_24h": 0,
                "completion_tokens_24h": 0,
                "tokens_24h": 0,
                "avg_latency_ms": 0,
            },
        )
        entry.update(
            limits_as_of=r[1].isoformat(),
            limit_requests=r[2],
            remaining_requests=r[3],
            limit_tokens=r[4],
            remaining_tokens=r[5],
        )

    cur.execute(
        """
        SELECT ts::date, COUNT(*),
               COALESCE(SUM(COALESCE(prompt_tokens, 0) + COALESCE(completion_tokens, 0)), 0)
        FROM usage_log WHERE ts > now() - interval '7 days' GROUP BY 1 ORDER BY 1
        """
    )
    days = [
        {"day": r[0].isoformat(), "requests": r[1], "tokens": int(r[2])}
        for r in cur.fetchall()
    ]
    return {
        "daily_token_limit": settings.daily_token_limit,
        "models": sorted(models.values(), key=lambda m: m["model"]),
        "days": days,
    }


@app.get("/api/usage")
def usage_dashboard(x_admin_key: str | None = Header(default=None)):
    # 404 when unconfigured so the endpoint's existence isn't advertised
    if not settings.admin_key:
        raise HTTPException(status_code=404, detail="Not found")
    if not x_admin_key or not secrets.compare_digest(
        x_admin_key.encode(), settings.admin_key.encode()
    ):
        raise HTTPException(status_code=401, detail="Invalid admin key")

    conn = None
    failed = False
    try:
        conn = db_pool.getconn()
        with conn.cursor() as cur:
            return _usage_summary(cur)
    except Exception as e:
        failed = True
        print(f"[usage] summary failed: {e}")
        raise HTTPException(status_code=500, detail="Could not load usage data")
    finally:
        _return_conn(conn, failed=failed)


def rewrite_query(description: str, history: list, gender: str | None = None) -> dict:
    """
    Use a fast LLM to rewrite the user's conversational query into a structured
    scent profile that matches the embedding space, and extract any brand intent.

    Returns a dict with:
      - embedding_text: structured profile for vector search
      - brand_filter:   brand to restrict results to, or null
      - exclude_name:   specific fragrance name to exclude (when user asks for similar to X)
    """
    gender_hint = f" The user has selected a gender filter: {gender}." if gender else ""
    system = (
        f"You are a fragrance expert.{gender_hint} Interpret the user's query and return a JSON object with exactly these fields:\n"
        '- "embedding_text": structured scent description in this format: '
        '"Gender: <men|women|unisex>. Notes: <comma-separated notes>. Accords: <comma-separated accords>". '
        "If the user references a specific fragrance by name, describe its known scent profile in notes/accords. "
        "Use conversation history to resolve follow-ups like 'something newer' or 'by that brand'.\n"
        "- \"brand_filter\": brand name as written (e.g. 'Creed', 'Carolina Herrera') ONLY if the user "
        "explicitly wants results FROM a specific brand (e.g. 'recommend me a Creed', 'show me Dior fragrances'). "
        "IMPORTANT: set to null when the brand only identifies a source fragrance in a 'similar to' query "
        "(e.g. 'something like Aventus by Creed' → brand_filter=null, exclude_name='Aventus'). "
        "Also null if the brand appears only in previous assistant responses or if the user wants to avoid a brand.\n"
        "- \"exclude_name\": fragrance name as written (e.g. 'Good Girl', 'Aventus') if the user "
        "wants something SIMILAR TO a named fragrance, so we exclude that fragrance from results. null otherwise.\n"
        "Return ONLY valid JSON. No explanation, no markdown."
    )

    history_messages = [
        {"role": m["role"], "content": m["content"]} for m in history[-6:]
    ]

    t0 = time.monotonic()
    try:
        raw = groq_client.chat.completions.with_raw_response.create(
            model=REWRITE_MODEL,
            messages=[
                {"role": "system", "content": system},
                *history_messages,
                {"role": "user", "content": description},
            ],
            # Reasoning tokens count against max_tokens; without headroom the JSON gets cut off
            max_tokens=600,
            reasoning_effort="low",
            temperature=0.1,
            response_format={"type": "json_object"},
            timeout=30,
        )
        response = raw.parse()
        usage = response.usage
        elapsed = round((time.monotonic() - t0) * 1000)
        record_usage("rewrite", REWRITE_MODEL, usage, elapsed, raw.headers)
        result = json.loads(response.choices[0].message.content)
        print(
            f"[rewrite] {elapsed}ms | "
            f"prompt={usage.prompt_tokens} completion={usage.completion_tokens} total={usage.total_tokens} | "
            f"result={result}"
        )
        return {
            "embedding_text": result.get("embedding_text") or description,
            "brand_filter": result.get("brand_filter"),
            "exclude_name": result.get("exclude_name"),
        }
    except Exception as e:
        elapsed = round((time.monotonic() - t0) * 1000)
        print(f"[rewrite] {elapsed}ms | FAILED ({e}), falling back to raw query")
        return {
            "embedding_text": description,
            "brand_filter": None,
            "exclude_name": None,
        }


@app.post("/api/recommend")
def recommend(request: RecommendRequest):
    if not db_pool:
        raise HTTPException(
            status_code=500, detail="Database connection pool is uninitialized."
        )
    if not groq_client:
        raise HTTPException(status_code=500, detail="Groq API client is unconfigured.")

    def generate():
        # --- Stage 1: rewrite + embedding (no DB connection held), then vector search ---
        t_request = time.monotonic()
        matches = []

        history_dicts = [
            {"role": m.role, "content": m.content} for m in (request.history or [])
        ]
        rewrite = rewrite_query(
            request.description, history_dicts, gender=request.gender
        )

        embedding_query = rewrite.get("embedding_text") or request.description
        exclude_name = rewrite.get("exclude_name")
        brand_filter = rewrite.get("brand_filter") if not exclude_name else None
        brand_hint = rewrite.get("brand_filter")

        try:
            query_vector = get_query_embedding(embedding_query)
        except Exception as e:
            detail = e.detail if isinstance(e, HTTPException) else str(e)
            yield json.dumps({"type": "error", "detail": detail}) + "\n"
            return

        conn = None
        failed = False
        db_error = None
        try:
            conn = db_pool.getconn()
            conditions, filter_params = _build_conditions(
                request.gender, brand_filter, exclude_name
            )
            where_clause = ("WHERE " + " AND ".join(conditions)) if conditions else ""
            query_sql = f"""
                SELECT name, brand, gender, rating, rating_count, year, top_notes, middle_notes, base_notes, main_accords, url,
                       embedding <=> %s::vector AS distance
                FROM fragrances
                {where_clause}
                ORDER BY distance LIMIT 30;
            """
            t_db = time.monotonic()
            with conn.cursor() as cur:
                cur.execute(query_sql, [query_vector] + filter_params)
                rows = cur.fetchall()
            print(f"[db] {round((time.monotonic() - t_db) * 1000)}ms | {len(rows)} rows")

            scored = _score_and_rank(rows)
            for _blended, row in scored[:30]:
                match_pct = max(0, round((1 - row[11]) * 100))
                popularity_pct = min(
                    round(math.log1p(row[4] or 0) / POPULARITY_ANCHOR * 100), 100
                )
                matches.append(
                    FragranceMatch(
                        name=row[0],
                        brand=row[1],
                        gender=row[2],
                        rating=float(row[3]) if row[3] is not None else None,
                        rating_count=row[4],
                        year=row[5],
                        top_notes=row[6],
                        middle_notes=row[7],
                        base_notes=row[8],
                        main_accords=row[9],
                        url=row[10],
                        match_score=match_pct,
                        popularity_score=popularity_pct,
                    )
                )
        except Exception as e:
            failed = True
            print(f"Database query error: {e}")
            db_error = True
        finally:
            _return_conn(conn, failed=failed)

        if db_error:
            yield json.dumps({"type": "error", "detail": "Database query failed."}) + "\n"
            return

        # Send matches immediately so the sidebar populates without waiting for LLM
        yield json.dumps({"type": "matches", "data": [m.model_dump() for m in matches]}) + "\n"

        if not matches:
            yield json.dumps({"type": "token", "text": "I couldn't find any fragrances matching your criteria. Try describing your preference in different terms!"}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
            return

        # --- Stage 2: stream LLM recommendation tokens ---
        candidates_text = ""
        for idx, match in enumerate(matches[:7]):
            notes_desc = []
            if match.top_notes:
                notes_desc.append(f"Top: {match.top_notes}")
            if match.middle_notes:
                notes_desc.append(f"Middle: {match.middle_notes}")
            if match.base_notes:
                notes_desc.append(f"Base: {match.base_notes}")
            notes_str = "; ".join(notes_desc) if notes_desc else "No notes listed"

            candidates_text += f"{idx + 1}. **{match.name}** by {match.brand}\n"
            candidates_text += f"   - Profile: {match.gender or 'Unisex'}, Rating: {match.rating or 'N/A'}/5\n"
            candidates_text += f"   - Notes: {notes_str}\n"
            candidates_text += f"   - Accords: {match.main_accords or 'None'}\n\n"

        system_prompt = (
            "You are an elegant, highly knowledgeable, and poetic fragrance sommelier.\n"
            "Your task is to recommend the best fragrances from the provided candidate list.\n\n"
            "RULES:\n"
            "1. Recommend 2-3 fragrances. If the candidate list does not contain enough good matches, "
            "recommend fewer — never pad with poor fits.\n"
            "2. CRITICAL: You may ONLY recommend fragrances that appear verbatim in the candidate list. "
            "Do not invent, recall from memory, or suggest any fragrance not in the list.\n"
            "3. For each recommendation, describe why it fits using poetic, sensory language referencing "
            "specific notes or accords. Keep it to 2-3 sentences per fragrance.\n"
            "4. Be warm and welcoming. Do NOT open with salutations like 'Dear friend' or 'My dear'.\n"
            "5. Use conversation history to understand follow-up requests in context.\n"
            "6. Format your response using markdown: bold (**name**) each fragrance name, "
            "and use a blank line between each recommendation."
        )

        brand_context = (
            (
                f"\nNote: the user's query references the brand '{brand_hint}'. "
                "Use your judgement — prefer candidates from that brand if the user wants them; "
                "handle 'not X' or 'similar to X' accordingly."
            )
            if brand_hint
            else ""
        )

        user_prompt = (
            f'The user wants: "{request.description}"{brand_context}\n\n'
            f"Candidate Fragrances (you may ONLY recommend from this list):\n{candidates_text}\n"
            f"Recommend the best matches and explain why."
        )

        history_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in (request.history or [])[-6:]
        ]

        try:
            t_llm = time.monotonic()
            t_first_token = None
            streamed_any = False
            raw = groq_client.chat.completions.with_raw_response.create(
                model=RECOMMEND_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    *history_messages,
                    {"role": "user", "content": user_prompt},
                ],
                # Reasoning tokens count against max_tokens, so leave room beyond the ~450 of prose
                max_tokens=1500,
                reasoning_effort="low",
                temperature=0.4,
                timeout=30,
                stream=True,
            )
            usage = None
            for chunk in raw.parse():
                # Groq puts stream usage on the final chunk, either top-level or under x_groq.usage
                chunk_usage = getattr(chunk, "usage", None) or getattr(
                    getattr(chunk, "x_groq", None), "usage", None
                )
                if chunk_usage:
                    usage = chunk_usage
                if not chunk.choices:
                    continue
                # gpt-oss writes fragrance slugs with U+2011 non-breaking hyphens
                text = (chunk.choices[0].delta.content or "").replace("\u2011", "-")
                if text:
                    streamed_any = True
                    if t_first_token is None:
                        t_first_token = time.monotonic()
                    yield json.dumps({"type": "token", "text": text}) + "\n"
            elapsed_llm = round((time.monotonic() - t_llm) * 1000)
            ttft = round((t_first_token - t_llm) * 1000) if t_first_token else "n/a"
            token_log = (
                f" | prompt={usage.prompt_tokens} completion={usage.completion_tokens} total={usage.total_tokens}"
                if usage
                else ""
            )
            print(f"[recommend] first_token={ttft}ms | total={elapsed_llm}ms{token_log}")
            record_usage("recommend", RECOMMEND_MODEL, usage, elapsed_llm, raw.headers)
            if not streamed_any:
                # Reasoning can exhaust max_tokens before any prose is written
                print("[recommend] empty completion, using fallback text")
                fallback = (
                    "I couldn't put my thoughts into words this time. Here are the top matches I found: "
                    + ", ".join(f"**{m.name}** by {m.brand}" for m in matches[:3])
                    + "."
                )
                yield json.dumps({"type": "token", "text": fallback}) + "\n"
        except RateLimitError as e:
            print(f"Groq rate limit hit: {e}")
            import re
            retry_match = re.search(r"try again in (\d+m[\d.]+s|\d+[\d.]*s)", str(e))
            retry_hint = (
                f" Please try again in {retry_match.group(1)}."
                if retry_match
                else " Please try again in a few minutes."
            )
            prefix = "\n\n" if streamed_any else ""
            fallback = (
                f"{prefix}I've hit my usage limit for the moment and can't write descriptions right now.{retry_hint} In the meantime, here are the top matches I found: "
                + ", ".join(f"**{m.name}** by {m.brand}" for m in matches[:3])
                + "."
            )
            yield json.dumps({"type": "token", "text": fallback}) + "\n"
        except Exception as e:
            print(f"Groq API error: {e}")
            prefix = "\n\n" if streamed_any else ""
            fallback = (
                f"{prefix}My sommelier reasoning is unavailable right now. Here are the top matches I found: "
                + ", ".join(f"**{m.name}** by {m.brand}" for m in matches[:3])
                + "."
            )
            yield json.dumps({"type": "token", "text": fallback}) + "\n"

        print(
            f"[request] total={round((time.monotonic() - t_request) * 1000)}ms | rss={_rss_mb():.1f}MB"
        )
        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
