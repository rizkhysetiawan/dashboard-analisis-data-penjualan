from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.requests import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = DATA_DIR / "superstore.csv"
ACTIVE_DATASET_FILE = DATA_DIR / ".active_dataset"
TEMPLATES_DIR = BASE_DIR / "templates"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

REQUIRED_COLUMNS = [
    "Order Date",
    "Region",
    "Category",
    "Sub-Category",
    "Sales",
    "Profit",
    "Quantity",
]

DATE_CANDIDATE_COLUMNS = [
    "order date",
    "order_date",
    "orderdate",
    "ship date",
    "ship_date",
    "transaction date",
    "tanggal",
    "date",
]

COLUMN_ALIASES: dict[str, list[str]] = {
    "Order Date": ["order date", "order_date", "orderdate", "ship date", "ship_date", "tanggal", "date"],
    "Region": ["region", "wilayah", "area"],
    "Category": ["category", "kategori"],
    "Sub-Category": ["sub-category", "sub_category", "sub category", "subcategory"],
    "Sales": ["sales", "omzet", "revenue", "total_sales"],
    "Profit": ["profit", "laba", "margin_value"],
    "Quantity": ["quantity", "qty", "jumlah"],
}

COLUMN_GLOSSARY: dict[str, dict[str, str]] = {
    "Order Date": {
        "arti": "Tanggal transaksi atau pesanan dicatat (atau fallback bila file tidak punya kolom tanggal).",
        "contoh_tanya": "kapan periode transaksi?",
    },
    "Region": {
        "arti": "Wilayah geografis penjualan (misalnya Central, East, South, West).",
        "contoh_tanya": "region isinya apa saja?",
    },
    "Category": {
        "arti": "Kelompok besar produk (Furniture, Office Supplies, Technology).",
        "contoh_tanya": "maksud kolom category apa?",
    },
    "Sub-Category": {
        "arti": "Rincian jenis produk di dalam satu kategori.",
        "contoh_tanya": "bedanya category dan sub-category?",
    },
    "Sales": {
        "arti": "Total nilai penjualan kotor/tercatat (bukan laba bersih).",
        "contoh_tanya": "sales itu omzet atau untung?",
    },
    "Profit": {
        "arti": "Laba atau rugi bersih setelah biaya terkait; nilai negatif berarti rugi.",
        "contoh_tanya": "kenapa profit bisa minus?",
    },
    "Quantity": {
        "arti": "Jumlah unit barang yang terjual dalam satu baris transaksi.",
        "contoh_tanya": "quantity satuannya apa?",
    },
}

_CSV_CACHE: dict[str, tuple[tuple[int, int], pd.DataFrame, dict[str, Any]]] = {}


def available_csv_files() -> list[str]:
    return sorted(p.name for p in DATA_DIR.glob("*.csv"))


def _safe_dataset_path(filename: str) -> Path:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Nama file harus berupa .csv yang valid.")

    target = (DATA_DIR / safe_name).resolve()
    if DATA_DIR.resolve() not in target.parents:
        raise HTTPException(status_code=400, detail="Path file tidak diizinkan.")
    return target


def _get_active_csv_path() -> Path:
    if ACTIVE_DATASET_FILE.exists():
        chosen = ACTIVE_DATASET_FILE.read_text(encoding="utf-8").strip()
        if chosen:
            candidate = DATA_DIR / chosen
            if candidate.exists():
                return candidate
    return DATA_PATH


def parse_selected_files(files_param: str | list[str] | None) -> list[str] | None:
    if not files_param:
        return None
    raw_items = files_param.split(",") if isinstance(files_param, str) else list(files_param)
    cleaned: list[str] = []
    for item in raw_items:
        name = item.strip()
        if not name or name == "__ALL__":
            return None
        target = _safe_dataset_path(name)
        if target.exists() and target.name not in cleaned:
            cleaned.append(target.name)
    return cleaned or None


def _read_csv_smart(path: Path) -> pd.DataFrame:
    encodings = ["utf-8-sig", "utf-8", "latin1", "cp1252"]
    last_err: Exception | None = None

    for enc in encodings:
        try:
            frame = pd.read_csv(
                path,
                encoding=enc,
                sep=None,
                engine="python",
                on_bad_lines="skip",
            )
            if frame.shape[1] == 1 and ";" in str(frame.columns[0]):
                frame = pd.read_csv(path, encoding=enc, sep=";", on_bad_lines="skip")
            return frame
        except Exception as exc:
            last_err = exc

    raise HTTPException(status_code=400, detail=f"Gagal membaca CSV ({path.name}): {last_err}")


def _find_date_source_column(frame: pd.DataFrame) -> str | None:
    lower_map = {str(col).strip().lower(): col for col in frame.columns}
    for candidate in DATE_CANDIDATE_COLUMNS:
        if candidate in lower_map:
            return str(lower_map[candidate])
    return None


def _map_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed: dict[str, str] = {}
    lower_to_actual = {str(col).strip().lower(): col for col in frame.columns}

    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in frame.columns:
            continue
        for alias in aliases:
            if alias in lower_to_actual:
                renamed[lower_to_actual[alias]] = canonical
                break

    return frame.rename(columns=renamed)


def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = _map_columns(frame.copy())

    for col in REQUIRED_COLUMNS:
        if col not in frame.columns:
            frame[col] = pd.Series(pd.NA, index=frame.index)

    date_col = _find_date_source_column(frame)
    if len(frame) > 0 and date_col is not None:
        parsed_dates = pd.to_datetime(frame[date_col], errors="coerce", format="mixed")
        valid_mask = parsed_dates.notna()
        if valid_mask.any():
            frame = frame.loc[valid_mask].copy()
            frame["Order Date"] = parsed_dates.loc[valid_mask]
        else:
            frame = frame.copy()
            frame["Order Date"] = pd.Timestamp("2025-01-01")
    elif len(frame) > 0:
        frame = frame.copy()
        frame["Order Date"] = pd.Timestamp("2025-01-01")
    else:
        frame["Order Date"] = pd.to_datetime(frame["Order Date"], errors="coerce")

    frame["Region"] = frame["Region"].fillna("Unknown").astype(str).str.strip()
    frame["Category"] = frame["Category"].fillna("Unknown").astype(str).str.strip()
    frame["Sub-Category"] = frame["Sub-Category"].fillna("Unknown").astype(str).str.strip()

    for col in ("Sales", "Profit", "Quantity"):
        cleaned_num = (
            frame[col]
            .astype(str)
            .str.replace(r"[$€Rp,\s]", "", regex=True)
            .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
        )
        frame[col] = pd.to_numeric(cleaned_num, errors="coerce").fillna(0.0)

    frame["YearMonth"] = frame["Order Date"].dt.to_period("M").astype(str)
    return frame


def _load_and_diagnose_cached(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not path.exists():
        diag = {
            "file": path.name,
            "ok": False,
            "rows": 0,
            "raw_columns": [],
            "issues": ["File tidak ditemukan di folder data/."],
        }
        return _normalize_frame(pd.DataFrame(columns=REQUIRED_COLUMNS)), diag

    stat = path.stat()
    sig = (int(stat.st_mtime_ns), int(stat.st_size))
    cache_key = str(path.resolve())
    cached = _CSV_CACHE.get(cache_key)
    if cached and cached[0] == sig:
        return cached[1], cached[2]

    issues: list[str] = []
    try:
        raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        if raw.shape[1] == 1 and ";" in str(raw.columns[0]):
            raw = pd.read_csv(path, encoding="utf-8-sig", sep=";", low_memory=False)
    except Exception:
        try:
            raw = _read_csv_smart(path)
        except HTTPException as exc:
            diag = {
                "file": path.name,
                "ok": False,
                "rows": 0,
                "raw_columns": [],
                "issues": [f"Encoding/parsing gagal: {exc.detail}"],
            }
            empty_norm = _normalize_frame(pd.DataFrame(columns=REQUIRED_COLUMNS))
            _CSV_CACHE[cache_key] = (sig, empty_norm, diag)
            return empty_norm, diag

    if raw.empty:
        diag = {
            "file": path.name,
            "ok": False,
            "rows": 0,
            "raw_columns": [str(c) for c in raw.columns],
            "issues": ["File CSV kosong (0 baris data)."],
        }
        norm = _normalize_frame(raw)
        _CSV_CACHE[cache_key] = (sig, norm, diag)
        return norm, diag

    if raw.shape[1] == 1:
        issues.append("Hanya 1 kolom terdeteksi (periksa pemisah/delimiter CSV, misal ';' atau tab).")

    mapped = _map_columns(raw.copy())
    date_col = _find_date_source_column(mapped)
    effective_required = [c for c in REQUIRED_COLUMNS if c != "Order Date"]
    missing = [col for col in effective_required if col not in mapped.columns]
    if missing:
        issues.append(f"Kolom wajib tidak ditemukan: {', '.join(missing)}.")

    if date_col is None:
        issues.append(
            "Kolom tanggal (Order Date / Ship Date) tidak ada di file; tren bulanan memakai tanggal fallback 2025-01-01."
        )
    elif len(mapped) > 0:
        parsed_dates = pd.to_datetime(mapped[date_col], errors="coerce", format="mixed")
        valid_dates = int(parsed_dates.notna().sum())
        if valid_dates == 0:
            issues.append(f"Semua nilai pada kolom '{date_col}' tidak valid (fallback 2025-01-01 dipakai).")
        elif valid_dates < len(mapped):
            issues.append(f"{len(mapped) - valid_dates} baris memiliki tanggal tidak valid dan diabaikan.")

    norm = _normalize_frame(raw)
    if float(norm["Sales"].abs().sum()) == 0.0 and float(norm["Profit"].abs().sum()) == 0.0:
        issues.append("Nilai Sales dan Profit terbaca 0 semua (cek format angka atau mata uang).")

    diag = {
        "file": path.name,
        "ok": len(issues) == 0,
        "rows": int(len(norm)),
        "raw_columns": [str(c) for c in raw.columns],
        "issues": issues,
    }
    _CSV_CACHE[cache_key] = (sig, norm, diag)
    return norm, diag


def inspect_csv_diagnostics(path: Path) -> dict[str, Any]:
    _, diag = _load_and_diagnose_cached(path)
    return diag


def load_dataset(csv_path: Path | None = None) -> pd.DataFrame:
    path = csv_path or _get_active_csv_path()
    if path.exists():
        frame, _ = _load_and_diagnose_cached(path)
        return frame
    fallback = pd.DataFrame(
        [
            {"Order Date": "2025-01-10", "Region": "West", "Category": "Technology", "Sub-Category": "Phones", "Sales": 1200.0, "Profit": 240.0, "Quantity": 3},
            {"Order Date": "2025-01-18", "Region": "Central", "Category": "Furniture", "Sub-Category": "Tables", "Sales": 900.0, "Profit": -150.0, "Quantity": 2},
            {"Order Date": "2025-02-05", "Region": "East", "Category": "Office Supplies", "Sub-Category": "Binders", "Sales": 400.0, "Profit": 90.0, "Quantity": 5},
        ]
    )
    return _normalize_frame(fallback)


def load_datasets_with_diagnostics(
    selected_files: list[str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    all_files = available_csv_files()
    targets = selected_files if selected_files is not None else all_files

    frames: list[pd.DataFrame] = []
    diagnostics: list[dict[str, Any]] = []

    for name in targets:
        path = DATA_DIR / name
        try:
            frame, diag = _load_and_diagnose_cached(path)
            diagnostics.append(diag)
            copy_frame = frame.copy()
            copy_frame["source_file"] = name
            frames.append(copy_frame)
        except Exception as exc:
            diagnostics.append({
                "file": name,
                "ok": False,
                "rows": 0,
                "raw_columns": [],
                "issues": [f"Gagal memproses file: {exc}"],
            })

    if not frames:
        fallback = load_dataset(None).copy()
        fallback["source_file"] = DATA_PATH.name
        return fallback, diagnostics or [inspect_csv_diagnostics(DATA_PATH)]

    return pd.concat(frames, ignore_index=True), diagnostics


def load_datasets_frame(selected_files: list[str] | None = None) -> pd.DataFrame:
    frame, _ = load_datasets_with_diagnostics(selected_files)
    return frame


_corpus_cols = list(COLUMN_GLOSSARY.keys())
_corpus_texts = [
    f"{col} {meta['arti']} {meta['contoh_tanya']}"
    for col, meta in COLUMN_GLOSSARY.items()
]
_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
_tfidf_matrix = _vectorizer.fit_transform(_corpus_texts)


def _clean_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s-]", " ", text.lower()).strip()


def _filter_frame(selected_files: list[str] | None, region: str | None) -> pd.DataFrame:
    base_df = load_datasets_frame(selected_files)
    if not region or region == "ALL":
        return base_df
    return base_df[base_df["Region"] == region]


class ColumnQAResponse(BaseModel):
    referenced_columns: list[str] = Field(
        default_factory=list,
        description="Daftar nama kolom valid yang dirujuk (kosongkan jika tidak relevan).",
    )
    short_answer: str = Field(
        description="Jawaban ringkas berbahasa Indonesia yang terikat pada konteks."
    )
    suggested_followups: list[str] = Field(
        default_factory=list,
        description="Maksimal 3 saran pertanyaan lanjutan yang relevan.",
    )


def build_column_context(
    data: pd.DataFrame,
    region: str,
    active_files: list[str],
    mode_files: str,
) -> dict[str, Any]:
    loss_subs = (
        data.groupby("Sub-Category")["Profit"]
        .sum()
        .loc[lambda s: s < 0]
        .sort_values()
        .round(2)
        .to_dict()
        if len(data)
        else {}
    )
    schema_summary = {
        col: {
            "arti": meta["arti"],
            "dtype": str(data[col].dtype) if col in data.columns else "missing",
            "unique_count": int(data[col].nunique(dropna=True)) if col in data.columns else 0,
            "samples": [str(x) for x in data[col].dropna().unique()[:5]] if col in data.columns else [],
        }
        for col, meta in COLUMN_GLOSSARY.items()
    }
    return {
        "mode_files": mode_files,
        "active_files": active_files,
        "active_region": region,
        "rows_count": int(len(data)),
        "total_sales": round(float(data["Sales"].sum()), 2) if len(data) else 0.0,
        "total_profit": round(float(data["Profit"].sum()), 2) if len(data) else 0.0,
        "loss_subcategories": loss_subs,
        "columns": schema_summary,
    }


app = FastAPI(title="Superstore BI + NLP Dashboard")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {})


@app.get("/api/bi-summary")
def bi_summary(
    region: str | None = Query(default=None),
    files: str | None = Query(default=None),
):
    active_region = region or "ALL"
    selected = parse_selected_files(files)
    base_df, diagnostics = load_datasets_with_diagnostics(selected)
    data = base_df if active_region == "ALL" else base_df[base_df["Region"] == active_region]

    total_sales = float(data["Sales"].sum()) if len(data) else 0.0
    total_profit = float(data["Profit"].sum()) if len(data) else 0.0
    margin_pct = (total_profit / total_sales * 100) if total_sales else 0.0

    trend = (
        data.groupby("YearMonth", as_index=False)["Sales"]
        .sum()
        .sort_values("YearMonth")
        if len(data)
        else pd.DataFrame(columns=["YearMonth", "Sales"])
    )
    by_category = (
        data.groupby("Category", as_index=False)[["Sales", "Profit"]]
        .sum()
        .sort_values("Sales", ascending=False)
        if len(data)
        else pd.DataFrame(columns=["Category", "Sales", "Profit"])
    )
    by_source = (
        data.groupby("source_file", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
        if len(data) and "source_file" in data.columns
        else pd.DataFrame(columns=["source_file", "Sales"])
    )

    avail = available_csv_files()
    active_list = selected if selected is not None else avail

    return {
        "kpis": {
            "total_sales": round(total_sales, 2),
            "total_profit": round(total_profit, 2),
            "profit_margin_pct": round(margin_pct, 2),
            "orders_count": int(len(data)),
        },
        "trend": trend.to_dict(orient="records"),
        "by_category": by_category.to_dict(orient="records"),
        "by_source": by_source.to_dict(orient="records"),
        "regions": ["ALL"] + sorted(base_df["Region"].dropna().unique().tolist()) if len(base_df) else ["ALL"],
        "available_files": avail,
        "selected_files": active_list,
        "mode_files": "ALL" if selected is None else "SELECTED",
        "diagnostics": diagnostics,
    }


@app.get("/api/datasets")
def list_datasets():
    files = available_csv_files()
    active_path = _get_active_csv_path()
    active = active_path.name if active_path.exists() else None
    return {"files": files, "active_file": active}


@app.get("/api/datasets/{filename}/inspect")
def inspect_dataset(filename: str):
    target = _safe_dataset_path(filename)
    if not target.exists():
        raise HTTPException(status_code=404, detail="File dataset tidak ditemukan.")

    norm, diag = _load_and_diagnose_cached(target)
    return {
        **diag,
        "preview": norm.head(3).fillna("").astype(str).to_dict(orient="records"),
    }


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...), activate: bool = True):
    if not file.filename:
        raise HTTPException(status_code=400, detail="File belum dipilih.")

    target = _safe_dataset_path(file.filename)
    with target.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    _CSV_CACHE.pop(str(target.resolve()), None)

    if activate:
        ACTIVE_DATASET_FILE.write_text(target.name, encoding="utf-8")

    _, diag = _load_and_diagnose_cached(target)
    return {
        "status": "uploaded",
        "filename": target.name,
        "active_file": _get_active_csv_path().name,
        "diagnostics": diag,
    }


@app.post("/api/datasets/{filename}/activate")
def activate_dataset(filename: str):
    target = _safe_dataset_path(filename)
    if not target.exists():
        raise HTTPException(status_code=404, detail="File dataset tidak ditemukan.")

    ACTIVE_DATASET_FILE.write_text(target.name, encoding="utf-8")
    return {"status": "activated", "active_file": target.name}


@app.delete("/api/datasets/{filename}")
def delete_dataset(filename: str):
    target = _safe_dataset_path(filename)
    if not target.exists():
        raise HTTPException(status_code=404, detail="File dataset tidak ditemukan.")

    remaining = [p for p in DATA_DIR.glob("*.csv") if p.resolve() != target]
    if not remaining:
        raise HTTPException(status_code=400, detail="Minimal harus ada 1 file CSV tersisa.")

    target.unlink()
    _CSV_CACHE.pop(str(target.resolve()), None)

    if _get_active_csv_path().resolve() == target:
        next_file = sorted(remaining, key=lambda p: p.name)[0]
        ACTIVE_DATASET_FILE.write_text(next_file.name, encoding="utf-8")

    return {
        "status": "deleted",
        "deleted": target.name,
        "active_file": _get_active_csv_path().name,
    }


@app.post("/api/ask-column")
def ask_column(payload: dict[str, Any] = Body(...)):
    question = (payload.get("question") or "").strip()[:300]
    region = payload.get("region") or "ALL"
    selected = parse_selected_files(payload.get("files"))
    if not question:
        return {"matched_column": None, "confidence": 0.0, "answer": "Tulis dulu pertanyaan tentang kolomnya."}

    data = _filter_frame(selected, region)
    q_clean = _clean_text(question)

    matched = next((c for c in _corpus_cols if c.lower().replace("-", " ") in q_clean), None)
    score = 1.0

    if not matched:
        q_vec = _vectorizer.transform([q_clean])
        sims = cosine_similarity(q_vec, _tfidf_matrix)[0]
        best_idx = int(sims.argmax())
        score = float(sims[best_idx])
        matched = _corpus_cols[best_idx] if score >= 0.08 else None

    if not matched:
        return {
            "matched_column": None,
            "confidence": round(score, 3),
            "answer": f"Belum ketemu kolom yang pas. Coba sebutkan salah satu: {', '.join(_corpus_cols)}.",
        }

    meta = COLUMN_GLOSSARY[matched]
    series = data[matched].dropna() if len(data) else pd.Series(dtype=object)

    if len(series) == 0:
        stats = "tidak ada baris pada filter aktif."
    elif matched == "Profit":
        neg_count = int((series < 0).sum())
        stats = f"rata-rata {series.mean():.2f}, ada {neg_count} baris rugi (negatif)."
    elif matched == "Sales":
        stats = f"total {series.sum():,.2f}, rata-rata {series.mean():.2f}."
    elif matched == "Quantity":
        stats = f"total {int(series.sum()):,} unit, rata-rata {series.mean():.2f}/baris."
    elif matched == "Order Date":
        stats = f"rentang {series.min().strftime('%Y-%m-%d')} s.d. {series.max().strftime('%Y-%m-%d')}."
    else:
        samples = ", ".join(map(str, series.unique()[:5]))
        stats = f"{series.nunique()} nilai unik (contoh: {samples})."

    extra = ""
    if "margin" in q_clean:
        sales_sum = float(data["Sales"].sum()) if len(data) else 0.0
        profit_sum = float(data["Profit"].sum()) if len(data) else 0.0
        margin = (profit_sum / sales_sum * 100) if sales_sum else 0.0
        extra = f" Catatan: Profit Margin dihitung dari (Profit / Sales) × 100%, saat ini {margin:.2f}%."

    scope_label = "SEMUA FILE" if selected is None else ", ".join(selected)
    return {
        "matched_column": matched,
        "confidence": round(score, 3),
        "answer": f"{meta['arti']} Pada filter ({scope_label} | {region}): {stats}{extra}",
    }


def _build_tfidf_fallback(question: str, region: str, files_param: Any = None) -> dict[str, Any]:
    raw = ask_column({"question": question, "region": region, "files": files_param})
    matched = raw.get("matched_column")
    refs = [matched] if matched in COLUMN_GLOSSARY else []

    if matched == "Profit":
        followups = [
            "Sub-kategori mana saja yang total profit-nya negatif?",
            "Bagaimana cara menghitung profit margin dari Sales dan Profit?",
        ]
    elif matched == "Region":
        followups = [
            "Region mana yang menyumbang total sales tertinggi?",
            "Apakah ada perbedaan profit margin antar region?",
        ]
    elif matched:
        followups = [
            f"Apa contoh nilai dan distribusi statistik pada kolom {matched}?",
            "Bagaimana hubungan kolom ini dengan Profit?",
        ]
    else:
        followups = [
            "Apa arti kolom Sales dan Profit?",
            "Apa perbedaan Category dan Sub-Category?",
        ]

    return {
        "referenced_columns": refs,
        "short_answer": raw.get("answer", "Tidak ada jawaban."),
        "suggested_followups": followups[:3],
    }


@app.post("/api/ask-column-llm")
def ask_column_llm(payload: dict[str, Any] = Body(...)):
    question = (payload.get("question") or "").strip()[:300]
    region = payload.get("region") or "ALL"
    raw_files = payload.get("files")
    selected = parse_selected_files(raw_files)

    if not question:
        return {
            "mode": "validation",
            "referenced_columns": [],
            "short_answer": "Tulis dulu pertanyaan tentang kolomnya.",
            "suggested_followups": [
                "Apa arti kolom Profit?",
                "Region isinya apa saja?",
            ],
        }

    data = _filter_frame(selected, region)
    avail = available_csv_files()
    active_files = selected if selected is not None else avail
    mode_files = "ALL" if selected is None else "SELECTED"
    context = build_column_context(data, region, active_files, mode_files)
    allowed_cols = list(COLUMN_GLOSSARY.keys())

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return {"mode": "fallback_tfidf", **_build_tfidf_fallback(question, region, raw_files)}

    try:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"Daftar kolom valid: {allowed_cols}\n"
            f"Pertanyaan user: {question}\n\n"
            f"Konteks BI terverifikasi (JSON):\n{json.dumps(context, ensure_ascii=False)}"
        )
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=ColumnQAResponse,
                system_instruction=(
                    "Kamu asisten BI. Jawab dalam bahasa Indonesia yang singkat dan akurat. "
                    "Gunakan hanya angka, nama kolom, dan contoh nilai dari konteks. "
                    "Isi referenced_columns hanya dengan nama kolom yang ada di daftar kolom valid. "
                    "Jika data tidak tersedia di konteks, nyatakan secara jujur tanpa mengarang."
                ),
            ),
        )

        parsed = ColumnQAResponse.model_validate_json(response.text or "{}")
        valid_refs = [c for c in parsed.referenced_columns if c in COLUMN_GLOSSARY]

        return {
            "mode": "llm_grounded",
            "model": GEMINI_MODEL,
            "referenced_columns": valid_refs,
            "short_answer": parsed.short_answer,
            "suggested_followups": parsed.suggested_followups[:3],
        }
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[ask_column_llm] Gemini error: {err_msg}", flush=True)
        return {
            "mode": "fallback_tfidf",
            "warning": f"LLM gagal diakses ({type(exc).__name__}), memakai fallback lokal.",
            "error_detail": str(exc)[:200],
            **_build_tfidf_fallback(question, region, raw_files),
        }
