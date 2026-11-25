import io
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

from . import pipeline as P


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def decode_audio_bytes(data: bytes):
    native, native_sr = sf.read(io.BytesIO(data), dtype="int16", always_2d=True)
    if native.shape[1] > 1:
        native = native.mean(axis=1).astype(np.int16)
    else:
        native = native[:, 0]
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        input=data,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg decode failed")
    w16 = np.frombuffer(proc.stdout, dtype=np.float32)
    return native, native_sr, w16


def parquet_files(repo: str) -> list[str]:
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))


def load_ipa_lookup(repo: str | None) -> dict[str, str]:
    if not repo:
        return {}
    lookup = {}
    for name in parquet_files(repo):
        path = hf_hub_download(repo, name, repo_type="dataset")
        table = pq.read_table(path, columns=["id", "phonemes_raw", "phonemes"])
        for row in table.to_pylist():
            ipa = row.get("phonemes_raw") or row.get("phonemes") or ""
            if ipa:
                lookup[row["id"]] = ipa
    return lookup


def ipa_converter(lang: str | None):
    if not lang:
        return lambda text: ""
    import africa_g2p
    cache = {}

    def convert(text: str) -> str:
        if text not in cache:
            try:
                cache[text] = africa_g2p.g2p(text, lang=lang, output="ipa")
            except Exception:
                cache[text] = ""
        return cache[text]

    return convert


def make_short_row(words, times, idx, cid, gram, native, native_sr, original_text, source, split, to_ipa,
                   clip_duration):
    prev_end = times[idx[0] - 1][1] if idx[0] > 0 else 0.0
    next_start = times[idx[-1] + 1][0] if idx[-1] + 1 < len(words) else clip_duration
    a = max(prev_end, times[idx[0]][0] - P.SHORT_PAD, 0.0)
    b = min(next_start, times[idx[-1]][1] + P.SHORT_PAD, clip_duration)
    if not (P.SHORT_MIN_CLIP <= b - a <= P.SHORT_MAX_CLIP):
        return None
    text = P.join_disp([words[i]["disp"] for i in idx])
    if not text:
        return None
    buf = io.BytesIO()
    sf.write(buf, native[int(a * native_sr):int(b * native_sr)], native_sr, format="WAV", subtype="PCM_16")
    scores = [times[i][2] for i in idx]
    return {
        "id": cid,
        "audio": {"bytes": buf.getvalue(), "path": f"{cid}.wav"},
        "text": text,
        "original_text": original_text,
        "duration": round(b - a, 3),
        "sample_rate": native_sr,
        "source": source,
        "split": split,
        "score": float(np.mean(scores)),
        "min_word_score": float(min(scores)),
        "gram": gram,
        "ipa": to_ipa(text),
    }


def normalize_row(row: dict, lookup: dict[str, str], to_ipa) -> dict:
    native, native_sr, _ = decode_audio_bytes(row["audio"]["bytes"])
    text = row.get("text") or ""
    ipa = row.get("ipa") or row.get("phonemes_raw") or lookup.get(row["id"]) or to_ipa(text)
    return {
        "id": row["id"],
        "audio": row["audio"],
        "text": text,
        "original_text": row.get("original_text") or text,
        "duration": float(row.get("duration") or len(native) / native_sr),
        "sample_rate": int(row.get("sample_rate") or native_sr),
        "source": row.get("source") or "speech_text",
        "split": row.get("split") or "train",
        "score": float(row.get("score") or 1.0),
        "min_word_score": float(row.get("min_word_score") or 1.0),
        "gram": row.get("gram") or "normal",
        "ipa": ipa,
    }


def add_hf_shorts(repo: str, out: Path, ipa_repo: str | None = None, ipa_lang: str | None = None,
                  mix: float = P.SHORT_MIX_PER_TYPE, limit: int = 0, device: str = "cuda:0"):
    out.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("id", pa.string()),
        ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        ("text", pa.string()),
        ("original_text", pa.string()),
        ("duration", pa.float64()),
        ("sample_rate", pa.int64()),
        ("source", pa.string()),
        ("split", pa.string()),
        ("score", pa.float64()),
        ("min_word_score", pa.float64()),
        ("gram", pa.string()),
        ("ipa", pa.string()),
    ])
    api = HfApi()
    files = parquet_files(repo)
    if limit:
        files = files[:limit]
    lookup = load_ipa_lookup(ipa_repo)
    to_ipa = ipa_converter(ipa_lang)
    aligner = P.Aligner(device)
    writer = None
    rows = []
    counts = {}
    t0 = time.time()
    for fi, name in enumerate(files):
        path = hf_hub_download(repo, name, repo_type="dataset")
        table = pq.read_table(path)
        for source_row in table.to_pylist():
            base = normalize_row(source_row, lookup, to_ipa)
            rows.append(base)
            counts[base["gram"]] = counts.get(base["gram"], 0) + 1
            native, native_sr, w16 = decode_audio_bytes(source_row["audio"]["bytes"])
            words = P.tokenize(base["text"])
            if not words or all(word["wild"] for word in words):
                continue
            times = aligner.align_unit(aligner.logprobs(w16), words)
            if len(times) != len(words):
                continue
            rng = P.rng_for_key(base["id"])
            for n, label in P.SHORT_GRAM_LABELS.items():
                if rng.random() >= mix:
                    continue
                candidates = P.ngram_indices(words, times, n)
                if not candidates:
                    continue
                idx = rng.choice(candidates)
                row = make_short_row(
                    words, times, idx, f"{base['id']}_{label}", label,
                    native, native_sr, base["original_text"], base["source"], base["split"], to_ipa,
                    len(w16) / 16000,
                )
                if row:
                    rows.append(row)
                    counts[label] = counts.get(label, 0) + 1
            if len(rows) >= 500:
                writer = writer or pq.ParquetWriter(out, schema)
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                rows = []
        if (fi + 1) % 10 == 0 or fi + 1 == len(files):
            log(f"  {repo} [{fi+1}/{len(files)}] {(time.time()-t0)/60:.1f} min")
    if rows:
        writer = writer or pq.ParquetWriter(out, schema)
        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    if writer:
        writer.close()
    log(f"shorts {repo}: {counts} -> {out}")


def push_parquet(parquet: Path, repo: str, rows_per_shard: int = 300, min_score: float = 0.0,
                 delete_from: int | None = None, private: bool = False, dry: bool = False):
    api = HfApi()
    table = pq.read_table(parquet)
    if "score" in table.column_names and min_score > 0:
        import pyarrow.compute as pc
        table = table.filter(pc.greater_equal(table["score"], min_score))
    drop = {"score", "min_word_score", "doc"}
    columns = [name for name in table.column_names if name not in drop]
    table = table.select(columns)
    feats = {}
    for field in table.schema:
        if field.name == "audio":
            feats[field.name] = {"_type": "Audio"}
        elif pa.types.is_integer(field.type):
            feats[field.name] = {"dtype": "int64", "_type": "Value"}
        elif pa.types.is_floating(field.type):
            feats[field.name] = {"dtype": "float64", "_type": "Value"}
        else:
            feats[field.name] = {"dtype": "string", "_type": "Value"}
    table = table.replace_schema_metadata({b"huggingface": json.dumps({"info": {"features": feats}}).encode()})
    shards_dir = parquet.parent / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    operations = []
    for start in range(0, table.num_rows, rows_per_shard):
        shard = len(operations)
        path = shards_dir / f"train-{shard:05d}.parquet"
        pq.write_table(table.slice(start, rows_per_shard), path, compression="snappy", row_group_size=100,
                       write_page_index=True)
        operations.append(CommitOperationAdd(path_in_repo=f"data/{path.name}", path_or_fileobj=str(path)))
    if delete_from is not None and not dry:
        new = {operation.path_in_repo for operation in operations}
        for name in api.list_repo_files(repo, repo_type="dataset"):
            match = re.match(r"^data/train-(\d+)\.parquet$", name)
            if match and int(match.group(1)) >= delete_from and name not in new:
                operations.append(CommitOperationDelete(path_in_repo=name))
    log(f"push {repo}: {table.num_rows} rows, {len(operations)} operations")
    if dry:
        log("dry run: not committing")
        return
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    api.create_commit(repo_id=repo, repo_type="dataset", operations=operations,
                      commit_message=f"Add aligned speech clips with short n-grams: {table.num_rows} rows")
    log("committed.")
