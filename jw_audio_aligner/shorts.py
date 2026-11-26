import difflib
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

MAPPING = {
    "t": "t", "i": "e", "m": "m", "s": "s", "k": "c", "ɹ": "r", "ɪ": "i",
    "p": "p", "ʃ": "s", "ɜ": "e", "l": "l", "ə": "o", "v": "v", "z": "s",
    "ɔ": "a", "θ": "t", "ŋ": "n", "h": "h", "o": "o", "ʊ": "u", "æ": "a",
    "ɛ": "e", "ʌ": "u", "a": "a", "b": "b", "d": "d", "f": "f", "g": "g",
    "j": "y", "w": "w", "r": "r", "n": "n", "e": "e", "u": "u",
}


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def blank_ipa():
    return {"phonemes": "", "phonemes_raw": "", "phonemes_punctuated": ""}


def project_transcript_punctuation(text, phones):
    if not phones:
        return ""
    if not text.strip():
        return " ".join(phones)
    phone_chars = "".join(MAPPING.get(p[0], p[0]) for p in phones)
    words = text.split()
    clean_words = []
    word_end_punc = []
    for w in words:
        punc = ""
        while w and w[-1] in ".!?,;:\":'":
            if w[-1] in ".!?,;:":
                punc = w[-1] + punc
            w = w[:-1]
        clean_words.append(w.lower())
        word_end_punc.append(punc)
    word_ends = []
    acc = 0
    for w in clean_words:
        acc += len(w)
        word_ends.append(acc)
    text_chars = "".join(clean_words)
    blocks = difflib.SequenceMatcher(None, text_chars, phone_chars).get_matching_blocks()
    text_to_phone = {}
    for block in blocks:
        for offset in range(block.size):
            text_to_phone[block.a + offset] = block.b + offset
    last_p = 0
    for t_idx in range(len(text_chars)):
        if t_idx in text_to_phone:
            last_p = text_to_phone[t_idx]
        else:
            text_to_phone[t_idx] = last_p
    phone_punc = {i: "" for i in range(len(phones))}
    for w_idx, t_end in enumerate(word_ends):
        punc = word_end_punc[w_idx]
        if punc:
            p_idx = min(text_to_phone.get(t_end - 1, len(phones) - 1), len(phones) - 1)
            phone_punc[p_idx] = punc
    if word_end_punc and word_end_punc[-1]:
        phone_punc[len(phones) - 1] = word_end_punc[-1]
    else:
        phone_punc[len(phones) - 1] = ""
    result = []
    for i, phone in enumerate(phones):
        result.append(phone)
        if phone_punc[i]:
            result.append(phone_punc[i])
    return " ".join(result)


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
    wav16 = np.frombuffer(proc.stdout, dtype=np.float32)
    return native, native_sr, wav16


def parquet_files(repo: str) -> list[str]:
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))


def load_ipa_lookup(repo: str | None) -> dict[str, dict[str, str]]:
    if not repo:
        return {}
    lookup = {}
    columns = ["id", "phonemes", "phonemes_raw", "phonemes_punctuated"]
    for name in parquet_files(repo):
        path = hf_hub_download(repo, name, repo_type="dataset")
        available = pq.ParquetFile(path).schema_arrow.names
        table = pq.read_table(path, columns=[c for c in columns if c in available])
        for row in table.to_pylist():
            fields = {key: row.get(key) or "" for key in columns if key != "id"}
            if any(fields.values()):
                lookup[row["id"]] = fields
    return lookup


def ipa_converter(lang: str | None):
    if not lang:
        return lambda text, wav=None: blank_ipa()
    import africa_g2p
    cache = {}

    def convert(text: str, wav=None) -> dict[str, str]:
        if text not in cache:
            try:
                cache[text] = africa_g2p.g2p(text, lang=lang, output="ipa")
            except Exception:
                cache[text] = ""
        raw = cache[text]
        return {"phonemes": raw, "phonemes_raw": raw, "phonemes_punctuated": raw}

    return convert


def ipa_recognizer(model_id: str, device: str, fallback=None):
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(device).eval()

    def convert(text: str, wav=None) -> dict[str, str]:
        if wav is None or len(wav) < 1600:
            return fallback(text) if fallback else blank_ipa()
        samples = np.asarray(wav, dtype=np.float32)
        if len(samples) < 8000:
            samples = np.pad(samples, (0, 8000 - len(samples)))
        speech = torch.as_tensor(samples, dtype=torch.float32)
        with torch.inference_mode():
            result = model.transcribe(speech, sampling_rate=16000)[0]
        raw = result.get("processed_transcript") or ""
        slash_phones = result.get("predicted_transcript") or ""
        phones = [p.strip() for p in slash_phones.split("/") if p.strip()]
        if not phones and raw:
            phones = list(raw)
        if not raw and fallback:
            return fallback(text)
        return {
            "phonemes": " ".join(phones),
            "phonemes_raw": raw,
            "phonemes_punctuated": project_transcript_punctuation(text, phones),
        }

    return convert


def make_short_row(words, times, idx, cid, gram, native, native_sr, original_text, source, split, to_fields,
                   clip_duration, wav16):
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
    fields = to_fields(text, wav=wav16[int(a * 16000):int(b * 16000)])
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
        **fields,
    }


def normalize_row(row: dict, lookup: dict[str, dict[str, str]], to_fields, wav16) -> dict:
    text = row.get("text") or ""
    cached = lookup.get(row["id"], {})
    fields = {
        "phonemes": row.get("phonemes") or cached.get("phonemes") or "",
        "phonemes_raw": row.get("phonemes_raw") or row.get("ipa") or cached.get("phonemes_raw") or "",
        "phonemes_punctuated": row.get("phonemes_punctuated") or cached.get("phonemes_punctuated") or "",
    }
    if not fields["phonemes_raw"]:
        fields = to_fields(text, wav=wav16)
    return {
        "id": row["id"],
        "audio": row["audio"],
        "text": text,
        "original_text": row.get("original_text") or text,
        "duration": float(row.get("duration") or len(wav16) / 16000),
        "sample_rate": int(row.get("sample_rate") or 16000),
        "source": row.get("source") or "speech_text",
        "split": row.get("split") or "train",
        "score": float(row.get("score") or 1.0),
        "min_word_score": float(row.get("min_word_score") or 1.0),
        "gram": row.get("gram") or "normal",
        **fields,
    }


def add_hf_shorts(repo: str, out: Path, ipa_repo: str | None = None, ipa_lang: str | None = None,
                  mix: float = P.SHORT_MIX_PER_TYPE, limit: int = 0, device: str = "cuda:0",
                  ipa_model: str | None = None):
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
        ("phonemes", pa.string()),
        ("phonemes_raw", pa.string()),
        ("phonemes_punctuated", pa.string()),
    ])
    files = parquet_files(repo)
    if limit:
        files = files[:limit]
    lookup = load_ipa_lookup(ipa_repo)
    fallback = ipa_converter(ipa_lang) if ipa_lang else None
    to_fields = ipa_recognizer(ipa_model, device, fallback) if ipa_model else fallback or ipa_converter(None)
    aligner = P.Aligner(device)
    writer = None
    rows = []
    counts = {}
    t0 = time.time()
    for fi, name in enumerate(files):
        path = hf_hub_download(repo, name, repo_type="dataset")
        table = pq.read_table(path)
        for source_row in table.to_pylist():
            native, native_sr, wav16 = decode_audio_bytes(source_row["audio"]["bytes"])
            base = normalize_row(source_row, lookup, to_fields, wav16)
            rows.append(base)
            counts[base["gram"]] = counts.get(base["gram"], 0) + 1
            words = P.tokenize(base["text"])
            if not words or all(word["wild"] for word in words):
                continue
            times = aligner.align_unit(aligner.logprobs(wav16), words)
            if times is None or len(times) != len(words) or any(t[0] is None or t[1] is None for t in times):
                continue
            rng = P.rng_for_key(base["id"])
            for n, label in P.SHORT_GRAM_LABELS.items():
                if rng.random() >= mix:
                    continue
                candidates = P.ngram_indices(words, times, n)
                if not candidates:
                    continue
                end_candidates = [idx for idx in candidates if P.SENT_END.search(words[idx[-1]]["disp"])]
                clean_end_candidates = [idx for idx in end_candidates
                                        if not any("," in words[j]["disp"] for j in idx)]
                if clean_end_candidates:
                    candidates = clean_end_candidates
                elif end_candidates:
                    candidates = end_candidates
                else:
                    comma_free = [idx for idx in candidates
                                  if not any("," in words[j]["disp"] for j in idx)]
                    if comma_free:
                        candidates = comma_free
                idx = rng.choice(candidates)
                row = make_short_row(
                    words, times, idx, f"{base['id']}_{label}", label,
                    native, native_sr, base["original_text"], base["source"], base["split"], to_fields,
                    len(wav16) / 16000, wav16,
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
