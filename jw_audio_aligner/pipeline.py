"""JW.org audio -> aligned speech-text clips: harvest -> [rewrite] -> align -> report -> push.

Every JW.org recording ships publisher timing markers: per-verse for the Bible
(`verseNumber`), per-paragraph for everything else (`mepsParagraphId`, matching
the WOL HTML `data-pid`). Those pair each short audio span with its exact text
(a "unit"). MMS CTC forced alignment then runs *inside* each unit, so alignment
never has to cope with long audio, and clips are cut at sentence punctuation.

Optionally, `rewrite` first asks Gemini to turn each unit's printed text into what
was actually spoken (numbers as words, citations expanded, read-aloud scriptures
written out, unread paragraph numbers dropped, punctuation restored), using the
unit's audio as the guide. Alignment then verifies that text against the audio.

All state lives under --data-dir; every stage is resumable.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (jw-audio-aligner; speech-corpus research)"}
API = "https://b.jw-cdn.org/apis/pub-media/GETPUBMEDIALINKS"

MAX_CLIP = 20.0      # hard ceiling (s)
TARGET_CLIP = 15.0   # merge sentences up to this
MIN_CLIP = 1.0
PAD = 0.20
SHORT_MIN_CLIP = 0.25
SHORT_MAX_CLIP = 6.0
SHORT_PAD = 0.08
SHORT_MIX_PER_TYPE = 0.10
SHORT_GRAM_LABELS = {1: "word", 2: "bigram", 3: "trigram"}
FRAME = 0.02         # MMS frame stride (320 samples @ 16 kHz)
DEFAULT_MIN_SCORE = 0.35  # calibrated: below this, clips are misaligned (ASR CER ~0.7 vs ~0.3 above)
ALIGN_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"
WILD = "⟦REF⟧"   # placeholder token for scripture citations (absorbed by a CTC star token)

BIBLE_BOOKS = {1: "Ge", 2: "Ex", 3: "Le", 4: "Nu", 5: "De", 6: "Jos", 7: "Jg", 8: "Ru", 9: "1Sa", 10: "2Sa",
               11: "1Ki", 12: "2Ki", 13: "1Ch", 14: "2Ch", 15: "Ezr", 16: "Ne", 17: "Es", 18: "Job", 19: "Ps",
               20: "Pr", 21: "Ec", 22: "Ca", 23: "Isa", 24: "Jer", 25: "La", 26: "Eze", 27: "Da", 28: "Ho",
               29: "Joe", 30: "Am", 31: "Ob", 32: "Jon", 33: "Mic", 34: "Na", 35: "Hab", 36: "Zep", 37: "Hag",
               38: "Zec", 39: "Mal", 40: "Mt", 41: "Mr", 42: "Lu", 43: "Joh", 44: "Ac", 45: "Ro", 46: "1Co",
               47: "2Co", 48: "Ga", 49: "Eph", 50: "Php", 51: "Col", 52: "1Th", 53: "2Th", 54: "1Ti", 55: "2Ti",
               56: "Tit", 57: "Phm", 58: "Heb", 59: "Jas", 60: "1Pe", 61: "2Pe", 62: "1Jo", 63: "2Jo", 64: "3Jo",
               65: "Jude", 66: "Re"}
PERIODICALS = {"w", "wp", "g", "mwb"}


@dataclass
class Config:
    data_dir: Path = Path("jw_data")
    lang: str = "ELI"                 # JW language code (mepsLanguage), e.g. ELI = Liberian English
    wol_lang: str = "lir"             # wol.jw.org path segment
    wol_rsconf: str = "r737"          # WOL library id for the language
    wol_lp: str = "lp-eli"            # WOL language-pack segment
    language_name: str = "Liberian English"
    dialect_examples: str = "dem, wetin, na, dey"  # shown to the rewriter as words to preserve
    device: str = "cuda:0"
    rewrite_model: str = "models/gemini-3.5-transcribe-live"  # Gemini Live ASR model

    @property
    def wol_doc(self) -> str:
        return f"https://wol.jw.org/{self.wol_lang}/wol/d/{self.wol_rsconf}/{self.wol_lp}/{{docid}}"

    @property
    def wol_bible(self) -> str:
        return f"https://wol.jw.org/{self.wol_lang}/wol/b/{self.wol_rsconf}/{self.wol_lp}/nwt/{{book}}/{{chapter}}"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def source_label(pub: str) -> str:
    return "bible_nwt" if pub == "nwt" else f"jw_{pub}"


# --------------------------------------------------------------------------- HTTP
def http_get(url: str, tries: int = 5, binary: bool = False):
    import urllib.request
    import urllib.error
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
            return data if binary else data.decode("utf-8")
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500 and e.code != 429:
                raise  # 4xx (bad language params, missing resource): no retry
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def pub_media(cfg: Config, pub: str, issue: str | None = None, booknum: int | None = None) -> list[dict]:
    q = f"{API}?output=json&pub={pub}&fileformat=MP3&alllangs=0&langwritten={cfg.lang}&txtCMSLang={cfg.lang}"
    if issue:
        q += f"&issue={issue}"
    if booknum is not None:
        q += f"&booknum={booknum}"
    try:
        d = json.loads(http_get(q, tries=2))
    except Exception:  # noqa: BLE001  (404 = not published in this language)
        return []
    return d.get("files", {}).get(cfg.lang, {}).get("MP3", []) or []


def ts(s: str) -> float:
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(http_get(url, binary=True))
    tmp.rename(dest)
    return dest


def cached_get(url: str, cache: Path) -> str:
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(http_get(url), encoding="utf-8")
    return cache.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- text
def wol_paragraphs(cfg: Config, docid: int) -> dict[int, str]:
    """pid -> paragraph text, with linked scripture citations replaced by WILD."""
    from bs4 import BeautifulSoup
    html = cached_get(cfg.wol_doc.format(docid=docid), cfg.data_dir / "wol" / f"{docid}.html")
    soup = BeautifulSoup(html, "lxml")
    out = {}
    for el in soup.select("[data-pid]"):
        if el.find_parent(attrs={"data-pid": True}):
            continue  # nested; parent carries it
        for bad in el.select("sup, .fn, .footnote, .parNum, .gen-field, script, style"):
            bad.decompose()
        for a in el.select("a.b"):
            a.replace_with(f" {WILD} ")
        out[int(el["data-pid"])] = re.sub(r"\s+", " ", el.get_text(" ")).strip()
    return out


def wol_bible_chapter(cfg: Config, book: int, chapter: int) -> str:
    """Chapter text with inline verse numbers ('1 Foo. 2 Bar ...'), footnote markers removed."""
    from bs4 import BeautifulSoup
    html = cached_get(cfg.wol_bible.format(book=book, chapter=chapter),
                      cfg.data_dir / "wol_bible" / f"{book:02d}_{chapter:03d}.html")
    soup = BeautifulSoup(html, "lxml")
    parts = []
    for p in soup.find_all("p", class_=lambda c: c and any(k in c for k in ["sb", "sl", "sz"])):
        for bad in p.select("a.fn, span.footnote"):
            bad.decompose()
        txt = re.sub(r"[*+]", "", p.get_text(" ", strip=True))
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt:
            parts.append(txt)
    return " ".join(parts)


def split_verses(chapter_text: str, verse_nums: list[int]) -> dict[int, str]:
    """Split '1 Foo bar. 2 Baz...' into verses by locating each expected number in order."""
    found, cursor = [], 0
    for v in verse_nums:
        m = re.compile(rf"(?:^|(?<=\s)){v}\s+").search(chapter_text, cursor)
        if m:
            found.append((v, m.start(), m.end()))
            cursor = m.end()
    out = {}
    for i, (v, s, e) in enumerate(found):
        end = found[i + 1][1] if i + 1 < len(found) else len(chapter_text)
        out[v] = chapter_text[e:end].strip()
    return out


_ORD = re.compile(r"^(\d+)(st|nd|rd|th)$", re.I)


def expand_number_token(tok: str) -> str:
    from num2words import num2words
    pre, mid, post = re.match(r"^([^\w]*)(.*?)([^\w]*)$", tok).groups()
    m = _ORD.match(mid)
    if m:
        return pre + num2words(int(m.group(1)), to="ordinal") + post
    if re.fullmatch(r"\d{1,3}(,\d{3})+", mid):
        mid = mid.replace(",", "")
    if re.fullmatch(r"\d+", mid):
        n = int(mid)
        words = num2words(n, to="year") if 1100 <= n <= 2099 and len(mid) == 4 else num2words(n)
        return pre + words + post
    if re.fullmatch(r"\d+%", mid):
        return pre + num2words(int(mid[:-1])) + " percent" + post
    return tok  # mixed alnum etc: leave; alignment score decides


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace(" ", " ").replace("​", "").replace("﻿", "")
    s = re.sub(r"[′ʹ·]", "", s)  # pronunciation marks: Pe′rez, Am·min′a·dab
    s = s.replace("*", "").replace("+", " ")
    s = re.sub(r"\s*\.\s*\.\s*\.\s*", " . . . ", s)
    # bare citations not linked in HTML (e.g. '1 COR. 13:4, 7')
    s = re.sub(r"(?:\b[1-3]\s)?\b[A-Z][A-Za-z]*\.?\s\d+:\d+(?:\s?[-–,]\s?\d+)*", f" {WILD} ", s)
    s = re.sub(r"\b\d+:\d+(?:\s?[-–,]\s?\d+)*", f" {WILD} ", s)
    s = re.sub(rf"\(\s*(?:{WILD}\s*[,;]?\s*)+\)", f" {WILD} ", s)  # '(Acts 8:27)' -> wildcard, no parens
    s = re.sub(r"[—–]", " — ", s)
    return re.sub(r"\s+", " ", s).strip()


def align_chars(tok: str) -> str:
    t = unicodedata.normalize("NFKD", tok.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.replace("’", "'").replace("‘", "'")
    return re.sub(r"[^a-z']", "", t).strip("'")


def tokenize(text: str) -> list[dict]:
    """-> [{disp, chars, wild}]; numbers expanded; punctuation glued to neighbouring words."""
    words: list[dict] = []
    for raw in clean_text(text).split(" "):
        if not raw:
            continue
        if WILD in raw:
            if not (words and words[-1]["wild"]):
                words.append({"disp": "", "chars": "", "wild": True})
            continue
        disp = expand_number_token(raw) if re.search(r"\d", raw) else raw
        if re.search(r"\d", disp):  # unexpandable number -> wildcard
            words.append({"disp": disp, "chars": "", "wild": True})
            continue
        for part in disp.split(" "):
            ch = align_chars(part)
            if ch:
                words.append({"disp": part, "chars": ch, "wild": False})
            elif re.fullmatch(r"[“‘(\[]+", part):
                words.append({"disp": part, "chars": "", "wild": False, "pending": True})
            elif words and not words[-1]["wild"] and not words[-1].get("pending"):
                words[-1]["disp"] += ("" if re.fullmatch(r"[,.;:?!”’)\]]+", part) else " ") + part
    merged, carry = [], ""
    for w in words:
        if w.get("pending"):
            carry += w["disp"]
            continue
        if carry and not w["wild"]:
            w["disp"] = carry + w["disp"]
        carry = ""
        merged.append(w)
    return merged


# --------------------------------------------------------------------------- harvest
def harvest_bible(cfg: Config) -> list[dict]:
    units = []
    for b, abbr in BIBLE_BOOKS.items():
        files = pub_media(cfg, "nwt", booknum=b)
        for f in files:
            ch = f.get("track")
            vm = [m for m in ((f.get("markers") or {}).get("markers") or []) if m.get("verseNumber")]
            if not ch or not vm:
                continue
            cid = f"nwt_{b}_{abbr}_{ch:03d}"
            audio = cfg.data_dir / "nwt" / "audio" / f"{cid}.mp3"
            if audio.exists():  # resumable: audio already downloaded
                text = ""
                try:
                    text = wol_bible_chapter(cfg, b, ch)
                except Exception:  # noqa: BLE001
                    pass  # printed text unavailable: ASR rewrite will transcribe the audio
                verses = split_verses(text, [m["verseNumber"] for m in vm]) if text else {}
                for m in vm:
                    v = m["verseNumber"]
                    s = ts(m["startTime"])
                    units.append({"unit_id": f"{cid}_v{v:03d}", "pub": "nwt", "doc": cid, "audio_file": str(audio),
                                  "start": s, "end": s + ts(m["duration"]), "text": verses.get(v, "")})
                continue
            try:
                download(f["file"]["url"], audio)
                try:
                    text = wol_bible_chapter(cfg, b, ch)
                except Exception:  # noqa: BLE001
                    text = ""  # ASR rewrite will transcribe the audio
                verses = split_verses(text, [m["verseNumber"] for m in vm]) if text else {}
                for m in vm:
                    v = m["verseNumber"]
                    s = ts(m["startTime"])
                    units.append({"unit_id": f"{cid}_v{v:03d}", "pub": "nwt", "doc": cid, "audio_file": str(audio),
                                  "start": s, "end": s + ts(m["duration"]), "text": verses.get(v, "")})
            except Exception as e:  # noqa: BLE001
                log(f"    [skip] {cid}: {e}")
                continue
        if files:
            log(f"  book {b} ({abbr}): {len(files)} chapters; units so far {len(units)}")
    return units


def harvest_pub(cfg: Config, pub: str, years: tuple[int, int]) -> list[dict]:
    tracks = []
    if pub in PERIODICALS:
        issues = [f"{y}{m:02d}" for y in range(years[0], years[1] + 1) for m in range(1, 13)]
        with ThreadPoolExecutor(8) as ex:
            for iss, files in zip(issues, ex.map(lambda i: pub_media(cfg, pub, issue=i), issues)):
                tracks += [(iss, f) for f in files]
    else:
        tracks = [(None, f) for f in pub_media(cfg, pub)]
    tracks = [(i, f) for i, f in tracks if f.get("docid") and (f.get("markers") or {}).get("markers")]
    log(f"  {pub}: {len(tracks)} tracks with docid+markers")

    def one(item):
        iss, f = item
        docid = f["docid"]
        tag = f"{pub}_{iss}_{docid}" if iss else f"{pub}_{docid}"
        audio = cfg.data_dir / pub / "audio" / f"{tag}.mp3"
        try:
            download(f["file"]["url"], audio)
            paras = wol_paragraphs(cfg, docid)
        except Exception as e:  # noqa: BLE001  (e.g. WOL 404 for one doc) -> skip that track only
            log(f"    [skip] {tag}: {e}")
            return []
        out = []
        for m in f["markers"]["markers"]:
            pid = m.get("mepsParagraphId")
            if paras.get(pid):
                s = ts(m["startTime"])
                out.append({"unit_id": f"{tag}_p{pid:03d}", "pub": pub, "doc": tag, "audio_file": str(audio),
                            "start": s, "end": s + ts(m["duration"]), "text": paras[pid], "title": f.get("title")})
        return out

    units = []
    with ThreadPoolExecutor(6) as ex:
        for i, us in enumerate(ex.map(one, tracks)):
            units += us
            if (i + 1) % 25 == 0:
                log(f"    {i+1}/{len(tracks)} tracks, {len(units)} units")
    return units


def cmd_harvest(cfg: Config, pub: str, years: tuple[int, int]):
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    units = harvest_bible(cfg) if pub == "nwt" else harvest_pub(cfg, pub, years)
    out = cfg.data_dir / f"units_{pub}.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for u in units:
            fh.write(json.dumps(u, ensure_ascii=False) + "\n")
    log(f"harvest {pub}: {len(units)} units, {sum(u['end']-u['start'] for u in units)/3600:.2f} h -> {out}")


# --------------------------------------------------------------------------- rewrite (Gemini, before alignment)
def rewrite_prompt(cfg: Config) -> str:
    ex = f" (e.g. {cfg.dialect_examples})" if cfg.dialect_examples else ""
    return (
        f"You are an expert {cfg.language_name} speech-text alignment and TTS text normalizer. "
        "Listen to the provided audio carefully and compare with the rough reference text. "
        "Output the exact verbatim spoken words heard in the audio. "
        "CRITICAL RULES FOR TTS ALIGNMENT:\n"
        "1. Convert ALL numbers, ordinals, dates, and verse references to fully spelled-out spoken words "
        "(e.g. one, twenty-two, first, chapter thirteen verses four and seven). NEVER output any digits (0-9).\n"
        "2. Do NOT include unread paragraph numbers (like 5) or headers if the speaker did not speak them.\n"
        "3. Expand abbreviations (e.g., COR. -> Corinthians, Nov. -> November).\n"
        f"4. Preserve authentic {cfg.language_name} words and phrasing exactly as spoken{ex}.\n"
        "5. Output ONLY the clean, final spoken text with standard punctuation. No preamble, no explanation."
    )


def load_rewrites(cfg: Config, pub: str) -> dict:
    f = cfg.data_dir / f"rewrite_{pub}.jsonl"
    out = {}
    if f.exists():
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
                if r.get("text"):
                    out[r["unit_id"]] = r["text"]
            except Exception:  # noqa: BLE001
                pass
    return out


def cmd_rewrite(cfg: Config, pub: str, workers: int, limit: int | None, max_sec: float = 900):
    """Rewrite printed text -> spoken text using the Gemini Live ASR model.

    Streams each unit's audio over a Live session (gemini-3.5-transcribe-live)
    and collects the input transcription: what was actually spoken. The unit's
    printed words are passed as custom_vocabulary so the ASR recognises unusual
    proper nouns and dialect words. Multiple keys in GEMINI_API_KEYS
    (comma-separated) rotate round-robin across workers.
    """
    import asyncio
    from google import genai
    from google.genai import types

    keys = [k.strip() for k in (os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").split(",") if k.strip()]
    if not keys:
        raise SystemExit("Set GEMINI_API_KEY or GEMINI_API_KEYS to use `rewrite`.")
    clients = [genai.Client(api_key=k, http_options=types.HttpOptions(api_version="v1alpha")) for k in keys]
    prompt = rewrite_prompt(cfg)
    units = [json.loads(line) for line in open(cfg.data_dir / f"units_{pub}.jsonl", encoding="utf-8")]
    done = set(load_rewrites(cfg, pub))
    todo = [u for u in units if u["unit_id"] not in done and 0.5 <= u["end"] - u["start"] <= max_sec]
    if limit:  # whole documents, so a sample can be compared before/after
        keep = []
        for u in todo:
            if u["doc"] not in keep:
                if sum(1 for x in todo if x["doc"] in keep) >= limit:
                    break
                keep.append(u["doc"])
        todo = [u for u in todo if u["doc"] in keep]
    log(f"rewrite(live-asr) {pub}: {len(todo)} units to do ({len(done)} cached), "
        f"{sum(u['end']-u['start'] for u in todo)/3600:.2f} h | model={cfg.rewrite_model} keys={len(keys)} workers={workers}")
    lock = threading.Lock()
    fh = open(cfg.data_dir / f"rewrite_{pub}.jsonl", "a", encoding="utf-8")

    def get_pcm(u) -> tuple[bytes, int]:
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{max(0, u['start']):.3f}",
                              "-t", f"{u['end'] - u['start']:.3f}", "-i", u["audio_file"], "-ac", "1",
                              "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
        return raw, 16000

    async def rewrite_one(client, u) -> tuple[str, str]:
        pcm, rate = await asyncio.to_thread(get_pcm, u)
        vocab = list(dict.fromkeys(w.strip(".,!?;:()[]\"'").lower() for w in u["text"].split() if w.strip()))[:200]
        connect_config = types.LiveConnectConfig(
            response_modalities=[types.Modality.TEXT],
            system_instruction=types.Content(role="user", parts=[types.Part(text=prompt)]),
            input_audio_transcription=types.AudioTranscriptionConfig(
                custom_vocabulary=vocab,
                mode=types.AudioTranscriptionConfigMode.VERBATIM,
            ),
        )
        async with client.aio.live.connect(model=cfg.rewrite_model, config=connect_config) as session:
            chunk_size = int(rate * 2 * 0.1)
            audio_done = asyncio.Event()

            async def send_audio():
                for i in range(0, len(pcm), chunk_size):
                    await session.send_realtime_input(
                        audio=types.Blob(data=pcm[i:i+chunk_size], mime_type=f"audio/pcm;rate={rate}"))
                    await asyncio.sleep(0.005)
                await session.send_realtime_input(audio_stream_end=True)
                audio_done.set()

            parts: list[str] = []

            async def listen():
                async for msg in session.receive():
                    sc = msg.server_content
                    if not sc:
                        continue
                    if sc.input_transcription and sc.input_transcription.text:
                        parts.append(sc.input_transcription.text)
                    if audio_done.is_set() and (sc.generation_complete or sc.turn_complete):
                        break

            sender = asyncio.create_task(send_audio())
            listener = asyncio.create_task(listen())
            try:
                dur = len(pcm) / (rate * 2)
                await asyncio.wait_for(asyncio.gather(sender, listener), timeout=max(60, dur * 3 + 30))
            except asyncio.TimeoutError:
                sender.cancel()
                listener.cancel()
            return u["unit_id"], " ".join(parts).strip()

    async def run_all():
        sem = asyncio.Semaphore(workers)
        async def worker(idx, u):
            async with sem:
                for attempt in range(5):
                    try:
                        client = clients[(idx + attempt) % len(clients)]
                        uid, txt = await rewrite_one(client, u)
                        txt = txt.replace("\n", " ")
                        txt = re.sub(r"([.?!,;:])([A-Za-z])", r"\1 \2", txt)
                        txt = re.sub(r"\s+", " ", txt).strip()
                        with lock:
                            fh.write(json.dumps({"unit_id": uid, "text": txt}, ensure_ascii=False) + "\n")
                            fh.flush()
                        return
                    except Exception as e:
                        log(f"  retry {attempt+1}/5 for {u['unit_id']}: {e}")
                        await asyncio.sleep(10.0 * (attempt + 1))
                with lock:
                    fh.write(json.dumps({"unit_id": u["unit_id"], "text": ""}, ensure_ascii=False) + "\n")
                    fh.flush()
        t0 = time.time()
        tasks = [asyncio.create_task(worker(i, u)) for i, u in enumerate(todo)]
        done_count = 0
        for t in asyncio.as_completed(tasks):
            await t
            done_count += 1
            if done_count % 200 == 0 or done_count == len(todo):
                log(f"  [{done_count}/{len(todo)}] rewritten | {(time.time()-t0)/60:.1f} min")

    asyncio.run(run_all())
    fh.close()


def decode(path: str, sr: int | None):
    import numpy as np
    args = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-ac", "1"] + (["-ar", str(sr)] if sr else [])
    raw = subprocess.run(args + ["-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def native_sr(path: str) -> int:
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                        "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip()
    return int(o)


class Aligner:
    """MMS CTC forced alignment with a 'star' wildcard token (absorbs unscripted speech at the edges)."""

    def __init__(self, device: str):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC
        self.torch = torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.dtype = dtype
        self.model = Wav2Vec2ForCTC.from_pretrained(ALIGN_MODEL, torch_dtype=dtype).to(device).eval()
        self.vocab = json.load(open(hf_hub_download(ALIGN_MODEL, "vocab.json")))
        self.star = len(self.vocab)

    def logprobs(self, wav16):
        torch = self.torch
        x = torch.from_numpy(wav16.copy()).to(self.device)
        x = (x - x.mean()) / (x.std() + 1e-7)
        W, P = 16000 * 60, 16000 * 2   # 60 s windows with 2 s context each side
        outs = []
        with torch.inference_mode():
            for s in range(0, len(x), W):
                a, b = max(0, s - P), min(len(x), s + W + P)
                lp = self.model(x[a:b][None].to(self.dtype)).logits.float().log_softmax(-1)[0]
                fa = (s - a) // 320
                outs.append(lp[fa:fa + (min(s + W, len(x)) - s) // 320])
        lp = torch.cat(outs)
        return torch.cat([lp, torch.zeros(lp.shape[0], 1, device=lp.device)], dim=1)  # star column

    def align_unit(self, lp, words):
        """Returns per-word (start_s, end_s, mean char prob) or None if the text can't fit the audio."""
        import torchaudio.functional as F
        torch = self.torch
        targets, owner = [self.star], [-1]
        for wi, w in enumerate(words):
            if w["wild"]:
                targets.append(self.star); owner.append(wi)
            else:
                for c in w["chars"]:
                    targets.append(self.vocab[c]); owner.append(wi)
        targets.append(self.star); owner.append(-1)
        rep = sum(1 for i in range(1, len(targets)) if targets[i] == targets[i - 1])
        if lp.shape[0] < len(targets) + rep:
            return None
        ali, sc = F.forced_align(lp[None], torch.tensor([targets], dtype=torch.int32, device=lp.device), blank=0)
        spans = F.merge_tokens(ali[0], sc[0].exp())
        if len(spans) != len(targets):
            return None
        res = [[None, None, []] for _ in words]
        for sp, wi in zip(spans, owner):
            if wi >= 0:
                r = res[wi]
                r[0] = sp.start if r[0] is None else r[0]
                r[1] = sp.end
                r[2].append(sp.score)
        return [(r[0] * FRAME, r[1] * FRAME, (sum(r[2]) / len(r[2])) if r[2] else 0.0) for r in res]


SENT_END = re.compile(r"[.?!][”’\"')\]]*(?: —)?$")
SOFT_END = re.compile(r"[,;:—][”’\"')\]]*$")


def plan_clips(words, times):
    """Group aligned words into clips: sentence-based, <= MAX_CLIP, wildcard-free."""
    sents, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        if SENT_END.search(w["disp"]) or i == len(words) - 1:
            sents.append(cur); cur = []

    def dur(idx):
        return times[idx[-1]][1] - times[idx[0]][0]

    def split_long(idx):
        if dur(idx) <= MAX_CLIP or len(idx) < 2:
            return [idx]
        best, bestv = 1, -1.0
        for k in range(1, len(idx)):
            gap = times[idx[k]][0] - times[idx[k - 1]][1]
            soft = 0.3 if SOFT_END.search(words[idx[k - 1]]["disp"]) else 0.0
            bal = min(dur(idx[:k]), dur(idx[k:])) / max(1e-3, dur(idx))
            v = gap + soft + 0.5 * bal
            if v > bestv:
                best, bestv = k, v
        return split_long(idx[:best]) + split_long(idx[best:])

    pieces = [p for s in sents for p in split_long(s)]
    clips, cur = [], []
    for p in pieces:
        if any(words[i]["wild"] for i in p):
            if cur:
                clips.append(cur); cur = []
            continue
        if cur and times[p[-1]][1] - times[cur[0]][0] > TARGET_CLIP:
            clips.append(cur); cur = []
        cur = cur + p
    if cur:
        clips.append(cur)
    return clips


# Printed stage directions / UI labels (English-language JW layout) that narrators don't read verbatim.
JUNK = re.compile(r"\bVIDEO\b|\bmin\.\)|lmd lesson|Web article|[Ss]ee the picture|^Play the|LEARN MORE"
                  r"|^(?:Song|SONG|LESSON|SECTION|PART)\b")


def is_junk(text: str) -> bool:
    if JUNK.search(text) or len(text.split()) < 2:
        return True
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 8 and sum(c.isupper() for c in letters) / len(letters) > 0.6


def join_disp(parts: list[str]) -> str:
    s = " ".join(parts)
    s = re.sub(r"\s+([,.;:?!”’)])", r"\1", s)
    s = re.sub(r"([“‘(])\s+", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\s*[—,;:]$", "", s).strip()


def ngram_indices(words, times, n: int) -> list[list[int]]:
    result = []
    for i in range(max(0, len(words) - n + 1)):
        idx = list(range(i, i + n))
        if any(words[j]["wild"] for j in idx):
            continue
        if any(times[j][1] <= times[j][0] for j in idx):
            continue
        result.append(idx)
    return result


def rng_for_key(key: str) -> random.Random:
    seed = int.from_bytes(hashlib.sha256(str(key).encode("utf-8")).digest()[:8], "big")
    return random.Random(seed)


def mix_count(total: int, mix: float, rng: random.Random | None = None) -> int:
    exact = max(0.0, total * mix)
    count = int(math.floor(exact))
    fraction = exact - count
    if fraction and (rng.random() < fraction if rng is not None else fraction >= 0.5):
        count += 1
    return min(total, count)


def cmd_align(cfg: Config, pub: str, limit: int | None = None, rewritten: bool = False,
              short_mix: float = SHORT_MIX_PER_TYPE, add_shorts: bool = True):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    units = [json.loads(line) for line in open(cfg.data_dir / f"units_{pub}.jsonl", encoding="utf-8")]
    RW = load_rewrites(cfg, pub) if rewritten else {}
    if rewritten and limit:
        rw_docs = {u["doc"] for u in units if u["unit_id"] in RW}
        units, limit, tag = [u for u in units if u["doc"] in rw_docs], None, "_rw_sample"
    else:
        tag = "_sample" if limit else ""
    by_audio: dict[str, list[dict]] = {}
    for u in units:
        by_audio.setdefault(u["audio_file"], []).append(u)
    files = sorted(by_audio)[:limit] if limit else sorted(by_audio)
    al = Aligner(cfg.device)
    out = cfg.data_dir / f"clips_{pub}{tag}.parquet"
    schema = pa.schema([("id", pa.string()), ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                        ("text", pa.string()), ("original_text", pa.string()), ("duration", pa.float64()),
                        ("sample_rate", pa.int64()), ("source", pa.string()), ("split", pa.string()),
                        ("doc", pa.string()), ("score", pa.float64()), ("min_word_score", pa.float64()),
                        ("gram", pa.string())])
    rows, writer, t0, src_sec = [], None, time.time(), 0.0

    def flush():
        nonlocal rows, writer
        if rows:
            writer = writer or pq.ParquetWriter(out, schema)
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
            rows = []

    for fi, path in enumerate(files):
        try:
            sr = native_sr(path)
            w16, wn = decode(path, 16000), decode(path, sr)
        except Exception as e:  # noqa: BLE001
            log(f"  decode fail {path}: {e}")
            continue
        total = len(w16) / 16000
        unit_rows = []
        for u in by_audio[path]:
            s, e = max(0.0, u["start"]), min(total, u["end"])
            if e - s < 0.5:
                continue
            src_sec += e - s
            is_rw = u["unit_id"] in RW
            utext = RW[u["unit_id"]] if is_rw else u["text"]
            if pub != "nwt" and not is_rw:
                utext = re.sub(r"^\s*\d+(?:\s?[-–,]\s?\d+)*\.\s+", "", utext)
            words = tokenize(utext)
            if not words or all(w["wild"] for w in words):
                continue
            times = al.align_unit(al.logprobs(w16[int(s * 16000):int(e * 16000)]), words)
            if not times:
                continue

            def make_row(idx, cid, gram, short=False):
                prev_end = times[idx[0] - 1][1] if idx[0] > 0 else 0.0
                next_start = times[idx[-1] + 1][0] if idx[-1] + 1 < len(words) else (e - s)
                pad = SHORT_PAD if short else PAD
                a = max(prev_end, times[idx[0]][0] - pad, 0.0)
                b = min(next_start, times[idx[-1]][1] + pad, e - s)
                min_dur = SHORT_MIN_CLIP if short else MIN_CLIP
                max_dur = SHORT_MAX_CLIP if short else MAX_CLIP + 2 * PAD
                if not (min_dur <= b - a <= max_dur):
                    return None
                text = join_disp([words[i]["disp"] for i in idx])
                if not text:
                    return None
                if not short and (is_rw and len(text.split()) < 2 or not is_rw and pub != "nwt" and is_junk(text)):
                    return None
                buf = io.BytesIO()
                sf.write(buf, wn[int((s + a) * sr):int((s + b) * sr)], sr, format="WAV", subtype="PCM_16")
                scores = [times[i][2] for i in idx]
                return {"id": cid, "audio": {"bytes": buf.getvalue(), "path": f"{cid}.wav"},
                        "text": text, "original_text": u["text"], "duration": round(b - a, 3),
                        "sample_rate": sr, "source": source_label(pub), "split": u.get("split", "train"),
                        "doc": u["doc"], "score": float(np.mean(scores)), "min_word_score": float(min(scores)),
                        "gram": gram}

            normal_start = len(unit_rows)
            for ci, idx in enumerate(plan_clips(words, times)):
                row = make_row(idx, f"{u['unit_id']}_s{ci:02d}", "normal")
                if row:
                    unit_rows.append(row)
            normal_added = len(unit_rows) - normal_start
            if add_shorts and short_mix > 0:
                candidates = {}
                for n, label in SHORT_GRAM_LABELS.items():
                    candidates[n] = []
                    for ci, idx in enumerate(ngram_indices(words, times, n)):
                        row = make_row(idx, f"{u['unit_id']}_g{n}_{ci:04d}", label, short=True)
                        if row:
                            candidates[n].append(row)
                rng = rng_for_key(u["unit_id"])
                for n, label in SHORT_GRAM_LABELS.items():
                    pool = candidates[n]
                    end_pool = [row for row in pool if SENT_END.search(row["text"])]
                    clean_end_pool = [row for row in end_pool if "," not in row["text"]]
                    if clean_end_pool:
                        pool = clean_end_pool
                    elif end_pool:
                        pool = end_pool
                    else:
                        comma_free = [row for row in pool if "," not in row["text"]]
                        if comma_free:
                            pool = comma_free
                    take = min(mix_count(normal_added, short_mix, rng), len(pool))
                    if take:
                        unit_rows.extend(rng.sample(pool, take))
        rows.extend(unit_rows)
        if len(rows) >= 500:
            flush()
        if (fi + 1) % 20 == 0 or fi + 1 == len(files):
            log(f"  [{fi+1}/{len(files)}] files | src {src_sec/3600:.2f} h | {(time.time()-t0)/60:.1f} min")
    flush()
    if writer:
        writer.close()
    log(f"align {pub}: done -> {out}")


# --------------------------------------------------------------------------- dedupe / report
def norm_words(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.findall(r"[a-z']+", re.sub(r"\d+", " ", s))


def load_ngrams(path: str | None, field: str, n: int = 6) -> set:
    """6-gram set from a JSONL file of existing transcripts (to skip material you already have)."""
    grams: set = set()
    if path:
        for line in open(path, encoding="utf-8"):
            w = norm_words(json.loads(line).get(field) or "")
            grams.update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return grams


def overlap_frac(text: str, grams: set, n: int = 6) -> float:
    if not grams:
        return 0.0
    w = norm_words(text)
    g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return sum(x in grams for x in g) / len(g) if g else 0.0


def cmd_report(cfg: Config, pub: str, min_score: float, dedupe: str | None, field: str):
    import pandas as pd
    import pyarrow.parquet as pq
    units = pd.read_json(cfg.data_dir / f"units_{pub}.jsonl", lines=True)
    df = pq.read_table(cfg.data_dir / f"clips_{pub}.parquet",
                       columns=["id", "text", "duration", "doc", "score"]).to_pandas()
    keep = df[df.score >= min_score]
    print(f"\n=== {pub} ===")
    print(f"marked source audio : {(units.end - units.start).sum()/3600:.2f} h in {units.doc.nunique()} docs")
    print(f"aligned clips       : {len(df)} / {df.duration.sum()/3600:.2f} h")
    print(f"pass score>={min_score}  : {len(keep)} / {keep.duration.sum()/3600:.2f} h")
    print("score quantiles     :", df.score.quantile([.01, .05, .1, .25, .5]).round(3).to_dict())
    print("duration quantiles  :", df.duration.quantile([.05, .5, .95]).round(1).to_dict())
    if dedupe:
        grams = load_ngrams(dedupe, field)
        ovl = keep.text.map(lambda t: overlap_frac(t, grams))
        dup = keep[ovl >= 0.5]
        print(f"overlap with {Path(dedupe).name}: {len(dup)} clips / {dup.duration.sum()/3600:.2f} h")


# --------------------------------------------------------------------------- push
def cmd_push(cfg: Config, repo: str, pubs: list[str], start_shard: int, delete_from: int | None, min_score: float,
             rows_per_shard: int, dedupe: str | None, field: str, private: bool, dry: bool):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    api = HfApi()
    grams = load_ngrams(dedupe, field)
    feats = {"id": {"dtype": "string", "_type": "Value"}, "audio": {"_type": "Audio"},
             "text": {"dtype": "string", "_type": "Value"}, "original_text": {"dtype": "string", "_type": "Value"},
             "duration": {"dtype": "float64", "_type": "Value"}, "sample_rate": {"dtype": "int64", "_type": "Value"},
             "source": {"dtype": "string", "_type": "Value"}, "split": {"dtype": "string", "_type": "Value"},
             "gram": {"dtype": "string", "_type": "Value"}}
    shards_dir = cfg.data_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ops, shard, tot_h, tot_n = [], start_shard, 0.0, 0
    for pub in pubs:
        t = pq.read_table(cfg.data_dir / f"clips_{pub}.parquet")
        if "gram" not in t.column_names:
            t = t.append_column("gram", pa.array(["normal"] * t.num_rows))
        meta = t.select(["text", "score"]).to_pandas()
        mask = meta.score >= min_score
        if grams:
            mask &= pd.Series([overlap_frac(x, grams) < 0.5 for x in meta.text], index=meta.index)
        t = t.filter(pa.array(mask.values)).select(list(feats))
        t = t.replace_schema_metadata({b"huggingface": json.dumps({"info": {"features": feats}}).encode()})
        h = (pc.sum(t["duration"]).as_py() or 0.0) / 3600
        log(f"push {pub}: {t.num_rows} clips, {h:.2f} h after filters")
        tot_h += h
        tot_n += t.num_rows
        for i in range(0, t.num_rows, rows_per_shard):
            p = shards_dir / f"train-{shard:05d}.parquet"
            pq.write_table(t.slice(i, rows_per_shard), p, compression="snappy", row_group_size=100,
                           write_page_index=True)
            ops.append(CommitOperationAdd(path_in_repo=f"data/{p.name}", path_or_fileobj=str(p)))
            shard += 1
    if delete_from is not None and not dry:
        api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
        new = {o.path_in_repo for o in ops}
        for f in api.list_repo_files(repo, repo_type="dataset"):
            m = re.search(r"^data/train-(\d+)\.parquet$", f)
            if m and int(m.group(1)) >= delete_from and f not in new:
                ops.append(CommitOperationDelete(path_in_repo=f))
    log(f"total: {tot_n} clips, {tot_h:.2f} h; shards {start_shard}..{shard-1}; {len(ops)} operations")
    if dry:
        log("dry run: not committing")
        return
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    api.create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                      commit_message=f"Add aligned JW audio ({', '.join(pubs)}): {tot_n} clips, {tot_h:.2f} h")
    log("committed.")
