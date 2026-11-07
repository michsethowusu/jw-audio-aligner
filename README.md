# jw-audio-aligner

Turn JW.org narrated audio and its published text into **sentence-level, aligned speech-text
clips** for ASR/TTS training, especially for low-resource languages, where JW.org is often
one of the largest sources of read speech with matching text.

It was built to expand [`AfriSpeech/kolokwa-speech-text`](https://huggingface.co/datasets/AfriSpeech/kolokwa-speech-text)
(Liberian English / Kolokwa) from 43.7 h to **149.5 h**.

## Why it works

Aligning a 10-minute chapter in one pass fails. In our first attempt, chapters longer than
8 minutes kept only about 10% of their audio. JW.org, however, publishes **timing markers** with every recording:

| Content | Marker | Paired with |
|---|---|---|
| Bible (`nwt`) | `verseNumber` → start/duration | the verse text from wol.jw.org |
| Everything else | `mepsParagraphId` → start/duration | the WOL paragraph with the same `data-pid` |

So every recording becomes a list of short **units** (a verse or a paragraph plus its exact
audio span). Alignment only ever runs inside a unit, so audio length stops mattering.

## Pipeline

```
harvest ──► [rewrite] ──► align ──► report ──► push
 audio,       Gemini:       MMS CTC      yield,      filter, dedupe,
 markers,     printed →     forced       scores,     shard, one HF
 WOL text     spoken text   alignment    overlap     commit
```

1. **harvest**: track list and markers from the JW media API, MP3s, and text from wol.jw.org
   (Bible verses are split at their printed verse numbers, which are never read aloud).
2. **rewrite** (optional, recommended except for the Bible): Gemini gets each unit's audio
   **and** its printed text and returns what was actually spoken: numbers, dates and
   citations as words; read-aloud scriptures written out; unread paragraph numbers and
   headings dropped; punctuation restored.
3. **align**: character-level CTC forced alignment with
   [`MahmoudAshraf/mms-300m-1130-forced-aligner`](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner)
   on 60 s windows, with a wildcard ("star") token at the edges to absorb unscripted speech. Clips are cut at
   sentence punctuation (at most 20 s, 200 ms padding). Each clip gets a confidence `score` (mean character probability).
4. **report**: hours in vs. out, score distribution, and optional overlap with transcripts you already have.
5. **push**: drops clips below `--min-score` (default **0.35**), optionally drops clips that
   overlap an existing dataset (6-gram match), writes Parquet shards with HF `Audio` metadata,
   and pushes them in **one atomic commit**.

### The 0.35 threshold

Calibrated against an independent ASR model (MMS-1b-all) on the Bible: the alignment score
correlated with ASR character error at **r = −0.95**. Clips scoring ≥ 0.42 matched (CER 0.1–0.4,
normal for an English model on Kolokwa). Clips scoring ≤ 0.26 contained the *neighbouring* verse,
because the publisher's markers are occasionally shifted. 0.35 falls in the gap between the two.

### When to use `rewrite`

| | Pure alignment | Rewrite → align |
|---|---|---|
| Bible (read exactly as printed) | **16.44 h** of 18.65 h, no model text | 16.67 h, but introduced dialect slips into 55 clips |
| *Enjoy Life Forever!* (lessons with read-aloud scriptures) | 4.61 h of 18.26 h | **14.50 h** |
| *Meeting Workbook* | 10.06 h of 28.37 h | **25.13 h** |

Use pure alignment for the Bible. Use rewrite for everything else, where the printed page
(citations, "Read Psalm 119:105", question numbers, video prompts) differs from what is spoken.
The rewrite can still slip on a word ("They lesson" for "This lesson"), and alignment won't
catch near-misses like that, so treat rewritten text as high quality but not perfect.

## Install

Needs Python ≥ 3.10, `ffmpeg`, and preferably a CUDA GPU (CPU works, slowly).

```bash
git clone https://github.com/michsethowusu/jw-audio-aligner
cd jw-audio-aligner
pip install -e ".[rewrite]"          # drop [rewrite] if you won't use Gemini
export GEMINI_API_KEY=...            # only for `rewrite`
huggingface-cli login                # only for `push`
```

## Usage

```bash
# Bible: pure alignment
jw-audio-aligner harvest --pub nwt
jw-audio-aligner align   --pub nwt
jw-audio-aligner report  --pub nwt

# A publication: rewrite first (try a sample before the full run)
jw-audio-aligner harvest --pub lff
jw-audio-aligner rewrite --pub lff --limit 150        # trial on a few whole lessons
jw-audio-aligner align   --pub lff --rewritten --limit 1   # aligns just that sample
jw-audio-aligner rewrite --pub lff --workers 30       # full run (resumes, skips cached units)
jw-audio-aligner align   --pub lff --rewritten

# Periodicals take an issue range
jw-audio-aligner harvest --pub w --years 2022-2026

# Push, skipping anything already in your dataset
jw-audio-aligner push --repo you/your-dataset --pubs nwt,lff,w \
    --start-shard 0 --dedupe-against existing_transcripts.jsonl --dedupe-field text --dry
```

Publication codes that worked for Liberian English: `nwt` (Bible), `lff` (*Enjoy Life Forever!*), `lfb`
(*Lessons You Can Learn From the Bible*), `lmd` (*Love People—Make Disciples*), `ll` (*Listen to God*),
`mwb` (*Meeting Workbook*), `w` (*The Watchtower*). Which ones exist, and for which years,
depends on the language.

### Other languages

The defaults are Liberian English. For another language, pass its JW language code and WOL
locale. You can read them off any wol.jw.org URL for that language:
`https://wol.jw.org/<wol-lang>/wol/d/<wol-rsconf>/<wol-lp>/...`

```bash
jw-audio-aligner --lang <JW_CODE> --wol-lang <wol-lang> --wol-rsconf <rNNN> --wol-lp <lp-xx> \
    --language-name "<Language>" --dialect-examples "" harvest --pub nwt
```

Limitations for other languages:
- The aligner's vocabulary is romanised a–z plus apostrophe. Diacritics are stripped for
  alignment but kept in the text, which works for Latin-script languages only.
- Number expansion (`num2words`) and the stage-direction filter assume English-language layout.
  With `rewrite`, Gemini does the number expansion instead.

## Outputs

`<data-dir>/clips_<pub>.parquet`, one row per clip:

| column | |
|---|---|
| `id` | `<pub>_<doc>_<verse/paragraph>_sNN` |
| `audio` | `{bytes, path}`, 16-bit PCM WAV at the native sample rate |
| `text` | the transcript as spoken, with punctuation |
| `original_text` | the published text of the whole verse or paragraph |
| `duration`, `sample_rate`, `source`, `split` | |
| `doc`, `score`, `min_word_score` | for filtering (not pushed) |

## Content and licensing

The code is MIT-licensed. **The audio and text belong to their publisher** (Watch Tower Bible and
Tract Society of Pennsylvania), so read the [jw.org terms of use](https://www.jw.org/en/terms-of-use/)
before downloading or redistributing anything. Datasets built with this tool should
be non-commercial and research-only; `AfriSpeech/kolokwa-speech-text` is released under
CC-BY-NC-4.0. Requests are throttled (≤ 8 concurrent API calls, ≤ 6 page fetches) and every
download and page is cached, so nothing is fetched twice.
