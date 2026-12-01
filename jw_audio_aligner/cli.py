"""Command-line interface: `jw-audio-aligner <stage> ...`."""
from __future__ import annotations

import argparse
import datetime
from pathlib import Path

from . import pipeline as P
from . import shorts as S


def main(argv=None):
    ap = argparse.ArgumentParser(prog="jw-audio-aligner", description=__doc__)
    ap.add_argument("--data-dir", default="jw_data", help="where audio, text, caches and clips live")
    ap.add_argument("--lang", default="ELI", help="JW language code (default ELI = Liberian English)")
    ap.add_argument("--wol-lang", default="lir", help="wol.jw.org language path segment")
    ap.add_argument("--wol-rsconf", default="r737", help="WOL library id (rNNN) for the language")
    ap.add_argument("--wol-lp", default="lp-eli", help="WOL language-pack segment (lp-xxx)")
    ap.add_argument("--language-name", default="Liberian English", help="used in the rewrite prompt")
    ap.add_argument("--dialect-examples", default="dem, wetin, na, dey",
                    help="words the rewriter must preserve as spoken ('' to omit)")
    ap.add_argument("--device", default="cuda:0")
    sub = ap.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("harvest", help="download audio + publisher markers + WOL text -> units_<pub>.jsonl")
    h.add_argument("--pub", required=True, help="nwt (Bible), lff, lfb, lmd, ll, mwb, w, ...")
    h.add_argument("--years", default=f"2015-{datetime.date.today().year}",
                   help="issue range for periodicals (w, mwb, ...), e.g. 2020-2026")

    w = sub.add_parser("rewrite", help="Gemini Live: printed text + audio -> spoken text (needs GEMINI_API_KEY/GEMINI_API_KEYS)")
    w.add_argument("--pub", required=True)
    w.add_argument("--workers", type=int, default=15)
    w.add_argument("--limit", type=int, help="only ~N units (whole documents), for a trial")
    w.add_argument("--model", default="models/gemini-3.5-transcribe-live", help="Gemini Live ASR model for rewrite")

    a = sub.add_parser("align", help="CTC forced alignment per unit -> clips_<pub>.parquet")
    a.add_argument("--pub", required=True)
    a.add_argument("--rewritten", action="store_true", help="use rewrite output where available")
    a.add_argument("--limit", type=int, help="only the first N audio files (or the rewritten sample)")
    a.add_argument("--short-mix", type=float, default=P.SHORT_MIX_PER_TYPE,
                   help="fraction of normal clips added per word/bigram/trigram")
    a.add_argument("--no-shorts", action="store_true", help="disable short n-gram mixing")

    r = sub.add_parser("report", help="yield / score / overlap statistics")
    r.add_argument("--pub", required=True)
    r.add_argument("--min-score", type=float, default=P.DEFAULT_MIN_SCORE)
    r.add_argument("--dedupe-against", help="JSONL of existing transcripts to measure overlap with")
    r.add_argument("--dedupe-field", default="text")

    p = sub.add_parser("push", help="filter, dedupe, shard and push to a Hugging Face dataset in one commit")
    p.add_argument("--repo", required=True, help="HF dataset repo id, e.g. user/my-dataset")
    p.add_argument("--pubs", required=True, help="comma-separated, e.g. nwt,lff,mwb")
    p.add_argument("--start-shard", type=int, default=0)
    p.add_argument("--delete-from", type=int, help="also delete existing data/train-NNNNN shards >= this index")
    p.add_argument("--min-score", type=float, default=P.DEFAULT_MIN_SCORE)
    p.add_argument("--rows", type=int, default=300, help="rows per shard")
    p.add_argument("--dedupe-against", help="JSONL of transcripts already in the dataset; overlapping clips dropped")
    p.add_argument("--dedupe-field", default="text")
    p.add_argument("--private", action="store_true")
    p.add_argument("--dry", action="store_true")

    s = sub.add_parser("hf-shorts", help="add mixed short n-gram clips to an existing HF speech-text dataset")
    s.add_argument("--repo", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--ipa-repo", help="HF dataset with phoneme columns keyed by id")
    s.add_argument("--ipa-lang", help="africa-g2p fallback language code")
    s.add_argument("--ipa-model", help="audio-to-IPA model, e.g. changelinglab/PhoneticXeus")
    s.add_argument("--mix", type=float, default=P.SHORT_MIX_PER_TYPE)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--device", default="cuda:0")

    q = sub.add_parser("push-parquet", help="shard and push an existing parquet to a HF dataset")
    q.add_argument("--parquet", required=True)
    q.add_argument("--repo", required=True)
    q.add_argument("--rows", type=int, default=300)
    q.add_argument("--min-score", type=float, default=0.0)
    q.add_argument("--delete-from", type=int)
    q.add_argument("--private", action="store_true")
    q.add_argument("--dry", action="store_true")

    args = ap.parse_args(argv)
    cfg = P.Config(data_dir=Path(args.data_dir), lang=args.lang, wol_lang=args.wol_lang,
                   wol_rsconf=args.wol_rsconf, wol_lp=args.wol_lp, language_name=args.language_name,
                   dialect_examples=args.dialect_examples, device=args.device)
    if args.cmd == "harvest":
        y0, y1 = (int(x) for x in args.years.split("-"))
        P.cmd_harvest(cfg, args.pub, (y0, y1))
    elif args.cmd == "rewrite":
        cfg.rewrite_model = args.model
        P.cmd_rewrite(cfg, args.pub, args.workers, args.limit)
    elif args.cmd == "align":
        P.cmd_align(cfg, args.pub, args.limit, args.rewritten, args.short_mix, not args.no_shorts)
    elif args.cmd == "report":
        P.cmd_report(cfg, args.pub, args.min_score, args.dedupe_against, args.dedupe_field)
    elif args.cmd == "push":
        P.cmd_push(cfg, args.repo, args.pubs.split(","), args.start_shard, args.delete_from, args.min_score,
                   args.rows, args.dedupe_against, args.dedupe_field, args.private, args.dry)
    elif args.cmd == "hf-shorts":
        S.add_hf_shorts(args.repo, Path(args.out), ipa_repo=args.ipa_repo, ipa_lang=args.ipa_lang,
                        mix=args.mix, limit=args.limit, device=args.device, ipa_model=args.ipa_model)
    elif args.cmd == "push-parquet":
        S.push_parquet(Path(args.parquet), args.repo, args.rows, args.min_score,
                       args.delete_from, args.private, args.dry)


if __name__ == "__main__":
    main()
