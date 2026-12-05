"""Build token-length files for the dataset-based agent profiles.

    pip install datasets
    python prepare_workloads.py                 # all four, 2,000 examples each
    python prepare_workloads.py --only imdb wmt14

For each Fernandez et al. dataset this streams examples from the Hugging Face
Hub (no full download), tokenizes them with the model's tokenizer and writes
data/<name>.csv with columns input_tokens,output_tokens:

  imdb          router agent      input = review,              output = label (2 tokens)
  cnn-dailymail research agent    input = article,             output = highlights
  wmt14         translation agent input = German sentence,     output = English reference
  wikitext2     writing agent     input = a paragraph,         output = the next paragraph

The Azure and BurstGPT trace files already ship in data/.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from agent_energy.workloads import DATA_DIR


def _rows_imdb(ds, n):
    for ex in ds:
        yield ex["text"], None
        n -= 1
        if n == 0:
            return


def _rows_cnn(ds, n):
    for ex in ds:
        yield ex["article"], ex["highlights"]
        n -= 1
        if n == 0:
            return


def _rows_wmt(ds, n):
    for ex in ds:
        tr = ex["translation"]
        yield tr["de"], tr["en"]
        n -= 1
        if n == 0:
            return


def _rows_wikitext(ds, n):
    paras, cur = [], []
    for ex in ds:
        line = ex["text"].strip()
        if line.startswith("="):           # section heading ends a paragraph
            line = ""
        if line:
            cur.append(line)
        elif cur:
            paras.append(" ".join(cur))
            cur = []
        if len(paras) > n:
            break
    for a, b in zip(paras, paras[1:]):
        if len(a.split()) >= 20 and len(b.split()) >= 20:
            yield a, b


# name -> (hub id, config, split, row reader, fixed output length or None)
SOURCES = {
    "imdb": ("stanfordnlp/imdb", None, "test", _rows_imdb, 2),
    "cnn-dailymail": ("abisee/cnn_dailymail", "3.0.0", "test", _rows_cnn, None),
    "wmt14": ("wmt/wmt14", "de-en", "test", _rows_wmt, None),
    "wikitext2": ("Salesforce/wikitext", "wikitext-2-raw-v1", "test", _rows_wikitext, None),
}
FILES = {"imdb": "imdb.csv", "cnn-dailymail": "cnn_dailymail.csv", "wmt14": "wmt14.csv", "wikitext2": "wikitext2.csv"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="tokenizer to count tokens with")
    p.add_argument("--only", nargs="+", choices=list(SOURCES))
    p.add_argument("-n", type=int, default=2000, help="examples per dataset")
    args = p.parse_args()

    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
    except ImportError:
        sys.exit("needs: pip install datasets")
    tok = AutoTokenizer.from_pretrained(args.model)

    def count(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    failed = []
    for name in args.only or list(SOURCES):
        hub, config, split, reader, fixed_out = SOURCES[name]
        print(f"{name}: streaming {hub} {config or ''} [{split}] ...", flush=True)
        try:
            ds = load_dataset(hub, config, split=split, streaming=True)
            rows = []
            for x, y in reader(ds, args.n):
                rows.append((count(x), fixed_out if fixed_out is not None else count(y)))
                if len(rows) >= args.n:
                    break
        except Exception as err:  # network, renamed dataset, ...
            print(f"  skipped: {type(err).__name__}: {err}")
            failed.append(name)
            continue
        path = DATA_DIR / FILES[name]
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["input_tokens", "output_tokens"])
            w.writerows(r for r in rows if r[0] > 0)
        ins = sorted(r[0] for r in rows)
        outs = sorted(r[1] for r in rows)
        print(f"  wrote {path.name}: {len(rows)} rows, median input {ins[len(ins)//2]}, median output {outs[len(outs)//2]}")
    if failed:
        print(f"\nskipped {failed}; the benchmark runs the other profiles.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
