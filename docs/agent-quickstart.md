<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up npu-benchmarks with a coding agent

```sh
claude "Set up https://github.com/XylolabsInc/npu-benchmarks by following its docs/agent-quickstart.md"
```

Start it in an empty folder. Codex and other coding agents take the same text.

## For the agent

- Ask the user before you run the optional card check, which downloads about 1,400 files.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  OK
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Which of these NPUs runs Qwen3-4B fastest, and at how many joules per token? Cite the CSV rows."
- "Plot decode speed against power for the models I name."

Nothing here needs an NPU or root. The chart check takes a few minutes, and the optional card check downloads about 1,400 files from Hugging Face.

## Steps

No NPU is involved. The scripts read `data/*.csv` and the public Hugging Face cards. Check the host:

```sh
uname -sm                     # Linux x86_64 or Darwin arm64 (both tried)
python3 -c 'import sys; print(sys.version_info >= (3, 12))'  # True (the pinned numpy 2.5.5 needs 3.12+)
git --version                 # any git
uv --version                  # any uv; verified with 0.9.8
df -Pk . | awk 'NR==2 {print ($4 >= 1048576) ? "disk-ok" : "need 1 GiB"}'  # disk-ok
curl -sI https://huggingface.co | head -n 1  # HTTP/2 200 (only the card check needs the Hub)
```

Clone the `v0.3.0` tag and install the pinned chart wheels:

```sh
git clone --branch v0.3.0 --depth 1 https://github.com/XylolabsInc/npu-benchmarks.git
cd npu-benchmarks
uv venv .venv
uv pip install --python .venv/bin/python -r scripts/requirements-charts.txt
```

Smoke test, offline, about a second. It checks that every CSV row is complete and that the tables in the README and on the Blackhole page agree with the CSVs:

```sh
python3 -m unittest discover -s tests 2>&1 | tail -n 1
# OK
```

Chart check, offline, one to three minutes. `check_charts.py` redraws all 28 charts from `data/*.csv` into a temporary directory and compares them with `assets/charts`. On Linux x86_64:

```sh
.venv/bin/python scripts/check_charts.py; echo "exit $?"
# 28 of 28 charts byte-identical to a fresh render
# exit 0
```

The PNGs carry no timestamp or version text. On an Apple Silicon Mac, two charts come out one color level different in about 100 pixels; the check accepts that and exits 0.

Card check, online. It fetches about 1,400 card files, takes about a minute and a half and exits 1 if any row fails. Rate limits and network errors are retried; if some cards still can't be downloaded, it lists them as `NOT CHECKED` and exits 3. Each row pins its card by SHA-256 as well as by revision, so a revision that a later release squashed away is matched on `main` by the file's hash:

```sh
python3 scripts/check_model_card_data.py | grep -E '^(OK|FAIL|NOT CHECKED)'
# OK: every value appears in its source card
```

Common failures:

- `ModuleNotFoundError: No module named 'numpy'` (or `'matplotlib'`) → run the chart scripts with `.venv/bin/python`.
- `check_charts.py` exits 1 with `pixels differ (stale, re-render and commit)` → on Linux x86_64, the data changed after the last render; run `.venv/bin/python scripts/render_charts.py` there and commit the PNGs. Don't commit renders from a Mac.
- `check_charts.py` exits 3 with `bytes differ, pixels match (different encoder build)` → the venv has other matplotlib, Pillow or zlib builds; reinstall from `scripts/requirements-charts.txt`.
- `NOT CHECKED: <N> rows` and exit 3 → Hugging Face refused or dropped some downloads; run it again later, or with a token, which has a higher rate limit.
- `changed since the pin (revision <sha> squashed away); rebuild with build_model_card_data.py` → the card changed after the CSVs were built; rebuild both CSVs and commit them.
- `SKIP: <N> rows on <M> gated or private card files` → expected without a token, and the check still passes. To include them, save a token for an account with access in a file and pass `--token-file PATH` or set `HF_TOKEN_PATH`; both scripts also read `~/.cache/huggingface/token`.

Outputs:

- `assets/charts/*.png`: 28 light and dark charts, overwritten by `render_charts.py` (`--out DIR` writes elsewhere). `check_charts.py` renders into a temporary directory and deletes it.
- `data/model-card-accuracy.csv` and `data/model-card-performance.csv`: overwritten by `build_model_card_data.py`, which caches the cards in `/tmp/npu-benchmarks-cards` (`--cache DIR`).
- The card checker writes no files. On Linux, matplotlib keeps its font cache in `~/.cache/matplotlib` unless `MPLCONFIGDIR` is set.
