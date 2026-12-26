<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `npu-benchmarks`. To install and try it, follow [docs/agent-quickstart.md](docs/agent-quickstart.md).

## Repository map

- `data/*.csv`: the measurements. `docs/*.md` cite them and `assets/charts` is drawn from them.
- `data/tenstorrent-blackhole-batch.csv`: Blackhole multi-user runs and fused-kernel comparisons.
- `scripts`: chart rendering and the checks below.

## Standard commands

In the quickstart's environment:

```sh
python3 -m unittest discover -s tests           # offline: table shape, row counts, tables against CSVs
.venv/bin/python scripts/check_charts.py        # offline, about three minutes
python3 scripts/check_model_card_data.py        # online: about 1,400 Hugging Face files
```

After a change to a CSV, run `.venv/bin/python scripts/render_charts.py` on Linux x86_64 and commit the PNGs with it.

## Rules

- Never estimate or fill in a number. A row needs a measurement with its date, software version and conditions.
- When a run replaces an older one, change the CSV, the page in `docs/` and the README count together. The tests fail when they disagree.
- Name our software by release, or as "before vX.Y.Z", never by commit.
- Don't edit `data/model-card-*.csv` by hand; `scripts/build_model_card_data.py` writes them.
