# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Which Blackhole run the comparison pages and charts show for a model.

The fastest traced run whose build has a KL divergence to BF16 no worse than GGUF Q4_K_M on the same texts
(data/blackhole-kl.csv, from the model cards). Without a usable Q4_K_M value the fastest traced run is shown, and if every
build on that many chips has a higher KL, the build with the lowest KL; both are marked.
"""
import csv
import pathlib

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
NO_REFERENCE = "†"  # no usable Q4_K_M value
NONE_PASSES = "‡"  # every build on this many chips has a higher KL than Q4_K_M


def load_kl(path: pathlib.Path = DATA / "blackhole-kl.csv") -> dict[tuple[str, str], tuple[str, ...]]:
    """{(model, build): (KL, KL of Q4_K_M)}, with a third field "unusable" where the texts do not suit the model or may differ."""
    with open(path, newline="", encoding="utf-8") as f:
        return {
            (r["model"].lower(), r["build"]): (r["kl"], r["q4_k_m_kl"], *([] if r["usable"] == "yes" else ["unusable"]))
            for r in csv.DictReader(f)
        }


def pick(runs: list[dict[str, str]], kl: dict[tuple[str, str], tuple[str, ...]], model: str, chips: int) -> tuple[dict[str, str] | None, str]:
    """(run, mark). No run and no mark: the model has no traced run on this many chips."""
    name = model.lower()
    mine = [
        r for r in runs
        if r["model"].lower() == name and r["chips"] == str(chips) and r["tg128_d0_tok_s"] and "traced" in r["mode"]
    ]
    mine.sort(key=lambda r: -float(r["tg128_d0_tok_s"]))
    if not mine:
        return None, ""
    entries = {build: v for (m, build), v in kl.items() if m == name}
    if not any(v[1] for v in entries.values()):
        return mine[0], NO_REFERENCE
    # Without a usable verdict the choice stays the same and is only marked: a faster build must not move up because of that.
    unusable = any(len(v) > 2 for v in entries.values())
    compared = []
    for r in mine:
        # a build without "-packed" is the same weights before packing
        own, q4, *_ = entries.get(r["variant"]) or entries.get(r["variant"] + "-packed") or ("", "")
        if own and q4:
            if float(own) <= float(q4):
                return r, NO_REFERENCE if unusable else ""
            compared.append((float(own), r))
    if not compared:
        return mine[0], NO_REFERENCE
    return min(compared, key=lambda c: c[0])[1], NO_REFERENCE if unusable else NONE_PASSES
