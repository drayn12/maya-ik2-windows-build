# Serve-mode DFly2 for maya-hy4f — notes

Patch: `maya-hy4f-dfly2-serve.patch` (18,744 bytes, SHA-256
`cad02535d966993a37709c55774c1ee1efd4ddfac9990285f0589bf17ce43873`)
— a unified diff against the `hy4-flash` branch of
alesha-pro/project-maya. It adds serve-mode DFly2 speculative decoding to
the hy4f engine (the engine `maya-hy4f.exe` was built from). MTP stays the
default: with no DFly2 file given, serve behaviour is unchanged.

## What changed (5 files, +101 / −32 lines)

- `src/hy4f/hy4f_serve.cpp` — the serve loop gains a DFly2 draft path:
  drafter selection (DFly2 when its file was loaded, else MTP; a sampled
  request without `HY4F_DFLY_LOGITS` falls back to MTP when it was kept,
  otherwise runs without drafting), a one-token priming verify after
  prefill (DFly2 drafts read the last verify's row 0, and prefill leaves
  no such row), a DFly2 draft branch in the draft lambda (one
  `m.dfly()` call per step: bonus `nt[T-1]` at anchor `mpos+T`, from the
  last verify's row `T-1`; up to 5 drafts), the adaptive-k controller
  generalised to a 5-wide block, and all the verify/draft buffers widened
  from 4 to 6 (the bonus + 5 drafts). DraftWidth and PromptLookup are now
  MTP-only (DFly2's block is full, and it has no MTP logits). The INFO
  line gains `dfly=` and `drafter=`, and the per-request stderr summary
  names the drafter.
- `src/hy4f/hy4f_serve.hpp` — `ServeOptions` gains `dfly_k` (−1 adaptive
  1..5, 0 none, 1..5 fixed).
- `src/hy4f/hy4f_main.cpp` — `--dfly-k` now also sets `so.dfly_k` (and
  accepts `auto`, like `--spec-k`); the serve usage line lists
  `[--dfly F] [--dfly-k auto|0..5]`.
- `src/hy4f/hy4f_jacobi_probe.hpp` — benchmark-only probe arrays widened
  to 6 (a DFly2 step's width 5 would have overflowed them).
- `serve/server.py` — `speculation_modes()` reports `DFly2` from the new
  INFO `dfly=` key, so the Monitor's Speculation line shows it. Optional:
  the engine works without this change; only the Monitor label is
  affected. No other server.py change was needed — the config's `args`
  are passed to the engine verbatim, so `--dfly <file>` in the JSON
  reaches the engine, and the DONE/STAT line formats are untouched.

## How to build it (GitHub Actions, same pattern as before)

The patch applies **after** the Windows port patch, on the same
`upstream` checkout. In `build-maya-hy4f.yml`, after the
"Apply Windows port patch" step, add:

```yaml
      - name: Apply DFly2 serve patch
        run: git -C upstream apply ../maya-hy4f-dfly2-serve.patch
```

Then build the **DFly2 target, not the production one** — DFly2 needs
verify steps of 6 tokens, and the production `maya-hy4f` target is
built with DT=4 (its `df_setup()` throws on a DFly2 load). Replace the
"Build maya-hy4f" step with:

```yaml
      - name: Build maya-hy4f-dfly
        run: cmake --build upstream/build -j 4 --target maya-hy4f-dfly
```

and in the "Package artifact" step, copy `upstream\build\maya-hy4f-dfly.exe`
instead of `maya-hy4f.exe` (the binary is named after the target).
The cmake file itself already defines both targets from the same
sources; the dfly target only adds `-DHY4F_DT6=1` (~40 MB more per GPU,
a few % slower prefill / short verify steps). The dfly binary is a
superset: it runs MTP exactly as before when no DFly2 file is given,
so it can replace `maya-hy4f.exe` outright. Keep the old exe as a
fallback until the new one is proven.

## What you need first (before it does anything)

1. **The drafter file.** `Hy4-Flash-Maya-XS-drafter.dfly2` (~0.7 GB),
   listed on the peasantsmith/Hy4-Flash-Maya-GGUF model card. Put it
   with the other model files, e.g. `D:\hy4-models\`.
2. **Config edits** (in `E:\maya-hy4f\docs\hy4-flash\hy4f-1gpu-iq2-nvme-windows.json`):
   - `"exe": "maya-hy4f-dfly.exe"` (the config names the binary; the
     launcher bat needs no change).
   - Add to `"args"`: `"--dfly", "D:\\hy4-models\\Hy4-Flash-Maya-XS-drafter.dfly2"`
     (and optionally `"--dfly-k", "auto"` — the default is already auto).
   - Add to `"env"`: `"HY4F_DFLY_LOGITS": "1"`.
3. **Why the env var is not optional for you.** Your config's sampling
   temperature is 0.9, so requests are sampled. DFly2 drafts need their
   own logits for exact speculative sampling, and the engine only keeps
   them when `HY4F_DFLY_LOGITS` was set at load. Without it, a sampled
   request runs **without any drafting** (MTP is dropped when DFly2
   loads, unless `HY4F_KEEP_MTP` is set) — slower than the MTP build,
   not faster. With the var set, sampled requests draft with DFly2.
   Greedy requests (temperature 0) draft with DFly2 regardless.
   Your config also has `HY4F_SPARSE_SAMPLE: "1"`, so the sparse
   sampling path is live — the patch handles it (the DFly2 draft rows
   skip the engine's ranked shortcut, which they never populate).

## How to test it

1. Stop Strata / Ollama / Inkling as usual, start the server with the
   edited config, and check the log's INFO line:
   `INFO ... dfly=1 drafter=dfly2 spec_k=auto`
   (`dfly=0 drafter=mtp` means the DFly2 file was not loaded — check
   the `--dfly` path; `drafter=none` means `--spec-k 0` or
   `--dfly-k 0` turned drafting off.)
2. Run a normal agent request and watch the per-request stderr summary:
   `... drafts X of Y kept (DFly2, k N at the end), ...`
   The `DFly2` in brackets is the proof DFly2 is drafting; `X of Y`
   is its acceptance. The STAT lines show the same numbers live.
3. Compare against the MTP build on the same task: decode tok/s and
   the draft acceptance rate. MTP on your box was ~39% accepted at
   k=3; DFly2 at k=5 needs a higher acceptance to win, because each
   verify step is wider. If DFly2's acceptance is much lower, try
   `--dfly-k 3` (same width as MTP) before concluding.
4. If the server fails at startup with a DFly2 error, the first thing
   to check is that you are running `maya-hy4f-dfly.exe`, not the
   DT=4 `maya-hy4f.exe` (the DT=4 build throws on a DFly2 load).

## What is NOT verified

- **This patch has not been built or run anywhere.** There is no GPU
  and no CUDA toolchain in the sandbox where it was written, so it
  could not be compiled, let alone tested on a live server. The
  first GitHub Actions build is the real compile check. It was
  reviewed line-by-line against the serve loop, the driver DFly2
  loop, and the engine headers, and it applies cleanly to a fresh
  `hy4-flash` checkout — but a compile error or a runtime fault in
  the new path is still possible. Treat the first build as a trial.
- **The priming verify is derived, not observed.** The fork's own
  `hy4f.hpp` documents `dfly()` as "After prefill, verify the
  prompt's last token alone (row 0) first", and the driver enforces
  the same thing with `--verify-tail 1`; the patch does the
  equivalent in serve mode. If the first DFly2 draft after a prompt
  misbehaves, this is the first place to look.
- **DFly2 acceptance on your abliterated weights is unproven.** The
  stock drafter file was trained against stock Hy4 weights; whether
  it drafts well for the abliterated set is unknown until measured.
  The acceptance rate in the log line is the verdict.
- **The drafter filename was not re-checked here** (the model-card
  page rate-limited the fetch); confirm the exact name on the
  peasantsmith/Hy4-Flash-Maya-GGUF card before downloading.
- The patch was written against the `hy4-flash` branch as fetched
  2026-12-04. If the branch moves, `git apply` will say so; the
  hunks are small and localised to the serve loop, so a rebase
  should be straightforward.
- No change to the serve protocol: DONE/STAT line formats and field
  order are untouched, and `speculation_modes()` in server.py only
  gains a key it previously ignored.
