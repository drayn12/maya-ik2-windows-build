# Serve-mode DFly2 for maya-hy4f — notes

Patch: `maya-hy4f-dfly2-serve.patch` (39,826 bytes, SHA-256
`1b0ea30ed80ab67fd35a183e261653fc4ca87c94ae8a19b41d08ae2a982951b4`)
— a unified diff against the `hy4-flash` branch of
alesha-pro/project-maya. It adds serve-mode DFly2 speculative decoding to
the hy4f engine (the engine `maya-hy4f.exe` was built from). MTP stays the
default: with no DFly2 file given, serve behaviour is unchanged.

Revision 4 (2026-12-04): convert every stock projection to Q8_0 (see
"Revision 4" below). The rev3 build loaded the stock drafter — metadata,
five `kv_b split:` lines, `drafter shard 0 loaded (stock format)`,
`df_setup done` — then died at graph capture with
`load failed: hy4f: dfly.fuse.eh_proj.weight is not Q8_0`. Cause:
`dec_mmvq` only reads Q8_0 weights (the fork format's type), the stock
file stores **all** its projections as Q6_K, and rev3 converted only
`kv_b_proj`; the rest loaded as Q6_K with their type preserved.
`eh_proj` is just the first `dec_mmvq` weight in block order — every
other projection would have thrown the same way. Rev4 converts each
stock projection Q6_K → fp32 → Q8_0 at load, with the same verified
dequantizer and ggml quantizer the `kv_b_proj` split uses. Norms,
sinks, and the fusion gate are F32 and load as-is; `attn_k_b` /
`attn_v_b` are unchanged (byte-identical to rev3); the fork-format
branch is untouched; no decode logic changed.

Revision 3 (2026-12-04): the stock-format loader (see "Revision 3" below).
The stock drafter file now LOADS: `load_dfly_meta()` accepts the stock
`hy_v4_flash_dfly.*` keys as fallbacks, `load_dfly_shard()` accepts the
stock `model.dfly_layers.*` tensors, and the fused Q6_K `kv_b_proj` is
dequantized, split into K/V, and requantized to Q8_0. Revision 2's logging
and null-checks are preserved. The first build's binary ran fine in MTP
mode but exited silently at startup with `--dfly`; the diagnosis is in the
"Why the first build died" section, and the fix is in "Revision 3".

**Build history:** the first rev3 build (run 47270664648, 2026-12-04)
FAILED at the compile step — MSVC error C2597 ("a nonstatic member
reference must be relative to a specific object") on the five new loader
helpers in `hy4f_dfly.inc`. Cause: the helpers were declared `static`,
but the `.inc` is included *inside* the `Model` class, so `walloc`,
`T`, `up_full`/`up_cols`, and `kvl`/`Hd`/`nope`/`vh` are non-static
members that a static function cannot touch. The fix (this patch) drops
`static` from all five helpers (`dfly_deq_q6_k`, `up_dfly_q8`,
`up_dfly_kv_b`, `up_as`, `up_cols_as`), matching the file's existing
functions. The free-function stub test did not catch this — it compiles
the helpers as free functions, where `static` is harmless — so a second,
class-context stub test was added that wraps the extracted code inside a
class with the same non-static members; it reproduces the MSVC error
with the old code and compiles clean with the fix. (The rev3 patch
that resulted was 36,373 bytes; the failed first rev3 patch was
36,408 bytes. Rev4 supersedes both — size/SHA at the top.)

Revision 2 (2026-12-04): adds DFly2 load/init logging (see "Logging" below)
and a null-check fix in the drafter metadata loader (see "Null-check fix" —
a real bug, not logging).

## What changed (7 files, +336 / −32 lines total; hy4f_dfly.inc +234 / −5)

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
  names the drafter. Logging: a `drafter select:` line at serve start
  and a `dfly priming verify` line pair per DFly2 request (see "Logging").
- `src/hy4f/hy4f_dfly.inc` — rev1/rev2: logging only, plus the null-check
  fix (see below). Rev3: the stock-format loader — `load_dfly_meta`
  accepts the stock keys, `load_dfly_shard` accepts the stock tensors,
  and three new helpers convert the fused Q6_K `kv_b_proj` (see
  "Revision 3"). Rev4: two more helpers convert every other stock
  projection from Q6_K to Q8_0 at load (see "Revision 4"). No DFly2
  decode logic changed.
- `src/hy4f/hy4f.cu` — logging only: `Model::load` logs the drafter
  file open and the metadata parse result. No logic changed.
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

## Why the first build died (diagnosis, 2026-12-04)

The first build's binary ran fine in MTP mode, but with `--dfly` the
engine printed the Engram line and then exited during startup with no
error in the log. The cause is a **drafter format mismatch**, found by
reading the stock drafter file's own header:

- The stock `Hy4-Flash-Maya-XS-drafter.dfly2` (peasantsmith) carries
  metadata keys `hy_v4_flash_dfly.block_count` / `.mask_token_id` /
  `.target_index_layers` and tensors named `model.dfly_layers.*`.
- The fork's loader (`load_dfly_meta` in `src/hy4f/hy4f_dfly.inc`)
  expects keys `dfly.layer_count` / `dfly.mask_token_id` /
  `dfly.block_size` / `dfly.target_layers` and tensors named `dfly.*`
  (the format its own `scripts/dfly_to_gguf.py` would produce — that
  script is not in the branch).
- `GgufFile::get()` returns `nullptr` for a missing key, and the loader
  dereferenced it unchecked (`f.get("dfly.layer_count")->u`), so the
  first metadata read segfaulted. A segfault bypasses `Model::load`'s
  try/catch, which is why there was no `load failed:` line — only the
  Engram line (printed just before) and then silence.
- Ruled out: the binary really is the DT=6 dfly target (build log shows
  `cmake --build ... --target maya-hy4f-dfly`, and the cmake file gives
  that target `-DHY4F_DT6=1`); the drafter file is present and the right
  size (677 MB); MTP mode works, so the binary, config, and model files
  are good. The 5-layer shape itself is compatible (the stock file has
  `block_count = 5` and target layers `[25, 29, 33, 37, 41]`, exactly
  what the fork expects) — only the key/tensor *names* differ. The
  tensor names also differ, and the stock `kv_b_proj` is one Q6_K tensor
  where the fork wants separate Q8_0 `attn_k_b` / `attn_v_b`, so a pure
  rename is not enough to make the stock file load — a real converter
  (or a loader that understands the stock format) is still needed. That
  conversion is what revision 3 does, in the loader (see "Revision 3").

## Null-check fix (a real bug fix, not logging)

In `load_dfly_meta`, every `f.get("dfly.*")` is now null-checked before
use, and a missing key throws a named error instead of segfaulting.
Revision 3 keeps this: a file with neither format's keys fails at
startup with a `load failed:` line naming the missing key. With the
stock keys now accepted, that error only fires for a file that is
neither format.

## Revision 3: the stock-format loader (2026-12-04)

`load_dfly_meta()` tries the fork keys first (`dfly.layer_count`); when
they are absent it reads the stock keys instead and sets `df_stock`.
`load_dfly_shard()` then takes the stock branch, which loads every
tensor under the fork name the engine looks it up by. The fork path is
untouched — a fork-format drafter loads exactly as before.

### Metadata (stock keys, read from the real file)

| Fork key | Stock key | Value in this file |
| --- | --- | --- |
| `dfly.layer_count` | `hy_v4_flash_dfly.block_count` | 5 |
| `dfly.mask_token_id` | `hy_v4_flash_dfly.mask_token_id` | 120009 |
| `dfly.block_size` | `hy_v4_flash_dfly.num_speculative_tokens` + 1 | 5 + 1 = 6 |
| `dfly.target_layers` | `hy_v4_flash_dfly.target_index_layers` | [25, 29, 33, 37, 41] |
| `dfly.0.ffn_gate.weight` shape[1] (ffn width) | `model.dfly_layers.0.mlp.gate_proj.weight` shape[1] | 9216 |

The stock file has no `block_size` key; the block is the bonus token +
the drafts, so `num_speculative_tokens` (5) + 1 = 6, checked against
`DF_B`. The other stock metadata (head_count 32, kv_lora_rank 512,
q_lora_rank 1024, embedding_length 3072) matches the target model's
dims, which the loader already reads from the target — the drafter's
dims are validated against them, not trusted on their own (see the
`kv_b_proj` shape check below).

### Tensors (stock name → fork name the engine looks up)

Per layer `i` (`model.dfly_layers.{i}.*` → `dfly.{i}.*`):

| Fork name | Stock name | Notes |
| --- | --- | --- |
| `attn_norm.weight` | `input_layernorm.weight` | F32 [3072] |
| `ffn_norm.weight` | `post_attention_layernorm.weight` | F32 [3072] |
| `attn_q_a_norm.weight` | `self_attn.q_a_layernorm.weight` | F32 [1024] |
| `attn_kv_a_norm.weight` | `self_attn.kv_a_layernorm.weight` | F32 [512] |
| `post_attention_norm.weight` | `self_attn.post_proj_norm.weight` | F32 [3072] |
| `attn_sinks.weight` | `self_attn.learnable_sink_param` | F32 [32] |
| `xproj` (concat) | `q_a_proj.weight` + `kv_a_proj_with_mqa.weight` + `linear_gate.weight` (this shard's head rows) | Q6_K → Q8_0, ne0 3072 |
| `qproj` (concat) | `q_b_proj.weight` | Q6_K → Q8_0 [1024, 8192] |
| `attn_k_b.weight` | `kv_b_proj.weight` K half (see below) | Q8_0 [16384, 192] |
| `attn_v_b.weight` | `kv_b_proj.weight` V half (see below) | Q8_0 [8192, 512], this shard's head rows |
| `attn_output.weight` | `o_proj.weight` (this shard's head cols) | Q6_K → Q8_0 [8192, 3072] |
| `dense_gu` (concat) | `mlp.gate_proj.weight` + `mlp.up_proj.weight` (this shard's FFN rows) | Q6_K → Q8_0 |
| `ffn_down.weight` | `mlp.down_proj.weight` (this shard's FFN cols) | Q6_K → Q8_0 [9216, 3072] |

Globals (`model.dfly_layers.*` → `dfly.*`):

| Fork name | Stock name |
| --- | --- |
| `fuse.enorm.weight` | `mtp_fusion.enorm.weight` |
| `fuse.hnorm.weight` | `mtp_fusion.hnorm.weight` |
| `fuse.gate.weight` | `mtp_fusion.gate` |
| `fuse.eh_proj.weight` | `mtp_fusion.eh_proj.weight` |
| `corr.hidden_norm.weight` | `hidden_correction.hidden_norm.weight` |
| `corr.embed_norm.weight` | `hidden_correction.embed_norm.weight` |
| `corr.down.weight` | `hidden_correction.down_proj.weight` |
| `final_norm.weight` | `final_norm.weight` |
| `corr.gu` (concat) | `hidden_correction.gate_proj.weight` + `hidden_correction.up_proj.weight` |

Of the globals, `fuse.eh_proj.weight`, `corr.down.weight`, and
`corr.gu` are Q6_K in the stock file and convert to Q8_0 like the
per-layer projections; the norms and `fuse.gate.weight` are F32 and
load as-is.

Not used by the engine (left unloaded): `confidence_head.proj.weight`
and `.bias` (the stock file's confidence head; the fork has no use for
it).

### The `kv_b_proj` split

The stock `kv_b_proj.weight` is one Q6_K tensor `[512, 14336]` (GGUF
order: ne0 = 512 = `kvl`, ne1 = 14336 = `Hd * (nope + v)`). Per head
(32 heads), the rows are the `nope` (192) K rows then the `v` (256) V
rows. The engine wants two Q8_0 tensors in different layouts:

- `attn_k_b`: Q8_0 `[Hd*kvl, nope]` = [16384, 192] — **per-head
  transposed**: row `(h, j)` is head `h`'s latent `j` over the `nope`
  K dims. This is the layout `kd_absorb` reads (`qabs[t][h][j] =
  k_b[h*kvl + j] . q_nope[t][h]`), and the same layout mainline's
  `dfly2_port.py` uses (`kvb[:, :nope].transpose(0, 2, 1)`).
- `attn_v_b`: Q8_0 `[Hd*v, kvl]` = [8192, 512] — row `(h, v)` over
  the `kvl` latent dims, the layout `kd_vb_gate` reads. Same
  orientation as the stock V half (no transpose).

`up_dfly_kv_b()` does it: it checks the tensor is Q6_K and its shape
is `[kvl, Hd*(nope+v)]` against the target model's dims (a mismatch
throws a named error instead of silently producing garbage),
dequantizes Q6_K → fp32 on the host (`dfly_deq_q6_k`, transliterated
from mainline's `deq_q6_k`), splits the K/V halves, transposes K per
head, and requantizes each half to Q8_0 with ggml's own
`ggml_quantize_chunk` (the same call `up_draft_head` uses). `attn_k_b`
is uploaded whole; `attn_v_b` is uploaded for this shard's heads only,
matching the fork's `up_rows` slice.

### Revision 4: every stock projection converts to Q8_0

`dec_mmvq` (the matvec every DFly2 projection goes through) throws
unless the weight is Q8_0 — that is the fork format's type for all
projections. The stock file stores all of them as Q6_K instead, and
the rev3 stock branch loaded them with `up_concat` / `up_cols` /
`up_full`, which preserve the source type. So rev3 got all the way to
graph capture and threw on `dfly.fuse.eh_proj.weight`, the first
`dec_mmvq` call in `df_block_ops`. The other seven projection kinds
(per layer `xproj`, `qproj`, `attn_output.weight`, `dense_gu`,
`ffn_down.weight`; globals `fuse.eh_proj.weight`, `corr.gu`,
`corr.down.weight`) were Q6_K too and would each have thrown in turn.

Rev4 replaces those eight loads in the stock branch with two helpers
next to `up_dfly_kv_b`:

- `up_dfly_concat_q8` — row-concat pieces (same piece list
  `up_concat` took): dequantize each piece's rows Q6_K → fp32 with
  `dfly_deq_q6_k`, assemble, requantize with `up_dfly_q8`
  (`ggml_quantize_chunk`, the same call the `kv_b_proj` split uses).
- `up_dfly_cols_q8` — one tensor, input-column slice
  (`attn_output.weight`, `ffn_down.weight`): dequantize row by row,
  copy the slice, requantize.

Both validate the source is Q6_K and 2D, the row width is a multiple
of 256 (whole Q6_K blocks per row), pieces share one width, and
slices are in range; `up_dfly_q8` validates the output width is a
multiple of 32. A mismatch throws a named error at load instead of
producing garbage. Each converted weight logs one line, e.g.
`hy4f: dfly: q8 convert: dfly.0.xproj [9792, 3072] (Q8_0, from Q6_K)`
(rows, cols — 28 lines per shard: 5 per layer + 3 globals). The
requantization adds Q8_0 noise on top of the stock Q6_K values
(relative RMS ≈ 0.5% in the stub test — the same order as the
`kv_b_proj` conversion rev3 already shipped). `attn_k_b` /
`attn_v_b` go through the unchanged rev3 path and come out
byte-identical. The fork-format branch does not call either helper,
and the rev3 `up_cols_as` helper, whose only callers these were, is
removed.

### Verification done here (no GPU, no CUDA in the sandbox)

- **The stock file was read, not assumed.** Its metadata keys, all 87
  tensor names/shapes/types, and the `kv_b_proj` layout were dumped
  from the downloaded file (677 MB, SHA-256
  `d171d5c75b9da5aa90ff0e46824480310745e83f1813649c1fc719f039117c75`).
  `nope`/`v` were derived from the file itself (`linear_gate` rows /
  heads = 256, `kv_b_proj` rows / heads − `v` = 192), and cross-checked
  against mainline's `dfly2_port.py` (`Shape`) and the fork's kernels
  (`kd_absorb`, `kd_vb_gate`).
- **The Q6_K dequantizer is bit-exact.** The C++ `dfly_deq_q6_k` was
  compiled standalone and compared against the NumPy reference on the
  real `kv_b_proj` layer 0: **0 mismatches out of 7,340,032 values**.
- **The whole stock load was simulated.** The new `load_dfly_meta` +
  `load_dfly_shard` were extracted verbatim and run against the real
  file with stubs (no CUDA): metadata parses as
  `layers=5 mask=120009 ff=9216 stock=1 target=[25,29,33,37,41]`, all
  **74** device weights land under fork names with the right types and
  shapes (5 layers × 13 + 9 globals), no stock-named weight leaks, and
  the converted `k_b`/`v_b` are 3,342,336 / 4,456,448 bytes as
  expected. The Q8_0 roundtrip error on the converted halves is ≤0.4%
  relative (the Q8_0 quantization noise itself).
- **The revision 4 conversion was checked numerically.** The stub
  test now expects every projection to land as Q8_0 and fails if any
  Q6_K weight remains after the stock load — the exact rev3 failure
  mode. Each converted weight (layer 0 plus the globals) was
  dequantized back and compared against the fp32 reference assembled
  from the stock Q6_K tensors: relative RMS ≈ 0.0053 for all eight
  projection kinds, i.e. Q8_0 requantization noise and no assembly
  (wrong rows/cols/order) error. The sharded slices were checked the
  same way with a second load as shard 1 of 2, since at S=1 every
  slice is full-width and proves nothing. The `k_b`/`v_b` dumps are
  byte-identical to rev3, and a NumPy spot-check of `eh_proj`,
  `xproj`, and `attn_output` against an independent dequantizer
  agrees at the same relative RMS.
- **The patch applies cleanly** to a fresh `hy4-flash` checkout after
  the Windows port patch, in the workflow's order, and the resulting
  `hy4f_dfly.inc` matches the patched tree byte-for-byte; the other
  six files' patch sections are unchanged from rev3. The new code
  compiles clean in isolation with stubs (g++, `-Wall -Wextra
  -Wformat`).
- **The helpers compile in the real class context.** The first rev3
  build failed on MSVC C2597 because the helpers were `static` while
  the `.inc` is included inside the `Model` class. A class-context
  stub test (the extracted code wrapped in a class with the same
  non-static members) reproduces that error with the old code and
  compiles clean with the fix. The free-function stub test alone
  does not catch this class of error.
- **Not verified here:** the real build (the GitHub Actions run is the
  first compile), and any runtime behaviour — the drafter loading,
  drafting, and acceptance can only be proven on Seng's machine.

## Logging (new in revision 2, kept in revision 3)

All lines go to stderr with the `hy4f: dfly:` prefix (the same log file
`maya-hy4f.log` you already send). In load order:

| Log line | Proves |
| --- | --- |
| `hy4f: dfly: opening drafter file <path>` | the `--dfly` path reached the engine |
| `hy4f: dfly: parsing drafter metadata` | the file opened; metadata parse started |
| `hy4f: dfly: meta keys ok: layers=N mask=M block=B format=F` | the keys were read; `F` is `stock` or `fork` |
| `hy4f: dfly: meta ok: layers=N mask=M ffn_width=W target_layers=[...] format=F` | the whole metadata block parsed, incl. target layers |
| `hy4f: dfly: drafter file parsed (layers=N)` | `load_dfly_meta` returned |
| `hy4f: dfly: loading drafter shard 0 (layers=N)` / `... shard 0 loaded (stock format)` | the drafter weights went to the GPU |
| `hy4f: dfly: kv_b split: k_b [16384, 192] v_b [8192, 512] (Q8_0, from Q6_K)` | (stock only, once per layer) the fused `kv_b_proj` was split and requantized |
| `hy4f: dfly: q8 convert: dfly.0.xproj [9792, 3072] (Q8_0, from Q6_K)` | (stock only, rev4; 28 lines per shard — 5 per layer + 3 globals) that projection was converted from Q6_K to Q8_0; shapes are [rows, cols] |
| `hy4f: dfly: df_setup: DT=6 DF_B=6 (DT must be >= DF_B)` | the binary is the DT=6 build (DT=4 would throw here) |
| `hy4f: dfly: df_setup done (shards=N df_logits=0/1)` | the DFly2 per-shard state is allocated; `df_logits=1` means `HY4F_DFLY_LOGITS` was seen |
| `hy4f: dfly: capturing drafter graphs (shard 0)` / `... graphs captured (shard 0)` | the DFly2 CUDA graphs were captured |
| `hy4f: serve: drafter select: has_dfly=1 dfly=1 has_mtp=0 mtp=0 dfly_k=-1 spec=-1` | serve mode sees the drafter and picked DFly2 (`dfly=1`); `has_dfly=0` means the drafter never became usable |
| `hy4f: serve: dfly priming verify at N` / `... priming verify ok` | the pre-request priming verify ran (once per DFly2 request) |

Reading the next run: the LAST `hy4f: dfly:` line in the log is where it
stopped. On a successful stock load you should see, in order: `meta
keys ok: ... format=stock`, `meta ok: ... format=stock`, `drafter file
parsed (layers=5)`, then per layer five `q8 convert:` lines and one
`kv_b split:` line (28 `q8 convert:` lines in total, the last three
for the globals), then `drafter shard 0 loaded (stock format)`, then
`df_setup done`, `capturing drafter graphs (shard 0)`, `drafter
graphs captured (shard 0)`, and `drafter select: has_dfly=1 dfly=1`.
Rev3 stopped between `df_setup done` and `graphs captured` with
`eh_proj.weight is not Q8_0`; rev4 exists to get past that point. If
it stops before `meta keys ok`, the file is neither format — you will
also see a `load failed:` line naming the missing key. If it stops
after `df_setup done` but before `drafter select`, the failure is in
the graph capture or serve setup. If `drafter select` shows
`has_dfly=0`, the drafter loaded but never became usable.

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
   with the other model files, e.g. `D:\hy4-models\`. (You already
   have it there — 677 MB, confirmed complete.)
2. **Config edits** (in `E:\maya-h4f-dfy\docs\hy4-flash\hy4f-1gpu-iq2-nvme-windows-dfly.json`):
   - `"exe": "maya-hy4f-dfly.exe"` (the config names the binary; the
     launcher bat needs no change).
   - Add to `"args"`: `"--dfly", "D:\\hy4-models\\Hy4-Flash-Maya-XS-drafter.dfly2"`
     (and optionally `"--dfly-k", "auto"` — the default is already auto).
   - Add to `"env"`: `"HY4F_DFLY_LOGITS": "1"`.
   - The DFly2 version of the config is saved as
     `hy4f-1gpu-iq2-nvme-windows-dfly-with-dfly.json` (the on-disk one
     is currently the MTP-only test version).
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
   DFly2 config, and watch the `hy4f: dfly:` lines in the log (see
   "Logging" above for what each one proves). The last one is where it
   stopped. You should now see `format=stock`, 28 `q8 convert:` lines
   and five `kv_b split:` lines, `drafter shard 0 loaded (stock
   format)`, `df_setup done`, `drafter graphs captured (shard 0)`,
   and `drafter select: has_dfly=1 dfly=1`. Getting past `graphs
   captured` is what rev4 is for — rev3 died there on
   `eh_proj.weight is not Q8_0`.
2. If the drafter loads, check the log's INFO line: `INFO ...
   dfly=1 drafter=dfly2 spec_k=auto` (`dfly=0 drafter=mtp` means the
   DFly2 file was not loaded — check the `--dfly` path;
   `drafter=none` means `--spec-k 0` or `--dfly-k 0` turned drafting
   off.)
3. Run a normal agent request and watch the per-request stderr summary:
   `... drafts X of Y kept (DFly2, k N at the end), ...`
   The `DFly2` in brackets is the proof DFly2 is drafting; `X of Y`
   is its acceptance. The STAT lines show the same numbers live.
4. Compare against the MTP build on the same task: decode tok/s and
   the draft acceptance rate. MTP on your box was ~39% accepted at
   k=3; DFly2 at k=5 needs a higher acceptance to win, because each
   verify step is wider. If DFly2's acceptance is much lower, try
   `--dfly-k 3` (same width as MTP) before concluding.
5. If the server fails at startup with a DFly2 error, the first thing
   to check is that you are running `maya-hy4f-dfly.exe`, not the
   DT=4 `maya-hy4f.exe` (the DT=4 build throws on a DFly2 load). The
   new `dfly: df_setup: DT=...` log line proves which build it is.

## What is NOT verified

- **The rev4 change has not run on a GPU anywhere.** There is no GPU
  and no CUDA toolchain in the sandbox where it was written, so the
  conversion could not be run on a live server. The GitHub Actions
  build is the real compile check, and the first run on the target
  machine is the real load check. The loader was verified in
  isolation against the real file (see "Revision 3" / "Revision 4"),
  and the new code compiles clean with stubs, including in the real
  class context — but a runtime fault in the new path is still
  possible. Treat the first run as a trial.
- **No outside review of the rev3/rev4 loader in this round.** The
  DeepSeek advisor was unavailable for rev3 (ADVISOR_UNAVAILABLE: the
  local wrapper is up but the token was not available in that
  session). Rev1 was reviewed by DeepSeek with no correctness bugs
  found; rev2 added logging + null-checks only; rev3 added the stock
  loader and rev4 the projection conversion, both instead verified
  in isolation against the real file (bit-exact dequantizer, full
  stub load test, numeric conversion checks — see "Revision 3" /
  "Revision 4"). An outside review of the loader is still worth
  doing when the advisor is back, before treating the build as
  settled.
- **DFly2 acceptance on your abliterated weights is unproven.** The
  stock drafter file was trained against stock Hy4 weights; whether
  it drafts well for the abliterated set is unknown until measured.
  The acceptance rate in the log line is the verdict. A bad
  acceptance does not mean the loader is broken — it means the
  drafter does not predict your weights well.
- **No speed gain is claimed.** This patch makes the stock drafter
  load. Whether DFly2 is faster than MTP on your box depends on the
  acceptance rate and the wider verify steps, and the ~12 tok/s
  RAM-bandwidth ceiling still applies to the target model itself.
  Measure decode tok/s on the same task before concluding.
- **The priming verify is derived, not observed.** The fork's own
  `hy4f.hpp` documents `dfly()` as "After prefill, verify the
  prompt's last token alone (row 0) first", and the driver enforces
  the same thing with `--verify-tail 1`; the patch does the
  equivalent in serve mode. If the first DFly2 draft after a prompt
  misbehaves, this is the first place to look.
- The patch was written against the `hy4-flash` branch as fetched
  2026-12-04. If the branch moves, `git apply` will say so; the
  hunks are small and localised to the serve loop and the DFly2
  loader, so a rebase should be straightforward.
- No change to the serve protocol: DONE/STAT line formats and field
  order are untouched, and `speculation_modes()` in server.py only
  gains a key it previously ignored.
