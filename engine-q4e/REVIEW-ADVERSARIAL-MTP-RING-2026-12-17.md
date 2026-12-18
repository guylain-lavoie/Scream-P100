# Adversarial review — MTP draft KV window ring (2026-12-17)

Scope: uncommitted working-tree changes on branch `gtx1080ti-iq3xxs` at HEAD `54507b7`:
`engine-q4e/src/q4e.cu`, `engine-q4e/src/q4e_win.cuh`, `engine-q4e/src/q4e_pf_read.cuh`,
`docs/Q4E.md`, and the new `engine-q4e/tests/test_mtp_ring.cu` (`Q4E_MTP_WINDOW` draft KV ring,
default 32,768 positions, `0` = full context).

Panel: 3 read-only reviewers — A) ring kernels and launch wiring (`q4e_win.cuh` + call sites),
B) host lifecycle, memory, slots, reader and checkpoint integration (`q4e.cu`, `q4e_pf_read.cuh`),
C) unit test and documentation (`test_mtp_ring.cu`, `docs/Q4E.md`) — plus parent adjudication
against the source. Static review only; no GPU/model runs (local LLM was busy), no files modified.

Result: **1 Critical (test-only), 0 Hard, 1 Medium, 4 Low, 4 Nice-to-have**.
No production kernel arithmetic or indexing defect was confirmed; the ring math, launch wiring,
allocation/slot sizing, prompt-read skip geometry and target-path independence verify clean.
The Critical is a broken test helper that prevents the new test from running at all; the Medium is a
draft-only checkpoint/rewind lifecycle gap (target output remains exact).

## Critical

### 1. `test_mtp_ring.cu` cleanup helper recurses infinitely instead of freeing
(`engine-q4e/tests/test_mtp_ring.cu:57-59`)

```cpp
static void cf(void* p) {
    if (p) cf(p);
}
```

Trigger: first non-null cleanup (`cf(rK2)`, around line 217). The call recurses/stack-overflows
(or becomes an infinite loop) instead of calling `cudaFree`, so every allocation leaks and all
cases after the first `k_idx_kp` sub-test (`test_idx_score_sel`, attention, prep, all `int8` and
MS work) never run. The previously reported "0 failures in f16 and int8" cannot be true for this
file as written, and the header's "freeing every allocation" is false.
Fix: `static void cf(void* p) { if (p) CUCHECK(cudaFree(p)); }`, then rebuild and rerun both modes
when the GPU is free; keep any further test fixes below in the same pass.

## Medium

### 2. Checkpoint restore / rewind does not save or invalidate ring state; stale draft keys can
enter the live window at a lower threshold than documented
(`engine-q4e/src/q4e.cu:2442-2453` `save_hckpt`, `:2472-2491` `load_best_ckpt`, `:4933-4940`
`Served::rewind`; `engine-q4e/src/q4e_serve.cpp:1208-1212`; `docs/Q4E.md:189-192`)

Device checkpoints store recurrent states only (`save_ckpt`/`load_ckpt`), and host checkpoints
(`Q4E_CKP_EVERY`, default 65536, `each_state`) also copy recurrent states only. `rewind(p)` calls
`load_best_ckpt(p)`; restoring at position `b` after a conversation reached length `N` keeps
positions `0..b-1` without rewriting their MTP K/V, raw keys or pooled keys. But ring cells alias
positions `p + 2W` (raw/K/V, 2W cells) and pooled blocks `b + W/2` (positions `+2W`, W/2 cells).
If the old history reached `p + 2W`, those kept cells now hold the old suffix's values. Live kept
blocks at the next draft query span roughly `[b-W, b]`, so:
- rewind distance `N-b > ~W` → the oldest live kept blocks are stale (partial window);
- `N-b > ~2W` → the whole kept live window is stale;
- the stale kept positions stay live for up to ~W new tokens, until they age out of the window
  (new positions write fresh cells from `b` onward; they do not re-pass the old 200k positions).

Consequence: drafter attends to valid old activations from the wrong positions; target answers
remain exact (target cache is linear and untouched), but draft acceptance/throughput can drop.
The docs caveat says only "more than `2 × window`" — sufficient for a fully stale window but
overstated as the onset. (Reviewer C's note that the docs example "200k→60k" is a 40k rewind is
an arithmetic error: 200000 − 60000 = 140000 > 2W = 65536. The example itself satisfies the
stated condition; the threshold wording is still wrong because staleness starts around W, and
"until the conversation passes those positions again" is also wrong.)
Fix options: (a) snapshot ring K/V, pooled keys and mapped-host raw keys with checkpoints (device
and host; default ring is ~36 MB/card K+V + 4 MB pooled with int8 K/V, ~67 MB/card + 4 MB with
f16, plus ~17 MB/card mapped host raw keys); (b) on restoring a checkpoint that could alias,
clear/invalidate the MTP ring and suppress drafting until it is overwritten/recomputed; or
(c) keep the current behavior as an explicit documented limitation (no crash/wrong target token)
but fix the threshold/recovery wording. Prefer (a) or (b) before treating the ring as
branch-safe; at minimum correct `docs/Q4E.md:189-192`.

Adjudication note: Reviewer A marked checkpoint/rewind "clean". That conclusion is overturned:
A checked stale cells beyond `ck_pos` but not old suffix positions `p + 2W` overwriting kept
prefix cells; parent traced `save_hckpt`/`load_best_ckpt`/`rewind` and the ring masks and confirms
Reviewer B's finding.

## Low

### 3. Default window is validated and allocated even when drafting is disabled or QSA/attn3 is off
(`engine-q4e/src/q4e.cu:2092-2109`, `:2114-2133`, `:2170-2199`)

`Q4E_MTP_WINDOW` defaults to 32768; with `0 < w < MAXPOS` the ring activates whenever the MTP
layer is loaded, regardless of `--spec 0`/drafting off or `Q4E_OFF=qsa`. Consequences:
`Q4E_OFF=qsa` with context > 32768 now throws at load unless `Q4E_MTP_WINDOW=0`; a model with an
MTP layer lacking the QSA indexer throws even if no drafter is used; otherwise ~36 MB/card
(int8) or ~67 MB/card (f16) K+V plus 4 MB pooled and ~17 MB mapped host raw keys are reserved
for an unused ring.
Fix: when `Q4E_MTP_WINDOW` is unset, auto-disable (ring = 0) unless MTP drafting is requested, or
at least auto-disable for `off("qsa")`/missing indexer and reject only when the user explicitly
set a nonzero window; gate allocation on the same condition. If keeping current behavior,
document that `Q4E_MTP_WINDOW=0` is required with `Q4E_OFF=qsa`/no-indexer models.

### 4. Prompt reader still runs `res_own` on chunks whose MTP cache work is skipped
(`engine-q4e/src/q4e_pf_read.cuh:1049-1054` vs `:885`, `:1056-1061`)

When `mtp_here` is false (ring skips chunks whose pair blocks are all older than the draft's
live window), `h_memb`/`mtp_kv` are skipped, but `if (mtp) res_own(h, hlen[h])` still runs.
`res_own` copies the other card's residual rows over P2P and records/waits events for both
halves. At profile `Q4E_PF_CHUNK=1024` (`D=8192`, 2 halves of 512, 256 rows each card) that is
~8.4 MB per half, ~16.8 MB per card per skipped chunk — about 2.7 GB per card over the ~163
skipped chunks of a 200k read at W=32768, plus event overhead, for data no MTP kernel will read.
Target output is unchanged.
Fix: change line 1053 to `if (mtp_here) res_own(h, hlen[h]);` (or skip residual exchange when
`mtp_here` is false); verify `take_own`/next-chunk dependencies.

### 5. Parked/adopted prompt that diverges at the first new token leaves one stale MTP pair
(`engine-q4e/src/q4e.cu:3999-4010`, `:4123-4131`, `:4150-4170`, `:5147-5194`, `:4956`, `:5293-5305`;
pre-existing boundary behavior, also applies to linear MTP cache)

Parked conversation has `L` tokens; a new prompt matches all `L` then supplies a different token
at position `L` (or continues a parked conversation after an earlier next-token guess). Adoption
keeps the prefix, `rewind` returns `L` (or checkpoint), and the prompt reader writes MTP pairs
from position `pos0 + 1` (`Chunk::mtp_kv` writes `pos0 + 1 .. pos0 + T`). The pair at position `L`
is never rewritten; if the old conversation/draft wrote a pair there (different token), it stays
in the drafter's live window for up to ~W positions. Target exact, draft-only quality loss.
Fix: when adopting/continuing a prefix under MTP, recompute/overwrite the pair at position `L`
with the actual token `ids[L]` (hook the pending-pair/`catch_up` path) before drafting; also note
in docs that this boundary behavior predates the ring.

### 6. Test coverage and docs/header claims overstate MS and wrap coverage
(`engine-q4e/tests/test_mtp_ring.cu:12-16`, `:244-419`, `:616-625`, `:669-671`; `docs/Q4E.md:193-197`)

- Header ("the multi-slot (MS) paths with `SPtr::ring`") and docs ("multi-slot rows") imply full
  MS coverage, but exercised MS paths are only `k_idx_score_w<true>`, `k_idx_sel<true>`,
  `k_w_attn3<false,true>` and `k_w_attn3c<true>`. Untested engine-used MS paths:
  `k_idx_kp<true>`, `k_idx_prep<true>`, `k_w_attn_prep<true>`, `k_w_attn3p<false,true>` (default-on
  `a3p`), and MS sparse/wrapped lists. All kernel tests use W=4096, none W=32768.
- `test_idx_score_sel` writes blocks `0..2037` with `BCELLS=2048`; `ring_blk_cell` is the
  identity, so score/select never crosses a pooled-block wrap. Only `test_idx_kp` wraps Kpool.
- No tests for: prompt-reader `mtp_keep_b`/`mtp_here` skip; `pfc >= 2*ring-2` guard; rewind stale
  nonzero cells; park/copy_slot ring sizing; non-`_w` ring path (engine uses only `_w`);
  `k_w_attn_prep` V bytes (only K compared); host helper copies `h_blo` instead of device
  `qsa_blo`/`ring_pos_cell`/`ring_blk_cell` (only `qsa_ring_tiles` is product code); MS attention
  test fills linear `lKa/lVa/lKb/lVb`/`dl` that are never read; test exits 0 when no CUDA device.
Fix: either add the MS/a3p/sparse/wrapped/W=32768, block-wrap-select, reader-skip and guard cases,
or narrow the header/docs claims to the tested set; dispose of or use the dead MS buffers; return
nonzero if CUDA init fails.

### 7. Documentation defaults, validation wording and live-window precision
(`docs/Q4E.md:171-172`, `:175-176`, `:177-186`, `:193-197`, `:493`; `engine-q4e/src/q4e_win.cuh:3590`)

- "a load with the default prints `q4e: MTP ring: ...`" is false for plain `q4e`: compile
  default `MAXPOS = Q4E_MAXPOS = 32768`; default `Q4E_MTP_WINDOW=32768` is not `< MAXPOS`, so ring
  stays 0/linear and no line prints unless `Q4E_CTX`/`--max-context` > 32768 (serve default
  `max_ctx = 262144` at `q4e_serve.hpp:171`) or the window is set below the context.
- `values >= MAXPOS stay linear` should state that `0`/power-of-two `>=4096` is validated first
  (`q4e.cu:2096-2100`) and `MAXPOS` comes from `Q4E_CTX`, `--max-context` (serve), or the build
  default — not only `--max-context`.
- "keeps its last 32,768 positions"/"last W positions" is up to W−3..W depending on `r % 4`:
  `qsa_blo = (r>>2)-(ring>>2)+1`, `nv=(r+1)>>2`, so `nv-blo = W/4-1` complete blocks plus 1..3
  tail positions; only `r%4==3` gives exactly W/4 blocks = W positions. Code is consistent and
  conservative; wording in docs and `q4e_win.cuh:3590` should say "the last `W/4` complete blocks
  plus the incomplete tail (W−3..W positions)".
- "implements item 2 of Basalt v0.7.3's feature list" is an external reference not verifiable
  from this repo; keep only if sourced from the user's Basalt list (it was the feature brief), or
  soften.
Fix: correct these sentences/comment in the docs pass.

## Nice-to-have

8. **pfc guard fires when no prompt reader exists** (`engine-q4e/src/q4e.cu:2158-2163`): with
   `Q4E_MTP_WINDOW=4096`, `Q4E_PF=0` and `Q4E_PF_CHUNK=8190..8192` (or drafting off) load throws
   even though `make_reader` is never used; the guard also uses the env/default `pfc`, not the
   actual auto/chosen `TM`. Restrict the check to the actual reader/chunk that writes MTP pairs
   (or reject only if the reader will exist); low impact.

9. **Dense-token rejection happens after `alloc_kv`** (`engine-q4e/src/q4e.cu:2046-2048` with
   `:2025-2026`): `Q4E_WIN=0` plus an explicit small ring throws only after heavy KV/ring
   allocation. Move the `mtp_ring && dense_token` check beside the other pre-allocation
   validation.

10. **Kernel launch/comment nits** (`engine-q4e/src/q4e_win.cuh:2434`, `:2600-2633`):
    `qsa_ring_tiles = ((ring>>2)+63)/64 + 3` launches one more block than the max needed for
    `T<=16` (~`W4/64 + 2`); harmless early-exit block, optional reduce. `k_idx_score` carries a
    ring parameter the engine never launches with a nonzero ring (ring uses `k_idx_score_w`);
    latent untested path only — drop the parameter or cover it if it becomes reachable.

11. **Reference attribution** (`docs/Q4E.md:172`): Basalt v0.7.3 "item 2" is external; if the
    public branch should stand alone, note it as the feature brief rather than a verified upstream
    item (see item 7).

## Verified clean (no defect found)

- Ring helpers/masks and kernel math: `qsa_blo`, `qsa_ring_tiles`, `ring_pos_cell` p&(2W−1),
  `ring_blk_cell` b&(W/2−1), live-block span < W/4 < W/2 and tail handling; min ring 4096 gives
  >512 live blocks so `k_idx_sel` assert is satisfied; early returns coincide with dense prefix.
- Key writes: `idx_kp_token`/`k_idx_kp`/`k_idx_kpq` raw/pooled cell mapping, pooled block
  completion for `p>=pos0` reading input keys (no intra-launch raw race), absolute position 0
  zeroing only (position 2W uses cell 0 legitimately), MS offsets/per-slot rings; prompt-chunk
  skip keeps blocks >= `qsa_blo(first post-read MTP r)` plus tail with same-stream ordering;
  `pfc >= 2*ring-2` guard conservative.
- Score/select: `k_idx_score_w` single/MS/LP staged Kpool load and live condition match
  `k_idx_sel`; tile bounds, shared-memory sizes, `sc`/group-max/dump paths in bounds;
  `k_idx_sel` histograms only `blo..nv-1`, ascending/tie/radix/tail/`pln`, per-row positions.
- Attention/prep: `k_w_attn3`/`k_w_attn3p`/`k_w_attn3c`/`k_w_attn_prep` map via `kv_pos_cell`,
  zero p==0, handle dense/sparse/int8/f16/f32 and MS per-slot ring; two-tier `bt`/`rl` paths are
  never entered for ring layers (`alloc_kv` skips tier allocation, `KvTier` defaults zero).
- Launch wiring: ring only on MTP layers (`target L.kt.ring == 0`), correct `lring`/grid/smem
  in `enqueue_wpart` branches, validation rejects ring with dense/off qsa/off attn3/no indexer;
  values 0 or `>=MAXPOS` linear.
- Allocation/slots/copy/park: `mtp_pool_b`, `slot_b`, `slot_bytes`, `setup_slots` SPtr/MS ring,
  `copy_slot`/`each_slot_buf`/`set_slot_images`/`park_slot` min sizing
  `min(2ring, ctx+1)` cells / `min(ring/2, ctx/4+1)` blocks match buffers; host copies ring-aware.
- Prompt reader geometry `mtp_keep_b = max(0, ((pos0+n+1)>>2)-(ring>>2)+1)` matches
  `qsa_blo` at the final draft query; live chunks ordered on `en.k[c].st`.
- Target path unchanged; ring only read by drafter.

## Fix status (17 Dec 2026)

All findings were addressed in the working tree; GPU validation is pending the local LLM becoming free (static
inspection and CPU-only compilation only). `test_mtp_ring.cu` recompiled cleanly (nvcc 12.8, sm_61, exit 0); q4e rebuilt
exit 0 (`engine-q4e/build/q4e`, log `/home/guylain/.claude/jobs/5dee24eb/tmp/build_mtp_ring4.log`).

- 1 (Critical): fixed `cf` to `CUCHECK(cudaFree(p))`. Test binary recompiles cleanly; both f16/int8 runs pending.
- 2 (Medium): ring K/V, raw keys and pooled keys are now snapshotted with device (`Card::ring_ck`, allocated in
  `alloc_kv` and reserved in `fit_cap`) and host (`HostCkpt::r`, `Q4E_CKP_EVERY`) checkpoints together with the last
  target residual row (`tail_h`/`tail_ck`, `HostCkpt::th`, `q4e.cu` `each_ring`, `save_ckpt`/`load_ckpt`,
  `save_hckpt`/`load_best_ckpt`); `load_best_ckpt` restores both. Prompt-reader `mtp_keep_b` now covers the read end,
  the device checkpoint position and the first host checkpoint the read leaves, so restored ring snapshots are complete.
  Docs rewritten with exact checkpoint costs and no stale-rewind caveat.
- 3 (Low): default validation/activation now requires drafting requested (`mtp_wanted`), an MTP attention layer with the
  QSA indexer, QSA/attn3 on and window graphs; drafting off/no MTP attention auto-disables the ring (default or
  explicit); explicit values with drafting on but missing indexer or `Q4E_OFF=qsa`/`attn3` are rejected. Docs updated.
- 4 (Low): `res_own` only runs when `mtp_here`; when residual columns are skipped on the hcsplit path, a single last-row
  P2P copy still feeds the tail snapshot. Target output unchanged.
- 5 (Low): added per-slot/checkpoint/parked target residual tail tracking (`tail_h`, `tail_ck`, `Parked::tail`,
  `copy_slot`, `reset_slot`, `move_engine`), tail capture in windows/commits/readers, and `Served::fix_boundary_pair`
  called in `prefill` and `read_in_slot` to recompute the MTP pair at a kept-prefix boundary with the prompt's actual
  token; the fix applies to linear MTP caches too and is documented.
- 6 (Low): narrowed test header/docs claims to the tested set, removed dead linear MS attention buffers (a residual
  unused `dl` was removed in R2), added nonzero return on no CUDA device, `qsa_ring_tiles` exact-bound checks, and moved
  `test_idx_score_sel` across the pooled-block wrap (`NBLK=3100`, `r0=12272`). Untested engine paths are listed in
  `docs/Q4E.md`; GPU rerun pending.
- 7 (Low): docs and `KvTier::ring` comment now state the live window as W/4 complete blocks plus incomplete tail
  (W−3..W), the `MAXPOS` sources and default-limitation, validation/activation rules, and the Basalt brief attribution
  was softened; settings row updated.
- 8 (Nice): `pfc` guard now applies only when prompt prefill is on (`Q4E_PF != 0`).
- 9 (Nice): dense-token rejection moved before the ring/K-V allocations.
- 10 (Nice): `qsa_ring_tiles` reduced to `((ring >> 2) + 63) / 64 + 2`; `k_idx_score`'s unused ring parameter removed.
- 11 (Nice): Basalt attribution softened in `docs/Q4E.md` and test/header wording.
