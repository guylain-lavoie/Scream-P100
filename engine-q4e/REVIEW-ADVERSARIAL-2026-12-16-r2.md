# Adversarial review — q4e changes since `8ab92f1` (2026-12-16, round 2)

Scope: all commits on `gtx1080ti-iq3xxs` since the previous BMAD review at `8ab92f1` (`8ab92f1..e9bdb5f`):
`c510e01` (prior-review fixes, validation, guards, tests, repack seam), `59b5e6f` (hot-kernel SASS/I-cache shrink),
`18665bf` (`read_in_slot` batch interleave + multi-slot Titan snapshot OOB fix), `52a13e2` (`k_idx_score_p`),
`c420a5c` (`k_bk_q6r_512` Q6_K head), `ca2575e` (`k_gq8r`), `b8aee59` (`k_sel_fused`), `e9bdb5f` (draft `Q4E_DRAFT_MIN_P` 0.3).
17 files, +2088/-385. Review at HEAD `e9bdb5f`.
Panel: 3 read-only reviewers (A: quant/dequant, new window/prefill kernels, QSA selection, head/dense kernels; B: loaders,
memory/lifetime, slots/Titan snapshots, repack, build; C: serving/API/batch, spec decode, drafts, CLI/env, tests) plus parent
consolidation and source re-check. Reviewers did static review only; no model/GPU execution. Parent ran read-only source checks
and `cuobjdump --dump-resource-usage` on the built binary.
Tags: `[new]` introduced/extended since `8ab92f1`; `[base]` already present at `8ab92f1`.
Prior report: `engine-q4e/REVIEW-ADVERSARIAL-2026-12-16.md`.

## Bugs

### Critical

None.

### Hard

None.

### Medium

1. `[new]` **`Q4E_MULTI` does not enforce the aggregate Titan snapshot budget; an allowed configuration throws mid-request**
   (B1; `engine-q4e/src/q4e.cu:5809, 5913-5953, 1189, 4146-4152`). Startup checks only the per-lane condition
   `KM + 1 <= titan_snap_t()` (`KM` = `Q4E_MTP`). Each lane can produce up to `KM` drafts (`d0` plus `KM-1` chain steps), and the
   multi-window planner trims only total rows (`T <= TS`) — not the snapshot count `sum(r - 1)`, which is what
   `window_lay` needs (`snapS` is sized to `titan_snap_t() - 1` rows per layer; the guard in `window_lay` throws when
   `srows > titan_snap_t() - 1`). Trigger on a Titan build, e.g. `Q4E_MULTI=2 Q4E_MTP=3 Q4E_SNAP_T=4 Q4E_DRAFT_MIN_P=0`
   (with lookup unset): two active lanes with 3 drafts each need 6 snapshots in 3 allocated rows; startup accepts it and the
   request fails late in the first such layout. At HEAD this is a clean exception, not an OOB (the guard added in `18665bf`
   catches it; before `18665bf` the same sizing was an OOB write). The debug timing paths `Q4E_MBENCH` (`:5862-5900`) and
   `Q4E_BENCH` (`:5994-6033`) can likewise throw late when given layouts/T larger than a small `Q4E_SNAP_T`. Fix: cap aggregate
   snapshots in the multi planner as it trims drafts (`sum(r - 1) <= titan_snap_t() - 1`, or fail fast at startup when the
   requested `Q4E_MULTI`/`Q4E_MTP`/`Q4E_SNAP_T` combination cannot hold the worst-case drafts), and bound/skip debug bench
   layouts above the budget.
   **Status (fixed 16 Dec, working tree uncommitted):** added `snap_rows_max()` (`q4e.cu`; Titan `titan_snap_t() - 1`, other
   builds `TMAX - 1`); the `Q4E_MULTI` planner now trims drafts until both `T <= TS` and aggregate `drafts <= snap_rows_max()`
   (with a clear error if no draft can be cut and the layout still cannot fit); `Q4E_MBENCH` validates each layout against
   prompt length, `TS`, and `snap_rows_max()` and skips oversized layouts with a message; `Q4E_BENCH` skips `T` whose `T - 1`
   snapshots exceed `snap_rows_max()`. Built `engine-q4e/build/q4e` (EXIT 0). Verification: pre-fix binary reproduced
   `q4e titan: a draft window of 6 snapshots needs Q4E_SNAP_T > 6`; fixed binary with `Q4E_MULTI=2 Q4E_MTP=3 Q4E_SNAP_T=4
   Q4E_DRAFT_MIN_P=0` completed 16 tokens each in 8 windows (drafts 18/23, 14 chain steps, no throw) and both lanes matched
   the `Q4E_MTP=0` baseline token-for-token; `Q4E_MBENCH=3,3;2,2` skipped `[3,3]` and ran `[2,2]`; `Q4E_BENCH=2,4,8` ran T 2
   and T 4 and skipped T 8 with the snapshot-limit message. 8081 unloaded before build, reloaded new binary and healthy.

### Low

2. `[new]` **`k_sel_fused` shared-memory budget guard is a duplicated magic constant with no static check** (A1; `q4e.cu:3344`,
   `q4e_pf_read.cuh:314`, `bench/mb_sel.cu:133`). Each site checks `sel_nw * 4 + 35584 <= 49152` and launches with
   `sel_nw * 4` dynamic shared bytes. `cuobjdump` shows the built `k_sel_fused<true>` uses 35,520 B static shared, leaving only
   64 B of slack in the constant; there is no `static_assert` on the shared-array size and the launch is not wrapped in `CK`.
   If shared arrays grow, the guard can still pass and the launch/graph capture fails later with an invalid-configuration error
   (no silent OOB, but a late failure). Fix: define the static shared size in one place with `static_assert` (or use
   `cudaFuncGetAttributes`/`cudaOccupancyMaxActiveBlocksPerMultiprocessor` at init) and check the launch error at all three sites.

3. `[new]` **`self_warp_select` reads `arr[0]` for `n == 0`; one caller lacks the zero guard** (A2; `q4e_win.cuh:5357-5359,
   5473, 5571-5578`). The `n <= 1` fast path does `Tout = (unsigned) arr[0]`, which is valid for `n == 1` only. The second
   call site guards `if (m2_s == 0 || m2_s > 32) fallback = true;`, but the first call site passes `m_s` directly after only an
   upper-bound check. In normal logic `hit_s >= 0` implies at least one group survivor, so no trigger was found, but a degenerate
   histogram/mask would read an uninitialized shared value. Fix: treat `n <= 0` as fallback (or add `m_s == 0` to the fallback
   condition) and make the helper assert/return safely for zero.

4. `[new]` **Non-inline `repack_iq3s` / `repack_iq` definitions in a header** (B2; `q4e_repack.cuh:16, 33`). Both are ordinary
   namespace-scope functions in a header. Currently only `q4e.cu` includes the header in the engine (tests/benches are separate
   binaries), so no duplicate-symbol failure today; including it from a second translation unit in one binary would break the link.
   Fix: mark them `inline` or move the definitions to a `.cpp`.

5. `[new]` **Malformed pack-index `# align ...` header on v3 silently skips validation** (B3; `gguf_min.cpp:748-772, 849-856,
   919-921`). Header recognition requires exactly 7 tokens with `ht[0] == "#" && ht[1] == "align" && ht[3] == "pool" &&
   ht[5] == "tensors"`. A malformed line such as `#align 64 pool ...` or one with the wrong arity/keys starts with `#`, so it is
   skipped as a comment; `have_pool_hdr` stays false. v4 then throws (header required), but v3 proceeds without checking
   `dst_off` alignment, pack-pool bounds, or the declared tensor count. Shape/size and overlapping-destination-range checks still
   apply. Fix: reject malformed `#` header lines that look like align/pool headers (or require the header for all supported
   versions), rather than treating them as comments.

6. `[new]` **Unchecked `std::atof` for new env knobs** (C1/B4; `q4e.cu:5584, 5834, 6113`; `q4e_serve.cpp:1046-1047`).
   `Q4E_DRAFT_MIN_P` is parsed with `std::atof` at all three serve sites (and `Q4E_READ_SLICE_MS`/`Q4E_READ_TURN_MS` likewise):
   garbage silently parses as 0 (gate disabled), a negative value disables the gate, `inf` stops all drafts, and `NaN` makes
   probability comparisons false (no MTP drafts in the direct path, or gate behavior depending on comparison). No memory-safety
   impact, but misconfiguration is silent. Fix: one checked parser requiring a finite float in the documented range (e.g. `[0,1]`
   for `Q4E_DRAFT_MIN_P`, non-negative finite ms for read slices/turns), with a clear error.

7. `[new]` **Test coverage gaps for the new kernels and paths** (A3/C2, residual of prior #16). No committed automated tests compare
   `k_gq8r` vs `k_gq8`/old fallback or `k_bk_q6r_512` vs `k_bk_q6r`/`k_bk` (byte/word exactness was checked with scratch harnesses
   before adoption, not stored as tests); `k_idx_score_p` is covered by a scores-only bench, `k_sel_fused` only by `bench/mb_sel.cu`;
   and there are no committed tests for `read_in_slot` interleave plus final-window `il_ok` protection, Titan multi-slot snapshot
   sizing/`SNAP_T=4` guard, `decode_drafts` `D`/`W` caps, sampled BGEN `drop_draft`, or `Q4E_DRAFT_MIN_P` token invariance.
   Fix: add fixed-vector kernel equivalence tests and small serve/protocol tests for the listed paths.

### Nice-to-have

8. `[new]` `[perf only]` **Multi-slot draft chain state truncated when `read_in_slot` writes `m_out`** (B5/B6; `q4e.cu:5165-5172`).
   `read_in_slot`'s `en.mtp_lay` writes `m_out` rows for the reading slot; to avoid stale residual rows it clears `smrow[e]` for
   every other slot (`if (e != k) smrow[e] = -1;`). Those slots retain `sd0`/`sp0` (their first draft) but lose the `smrow` pointer
   needed for multi-step chaining until the next fold, so the next batch window offers at most one draft for them. Tokens are
   unaffected. Similarly `batch_drop_draft` intentionally clears one slot's draft. If worth it, preserve/restore the other slots'
   chain residuals or accept the one-window acceptance dip.

9. `[base]` `[perf only]` **`read_through_slot0` discards the prompt-end MTP draft** (C3; `q4e.cu:5215-5233`). `catch_up(first)`
   computes the prompt's last pair draft (`d0`, `p0`, `mrow`), but after `move_engine(0, k)` the code clears `sd0[k]`/`smrow[k]`
   (`:5229`) and `back()` clears slot 0's draft (`:5207`), so the reading slot starts with no draft for its first decode window.
   Tokens are unaffected; the difference is one un-drafted window versus `read_in_slot`, which keeps its `mtp_lay` draft. Fix:
   translate the `d0`/`p0`/`mrow` state to slot `k` after `move_engine` instead of deleting it.

10. `[new]` `titan_snap_t()` treats explicit `Q4E_LOOKUP=0` as lookup enabled (B7; `q4e.cu:609-616`). The condition
    `if (!e || std::getenv("Q4E_LOOKUP")) return TMAX;` returns `TMAX` whenever `Q4E_LOOKUP` is set at all, including `"0"`.
    This is safe (allocates the full `TMAX` snapshot buffer) but ignores a small `Q4E_SNAP_T` when the user explicitly sets
    `Q4E_LOOKUP=0`; parse the value (`atoi != 0`) if the intent is to reserve `TMAX` only when lookup is actually active. (Also
    note `Q4E_LOOKUP` itself uses `env_int` in the multi path, so the two parsers disagree on malformed values.)

11. `[new]` **Stale comments claim `selfu`/`selfast` are off by default** (C4; `q4e.cu:3341, 3356`). The launch comments say
    `Q4E_OFF=selfu (off by default)` and `Q4E_ON=selfast (off by default)`, but both features are on by default via
    `sel_fused_on()` / `bound_on()`/selfast defaults from earlier commits. Source-only wording issue; update comments to match
    defaults.

12. `[new]` **Debug-only assertions in new kernels** (A4; `q4e_kern.cuh:137-143`, `q4e_win.cuh:2953, 3101, 3107, 3196, 3202,
    3504, 5657`). `Q4E_CHECK` is always on, but `Q4E_ASSERT` compiles to nothing unless `-DQ4E_CHK`. The new `k_sel_fused`
    invariant `Q4E_ASSERT(tid || total == QSA_TOP, ...)` (`:5657`) and `k_idx_sel*` assertions are therefore absent in production;
    current validation/token checks passed, so no observed failure, but a future selection regression would silently emit
    short/long lists. Consider a cheap release-mode check or keep these under an explicit debug-test build target.

13. `[new]` **`k_idx_score_p` MS mode reads uninitialized q rows for `t >= T`** (A5; `q4e_win.cuh:2731-2736, 2770-2783`).
    Staging fills `T * IDX_H * IDX_D` floats (`T = mt->r[e]` in MS mode), while the compute loops run `t < TT` and read
    `q4[w]` for all template tokens; stores and `gmx` updates are guarded by `t < T` (`:2799`), so no wrong output is written,
    but the extra reads consume uninitialized shared memory (harmless on current hardware, undefined values multiplied into unused
    accumulators). Loop `t < T` in MS mode (or zero/limit staging) to avoid reading uninitialized shared memory.

## Prior review status (`REVIEW-ADVERSARIAL-2026-12-16.md`)

- **Fixed / verified by reviewers:** #1 slot-fit off-by-one; #2 loader/tensor bounds (`take_rows`/`take_cols`/`load_layer`);
  #3 MTP KV boundary in `kv_reident`/`copy_slot`; #4 `window()` position/history bounds; #5 BGEN sampled-token draft drop;
  #6 MTP pack duplicate-name rejection; #7 drafter `n >= 2`; #8 canonical load_pack header/count/kind-0/dst-range validation
  (residual malformed-v3 header, new #5); #9 `mat()` conversion documented; #10 checked CLI/env integer parsing for the
  previously listed knobs (new `Q4E_DRAFT_MIN_P` / read-timing residuals, new #6); #11 park-pool both-cards commit; #12
  `pf_bench.cu` uses `NVC` flags; #13 `Q4E_CHECK` always-on critical checks and dead staging branches removed (other
  `Q4E_ASSERT`s still debug-only, new #12); #14 dynamic `att_kh`/`qsa_vh` env evaluation; #15 `read_in_slot` interleave +
  `batch_live` `es[p] >= 0` + final-window `il_ok` (new #7 tests gap); #17 slot accounting includes per-slot/fixed buffers.
- **Partial / residual:** #16 tests improved (`test_iq_dec32` goldens/edges, `test_kv_int8` device copy tests) but new kernels
  and paths still lack committed tests (new #7); #18 future IQ dense head/out-norm types still return a clean explicit error
  (accepted; current ISTA pack unaffected); #19 `dotq`/`GS` static assertions added; #20 `xchg8` `__threadfence_system` and
  prefill shared-memory asserts added (new `k_sel_fused` guard remains magic constant, new #2); #21 MTP inject mapping verified
  unused by the output mixer and commented; #22 gguf_min hygiene mostly fixed, malformed v3 header residual remains (new #5).

## Verification

Parent re-checked in source: `Q4E_MULTI` startup check and draft loop (`q4e.cu:5809, 5913-5953`), `window_lay` snapshot guard
and `snapS` sizing (`:4146-4152, 1189`), `k_sel_fused` static arrays and `sel_nw * 4 + 35584` guards (`q4e_win.cuh:5385-5388`,
`q4e.cu:3344`, `q4e_pf_read.cuh:314`, `bench/mb_sel.cu:133`), `self_warp_select` call sites (`q4e_win.cuh:5473, 5571-5578`),
`repack_iq3s`/`repack_iq` (`q4e_repack.cuh:16, 33`), pack-index header parser and validation gates (`gguf_min.cpp:748-772,
849-856, 919-921`), `Q4E_DRAFT_MIN_P` `atof` sites (`q4e.cu:5584, 5834, 6113`), `read_in_slot`/`read_through_slot0` draft state
(`q4e.cu:5165-5172, 5207-5233`), `titan_snap_t()` (`q4e.cu:609-616`), stale comments (`q4e.cu:3341, 3356`), and
`k_idx_score_p` staging/loop.

Parent resource check on the built `engine-q4e/build/q4e` (`cuobjdump --dump-resource-usage`): `k_bk_q6r_512<4,4>` REG64
STACK0 SHARED37888 LOCAL0, `<4,3>` REG63 STACK0 SHARED28416; `k_gq8r<2,2048,4,12,2,true/false>` REG80 STACK0 SHARED0;
`k_idx_score_p` instantiations REG88-168 STACK0 SHARED18432-32768; `k_sel_fused<true>` REG32 STACK0 SHARED35520 LOCAL0.
No launch-bounds register spill was observed in these instantiations (reviewer A's spill concern is not substantiated in the
built binary). Reviewers verified exact f32 arithmetic/order and list equivalence in the new kernels; no lossy FP16 path was
introduced, and no Critical/Hard/Medium kernel correctness bug was found. No model/GPU execution was performed for this review;
previous commit validations (token hashes/benchmarks) are recorded in `NOTES.md`.
