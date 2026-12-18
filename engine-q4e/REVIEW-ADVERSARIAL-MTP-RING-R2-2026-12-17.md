# Adversarial review R2 — MTP draft KV window ring fixes (17 Dec 2026)

Second BMAD-style adversarial review of the working-tree changes for Basalt item 2 (`Q4E_MTP_WINDOW`), after the
first review's fixes. Three read-only reviewers ran in parallel, scoped to:

- **Reviewer A** — ring kernels and engine wiring (`q4e_win.cuh`, `q4e.cu` MTP path, multi-slot MTP graphs).
- **Reviewer B** — prompt reader, checkpoints, parking and tail/residual handoff (`q4e_pf_read.cuh`, `q4e.cu`).
- **Reviewer C** — unit test (`tests/test_mtp_ring.cu`) and docs (`docs/Q4E.md`) against the implementation.

Scope of review: `git diff` against `54507b7` on `gtx1080ti-iq3xxs` plus untracked `engine-q4e/tests/test_mtp_ring.cu`.
Static inspection and CPU-only builds only; no GPU/model runs (the local LLM was busy). Reviewers were read-only.
The parent session verified every finding below against the source before accepting it.

## Result summary

| Severity | Count | Findings |
|---|---:|---|
| Critical | 0 | — |
| Hard | 0 | — |
| Medium | 2 | M1, M2 |
| Low | 6 | L1–L6 |
| Nice | 5 | N1–N5 |
| Rejected / invalid | 0 | — |

All three reviewers' findings reproduced on inspection. One reviewer-B Medium was downgraded to Low by the parent
(L1), because it requires the opt-in `Q4E_PF_HCSPLIT=1/2` path and affects only draft quality. No production
target-model defect was found: every new finding affects only the MTP drafter (draft acceptance/cache state), not
target output. The first review's fixes are structurally present and compile cleanly; the remaining issues are
edge paths and doc/test precision.

**No code or doc changes were made by this review.** These findings are open for the user to triage/fix.

## Findings

### M1 — Medium — `fix_boundary_pair` for an extra slot (`k > 0`) runs the slot-0 MTP graph and slot-0 ring

- **Where:** `engine-q4e/src/q4e.cu:5789-5797` (`fix_boundary_pair`), `:4787-4818` (`mtp_window`),
  `:4691`/`:4722-4742` (`enqueue_mtp` / `capture_mtp`), `:3910-3955` (`setup_slots`), callers `:5388`
  (`read_in_slot(k, ...)`), `:5113` (slot 0 `prefill`).
- **Trigger:** ring active (`Q4E_MTP_WINDOW` between 4,096 and `MAXPOS-1`), batch slots (`--batch > 1`, extra
  engine slot `k > 0`), and a prompt read in slot `k` that resumes from a kept prefix (`kept < n`) so
  `read_in_slot` calls `fix_boundary_pair(k, kept, ids[kept])` with `tail_pos[k] == kept`.
- **Defect:** `fix_boundary_pair` copies `kc.tail_h[slot]` into the shared `kc.m_h` and then calls
  `en.mtp_window(&tok, 1, pos, &d)`. `mtp_window` launches `kc.mexec_t/mexecL_t/mexec/mexecL`, which were captured
  by `capture_mtp()` with `s_multi == 0`. Those graphs read/update slot 0's `kc.mtp` ring (`kc.mtp.Kc/Vc/Kraw/Kpool`)
  and slot-0 MTP buffers, not slot `k`'s per-slot buffers (`S.mKc/mVc/mKraw/mKpool`, reached only through the
  multi-slot `SPtr` table in `setup_slots`). Therefore:
  1. slot `k`'s boundary MTP pair is not written (its `S.mK*` ring stays stale at that block), so its drafter keeps
     using the stale pair; and
  2. the call writes slot `k`'s pair/block into **slot 0's** MTP ring cells, which can corrupt slot 0's drafter cache if
     that position falls in slot 0's live window.
- **Impact:** draft-only; target verify output is unchanged. Extra-slot prompts lose the boundary-pair fix and may
  pollute slot 0's drafts.
- **Fix direction:** either make the boundary-pair recompute slot-aware (use the multi-slot MTP graph/slot table for
  `slot > 0`, or add a one-row multi MTP helper writing through `slot k`'s `S.mK*` buffers), or for `slot > 0` use a
  dedicated single-row launch with slot `k`'s buffers/states; at minimum do not run the slot-0 graph for `slot > 0`
  (avoid corrupting slot 0), and record the limitation if extra slots are deliberately not fixed.

### M2 — Medium — Host checkpoint Kraw snapshot/restore uses `cudaMemcpyDefault` on mapped-host memory (not stream-ordered)

- **Where:** `engine-q4e/src/q4e.cu:2536-2551` (`save_hckpt`), `:2590-2598` (`load_best_ckpt`), `:2428-2443`
  (`each_ring`), `:1076-1082` (`hmapped`), `engine-q4e/src/q4e_pf_read.cuh:1139` (`save_hckpt` called right after
  `chunk()` and before `collect()`/`fin` synchronization).
- **Trigger:** ring active with the QSA indexer (`Kraw` exists), prompt read crossing a host-checkpoint multiple
  (`Q4E_CKP_EVERY`, default 65,536), and later reuse/rewind through that host checkpoint.
- **Defect:** `hmapped()` stores raw keys in mapped page-locked host memory and returns its device alias pointer.
  `each_ring` passes that pointer as `p`. `save_hckpt` copies it with
  `cudaMemcpyAsync(c.r[i] + o, p, m, cudaMemcpyDefault, kc.st)`; with `cudaMemcpyDefault`, runtime pointer attributes
  classify the mapped pointer as host memory, so the transfer is host-to-host and is not stream-ordered behind the
  chunk's GPU writes (which are still queued/running when `save_hckpt` is called). The snapshot can therefore capture
  stale or torn raw-key cells for the chunk crossing the checkpoint. The restore path (`load_best_ckpt`, `:2597`) is
  also `cudaMemcpyDefault` from pinned host to the mapped-host alias (H2H), bypassing stream ordering if any earlier
  stream work is pending.
- **Impact:** draft-only (target recurrent states and K/V host-checkpoint rows use proper D2H/H2D copies and are
  ordered). After a resume from such a host checkpoint the drafter's raw keys can be stale, hurting draft acceptance;
  no target output change.
- **Fix direction:** copy the mapped-host `Kraw` segments with explicit stream-ordered direction
  (`cudaMemcpyDeviceToHost` for save, `cudaMemcpyHostToDevice` for restore, using the device alias), or stage via a
  device/pinned buffer with an event/sync; verify the direction works with mapped host pointers on the target CUDA
  build. Keep K/V and pooled keys as ordinary device-to-host/host-to-device copies.

### L1 — Low (reviewer B rated Medium; parent downgraded) — Tail peer copy race when `hs && !mtp_here`

- **Where:** `engine-q4e/src/q4e_pf_read.cuh:1056-1064` (single-row peer copy of the last residual from card 1 to
  card 0), `:907` (`k_w_init` at the start of the next chunk), `:917` (`hs` requires `Q4E_PF_HCSPLIT=1/2` and
  `nh == 2`), `:1052-1053` (`res_own` is skipped when `!mtp_here`), `:1066-1069` (`set_tail` captures the row).
- **Trigger:** `Q4E_PF_HCSPLIT=1` or `2` (opt-in, off by default), prompt read with MTP ring active and tail tracking
  on, at least two full chunks, and a chunk where `mtp_here == false` (chunk's pairs before `mtp_keep_b`, i.e. skipped
  by the ring read).
- **Defect:** card 0 waits on event `M[1][hl]` (recorded before the copy) and issues
  `cudaMemcpyPeerAsync(b[0][hl].res + ..., b[1][hl].res + ..., k[0].st)`. Card 1's stream does not wait for that peer
  copy to finish. The reader queues the next chunk immediately (double-buffered), and card 1's next-chunk `k_w_init`
  (`:907`) can overwrite `b[1][hl].res` while card 0's peer copy is still reading it. Card 1's own `set_tail` copy is
  stream-ordered on `k[1].st`, but card 0's copy of the last row can read torn/new data, corrupting card 0's
  `tail_h` at that boundary. When `mtp_here` is true, `res_own` records `G` events after the copies and both streams
  wait on them (`q4e_pf_read.cuh:788-818`), so that path is safe.
- **Impact:** draft-only; requires opt-in `Q4E_PF_HCSPLIT`. Boundary-pair recomputation from a corrupted tail row
  affects drafts only.
- **Fix direction:** make card 1 wait for a card-0 event recorded after the peer copy (before card 1 can start the
  next chunk's `k_w_init`), or use a `res_own`-style completion event/flag for this one-row copy; alternatively capture
  the last row before allowing next chunk writes (for example, a dedicated event after the peer copy waited by both
  streams, or reuse the `res_own` path for the single row).

### L2 — Low — Duplicate MTP window at a slot-0 prompt boundary (`catch_up` then `fix_boundary_pair`)

- **Where:** `engine-q4e/src/q4e.cu:5110-5113` (`catch_up(ids[0]); const int pos0 = ...;
  fix_boundary_pair(0, pos0, ids[0]);`), `:5800-5812` (`catch_up`), `:5789-5797`
  (`fix_boundary_pair`), `:5202-5204` / `:5142-5144` (pending pair creation).
- **Trigger:** normal slot-0 prompt read where a previous prefill/commit left `pend.on` true (so `catch_up` computes
  the pending pair ending at `pos0` using `ids[0]`) and `tail_pos[0] == pos0` (also true after the preceding
  prefill/commit tail capture).
- **Defect:** `catch_up(ids[0])` already calls `mtp_window` for the last pending pair at position `pos0 = hist.size()`
  using `m_h` row (the same target residual row), computes `d0/p0`, and clears `pend.on`. Immediately afterwards
  `fix_boundary_pair(0, pos0, ids[0])` sees `tail_pos[0] == pos0`, copies `tail_h` to `m_h`, and launches the same
  1-token `mtp_window` again at `pos0`. Both write the same ring cells; the second is redundant work (and overwrites
  the same deterministic pair) on every reused/continued prompt boundary.
- **Impact:** performance only (one extra T=1 MTP layer graph launch + stream synchronization per boundary); no
  correctness change. Draft-only path either way. Boundary fix itself is still needed when `catch_up` did not run
  (e.g., after rewind/load/park reset).
- **Fix direction:** have `catch_up` report whether it already wrote the pair at `pos0` (or let `fix_boundary_pair`
  skip when `pend.on` was consumed at that exact boundary), or fold the boundary recompute into the pending-pair
  logic so only one launch happens when both conditions hold. Keep the recompute when `catch_up` is a no-op.

### L3 — Low — `k_w_attn_prep` ring test checks K only, not V

- **Where:** `engine-q4e/tests/test_mtp_ring.cu:590-613` (prep test) and header comment `:12-18`; code comment at
  `:583` says K/V rows equal the linear prep's.
- **Trigger:** always (unit-test coverage gap).
- **Defect:** `k_w_attn_prep` is launched on both `rK/rV` (ring) and `lK/lV` (linear), but the comparison copies only
  `rK`/`lK` and compares their bytes; `rV`/`lV` are filled/freed but never compared. The first-review fix status
  claimed prep cell K/V coverage.
- **Impact:** test gap only; a regression in the V write path of the ring prep kernel would not be caught.
- **Fix direction:** copy `rV` and `lV` and compare V rows at the same true positions/cells as K (and fix the comment
  or header if any wording implies V was already checked).

### L4 — Low — Dead linear `dl` buffer remains in multi-slot attention test; fix-status item 6 overstates removal

- **Where:** `engine-q4e/tests/test_mtp_ring.cu:627-628` (`float *dr = ..., *dl = ...; hcopy(...);`), `:670`
  (`cf(dr); cf(dl); ...`); `engine-q4e/REVIEW-ADVERSARIAL-MTP-RING-2026-12-17.md:230-231` (fix status item 6 says
  "removed dead linear MS buffers").
- **Trigger:** always (test hygiene/claim accuracy).
- **Defect:** `dl` is allocated, copied and freed in the MS attention test but never read by any kernel or
  comparison; the first review fix status says dead linear MS buffers were removed, which is only partially true.
- **Impact:** test noise/memory only, plus inaccurate review status.
- **Fix direction:** remove `dl` (and its `hcopy`/`cf` references) in the MS test, or use it if the test intended a
  second comparison; correct item 6 wording to match the actual change.

### L5 — Low — Settings table contradicts the activation rules for explicit `Q4E_MTP_WINDOW`

- **Where:** `docs/Q4E.md:508` (settings row: "active only when drafting is on with a QSA-indexed MTP layer, window
  graphs on, and QSA/attn3 not off (explicit values rejected otherwise)") versus `docs/Q4E.md:189-194` (long section
  correctly says drafting off or no MTP attention leaves the ring off/linear for default or explicit) and
  `engine-q4e/src/q4e.cu:2106-2121` (code auto-disables when `!mtp_wanted || !mtp_attn`; only throws for explicit
  values with drafting on but missing indexer, or `Q4E_OFF=qsa`/`attn3`; `Q4E_WIN=0` rejects any active ring).
- **Trigger:** readers of the settings table with drafting off / no MTP attention layer.
- **Defect:** the parenthetical "(explicit values rejected otherwise)" overgeneralizes: explicit values are **not**
  rejected when drafting is off or when there is no MTP attention layer; they simply leave the ring linear.
- **Impact:** documentation inconsistency only.
- **Fix direction:** change the row to mirror the section: explicit values rejected when drafting is on but the MTP
  layer lacks the QSA indexer or QSA/attn3 is off (and when window graphs are off); drafting off/no MTP attention
  disables the ring for default or explicit values.

### L6 — Low — "values ≥ the context stay linear" omits validation-first ordering

- **Where:** `docs/Q4E.md:189-190` and `:508`; `engine-q4e/src/q4e.cu:2107-2110` validates `w != 0` power-of-two
  ≥ 4096 **before** checking `w < MAXPOS`.
- **Trigger:** a value that is invalid and ≥ context, e.g. `Q4E_MTP_WINDOW=5000` with a 4,096-position context, or
  values above `CTX_MAX` (parse range check).
- **Defect:** the docs imply any value ≥ context stays linear, but invalid values are rejected first even if they are
  ≥ the context; only valid powers of two ≥ 4,096 and ≥ `MAXPOS` stay linear.
- **Impact:** documentation/operator surprise only.
- **Fix direction:** say "valid values (`0`, or a power of two ≥ 4,096) at or above the context stay linear; invalid
  values are rejected regardless of context".

### Nice findings

- **N1 — Fix-status item 9 wording (reviewer B/C).**
  `engine-q4e/REVIEW-ADVERSARIAL-MTP-RING-2026-12-17.md:237` says "dense-token rejection moved before allocations";
  the check is in `alloc_kv`/engine setup at `q4e.cu:2125`, after card/model structures are already loaded (it is
  before the ring allocation, not literally before all allocations). Reword to "before the ring/K-V allocations" to
  avoid overclaiming.
- **N2 — Prompt-chunk guard is conservative (reviewer B).**
  `q4e.cu:2185-2186` rejects `Q4E_PF_CHUNK >= 2 * ring - 2` for any ring; the actual per-launch aliasing bound may be
  slightly looser, so the guard can reject a chunk size that would not race. Harmless safety margin; keep or tighten
  with a comment if desired.
- **N3 — `park_slot(at_ckpt = true)` copies live ring rows, not `ring_ck` snapshot (reviewer B).**
  `q4e.cu:4217-4225` takes states from `kc.ck` checkpoint offsets (`cko`) and tail from `kc.tail_ck`, but passes
  non-state row buffers from the live slot (`each_slot_buf` src), including the MTP ring rows. If the live ring has
  advanced past `ck_pos` (e.g., the last-token window or later work), the parked "as read at checkpoint" ring can
  differ from the checkpoint's state/rows. Draft-only and narrow; for strict checkpoint equivalence, copy ring bytes
  from `kc.ring_ck` when `at_ckpt` (mirroring the state mapping) or document the approximation.
- **N4 — Docs "window graphs on" wording (reviewer C).**
  `docs/Q4E.md:189-191,508` equates active-ring requirement with "`Q4E_WIN != 0`"; code's activation test is
  `dense_token = (Q4E_WIN <= 0)` only (`q4e.cu:2030,2125`), while `Q4E_GRAPH=0` is a separate switch (and `q4e serve`
  rejects `!use_graph` at `q4e.cu:5913`; plain q4e with context ≤ `DENSE_MAX` may permit `Q4E_GRAPH=0` with
  `Q4E_WIN != 0`). Say "window-graph path (`Q4E_WIN != 0`; `q4e serve` also requires graphs)" for precision.
- **N5 — Test's `h_blo` is a test-local copy, not production `qsa_blo` (reviewer C).**
  `engine-q4e/tests/test_mtp_ring.cu:55` defines `static int h_blo(...)` and `test_host_helpers` exercises it; the
  production device helper is `qsa_blo` in `q4e_win.cuh:2421`. The host test cannot catch a divergence between the two
  (they currently match). Either derive the host helper from the same formula/constant or add a small device check of
  `qsa_blo` values via a kernel; low priority.

## Verified clean / not re-opened

- Ring kernel indexing and window bounds (`qsa_blo`, `qsa_ring_tiles`, live blocks `W/4 + tail`, wrap aliases)
  reviewed statically; no new arithmetic defect found.
- First-review fixes for checkpoints (`ring_ck`, `HostCkpt::r`, tail `th`, `load_best_ckpt` restore), reader
  `mtp_keep_b` computation and prompt-chunk skip predicate: structurally present and consistent, except M2 (host
  `Kraw` copy ordering) and L1 (hcsplit tail copy ordering). Target output path remains independent of ring state.
- Activation/validation logic matches the long doc section (apart from L5/L6 row precision), including
  `Q4E_PF_CHUNK` guard gated on `Q4E_PF != 0` and `dense_token` rejection.
- No GPU/unit/model validation was possible in this review; previous pending validation list still applies (rerun
  `test_mtp_ring` f16/int8, startup/invalid configs, ring vs linear >W/>2W, reader skip + host checkpoints, rewind
  >2W, boundary-pair continuation, park/multi-slot, acceptance/speed A/B).

## Fix status (17 Dec 2026)

All findings were accepted (no false positives) and fixed uncommitted on `gtx1080ti-iq3xxs` (HEAD `54507b7`).

- **M1 — fixed.** `fix_boundary_pair` routes extra slots (`slot > 0`) through `mtp_lay` with a one-slot layout
  (multi-slot graph and the slot's own `SPtr` ring/buffers); slot 0 keeps `mtp_window`.
- **M2 — fixed.** `save_hckpt` ring copies use explicit `cudaMemcpyDeviceToHost` and `load_best_ckpt` explicit
  `cudaMemcpyHostToDevice`, keeping the mapped-host `Kraw` copy stream-ordered behind the chunk's GPU writes.
  `save_ckpt`/`load_ckpt` stay `cudaMemcpyDefault` (already classified D2D/D2H/H2D).
- **L1 — fixed.** `q4e_pf_read.cuh` records `M[1][hl]` on card 1 before the card-1→card-0 tail-row copy and waits
  with `M[0][hl]` on card 1 after it, so the next chunk's `k_w_init` cannot overwrite the source row while card 0
  reads it.
- **L2 — fixed.** `catch_up` now returns `bool` (true only when it actually wrote the pair at the conversation's
  end; it also refuses when the pending rows no longer land at `hist.size()`), and `fix_boundary_pair(0, pos0,
  ids[0])` is called only when `!caught`.
- **L3 — fixed.** Prep cell test fills and compares both K and V ring vs linear rows.
- **L4 — fixed.** Removed the dead `dl` from the MS attention test (and unused `kl`); first-review report item 6
  notes the removal.
- **L5/L6 — fixed.** `docs/Q4E.md` activation section and settings row now agree (validation first, then linear if
  `W >= MAXPOS`, then activation requirements) and say "window-graph path (`Q4E_WIN != 0`; `q4e serve` also
  requires graphs)".
- **N1 — fixed.** First-review report item 9 wording is "before the ring/K-V allocations".
- **N2 — fixed.** Comment in `q4e.cu` notes the prompt-chunk guard is deliberately conservative.
- **N3 — fixed.** `park_slot(at_ckpt = true)` copies state buffers from `kc.ck` and ring buffers from `kc.ring_ck`
  (via `rko` offset map, explicit D2H), matching the checkpoint rather than the live ring.
- **N4 — fixed.** Same docs edits as L5/L6.
- **N5 — fixed.** `h_blo` in `test_mtp_ring.cu` is now `qsa_blo` from `q4e_win.cuh` (production helper).

Build/test (CPU-only; GPU/model validation still deferred while local LLM busy):
- `test_mtp_ring.cu` compiled clean with nvcc 12.8 sm_61 (exit 0).
- Full `engine-q4e/build.sh` rebuild exit 0 (`engine-q4e/build/q4e` updated; only pre-existing warnings).
- No GPU or model tests run; pending validation list above still applies.
