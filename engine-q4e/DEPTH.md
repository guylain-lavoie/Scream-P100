# q4e windows at depth: where an attention layer's time goes, and the switches under test (6 Dec 2026)

A window of T tokens (writing, drafts) at position p pays, in each of the ten attention layers, for QSA's indexer over the
pooled keys of every earlier block of 4 positions (`nv = p / 4` blocks) and for the attention over the 2,048 selected positions.
Up to 2,051 positions the attention is dense and only the keys are made. Measured (m22b, 768k graphs, `Q4E_SKIP=attn`
differences): the ten layers together cost T1 0.64 → 1.99 ms and T2 0.74 → 2.40 ms from position 200 to 36k.

In order, on a card (`enqueue_wpart`, attention sublayer):

| Step | Kernel | Stream | Grows with depth |
|---|---|---|---|
| keys' projection, norm + RoPE, pooled keys | `bf32(idx_k)`, `k_idx_kp` | second | no |
| q's projection, norm + RoPE | `bf32(idx_q)`, `k_idx_prep` | second | no |
| scores of every visible block | `k_idx_score_w` (one read of the keys a window) | second | yes: 256 B a block and layer |
| selection of the 512 best blocks a token | `k_idx_sel` (before `SEL_DEEP` = 16,384 blocks), `k_sel_bound` + `k_sel_fin` (from there on) | second | yes |
| q k v projection, norms, K / V rows written | `bq8(wqkv)`, `k_w_attn_prep` | main | no |
| two tiers: slots for the window's blocks, selected blocks from host memory | `k_kv_claim` (third stream), `k_kv_fill`, `k_kv_copy` | main | only once the conversation no longer fits the cache (`idn` 0) |
| attention over the selected positions, combine | `k_w_attn3`, `k_w_attn3c` | main | no (2,048 positions) |

## Switches (each off by default; with all off the bits and the kernels are the base's)

All of them keep the bits: the same kernels' values, lists and sums in another order of launches or reads.

- `Q4E_SELR=1`: the one-block selection reads a token's scores once (`k_idx_selr`: thread i keeps the bits of a run of blocks, up
  to 16 or 32 a thread, the four radix passes count from registers, two scans make the lists) instead of once a pass and again
  for the lists (`k_idx_sel`). Tokens of up to `SELR_MAX` = 32,768 blocks before the deep line; past it `k_idx_sel` as before.
  The reader's one-block selection takes the same switch.
- `Q4E_SEL_DEEP=n`: the line (visible blocks) from which a window's token selects with `k_sel_*` (default 16,384; 2,048 at
  least). The lists are the same wherever the line is. For finding the cheaper side at each depth: e.g. 4096, 8192, 32768, 65536.
- `Q4E_IDX_GRID=n`: `k_idx_score_w` over a grid of n blocks instead of `MAXPOS / 256` (3,072 at 768k), each block taking tiles
  `blockIdx.x`, `+ n`, … up to the visible ones. At 768k all but the visible tiles' blocks only start and return; try 112, 224, 448.
- `Q4E_ON=idxpar`: in the long graphs the keys' half of the indexer (projection + `k_idx_kp`) on the third stream beside the q's
  half on the second, joined before the scores.
- `Q4E_ON=kvrows`: for a conversation past the K / V cache (`idn` 0). `k_kv_fill`, which runs before the attention and already
  walks the window's picks, also leaves every entry of the lists resolved: the card's row where the block has a slot (after the
  window's misses got theirs), else the position in host memory. `k_w_attn3` then reads a list's rows straight from that, the
  card's ones as in one tier, instead of looking each row up in the block table from every thread (64 threads a position and
  matrix: 131k lookups a token, each before its row's load can start). The clock's marks are made in the fill. Needs the fill first
  (`Q4E_KV_FIRST` as by default); one chat's windows only (several chats' windows and the reader as before).
- `Q4E_ON=scorep` (7 Dec): the block scores of a window of 1 to 8 tokens with `k_idx_score_p` instead of `k_idx_score_w`. The
  profile at 137k put `i:score` at 1.37 ms a T1 window, 137 µs a layer for 8.8 MB of pooled keys, about an eighth of the
  cards' bandwidth: each block staged half a tile, waited for it, scored it, and so had little in flight. `k_idx_score_p` runs a
  grid of the blocks that fit at once (`Q4E_SCOREP_GRID=n` to try others); each takes tiles `blockIdx.x`, `+ gridDim.x`, … and
  loads its next tile's 16 KB into registers while it scores the current one from shared memory (a whole tile a pass; rows and
  q heads padded against bank conflicts). The window size is the graph's, so a thread keeps exactly T dots. Every dot, score and
  group maximum is made as before: the same bits. `bench/mb_score.cu` times both kernels at 36k, 137k and 529k for T 1, 2, 4,
  8 on one card and checks every word they write.
  - 16 Dec (finding 3, long-context decode): the tile now runs on 128 threads, each thread two keys of a 64-key tile (`jlf[]`),
    sharing one q load across both keys; the keys and q rows are swizzled in shared memory (XOR by row / head) and prefetched
    as 8 × `uint4` a thread. Static shared is 16384 + 2048·T bytes (24576 B at T 4: 4 blocks an SM; 32768 B at T 8: 3).
    `gmx` still overlays `ks` after the tile's barrier when group maxima are asked for. One microbench (126k, T 4): 57.0–57.3 µs
    old vs 40.15–40.39 µs new (1.42×), all words equal; engine direct bench at 126k T 4 saw only −0.11 ms a window (20.67 →
    20.56 ms), as the score runs on the side stream beside `k_gq8` (clock-normalized kernel 63 → 55 µs). Window tokens at
    3k/2k prompts are identical; a 126k prompt run on both binaries gave the same summary (8 generated in 54 ms, 2 windows,
    drafts 5/5). Production binary rebuilt 16 Dec.
- `Q4E_ON=selfast` (7 Dec): `k_sel_fin` marks the taken blocks in a bitmap of the visible blocks and writes the lists in the
  bitmap's order with one scan, instead of gathering them and putting them in order with `sort_block` (45 steps of the whole block,
  each ending in a barrier; the selection runs one block a token, on one SM, while the rest of the card waits for it). The same
  blocks ascending: the same lists. With it, try the deep paths for all windows at depth: `Q4E_SEL_DEEP=2048` (36k's tokens on
  `k_sel_*` too, instead of the one-block `k_idx_sel` / `k_idx_selr`) and `Q4E_SEL_BOUND=0` (`k_sel_hist` + `k_sel_cand` over 64
  blocks a token instead of the one-block `k_sel_bound`). `bench/mb_sel.cu` times every path at 36k, 137k and 529k for T 1, 2, 4,
  on random scores and on scores with many ties, and checks each against `k_idx_sel`'s lists.
- `Q4E_OFF=selfu` (16 Dec, finding 6): the deep selection keeps the old pair `k_sel_bound` + `k_sel_fin<true>`; by default
  `k_sel_fused<true>` does both in one launch (group-key float-value histogram + warp-0 bin scan + exact warp select + candidate
  gather/histogram + bitmap lists, fallback `sel_pass` on overflow), the same lists. Code-size compaction for cold instruction
  fetch (2586 vs 3516 SASS instr): flush harness cold 30.5k cycles vs old pair ~37k, hot 22.3k; engine nsys k_sel_fused
  17.37 us/call vs 24.54 us old pair (-29.2%, ~0.072 ms/window, 0.37%); greedy 68k tokens identical.
- `Q4E_ON=msel,mscore` (7 Dec): the same two for several conversations' windows (`--batch`, slots). `msel`: each row selects with
  `k_idx_selq` (the `Q4E_SELR=2` kernel, the row's position from the layout) instead of `k_idx_sel`; a slot 0 row past `SELR_MAX`
  (131k positions) keeps `k_idx_sel` in a second launch. `mscore`: the scores with `k_idx_score_p<T, true>` (entry `blockIdx.y`
  over its slot's keys) instead of `k_idx_score_w<true>`, for windows of up to 8 rows. The same lists and scores (`Q4E_MULTI=4`
  over long prompts: the same files). Slot 0 at 36k beside a short slot: windows 3.6 to 4.7 % shorter.
- Tried and dropped (7 Dec): `Q4E_ON=ipri` (the indexer's stream at the highest priority, graphs by node priority: T1 -0.5 %, T4
  +1.3 %); a selection by a sample's bound and the candidates' ranks counted (the same lists, 10x slower: the count is O(n^2) on
  one SM); a bound from the threads' maxima (Strata's idea) before `k_sel_fin` (the same lists, 28.8 / 43.3 / 95.3 us at 36k / 137k
  / 529k against `selq` 22.8 / `bound` 35.4 / 49.1). The one-block selection is near its floor at about 20 us.

- 8 Dec, all exact (d14/ 32/32, 36k greedy files, `Q4E_MULTI=4` files the same), off by default:
  - `Q4E_ON=a3p`: `k_w_attn3p`, the next tile's K / V rows loaded while the current one is summed (`bench/mb_a3p.cu`: 1.10 to
    1.17x the kernel; windows at 36k -0.03 ms).
  - `Q4E_ON=rbf`: the router's rows read as BF16 when every F32 of them is one (this GGUF's are: low halves 0), 1 MB a layer
    instead of 2 (short windows -0.08 / -0.12 / -0.11 ms at T 1 / 2 / 4).
  - `Q4E_ON=ifirst`: I1's projection on the main stream before the fork (no gain: 36k T 2 -0.04, T 4 +0.06 ms).
  - `Q4E_ON=gq8w`: `k_gq8` in blocks of 16 warps for windows of 3 or more (x in shared memory left one block of 8 warps an SM at
    T 4; a row is still one warp's). Short windows T 3 / 4 / 5 -0.17 / -0.25 / -0.40 ms; with `rbf`, fresh writing with MTP 3
    (16 prompts x 128, the CLI) 160.2 / 160.3 -> 163.0 / 162.9 tok/s.
  - `Q4E_ON=bk2` (output head, 16 Dec, finding 4): the Q6_K output / drafter head's matvec (`k_bk_q6r_512<G, TT>`) for 3- or
  4-row windows. The old kernel read X through 65-float half rows (shared bank conflicts, scalar loads) and staged each KC 512
  chunk again for every group (32 barriers a block); the new one uses a 512-thread block (2 blocks an SM, 32 warps; 37,888 B
  shared at T 4), stages all K 2048 of X once (one barrier) in a padded layout (32-float half rows at 36, superblock 296, chunk
  592, token 2368) read as conflict-free 16-byte aligned float4, and takes the scales from shifts/selects of `sv` instead of
  `scb[]` local-stack spills (STACK 32 -> 0). The same g / c0 / wi order and per-lane sums: the same bits (microbench bad=0 at
  T 3 and T 4; serve greedy tokens old == new). Standalone on one card at T 4: old `k_bk_q6r<4, 4>` 1.33 ms (prod launch
  1.39-1.42 ms) -> 0.783 ms (1.69x); T 3 1.10 -> 0.757 ms. Not DRAM bound: flat read of the 222.5 MB is 0.609 ms (365 GB/s),
  loads + staging only 0.768 ms; the new kernel is within 2 % of that loads floor, the remaining ~0.17 ms over flat is the W
  access pattern (16-byte loads touching half of each 32-byte sector). Engine direct bench at position 126k against the
  pre-finding-3 binary (`q4e_f3_old`, old head): T 4 20.73 -> 19.83 ms a window (-0.90 ms, including finding 3's ~-0.11 ms),
  T 3 18.00 -> 17.49 ms (-0.51 ms). Production binary and 8081 reloaded 16 Dec. Fallback: `Q4E_OFF=bk2` uses `k_bk`, and
  `K != 2048` / `TT > 4` keep the old `k_bk_q6r` / `k_bk` paths.
  - `Q4E_ON=gq8r` (dense Q8 products, 16 Dec, finding 5): `k_gq8r<2, 2048, T, 12, 2>` for 3- and 4-row windows (else `k_gq8`).
    The old kernel preloaded all 4 chunks of weights/scales a warp, staged X with padding (36,864 B at T 4, 1 block an SM);
    the new one loops over 512-column chunks (weights/scales loaded and converted for that chunk), takes 2 rows a warp in
    12-warp blocks with X in a packed swizzled shared layout (32,768 B at T 4, 2 blocks an SM, grid 56 main / 22 side) and
    spreads the row groups evenly over the SMs; the same bits (`diff=0` T 3 / T 4 all shapes; greedy serve tokens old == new).
    Chunk loop `#pragma unroll 1`: code is 1056 SASS instr at T 4 vs 1752 unrolled (and 1080 old), because the dense product
    runs after other kernels with cold code fetch; flush test: old hot 25.5 -> cold 33.3 us, unrolled new 20.8 -> 32.8, final
    new 20.3 -> 26.1 us at M 2048. Standalone T 4 M 512 / 2048 / 4608 / 6176: old 11.3 / 25.5 / 48.3 / 59.9 -> new 8.0 /
    20.3 / 37.7 / 46.7 us (T 3 M 2048 19.9 -> 18.1). Engine direct bench at position 126k: T 4 19.77 -> 19.47 ms a window
    (-0.30 ms, -1.5 %), T 3 17.30 -> 17.22 ms (-0.08 ms); at 10k: T 4 -0.15 ms, T 3 -0.12 ms. Production binary rebuilt
    16 Dec; `Q4E_OFF=gq8r` restores `k_gq8`.
- `Q4E_TREESTAT=1` (a measurement): each MTP draft's runner-up. Fresh, MTP 3: drafts right 81-86 % by depth, the runner-up right
    in 5-8 % of the positions; one more window row costs ~2.2-2.7 ms of a ~14 ms round of 2.3 tokens, so tree drafts do not pay here.
  - Timing only: `Q4E_SKIP=iscore`, `isel`, `a3`, `deep`, `fill` (the deep path's and the fill's launches cost 0.07 and 0.04 to
    0.08 ms a window at 36k, where they have no work); `Q4E_SCDUMP=file` dumps every row's block scores (a selection from the last
    window's bound was measured with it and dropped: 15 to 50 % of the rows at 36k, 7 to 47 % at 137k, would have fallen back).
  - nvprof in the graphs (36k, T 1, an attention layer): `k_w_attn3` 36 us, `k_idx_selq` 27, `k_bbf16` 15, `k_idx_score_p` 12,
    `k_w_attn3c` 11, `k_idx_kpq` 9; the main stream waits ~56 us a layer for the indexer's chain.

## Profile of the steps (`Q4E_PROF=2`)

`Q4E_PROF=1` runs the windows' parts in turn without graphs and prints ms a window by part; `=2` adds marks inside the attention
sublayer: `a:qkv`, `a:claim`, `a:prep`, `a:fill`, `a:attn`, `a:c`, then `w_attn` (the rest: out projection and joins). The
indexer's marks `i:kproj`, `i:kp`, `i:qproj`, `i:prep`, `i:score`, `i:sel` come only where it runs in line (`Q4E_OFF=idxside`);
beside the projections its time shows as the wait in `a:fill`. `Q4E_OFF=claimside` puts `k_kv_claim` in line for `a:claim`.
Events are only recorded on the stream (no sync a mark), so the sum stays close to a window without graphs.

Since 6 Dec the profile runs at any depth (the windows take QSA's path as the long graphs do; before, without graphs the context
was at most 32,768), and the bench drops the prompt's and the warm-up's windows from it:

```bash
# ms a window of 1, 2, 4 tokens at the prompt's end, by step. Q4E_MTP stays unset (the drafter's windows launch graphs); no
# reader in this mode: the prompt goes in by windows of 16 (well over 9 min for 137k). Q4E_CTX as in the release profile, so the
# K/V cache, the tiers and the scores' grid are the ones measured
Q4E_PROF=2 Q4E_OFF=idxside,claimside Q4E_CTX=786432 Q4E_BENCH=1,2,4 ./q4e --model MODEL.gguf --prompts PROMPTS
```

The line `q4e: K/V: …` at the start gives the cache's size in positions: a conversation past it leaves the identity (`idn` 0) and
its windows read K / V through the block table from then on.

Run it with and without each switch above; the tok/s that count are the graphs' (`ab`, the depth table).
