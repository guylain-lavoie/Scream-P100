#!/usr/bin/env python3
"""park_max_snap_test.py --bin BIN [--profile PROFILE | ENGINE_ARGS...] (18 Dec 2026): automated check of
Q4E_PARK_MAX_SNAP against the real engine (two GPUs and a model; no Strata server needed).

Runs q4e --serve with Q4E_PARK_MAX_SNAP 1 or 2 (default 2), Q4E_PARK_MAX_CONV (default 2, >= 2), Q4E_PARK_MIB sized
for the test and --batch 1, sends four prompts through the GEN line protocol, then checks the engine log and DONE lines:
  - conversations A and B alternate so each one's whole snapshot is parked while the other runs;
  - the third prompt is a branch from A's prompt checkpoint (four tokens after the checkpoint prefix: a changed next
    token plus three extras, so it does not duplicate A0's prompt checkpoint) so A has three parked snapshots before
    the cap trims it; with --max-snap 1 the third and fourth prompts are continuations instead, which still exceed the
    cap on every park;
  - the exact `over Q4E_PARK_MAX_SNAP` eviction sequence matches per-conversation kind preference and cap ordering
    (cross-kind newest/global-LRU variants fail; within-kind LRU and some insertion-order global variants are not
    distinguished because each trim has one candidate of each kind), and no byte-pressure `(the oldest)`,
    `(a kept ancestor)` or whole-conversation `(the oldest conversation)` line fires;
  - DONE and exactly one RESUME field validate each request, and the A/B continuation prompts reuse the exact
    surviving prefix;
  - `N parked` never exceeded 2 * Q4E_PARK_MAX_SNAP and the final count is that limit;
  - no `not parked:` line, no protected-cap overflow (`parked snapshots kept over Q4E_PARK_MAX_SNAP` or `parked
    conversations kept over Q4E_PARK_MAX_CONV`) and the engine exits 0 after QUIT.
Plain Python 3, no packages. Exit 0: pass, 1: failure.

With --profile FILE (a Strata/q4e profile JSON holding "env" and "args"): the engine is started with the profile's
env and args, with --batch dropped and --max-context (both `--opt V` and `--opt=V`) rewritten, Q4E_KV_CACHE,
Q4E_SLOT_CTX and Q4E_PARK_EXTRA_MIB overridden for the test. Extra engine args must follow `--` and are appended;
--serve, --batch and --max-context are controlled by the script. Without --profile, pass the engine's own args after
`--` (e.g. `-- --native MODEL`); the script adds --serve, --batch 1, --max-context and the park env values.
Q4E_PARK_MIB is sized from the prompt lengths and --max-conv/--max-snap with the profile's Q4E_KV_INT8 unless
--park-mib is given; --max-context bounds the request guard."""
import argparse
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--bin", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "q4e"))
ap.add_argument("--profile", default="")
ap.add_argument("--max-conv", type=int, default=2)
ap.add_argument("--max-snap", type=int, default=2)
ap.add_argument("--max-context", type=int, default=8192)
ap.add_argument("--park-mib", type=int, default=0, help="MiB a card; 0 (default) sizes it from --max-conv/--max-snap and the prompts")
ap.add_argument("--prompt-tokens", type=int, default=300, help="conversation A's prompt length; B's is 12 longer")
ap.add_argument("--timeout", type=float, default=180.0, help="seconds without engine output while waiting for READY or in a request")
argv = sys.argv[1:]
if "--" in argv:
    sep = argv.index("--")
    own, extra = argv[:sep], argv[sep + 1:]
else:
    own, extra = argv, []
args = ap.parse_args(own)   # unknown script flags (e.g. --max_conv) are rejected, not forwarded to the engine
for a in extra:
    if a in ("--serve", "--batch", "--max-context") or a.startswith(("--batch=", "--max-context=")):
        ap.error(f"engine arg {a!r} is controlled by the script (use --max-context / --batch is always 1)")


def rewrite_opts(lst):
    """Drop --serve and --batch, and rewrite --max-context in both '--opt V' and '--opt=V' forms."""
    out = []
    i = 0
    while i < len(lst):
        a = lst[i]
        if a == "--serve":
            i += 1
        elif a == "--batch":
            i += 2
        elif a.startswith("--batch="):
            i += 1
        elif a == "--max-context":
            out += ["--max-context", str(args.max_context)]
            i += 2
        elif a.startswith("--max-context="):
            out += ["--max-context", str(args.max_context)]
            i += 1
        else:
            out.append(a)
            i += 1
    return out


env = dict(os.environ)
cmd = [args.bin, "--serve"]
if args.profile:
    try:
        with open(args.profile) as f:
            prof = json.load(f)
    except (OSError, json.JSONDecodeError) as ex:
        sys.exit(f"--profile {args.profile}: {ex}")
    if not isinstance(prof, dict) or not isinstance(prof.get("env", {}), dict) or not isinstance(prof.get("args", []), list):
        sys.exit(f"--profile {args.profile}: expected an object with object 'env' and list 'args'")
    env.update({k: str(v) for k, v in prof.get("env", {}).items()})
    pargs = rewrite_opts(list(prof.get("args", [])))
    if "--max-context" not in pargs:
        pargs += ["--max-context", str(args.max_context)]
    cmd += pargs
else:
    cmd += ["--max-context", str(args.max_context)]
cmd += extra
cmd += ["--batch", "1"]
# small, deterministic test settings (the profile's large context/park budgets are overridden for the test)
if args.max_conv < 2:
    sys.exit("--max-conv must be >= 2 (the trace uses two conversations A and B)")
if args.max_snap not in (1, 2):
    sys.exit("--max-snap must be 1 or 2 (the trace is built for those caps)")
env["Q4E_PARK_MAX_CONV"] = str(args.max_conv)
env["Q4E_PARK_MAX_SNAP"] = str(args.max_snap)
env["Q4E_PARK_EXTRA_MIB"] = "384"           # pin soft-extra retention the trace expects
env["Q4E_KV_CACHE"] = str(args.max_context)
env["Q4E_SLOT_CTX"] = str(args.max_context)
env.pop("Q4E_CTX", None)


def env_on(name):
    try:
        return int(str(env.get(name, "0"))) != 0
    except ValueError:
        return False


# Auto-size the park pool: at most min(max_conv, 2) * max_snap parked snapshots coexist (plus the one being parked).
# A ~300-token snapshot is ~36 MB/card: fixed recurrent/state buffers plus ~9.6 KB a token with int8 K/V and ~15 KB
# a token with f16; 45 MB fixed and 11/17 KB a token add margin.
base_a = args.prompt_tokens
base_b = args.prompt_tokens + 12
prompt_min = base_a - 1   # the prompt checkpoint is one token shorter than the prompt
if prompt_min <= 16:
    sys.exit(f"--prompt-tokens {args.prompt_tokens} is too short (need --prompt-tokens > 17)")
# longest request: B1 = B0 + one generated token + three extra tokens; GEN allows id_count + max_new + 8 positions
max_prompt = base_b + 1 + 3
max_request = max_prompt + 1 + 8
if max_request > args.max_context:
    sys.exit(f"the longest request reaches {max_request} positions (prompt {max_prompt} + max_new 1 + 8), beyond --max-context {args.max_context}")
per_tok = 0.011 if env_on("Q4E_KV_INT8") else 0.017
need_mib = int(math.ceil((min(args.max_conv, 2) * args.max_snap + 1) * (45.0 + per_tok * max_prompt) / 1.048576)) + 16
if args.park_mib <= 0:
    park_mib = max(256, need_mib)
else:
    park_mib = args.park_mib
    if park_mib < need_mib:
        sys.exit(f"--park-mib {park_mib} is too small for {min(args.max_conv, 2)}x{args.max_snap} snapshots and {max_prompt}-token prompts "
                 f"(need >= {need_mib} MiB; omit --park-mib to auto-size)")
env["Q4E_PARK_MIB"] = str(park_mib)
env["Q4E_PARK_MIN"] = "16"                  # test prompts (--prompt-tokens > 17 checked above) always park
env["Q4E_PARK_PROMPT_MAX"] = str(max(args.max_context, max_prompt))   # keep prompt checkpoints in the trace
print(f"Q4E_PARK_MAX_CONV={args.max_conv}, Q4E_PARK_MAX_SNAP={args.max_snap}, Q4E_PARK_MIB={park_mib} MiB a card", flush=True)

log_dir = tempfile.mkdtemp(prefix="q4e-parkmaxsnap-")
log_path = os.path.join(log_dir, "engine.log")
errf = None
p = None
q = queue.Queue()
run_err = None


def pump_out():
    for l in p.stdout:
        q.put(l.rstrip("\n"))
    q.put(None)


def line(timeout):
    try:
        l = q.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError(f"no engine output for {timeout:.0f} s")
    if l is None:
        raise RuntimeError(f"engine exited (code {p.poll()}); see {log_path}")
    return l


def send(s):
    p.stdin.write(s + "\n")
    p.stdin.flush()


def gen(tokens, timeout):
    send("GEN 1 " + ",".join(map(str, tokens)))
    out = []
    resume = None
    while True:
        l = line(timeout)
        if l.startswith("ERR"):
            raise RuntimeError("engine refused GEN: " + l)
        if l.startswith("RESUME "):
            if resume is not None:
                raise RuntimeError("duplicate RESUME line: " + l)
            try:
                resume = int(l.split()[1])
            except (IndexError, ValueError):
                raise RuntimeError("malformed RESUME line: " + l)
        elif l.startswith("T "):
            try:
                out.append(int(l.split()[1]))
            except (IndexError, ValueError):
                raise RuntimeError("malformed T line: " + l)
        elif l.startswith("DONE "):
            f = l.split()
            if len(f) < 9:
                raise RuntimeError("malformed DONE line: " + l)
            try:
                generated, prompt_tokens, reused = int(f[1]), int(f[2]), int(f[8])
            except ValueError:
                raise RuntimeError("non-numeric DONE field: " + l)
            if generated != 1:
                raise RuntimeError(f"DONE generated {generated} != 1: {l}")
            if prompt_tokens != len(tokens):
                raise RuntimeError(f"DONE prompt_tokens {prompt_tokens} != {len(tokens)}: {l}")
            if resume is None:
                raise RuntimeError("missing RESUME line before DONE: " + l)
            if reused < 0 or reused != resume:
                raise RuntimeError(f"DONE reused {reused} disagrees with RESUME {resume}: {l}")
            if len(out) != generated:
                raise RuntimeError(f"got {len(out)} T token(s) for DONE generated {generated}")
            return l, out, reused
        # ignore PP/INFO lines while the request runs


prompts = []
results = []
try:
    try:
        errf = open(log_path, "w")
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, bufsize=1, env=env)
        except OSError as ex:
            raise RuntimeError(f"cannot start {args.bin}: {ex}")
        threading.Thread(target=pump_out, daemon=True).start()
        while True:
            l = line(args.timeout)
            if l.startswith("INFO") or l.startswith("PP "):
                continue
            if l.startswith("ERR"):
                raise RuntimeError("engine error before READY: " + l)
            if l.startswith("READY"):
                break
        a0 = [1000 + j for j in range(base_a)]
        b0 = [5000 + j for j in range(base_b)]
        prompts = [a0, b0]
        print(f"GEN 1/4: A {len(a0)} tokens", flush=True)
        results.append(gen(a0, args.timeout))
        print("  " + results[-1][0], flush=True)
        print(f"GEN 2/4: B {len(b0)} tokens", flush=True)
        results.append(gen(b0, args.timeout))
        print("  " + results[-1][0], flush=True)
        gen_a = results[0][1][0]
        gen_b = results[1][1][0]
        a_extra = [20000, 20001, 20002]
        b_extra = [21000, 21001, 21002]
        if args.max_snap == 1:
            # cap 1: plain continuations; every park now has to trim the conversation to one snapshot
            a1 = a0 + [gen_a] + a_extra
            b1 = b0 + [gen_b] + b_extra
        else:
            # branch A from its prompt checkpoint (one token short of A's prompt): A's checkpoint + whole snapshot
            # are both parked, and parking this branch's prompt checkpoint makes three snapshots of A before trimming
            alt = 9000 if a0[-1] != 9000 else 9001
            a1 = a0[:-1] + [alt] + a_extra
            b1 = b0 + [gen_b] + b_extra
        prompts += [a1, b1]
        for i, (name, toks) in enumerate([("A1", a1), ("B1", b1)], start=3):
            print(f"GEN {i}/4: {name} {len(toks)} tokens", flush=True)
            results.append(gen(toks, args.timeout))
            print("  " + results[-1][0], flush=True)
        try:
            send("QUIT")
        except OSError:
            pass
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            raise RuntimeError("engine did not exit within 15 s after QUIT")
    finally:
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if p is not None and p.stdin is not None:
            try:
                p.stdin.close()
            except OSError:
                pass
        if errf is not None:
            errf.close()
except (RuntimeError, TimeoutError, OSError, ValueError) as ex:
    run_err = str(ex)
if run_err:
    print("FAIL: " + run_err)
    print(f"see {log_path}")
    sys.exit(1)

with open(log_path, errors="replace") as f:
    log = f.read()
errs = []
thrown = [int(x) for x in re.findall(r"parked conversation of (\d+) tokens thrown out \(over Q4E_PARK_MAX_SNAP\)", log)]
if args.max_snap == 1:
    expected = [len(prompts[0]) - 1, len(prompts[1]) - 1, len(prompts[0]), len(prompts[2]) - 1, len(prompts[1])]
    expected_reuse = [len(prompts[0]), len(prompts[1])]
else:
    expected = [len(prompts[0]) - 1, len(prompts[0]), len(prompts[1]) - 1]
    expected_reuse = [len(prompts[0]) - 1, len(prompts[1])]
if thrown != expected:
    errs.append(f"over Q4E_PARK_MAX_SNAP eviction sequence {thrown} != expected {expected}")
reused = [r[2] for r in results]
if reused[:2] != [0, 0]:
    errs.append(f"the first two prompts should reuse nothing, got {reused[:2]}")
if reused[2:] != expected_reuse:
    errs.append(f"continuation prompts reused {reused[2:]} tokens, expected surviving prefixes {expected_reuse}")
for pat, what in [(r"parked conversation of \d+ tokens thrown out \(the oldest\)", "byte-pressure eviction (`the oldest`)"),
                  (r"parked conversation of \d+ tokens thrown out \(a kept ancestor\)", "soft-extra eviction (`a kept ancestor`)"),
                  (r"parked conversation of \d+ tokens thrown out \(the oldest conversation\)", "whole-conversation eviction (`the oldest conversation`)")]:
    hits = re.findall(pat, log)
    if hits:
        errs.append(f"{what} fired {len(hits)} time(s); the per-conversation cap must evict before it")
if re.search(r"not parked:", log):
    errs.append("a snapshot was not parked (`not parked:` line in the log)")
parked = [int(x) for x in re.findall(r"; (\d+) parked, [\d.]+ GB", log)]
limit = 2 * args.max_snap
if not parked:
    errs.append("no `; N parked, ... GB` park lines in the engine log")
else:
    if max(parked) > limit:
        errs.append(f"max parked snapshots {max(parked)} > 2 * Q4E_PARK_MAX_SNAP ({limit})")
    if parked[-1] != limit:
        errs.append(f"final parked snapshot count {parked[-1]} != {limit}")
for pat, what in [(r"parked snapshots kept over Q4E_PARK_MAX_SNAP", "snapshot-cap protected overflow"),
                  (r"parked conversations kept over Q4E_PARK_MAX_CONV", "conversation-cap protected overflow")]:
    if re.search(pat, log):
        errs.append(f"{what} line appeared unexpectedly")
if p.returncode != 0:
    errs.append(f"engine exited with status {p.returncode} after QUIT")

print(f"thrown out (over Q4E_PARK_MAX_SNAP): {thrown} tokens")
print(f"reused (RESUME/DONE, A0 B0 A1 B1): {reused}")
print(f"max parked snapshots: {max(parked) if parked else 0} (limit {limit})")
if errs:
    for e in errs:
        print("FAIL: " + e)
    print(f"see {log_path}")
    sys.exit(1)
shutil.rmtree(log_dir, ignore_errors=True)
print("PASS: Q4E_PARK_MAX_SNAP trimmed exact per-conversation snapshots, preserved the expected prefixes and kept N parked <= 2 * max_snap")
