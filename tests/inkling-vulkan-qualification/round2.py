#!/usr/bin/env python3
"""Run the Inkling Vulkan v1.1.0 follow-up matrix from one shared build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import threading

FUSIONS = {
    f"GGML_VK_ENABLE_{fusion}_FUSION": "1"
    for fusion in ("RESIDUAL_GATE", "L2_CLIP", "SHORT_CONV", "SITU", "ROUTER_EPS", "REL_BIAS", "CONTROLLER")
}
FUSIONS.update(GGML_VK_ENABLE_NVFP4_ID_PACKED="1", GGML_VK_CONTROLLER_LANES="32")
HISTORY = {"GGML_VK_SHORT_CONV_HISTORY": "fused"}
REFERENCE = {**FUSIONS, **HISTORY}
DEPTH_MIX = "GGML_VK_INKLING_DEPTH_MIX"
CONTROLLER = {"GGML_VK_ENABLE_INKLING_CONTROLLER_DOWN": "1"}
VIEWS = {"LLAMA_INKLING2_DECODE_VIEWS": "1"}
BIAS = {"GGML_VK_ENABLE_INDEXED_BIAS": "1"}
BASELINE = {DEPTH_MIX: "off", **dict.fromkeys((*CONTROLLER, *VIEWS, *BIAS), "0")}
PROFILES = {
    "baseline": BASELINE,
    "depth-single": {DEPTH_MIX: "single"},
    "depth-v3": {DEPTH_MIX: "v3"},
    "controller-down": CONTROLLER,
    "decode-views": VIEWS,
    "compact-bias": BIAS,
    "all-single": {DEPTH_MIX: "single", **CONTROLLER, **VIEWS, **BIAS},
    "all-v3": {DEPTH_MIX: "v3", **CONTROLLER, **VIEWS, **BIAS},
}
SUITES = {
    "short": (512, tuple(PROFILES)),
    "long": (16384, ("baseline", "compact-bias", "all-single", "all-v3")),
}
CLEAR_PREFIXES = (
    "GGML_VK_ENABLE_", "GGML_VK_CONTROLLER_", "GGML_VK_PERF_LOGGER",
    "GGML_VK_Q8_0_MATVEC", "GGML_VK_IQ3_XXS_", "GGML_VK_IQ2_S_", "GGML_VK_NVFP4_ID_",
    "LLAMA_INKLING2_",
)
CLEAR = {
    DEPTH_MIX, "GGML_VK_MAX_NODES_PER_SUBMIT", "TL_INKLING_VERIFY_STATE",
    "GGML_VK_SHORT_CONV_HISTORY", "GGML_VK_SYNC_LOGGER", "GGML_VK_MEMORY_LOGGER",
    "GGML_VK_FORCE_MMVQ", "GGML_VK_DISABLE_MMVQ", "GGML_VK_DISABLE_FUSION",
    "GGML_VK_DISABLE_GRAPH_OPTIMIZE",
}
PCI_RE = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
BUFFER_RE = re.compile(r"^(.+?\bbuffer size)\s*=\s*([\d.]+) MiB\b")
OFFLOAD_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
TIMING_NUMBER = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
DISPATCH_RE = re.compile(rf"^(.+): (\d+) x {TIMING_NUMBER} us = ({TIMING_NUMBER}) us(?: \(|$)")


def env_for(flags):
    env = {k: v for k, v in os.environ.items() if k not in CLEAR and not k.startswith(CLEAR_PREFIXES)}
    env.update(flags, LC_ALL="C")
    return env


def vram_path(pci):
    return Path("/sys/bus/pci/devices") / pci / "mem_info_vram_used" if PCI_RE.fullmatch(pci) else None


def read_vram(path):
    try:
        return int(path.read_text()) if path else None
    except (OSError, ValueError):
        return None


class MemorySamples:
    def __init__(self, pid, pci):
        self.pid = pid
        self.pci = pci or ""
        self.path = vram_path(self.pci)
        self.before = read_vram(self.path)
        self.phase = ""
        self.values = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def update(self, event):
        with self.lock:
            reported_pci = event.get("pci", "")
            if reported_pci and self.pci and reported_pci != self.pci:
                raise RuntimeError(f"device reports PCI {reported_pci}, expected {self.pci}")
            if reported_pci:
                self.pci = reported_pci
                self.path = vram_path(self.pci)
            if "vram_before_bytes" in event and event["vram_before_bytes"] is not None:
                self.before = event["vram_before_bytes"]
            self.phase = event["phase"]
            self.sample()

    def sample(self):
        if not self.phase or self.phase == "done":
            return
        data = self.values.setdefault(self.phase, {"samples": 0})
        data["samples"] += 1
        vram = read_vram(self.path)
        if vram is not None:
            data["vram_peak_bytes"] = max(vram, data.get("vram_peak_bytes", 0))
        try:
            status = Path(f"/proc/{self.pid}/status").read_text()
            for key, output in (("VmRSS", "rss_peak_bytes"), ("VmHWM", "rss_hwm_bytes")):
                m = re.search(rf"^{key}:\s*(\d+) kB", status, re.M)
                if m:
                    data[output] = max(int(m[1])*1024, data.get(output, 0))
        except OSError:
            pass

    def poll(self):
        while not self.stop.wait(0.1):
            with self.lock:
                self.sample()


def run_one(cmd, env, pci, path):
    result, device = None, None
    with path.with_suffix(".log").open("w") as stderr, path.with_suffix(".jsonl").open("w") as events:
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                              stderr=stderr, text=True, encoding="utf-8") as child:
            samples = MemorySamples(child.pid, pci)
            monitor = threading.Thread(target=samples.poll, daemon=True)
            monitor.start()
            try:
                for line in child.stdout:
                    events.write(line)
                    events.flush()
                    event = json.loads(line)
                    if "phase" in event:
                        samples.update(event)
                    if event.get("phase") == "before_load":
                        device = {k: event[k] for k in ("device", "gpu", "pci", "device_total_bytes")}
                    if "prefill_submitted" in event:
                        print(f"  prefill submitted {event['prefill_submitted']}/{event['depth']}", flush=True)
                    if "result" in event:
                        result = event["result"]
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                raise
            finally:
                samples.stop.set()
                monitor.join()
            rc = child.wait()
    if rc or result is None or device is None:
        raise RuntimeError(f"{path.name}: exit {rc}, see {path.with_suffix('.log')}")
    buffers = []
    offload = None
    dispatch_profile = {}
    with path.with_suffix(".log").open(errors="replace") as log:
        for line in log:
            if line.strip() == "Vulkan Timings:":
                dispatch_profile.clear()
            if m := DISPATCH_RE.match(line):
                dispatch_profile[m[1]] = {"count": int(m[2]), "total_us": float(m[3])}
            if m := BUFFER_RE.match(line):
                buffers.append({"name": m[1], "mib": float(m[2])})
            if m := OFFLOAD_RE.search(line):
                offload = {"layers": int(m[1]), "total": int(m[2])}
    result.update(device=device, vram_pci=samples.pci, vram_before_bytes=samples.before,
                  memory=samples.values, buffers=buffers, offload=offload, dispatch_profile=dispatch_profile, native_log=path.with_suffix(".log").name)
    return result


def format_memory(results, phase, field):
    values = [r["memory"].get(phase, {}).get(field) for r in results]
    peaks = [value for value in values if value is not None]
    return f"{max(peaks)/2**30:.2f}" if peaks else "-"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, help="build directory (default: locate probe beside this script)")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--device", default="Vulkan0")
    p.add_argument("--pci", help="PCI address for VRAM sampling when the backend omits it")
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--suite", choices=SUITES, default="short")
    p.add_argument("--variant", action="append", choices=tuple(PROFILES)[1:],
                   help="test only these variants alongside baseline; repeat to select multiple variants")
    p.add_argument("--depth", type=int, action="append", help="actual input tokens; repeat for additional lengths")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repetitions", type=int)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--ubatch", type=int, default=128)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--ctx-size", type=int)
    p.add_argument("--submit-limit", type=int, help="override GGML_VK_MAX_NODES_PER_SUBMIT for all variants")
    p.add_argument("--profile-dispatches", action="store_true", help="collect dispatch logs in a separate run")
    p.add_argument("--verify-state", action="store_true", help="verify one decode step across a state save/restore")
    p.add_argument("--output", type=Path)
    args = p.parse_args()

    depth, variants = SUITES[args.suite]
    depths = list(dict.fromkeys(args.depth or [depth]))
    if args.variant:
        variants = ("baseline", *dict.fromkeys(args.variant))
    repetitions = args.repetitions if args.repetitions is not None else (3 if args.suite == "short" else 1)
    if min(*depths, args.tokens, args.batch, args.ubatch, args.threads, repetitions) < 1 or args.ubatch > args.batch:
        p.error("require positive sizes and ubatch <= batch")
    if args.ctx_size is not None and args.ctx_size < max(depths) + args.tokens:
        p.error("--ctx-size must fit the full prompt and continuation")
    if args.pci and not PCI_RE.fullmatch(args.pci):
        p.error("--pci must be a lowercase PCI address")
    if args.submit_limit is not None and not 0 < args.submit_limit <= 2**32 - 1:
        p.error("--submit-limit must be a positive uint32")

    bin_dir = args.build.resolve() / "bin" if args.build else Path(__file__).resolve().parent
    exe = bin_dir / "inkling-vulkan-qualification-probe"
    if not exe.is_file() or not os.access(exe, os.X_OK):
        p.error(f"missing executable {exe}; run build-probe.sh on the build host")
    model = args.model.resolve()
    if not model.is_file():
        p.error(f"missing model {model}")
    corpus_path = args.prompt_file or bin_dir / "inkling-vulkan-qualification-corpus.txt"
    try:
        if not 0 < corpus_path.stat().st_size <= 16 * 1024 * 1024:
            p.error(f"{corpus_path} must contain 1 byte to 16 MiB")
        corpus = corpus_path.read_bytes()
    except OSError as err:
        p.error(str(err))

    out = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix="inkling-v110-round2.", dir=".")).resolve()
    if args.output:
        try:
            out.mkdir(parents=True, exist_ok=False)
        except OSError as err:
            p.error(str(err))
    print(f"Results: {out}", flush=True)

    common = dict(REFERENCE)
    if args.profile_dispatches:
        common["GGML_VK_PERF_LOGGER"] = "1"
    if args.verify_state:
        common["TL_INKLING_VERIFY_STATE"] = "1"
    if args.submit_limit is not None:
        common["GGML_VK_MAX_NODES_PER_SUBMIT"] = str(args.submit_limit)

    report = {
        "probe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "model_bytes": model.stat().st_size, "prompt_sha256": hashlib.sha256(corpus).hexdigest(),
        "prompt_source": corpus_path.name, "depths": depths, "tokens": args.tokens, "device": args.device,
        "threads": args.threads, "batch": args.batch, "ubatch": args.ubatch, "ctx_size": args.ctx_size,
        "cache_k": "f16", "cache_v": "f16", "flash_attn": "on",
        "profile_dispatches": args.profile_dispatches, "verify_state": args.verify_state,
        "overrides": {name: {**common, **BASELINE, **PROFILES[name]} for name in variants},
        "runs": [],
    }

    def save():
        tmp_summary = out / "summary.tmp"
        tmp_summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp_summary.replace(out / "summary.json")

    save()
    with tempfile.TemporaryDirectory(prefix=".work-", dir=out) as tmp:
        work = Path(tmp)
        prompt = work / "corpus.txt"
        prompt.write_bytes(corpus)
        for depth in depths:
            n_ctx = args.ctx_size or ((depth + args.tokens + 255)//256)*256
            for rep in range(1, repetitions + 1):
                row = {"depth": depth, "repeat": rep, "runs": {}, "logits": {}}
                report["runs"].append(row)
                order = variants if rep % 2 else tuple(reversed(variants))
                captures = {name: work / f"{name}.f32" for name in variants}
                for name in order:
                    print(f"{depth} tokens, run {rep}, {name}", flush=True)
                    cmd = [str(exe), "run", str(model), args.device, str(prompt), str(depth),
                           str(args.tokens), str(args.batch), str(args.ubatch), str(args.threads),
                           str(n_ctx), str(captures[name]) if rep == 1 else "-"]
                    result = run_one(cmd, env_for(report["overrides"][name]), args.pci, out / f"d{depth}-r{rep}-{name}")
                    row["runs"][name] = result
                    save()
                    print(f"  prefill {result['prefill_tok_s']:.2f} tok/s, decode {result['decode_tok_s']:.2f} tok/s", flush=True)
                ref = row["runs"]["baseline"]
                for name in variants[1:]:
                    cand = row["runs"][name]
                    fields = ("token_fingerprint", "model_tensor_bytes", "n_vocab", "n_ctx", "n_ctx_seq",
                              "n_batch", "n_ubatch", "n_rs_seq", "offload", "prefill_pos", "final_pos", "device")
                    if any(ref[k] != cand[k] for k in fields):
                        raise RuntimeError(f"baseline and {name} use different inputs at depth {depth}, run {rep}")
                    if rep == 1:
                        comparison = subprocess.check_output(
                            [str(exe), "compare", str(captures["baseline"]), str(captures[name])],
                            env=env_for({}), text=True)
                        logits = json.loads(comparison)
                        row["logits"][name] = logits
                        print(f"  {name}: logits top-1 {logits['same_top1']}/{logits['rows']},"
                              f" mean KL {logits['kl_mean']:.3g}, max abs {logits['max_abs']:.3g}", flush=True)
                if rep == 1:
                    for file in captures.values():
                        file.unlink()
                save()

    print("\nDepth    Variant             Prefill tok/s  Decode tok/s   Decode     Prefill VRAM/RSS GiB")
    for depth in depths:
        rows = [r["runs"] for r in report["runs"] if r["depth"] == depth]
        reference = statistics.median(r["baseline"]["decode_tok_s"] for r in rows)
        for name in variants:
            runs = [r[name] for r in rows]
            prefill = statistics.median(r["prefill_tok_s"] for r in runs)
            decode = statistics.median(r["decode_tok_s"] for r in runs)
            vram = format_memory(runs, "prefill", "vram_peak_bytes")
            rss = format_memory(runs, "prefill", "rss_peak_bytes")
            print(f"{depth:>5}    {name:<19} {prefill:>13.2f}  {decode:>12.2f}  {decode/reference-1:>+8.2%}     {vram:>6} / {rss}")
    print(f"Results: {out}", flush=True)


if __name__ == "__main__":
    main()
