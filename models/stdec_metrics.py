"""Online generation statistics; no tokenizer work or disk I/O in the timer."""
import csv
import json
import math
import os
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


class GenerationTimer:
    def __init__(self, device):
        self.device = device

    def _synchronize(self):
        import torch
        if torch.device(self.device).type == "cuda":
            torch.cuda.synchronize(self.device)

    def __enter__(self):
        self._synchronize()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self._synchronize()
        self.seconds = time.perf_counter() - self.start


@dataclass
class EfficiencyTotals:
    samples: int = 0
    tokens: int = 0
    nfe: int = 0
    seconds: float = 0.0
    effective_tokens: int = 0

    def add(self, row):
        samples, tokens, nfe = (int(row[k]) for k in ("samples", "tokens", "nfe"))
        seconds = float(row["seconds"])
        if min(samples, tokens, nfe) <= 0 or seconds <= 0 or not math.isfinite(seconds):
            raise ValueError("Generation measurements must have positive samples/tokens/NFE/time")
        self.samples += samples
        self.tokens += tokens
        self.nfe += nfe
        self.seconds += seconds
        self.effective_tokens += int(row["effective_tokens"])

    def as_dict(self):
        return {
            "samples": self.samples, "tokens": self.tokens, "nfe": self.nfe,
            "seconds": self.seconds, "effective_tokens": self.effective_tokens,
            "tps": self.tokens / self.seconds if self.seconds else None,
            "tpf": self.tokens / self.nfe if self.nfe else None,
            "effective_tps": self.effective_tokens / self.seconds if self.seconds else None,
            "effective_tpf": self.effective_tokens / self.nfe if self.nfe else None,
        }

    def format(self):
        if not self.samples:
            return "TPS=N/A | TPF=N/A | no new generation measured (e.g. cached predictions / evaluation only)"
        return (f"samples={self.samples} | TPS={self.tokens / self.seconds:.2f} tokens/s"
                f" | TPF={self.tokens / self.nfe:.2f} tokens/forward"
                f" | tokens={self.tokens} | NFE={self.nfe} | generation_time={self.seconds:.3f}s")


class EfficiencyMeter:
    FIELDS = ("samples", "tokens", "nfe", "seconds", "effective_tokens")

    def __init__(self):
        self.totals = EfficiencyTotals()
        directory = os.environ.get("STDEC_METRICS_DIR")
        self.path = None
        if directory:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            self.path = directory / f"worker-{os.getpid()}-{uuid.uuid4().hex[:8]}.csv"

    def record(self, generated, *, nfe, seconds, eos_id=None, pad_id=None):
        # generated contains ONLY the new fixed-budget positions, never prompt/image positions.
        eos_ids = set(eos_id if isinstance(eos_id, (list, tuple)) else [eos_id])
        effective = 0
        for sequence in generated.tolist():
            for token in sequence:
                if token in eos_ids:
                    break
                effective += token != pad_id
        row = dict(samples=int(generated.shape[0]), tokens=int(generated.numel()),
                   nfe=int(nfe), seconds=float(seconds), effective_tokens=effective)
        self.totals.add(row)
        if self.path:
            new_file = not self.path.exists()
            with self.path.open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
        print("[STDec efficiency] " + self.totals.format(), flush=True)


def record_generation(owner, generated, **kwargs):
    if not hasattr(owner, "_stdec_efficiency"):
        owner._stdec_efficiency = EfficiencyMeter()
    owner._stdec_efficiency.record(generated, **kwargs)


def summarize_run(directory):
    """Merge this invocation's worker records by sums, never by averaging batch TPS/TPF."""
    totals = EfficiencyTotals()
    for path in sorted(Path(directory).glob("worker-*.csv")):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                totals.add(row)
    return totals


TEXT_SCORES = {
    "gpqa": ("GPQA_diamond", "accuracy"),
    "gsm8k": ("gsm8k", "accuracy"),
    "humaneval": ("openai_humaneval", "humaneval_pass@1"),
    "math": ("math", "accuracy"),
    "mbpp": ("mbpp", "score"),
}
VISION_SCORES = {
    "mathvista_testmini_format": "gpt_eval_score",
    "mathvision_testmini": "mathvision_standard_eval",
    "mathverse_testmini_vision_dominant": "gpt_eval_score",
}


def score_files(output, model, task):
    """Snapshot result file timestamps so old evaluations cannot supply the score."""
    pattern = ("*/*_results.json" if model == "lavida"
               else f"*/results/*/{TEXT_SCORES[task][0]}.json")
    return {path: path.stat().st_mtime_ns for path in output.glob(pattern)
            if model != "lavida" or path.parent.name != "submissions"}


def read_score(path, model, task):
    try:
        result = json.loads(path.read_text())
        if model == "lavida":
            value = result["results"][task][VISION_SCORES[task] + ",none"]
        else:
            value = result[TEXT_SCORES[task][1]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if type(value) in (float, int) and 0 <= value <= 100:
        return value
    return None


def read_new_score(output, model, task, previous):
    changed = [path for path, timestamp in score_files(output, model, task).items()
               if previous.get(path) != timestamp]
    if len(changed) == 1:
        return read_score(changed[0], model, task)
    return None


def report_run(output, *, model, method, task, token_budget, totals, score):
    score_name = "Pass@1" if task in ("humaneval", "mbpp") else "Accuracy"
    stats = totals.as_dict() if totals and totals.samples else {}
    fields = [
        ("Token budget", token_budget, "d", " tokens/sample"),
        ("Decoded tokens", stats.get("effective_tokens"), "d", ""),
        ("Generation time", stats.get("seconds"), ".2f", " s"),
        ("TPS", stats.get("tps"), ".4f", ""),
        ("TPF", stats.get("tpf"), ".2f", ""),
        (f"Score ({score_name})", score, ".2f", "%"),
    ]
    lines = [f"Model: {model}", f"Method: {method}", f"Benchmark: {task}"]
    lines.extend(f"{name}: " + (f"{value:{digits}}{unit}" if value is not None else "N/A")
                 for name, value, digits, unit in fields)
    report = "\n".join(lines) + "\n"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False) as stream:
        try:
            stream.write(report)
            stream.flush()
            os.replace(stream.name, output / "report.txt")
        finally:
            Path(stream.name).unlink(missing_ok=True)
    print(f"\n{report}", flush=True)
