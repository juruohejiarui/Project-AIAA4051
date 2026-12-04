"""Continue a frozen team-model run from its ordered, already charged HTTP observations."""
import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import time
from types import SimpleNamespace
import urllib.error
import urllib.request
from unittest.mock import patch

from run_full import ARMS, DATASETS, DEFAULT_OUT, dataset_runtime, read, worker, write


class EndOfCheckpoint(RuntimeError):
    """Offline verification reached the first request without a saved response."""


def records(path):
    """The client persists the HTTP response before writing the ledger entry."""
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    rows = []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise
            # Power loss in the last append. The original bytes stay in the archive.
    return rows


def seconds_spent(folder):
    ledger = folder / "ledger.jsonl"
    if not ledger.exists():
        return 0.0
    timing = folder / "resume_timing.json"
    if timing.exists():
        stamp = read(timing)
        return stamp["prior_seconds"] + max(0, ledger.stat().st_mtime - stamp["live_since"])
    meta = folder / "run_meta.json"
    return max(0, ledger.stat().st_mtime - meta.stat().st_mtime) if meta.exists() else 0.0


def history(folders, signature, *, test=False):
    longest, predictions, seconds = [], {}, 0.0
    for folder in folders:
        if not folder.is_dir():
            continue
        calls = records(folder / "calls.jsonl")
        ledger = [r for r in records(folder / "ledger.jsonl") if r["physical_calls"]]
        if calls or ledger:
            meta = read(folder / ("test_provenance.json" if test else "run_meta.json"))
            if any(meta.get(key) != value for key, value in signature.items()):
                raise ValueError(f"Different model, dataset or condition in {folder}")
        if len(ledger) > len(calls) or any(r != c["accounting"] for r, c in zip(ledger, calls)):
            raise ValueError(f"Conflicting physical call records in {folder}")
        if len(calls) - len(ledger) > 1 or any(c["call_id"] != c["accounting"]["call_id"] for c in calls):
            raise ValueError(f"Unmatched accounting in {folder}")
        if any(a != b for a, b in zip(calls, longest)):
            raise ValueError(f"Conflicting historical response prefixes in {folder}")
        if len(calls) > len(longest):
            longest = calls
        for file in folder.glob("**/predictions/*/result.json"):
            row = read(file)
            if not row["error"]:
                predictions[file.relative_to(folder)] = row
        seconds = max(seconds, seconds_spent(folder))
    if len({r["call_id"] for r in longest}) != len(longest):
        raise ValueError("Duplicate recorded physical call ID")
    return longest, predictions, seconds


def wait_for_service(config):
    """Probe only the configured model list. Recheck local IPs after campus DHCP changes."""
    from baseline.credentials import api_key
    from baseline.transport import open_model_request

    model = config["model"]
    request = urllib.request.Request(model["base_url"].rstrip("/") + "/models",
                                     headers={"Authorization": "Bearer " + api_key(config)})
    while True:
        # Prefer the last working source. A campus adapter may have a new address.
        try:
            local = [r[4][0] for r in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
        except OSError:
            local = []
        choices = dict.fromkeys([os.environ.get("PROJECT5_API_SOURCE_IP", ""), *local, ""])
        for source in choices:
            os.environ["PROJECT5_API_SOURCE_IP"] = source
            try:
                with open_model_request(request, timeout=5) as response:
                    models = [item["id"] for item in json.load(response)["data"]]
                if model["id"] not in models:
                    raise RuntimeError(f"Required model {model['id']} is missing from /models")
                return
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise RuntimeError(f"Team API rejected the credential (HTTP {exc.code}). Check .env.") from None
                if exc.code < 500 and exc.code not in (408, 429):
                    raise
            except (OSError, ValueError, KeyError):
                continue
        print("Team API unreachable. Waiting 30 seconds, then checking /models again.", flush=True)
        time.sleep(30)


@contextmanager
def resume_calls(active, calls, predictions, prior_seconds, *, offline=False, migration=None):
    from baseline import client as transport, evaluation, trainer
    from baseline.io import append_jsonl, digest

    original_chat = transport.ChatClient.chat
    original_qa = evaluation.run_qa
    original_open = transport.open_model_request
    transport_ready = False
    live_started = False
    live_count = 0
    index = 0
    saved_wall = 0.0
    if migration:
        import continue_5090

    def guarded_open(request, *, timeout):
        nonlocal transport_ready
        try:
            return original_open(request, timeout=timeout)
        except (OSError, TimeoutError):
            transport_ready = False
            raise

    def chat(client, system, user, *, maximum, stage, seed, temperature, phase=None):
        nonlocal index, transport_ready, live_started, saved_wall, live_count
        if index == len(calls):
            if offline:
                raise EndOfCheckpoint(f"next request: {stage}/{phase or 'optimize'}")
            if not transport_ready:
                if migration:
                    continue_5090.ready(migration)
                else:
                    wait_for_service(client.config)
                transport_ready = True
            if not live_started:
                # Paused time and time spent rebuilding state never consume the active wall budget.
                client.budget.started = time.monotonic() - prior_seconds
                write(active / "resume_timing.json", {"prior_seconds": prior_seconds, "live_since": time.time()})
                live_count = client.budget.totals()["physical_calls"]
                live_started = True
            try:
                send = original_chat if not migration else lambda *a, **k: continue_5090.chat(migration,*a,**k)
                reply = send(client, system, user, maximum=maximum, stage=stage, seed=seed,
                                      temperature=temperature, phase=phase)
            except transport.ModelError:
                transport_ready = False
                raise
            finally:
                live_count += 1
                if live_count % 50 == 0:
                    print(f"{active.name}: {live_count} physical calls recorded", flush=True)
            return reply

        row = calls[index]
        expected = {"model": client.config["model"]["id"],
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "max_tokens": maximum, "temperature": temperature, "top_p": client.config["top_p"],
                    "seed": seed, **client.config["model"]["extra_body"]}
        mode = client.config["model"].get("structured_operators")
        schema = transport.operator_response_format(stage, mode) if mode else None
        if schema is not None:
            expected["response_format"] = schema
        expected_phase = phase or ("initialize" if stage == "initialize" else "optimize")
        if row.get("deployment")=="rtx5090":
            expected=continue_5090.wire_request(migration["model"],expected["messages"],maximum,temperature,client.config["top_p"],seed)
        if (row["request"], row["stage"], row["phase"], row["prompt_hash"]) != (
                expected, stage, expected_phase, digest([system, user])):
            raise RuntimeError(f"Checkpoint request {index + 1} differs from frozen protocol")
        client.budget.preflight(maximum)
        event = row["accounting"]
        append_jsonl(client.log_path, row)
        client.budget.finish(event, maximum)
        index += 1
        saved_wall += event["wall_seconds"]
        if event["status"] != "ok":
            exc = transport.ProviderRefusal if event.get("provider_refusal") else transport.ModelError
            raise exc(row["error"])
        response = row["raw_response"]
        return response["choices"][0]["message"]["content"], dict(
            row.get("effective_usage") or response["usage"], call_id=row["call_id"], finish_reason=row["finish_reason"])

    def attempt_qa(client, item, skill, **options):
        file = (Path(options["out_dir"]) / "predictions" / item["id"] / "result.json").relative_to(active)
        old = predictions.get(file)
        if old is None and index >= len(calls):
            return original_qa(client, item, skill, **options)
        # run_qa measures time exactly twice. Preserve the observed latency, including
        # retries. A response saved just before its row was written has only HTTP timing.
        started = time.monotonic()
        old_wall = saved_wall
        ticks = 0

        def observation_time():
            nonlocal ticks
            ticks += 1
            if ticks == 1:
                return 0.0
            return old["latency_seconds"] if old else saved_wall - old_wall + time.monotonic() - started

        with patch.object(evaluation, "time", SimpleNamespace(monotonic=observation_time)):
            row = original_qa(client, item, skill, **options)
        if old is not None and row != old:
            raise RuntimeError(f"Rebuilt QA observation differs from saved result: {file}")
        return row

    def qa(client,item,skill,**options):
        delay=30
        while True:
            try:
                return attempt_qa(client,item,skill,**options)
            except evaluation.InfrastructureError:
                if not migration or options["split"]!="test":
                    raise
                # Preserve a failed infrastructure transaction before the frozen test
                # worker re-evaluates its unresolved row. All attempts stay charged.
                folder=Path(options["out_dir"])/"predictions"/item["id"]
                incident=read(folder/"result.json")
                transient=("HTTP Error 429","HTTP Error 5","HTTP Error 408","URLError:",
                           "TimeoutError:","RemoteDisconnected:","IncompleteRead:","ConnectionResetError:")
                if not all(any(s in a.get("error","") for s in transient) for a in incident["attempts"]):
                    raise
                write(folder/"infrastructure"/f"attempt-{len(client.budget.events)}.json",incident)
                if index>=len(calls):
                    print(f"Gateway interrupted {item['id']}; retaining charges and waiting {delay}s",flush=True)
                    time.sleep(delay)
                    delay=min(300,delay*2)

    with ExitStack() as stack:
        if migration:
            save=evaluation.write_json
            def write_prediction(path, value):
                if path.name=="result.json" and any(a.get("usage",{}).get("deployment")=="rtx5090" for a in value["attempts"]):
                    value["generation_config"]["model"]=migration.copy()
                    used=value["attempts"][-1].get("usage",{}).get("serving_url")
                    if used:
                        value["generation_config"]["model"]["base_url"]=used
                return save(path,value)
            stack.enter_context(patch.object(evaluation,"write_json",write_prediction))
        stack.enter_context(patch.object(transport.ChatClient, "chat", chat))
        stack.enter_context(patch.object(transport, "open_model_request", guarded_open))
        stack.enter_context(patch.object(trainer, "run_qa", qa))
        stack.enter_context(patch.object(evaluation, "run_qa", qa))
        yield
        if index != len(calls):
            raise RuntimeError(f"Only {index} of {len(calls)} saved calls were consumed")


def run_stage(root, ds, stage, *, offline=False):
    if ds not in DATASETS:
        raise ValueError("Unknown dataset")
    test = stage.startswith("test-")
    if not test and stage not in ("shared_init", *ARMS):
        if offline:
            raise ValueError("Offline replay requires a development stage")
        worker(ds, stage, root)
        return

    policy = read(root / ds / "policy.json")
    if test:
        if offline:
            raise ValueError("Offline verification is available for developmental stages")
        arm = stage.removeprefix("test-")
        frozen = read(root / ds / "freeze.json")
        if arm not in (*ARMS, "matched_B", "matched_C") or frozen["sources"].get(arm) != arm:
            raise ValueError("Unexpected frozen test source")
        active = root / ds / "test" / arm
        signature = dict(policy["settings"], dataset=ds, condition=arm, freeze_id=frozen["freeze_id"])
        completed = (active / "outputs.json").exists()
    else:
        active = root / ds / stage
        condition = "shared_initialization" if stage == "shared_init" else stage
        signature = dict(policy["settings"], dataset=ds, condition=condition, demo=False)
        summary = active / "summary.json"
        completed = summary.exists() and read(summary)["status"] != "running"
    checkpoint_root = root / "recovery" / ds / stage
    if completed:
        if offline:
            raise ValueError("The requested stage is already closed")
        worker(ds, stage, root)
        return

    dataset_runtime(ds)
    migration_file=root/"migration_5090.json"
    migration=read(migration_file)["target"] if ds=="hotpotqa" and migration_file.exists() else None
    folders = sorted(checkpoint_root.glob("*/")) + [active]
    pause_file = root / "pause.json"
    if pause_file.exists():
        pause = read(pause_file)
        if (pause.get("dataset"), pause.get("stage")) == (ds, stage):
            saved = (root / pause["checkpoint"]).resolve()
            if not saved.is_relative_to((root / "checkpoints").resolve()):
                raise ValueError("Unexpected checkpoint path")
            for name, expected in pause["journal_hashes"].items():
                if hashlib.sha256((saved / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Saved checkpoint changed: {name}")
            folders.insert(0, saved)
    calls, predictions, seconds = history(folders, signature, test=test)
    print(f"{ds}/{stage}: {len(calls)} recorded HTTP calls, {len(predictions)} saved QA rows, "
          f"{seconds / 3600:.2f} prior active hours", flush=True)

    if offline:
        with tempfile.TemporaryDirectory(prefix="project5-replay-") as temp:
            scratch = Path(temp)
            dest = scratch / ds
            dest.mkdir()
            shutil.copy2(root / ds / "policy.json", dest)
            if stage not in ("shared_init", "N", "I"):
                init = dest / "shared_init"
                init.mkdir()
                for file in ("run_meta.json", "summary.json", "population.json", "validation_cache.json", "ledger.jsonl"):
                    shutil.copy2(root / ds / "shared_init" / file, init)
            if stage == "C":
                shutil.copy2(root / ds / "feedback_design.json", dest)
            try:
                with resume_calls(dest / stage, calls, predictions, seconds, offline=True, migration=migration):
                    worker(ds, stage, scratch)
            except EndOfCheckpoint as end:
                print(f"Offline replay verified all {len(calls)} calls; {end}. No network request sent.", flush=True)
            if records(dest / stage / "calls.jsonl") != calls:
                raise ValueError("Offline replay journal mismatch")
        return

    if active.exists():
        target = checkpoint_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        parent = root / ds / "test" if test else root / ds
        if active.resolve().parent != parent.resolve() or not target.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unexpected recovery directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        active.rename(target)
    if test:
        write(active / "test_provenance.json", signature)
    with resume_calls(active, calls, predictions, seconds,migration=migration):
        worker(ds, stage, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--worker", nargs=2, required=True, metavar=("DATASET", "STAGE"))
    parser.add_argument("--verify-only", action="store_true", help="Replay the saved prefix offline into a temporary directory")
    args = parser.parse_args()
    run_stage(args.output.resolve(), *args.worker, offline=args.verify_only)
