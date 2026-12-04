"""Run Option B on the fixed SearchQA training and development sets."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT / "results/20261110/protocols/protocol-067f9db47e18"
sys.path[:0] = [str(ARCHIVE / "Baseline"), str(ARCHIVE / "Explore"), str(ROOT / "Explore")]

from baseline.budget import TokenCounter
from baseline.config import config_hash
from baseline.io import digest, read_json, write_json
from baseline.trainer import CourseTrainer, tree_fingerprint
from sampling import DisagreementFeedback

REFERENCE = ROOT / "Explore/runs/local/c2c-20261123-searchqa"
DATA = ROOT / "Baseline/data/prepared/searchqa"
RUN = HERE / "runs/searchqa-20261129"


def verify_controls(reference):
    published = read_json(ROOT / "results/20261123/design.json")
    config = published["config"]
    if tree_fingerprint() != published["protocol"]:
        raise ValueError("Archived trainer code differs from the reference")
    for name, expected in published["files"].items():
        if digest((ROOT/name).read_bytes()) != expected:
            raise ValueError(f"Reference implementation changed: {name}")
    shared = reference / "shared_init"
    init = read_json(shared/"summary.json")
    pop_hash = digest(read_json(shared/"population.json"))
    signature = {"config_hash":config_hash(config), "code_hash":tree_fingerprint(),
                 "data_hash":digest(read_json(DATA/"manifest.json")),
                 "tokenizer_hash":TokenCounter(config["model"]["tokenizer_path"]).identity}
    if init["status"] != "shared_initialization_complete" or any(init[k] != v for k,v in signature.items()):
        raise ValueError("Initialization is incompatible")
    for arm in ("B","C2c"):
        path = reference/arm
        s = read_json(path/"summary.json")
        if any(s[k] != v for k,v in signature.items()) or s["status"] != "completed" or s["completed_rounds"] != 3:
            raise ValueError(f"Invalid reference {arm}")
        if read_json(path/"shared_initialization.json")["population_hash"] != pop_hash:
            raise ValueError("Reference populations differ")
    return config, signature, pop_hash


def run(output, reference):
    config, signature, pop_hash = verify_controls(reference)
    ids = {s:read_json(DATA/(s+"_ids.json")) for s in ("train","dev")}
    policy = {**signature, "shared_population":pop_hash, "condition":"D", "dataset":"searchqa",
              "reference_arms":["B","C2c"], "splits":ids, "seed":config["seed"],"budget":config["budget"],
              "method":"Up to two of B's three failures prioritize a current-batch, same-context sibling EM success. Remaining slots use the seeded B failure sampler. Only original B failure feedback reaches the operator.",
              "selection":"Unmodified B parents, survivors and final dev selection. Full three rounds. Report paired EM repairs and regressions against B and C2c.",
              "files":{n:digest((HERE/n).read_text(encoding="utf8")) for n in ("run.py","sampling.py")}}
    destination = output/"policy.json"
    if destination.exists() and read_json(destination) != policy:
        raise ValueError("Existing experiment policy differs")
    write_json(destination,policy)
    result = output/"D/summary.json"
    if result.exists() and read_json(result)["status"] == "completed":
        return
    trainer = CourseTrainer(config, DATA, output/"D", condition="D", feedback=DisagreementFeedback(ids["train"]))
    # The pinned loader verifies all split hashes. Remove test before any model stage.
    trainer.data.pop("test")
    result = trainer.train_course(reference/"shared_init")
    if result["status"] != "completed" or result["completed_rounds"] != 3:
        raise ValueError("Requested three complete rounds within B's limits")
    print("Completed SearchQA D",result["dev"],result["cost"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=RUN)
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    args = parser.parse_args()
    run(args.output.resolve(),args.reference.resolve())
