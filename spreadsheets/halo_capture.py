"""Run Halo's own scripts/training/sft.py and record what its collator feeds the model for every training row.

Usage inside the Halo image: python -m spreadsheets.halo_capture <capture.jsonl> <config.yaml> [--key=value ...]
Each line of the capture holds one collated row's input_ids and the positions whose labels train. Training then
continues unchanged.
"""

import json
import runpy
import sys

SFT = "/workspace/scripts/training/sft.py"


def main():
    capture, *argv = sys.argv[1:]
    sys.argv = [SFT, *argv]
    module = runpy.run_path(SFT, run_name="halo_sft_capture")
    globals_ = module["main"].__globals__
    prepare = globals_["_prepare_text_data"]

    def recorded(*args, **kwargs):
        train, evaluation, generate, collator = prepare(*args, **kwargs)
        if globals_["is_global_main_process"]():
            with open(capture, "x") as stream:
                for index in range(len(train)):
                    batch = collator([train[index]])
                    ids = batch["input_ids"][0].tolist()
                    labels = batch["labels"][0].tolist()
                    trained = [i for i, label in enumerate(labels) if label != -100]
                    if any(labels[i] != ids[i] for i in trained):
                        raise ValueError("A trained label differs from its input token")
                    stream.write(
                        json.dumps({"index": index, "input_ids": ids, "trained": trained, "keys": sorted(batch)})
                        + "\n"
                    )
        return train, evaluation, generate, collator

    globals_["_prepare_text_data"] = recorded
    globals_["with_distributed_teardown"](module["main"])()


if __name__ == "__main__":
    main()
