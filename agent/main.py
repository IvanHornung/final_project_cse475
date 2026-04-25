#!/usr/bin/env python3
# main entrypoint to run the reasoning agent across questions
# run via: python3 -m agent.main --limit=50
# ^^^ if u want there to be a limit. thats used for testing

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import Any, Dict, List
from agent.pipeline import agent_loop

INPUT_PATH  =    Path("cse_476_final_project_test_data.json")
OUTPUT_PATH =   Path("cse_476_final_project_answers.json")

# simple loader for the json data
def load_questions(path: Path, limit: int | None = None) -> List[Dict[str, Any]]:
    with path.open("r") as fp:
        data = json.load(fp)
    if not isinstance(data, list):
        raise ValueError("input file must contain a list of question objects")
    
    if limit is not None  and  limit > 0:
        return data[:limit]
    return data

# this does the actual work of hitting the agent loop
def build_answers(qs: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    ans_list = []
    total = len(qs)

    for idx, q in enumerate(qs, start=1):
        print(f"processing q {idx} of {total}...")
        try:
            out = agent_loop(q)
            ans_list.append({"output": out})
        except Exception as exc:
            # if one q fails dont let the whole script die
            print(f"!!! ERRORRRRR on q {idx}: {exc}")
            traceback.print_exc()
            ans_list.append({"output": "Unable to determine answer within budget."})
        
        # save after every q just in case it crashes midway
        with OUTPUT_PATH.open("w") as fp:
            json.dump(ans_list, fp, ensure_ascii=False, indent=2)

    return ans_list

def validate_results(qs: List[Dict[str, Any]], ans: List[Dict[str, Any]]) -> None:
    # basic format verification for the final submission
    if (len(qs) != len(ans)):
        raise ValueError(f"length mismatch: {len(qs)} vs {len(ans)}")
    
    for i, a in enumerate(ans):
        if "output" not in a:
            raise ValueError(f"missing 'output' field at index {i}")
        if not isinstance(a["output"], str):
            raise TypeError(f"index {i} output is not a string")
        if ( len(a["output"]) >= 5000 ):
            # submission requirement: no massive trace logs in the final answer
            raise ValueError(f"index {i} too long: {len(a['output'])} chars")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="max qs to run")
    args = parser.parse_args()

    print(f"loading data from {INPUT_PATH}")
    qs = load_questions(INPUT_PATH, args.limit)
    print(f"loaded {len(qs)} questions")

    ans_list = build_answers(qs)

    validate_results(qs, ans_list)
    print(f"finished writing {len(ans_list)} answers to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
