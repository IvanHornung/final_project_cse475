# agent pipeline
# this is the main loop that iterates over questions and strats
# explained in submission doc

from typing import Dict, Any, List

from agent.llm import reset_call_count, get_call_count, MAX_CALLS_PER_QUESTION
from agent.router import (
    classify_question,
    route_question,
    has_budget_for_strategy,
    estimate_strategy_cost,
    run_strategy,
    get_final_answer,
    normalize_answer,
)
from agent.strategies.reflection_pass import reflection_pass, choose_reflected_answer


# strategy strength tiers - higher is usually better but costs more
STRATEGY_STRENGTH = {
    "direct": 1,
    "cot": 2,
    "react_tools": 3,
    "self_consistency": 4,
    "decomposition": 4,
    "self_refine": 4,
    "mini_tree_search":  5,
}

# how we rank the model's confidence verdicts
VERDICT_RANK = {
    "incorrect": 0,
    "uncertain": 1,
    "correct":   2,
}


def agent_loop(q_obj: Dict[str, Any]) -> str:
    """
    main loop for a single question.
    it runs through the route until it gets a correct answer or runs out of strat options.
    """
    # always reset the count before starting
    reset_call_count()

    q = (
        q_obj["input"]
        if isinstance(q_obj, dict)
        else str(q_obj)
    )

    # 1. figure out the type and the route
    c = classify_question(q)
    route = route_question(q)

    print("\n" + "-" * 40)
    print("--- routing debug info ---")
    print(f"type: {c['question_type']} | diff: {c['difficulty']}")
    print(f"route: {route}")
    print("-" * 42) # 42 cause its the answer to the universe n stuff

    best_ans = ""
    best_strat = ""
    best_v = "incorrect"
    records: List[dict] = []

    # 2. trying each strategy in the route one by one
    for idx, strat in enumerate(route, start=1):

        # check if we actually have the bdgt left for this
        cost = estimate_strategy_cost(strat) + 1
        if not has_budget_for_strategy(strat):
            left = MAX_CALLS_PER_QUESTION - get_call_count()
            print(f"skipping {strat}: needs {cost} calls but only {left} left")
            continue

        print(f"\n--- strategy attempt {idx}: {strat} ---")

        # 2a. run the actual strategy logic
        res = run_strategy(strat, q)
        proposed = get_final_answer(res)

        print(f"proposed: {proposed[:150]}...")

        # 2b. always verify the answer with reflection
        ref = reflection_pass(q, proposed)
        candidate = choose_reflected_answer(
            proposed,
            ref,
            allow_override=False,
        )
        v = ref.get("verdict", "uncertain")

        print(f"verdict: {v} | calls used: {get_call_count()}")

        records.append(
            {
            "attempt": idx,
            "strategy": strat,
            "proposed": proposed,
            "verdict": v,
            "candidate": candidate,
            "calls": get_call_count(),
        })

        # 2c. check if we can stop early
        if (v == "correct"):
            print("verdict correct - stopping early.")
            return normalize_answer(candidate)

        # else update our best-so-far fallback
        cur_str = STRATEGY_STRENGTH.get(strat, 0)
        prev_str = STRATEGY_STRENGTH.get(best_strat, 0)
        cur_rank = VERDICT_RANK.get(v, 0)
        prev_rank = VERDICT_RANK.get(best_v, -1)

        # tie breaking logic for fallbacks
        if (not best_ans or cur_rank > prev_rank or (cur_rank == prev_rank and cur_str > prev_str)):
            best_ans = candidate
            best_strat = strat
            best_v = v

        print(f"escalating from {strat}...")

    # 3. if we got here nothing was perfect
    if not best_ans:
        # this usually means everything was too expensive
        best_ans = "Unable to determine answer within budget."
        best_strat = "none"

    print(f"\n--- final decision: using fallback from {best_strat} ---")
    print(f"final answer: {best_ans[:100]}...")
    
    return normalize_answer(best_ans)
