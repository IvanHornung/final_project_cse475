from agent.llm import call_llm, get_call_count, MAX_CALLS_PER_QUESTION
from agent.strategies.chain_of_thought import cot_reason, extract_final_answer






# look for the needs revision flag in the model output
def extract_needs_revision(text: str) -> bool:
    if "NEEDS_REVISION:" in text:
        val = text.split("NEEDS_REVISION:")[-1].strip().lower()
        if val.startswith("yes"):
            return True
    return False

def self_refine(question: str) -> dict:
    """
    self-refine strategy.
    we generate an answer first, then ask the model to critique its own work,
    and finally revise it if it thinks something is wrong.
    """
    
    # saving one call for the final reflection step
    buffer = 1
    current_count = get_call_count()
    left = MAX_CALLS_PER_QUESTION - current_count
    can_use = left - buffer
    
    if (can_use <= 0):
        # if budget is dead just exit
        print("low budget fallback for self-refine")
        return {
            "final_answer": "Error: Budget exhausted",
            "initial_answer": "Error: Budget exhausted",
            "critique": "",
            "raw_revision": "",
            "revised_answer": "",
            "answer_changed": False
        }
        
    print("--- self-refine starting ---")
    
    if can_use == 1:
        # cant refine if we only have 1 shot left, so just do cot
        ans = cot_reason({"input":  question}, print_cot_reasoning=False)
        return {
            "final_answer": ans,
            "initial_answer": ans,
            "critique": "",
            "raw_revision": "",
            "revised_answer": "",
            "answer_changed": False
        }
        
    # step 1: get an initial guess
    init_ans = cot_reason({"input": question}, print_cot_reasoning=False)
    print(f"initial guess: {init_ans}")
    
    # step 2: critique the guess we just made
    crit_prompt = (
        f"Evaluate the following answer for factual correctness, reasoning errors, "
        f"missed constraints, formatting issues, and whether it actually addresses the question.\n\n"
        f"Question: {question}\n\n"
        f"Proposed Answer: {init_ans}\n\n"
        f"Provide your critique, and end with exactly 'NEEDS_REVISION: yes' or 'NEEDS_REVISION: no'.\n"
        f"Your response format should be:\n"
        f"CRITIQUE: <your critique>\n"
        f"NEEDS_REVISION: <yes/no>"
    )
    
    # keep temp low so it stays objective
    crit_res = call_llm(
        crit_prompt, 
        system="You are an expert critic. Evaluate the answer objectively.",
        temperature=0.0
    )
    should_rev = extract_needs_revision(crit_res)
    
    print(f"critique done. needs revision? { 'yes' if should_rev else 'no'}")
    
    # check if we can actually afford the revision step now
    if (can_use == 2  or  not should_rev):
        # return early if no bdgt left or no changes needed
        final_ans = init_ans
        return {
            "final_answer": final_ans,
            "initial_answer": init_ans,
            "critique": crit_res,
            "raw_revision": "",
            "revised_answer": "",
            "answer_changed": False
        }
        
    # step 3: actually doing the revision
    rev_prompt = (
        f"Original Question: {question}\n\n"
        f"Initial Answer: {init_ans}\n\n"
        f"Critique: {crit_res}\n\n"
        f"Based on the critique, produce a corrected and improved answer.\n"
        f"You must end your response with exactly 'FINAL_ANSWER: ' followed by your final answer."
    )
    
    # using a tiny bit of temp here just in case
    rev_res = call_llm(
        rev_prompt, 
        system="You are an expert problem solver. Revise the answer based on the critique.",
        temperature=0.2
    )
    rev_ans = extract_final_answer(rev_res)
    
    changed = rev_ans.strip() !=  init_ans.strip() 
    
    if changed:
        print(f"answer changed! new: {rev_ans}")
        final_ans = rev_ans
    else:
        final_ans = init_ans
    
    print(f"final refine output: {final_ans}\n")
    
    return {
        "final_answer": final_ans,
        "initial_answer": init_ans,
        "critique": crit_res,
        "raw_revision": rev_res,
        "revised_answer": rev_ans,
        "answer_changed": changed
    }



