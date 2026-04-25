import re
from typing import Dict, Any

from agent.llm import call_llm, get_call_count, MAX_CALLS_PER_QUESTION
from agent.strategies.chain_of_thought import cot_reason, extract_final_answer

# look for the branch number the judge Liked best
def parse_best_branch(text: str, num_branches: int) -> int:
    match = re.search(r'BEST_BRANCH:\s*(\d+)', text)
    if match:
        branch = int(match.group(1))
        if 1 <= branch <= num_branches:
            return branch
    return 1  # safety fallback if the judge didnt follow formatting

def mini_tree_search(question: str, branches: int = 3) -> dict:
    """
    mini tree search (basically tree-of-thought).
    we generate a few different ways to solve it and then let a judge pick the best one.
    """
    
    # same budget check as before, need to save one for the end
    buffer = 1  
    curr_count = get_call_count()
    left = MAX_CALLS_PER_QUESTION - curr_count
    can_use = left - buffer
    
    # we need at least 2 branches + 1 judge call (3 total) to justify the strategy
    if can_use < 3:
        # if and only if we're out of money, just do cot
        ans = cot_reason({"input": question}, print_cot_reasoning=False)
        return {
            "final_answer": ans,
            "candidates": [
                {"branch": 1, "raw_output": ans, "extracted_answer": ans}
            ],
            "raw_judgment": "Fallback to CoT due to budget.",
            "best_branch": 1
        }
        
    num_b = min(branches, can_use - 1)
    
    print("--- tree search starting -=--")
    
    candidates = []
    
    # trying different 'styles' for each branch so they don't all say the same thing
    branch_styles = {
        1: "Solve directly and conservatively.",
        2: "Look carefully for traps, hidden assumptions, and misleading wording.",
        3: "Solve by eliminating wrong options or invalid possibilities."
    }
    
    for i in range(1, num_b + 1):
        style = branch_styles.get(i, "Use an alternative valid reasoning path.")
        
        branch_prompt = (
            f"Question:\n{question}\n\n"
            f"You are Branch {i}. {style}\n"
            f"Keep your reasoning concise: no more than 8 bullet points or 150 words.\n"
            f"You must end your response with exactly 'FINAL_ANSWER: ' followed by your final answer."
        )
        
        # lets use some temperature here to get diverse thinking
        branch_res = call_llm(
            branch_prompt, 
            system="You are an expert problem solver.",
            temperature=0.7,
            max_tokens=512
        )
        extracted_ans = extract_final_answer(branch_res)
        
        candidates.append({
            "branch": i,
            "raw_output": branch_res,
            "extracted_answer": extracted_ans
        })
        
        print(f"branch {i} done. answer: {extracted_ans}")
        
    # judge time
    judge_prompt = f"Original Question:\n{question}\n\nHere are {num_b} candidate solutions:\n\n"
    
    for cand in candidates:
        b_num = cand['branch']
        b_ans = cand['extracted_answer']
        b_raw = cand['raw_output']
        judge_prompt += f"--- Candidate {b_num} ---\nReasoning:\n{b_raw}\nAnswer: {b_ans}\n\n"
        
    judge_prompt += (
        f"Evaluate the candidates for correctness, logical consistency, and satisfying constraints.\n"
        f"Pick the BEST_BRANCH number (from 1 to {num_b}).\n\n"
        f"You must output EXACTLY in this format:\n"
        f"BEST_BRANCH: <number>\n"
        f"FINAL_ANSWER: <the extracted answer for that branch>"
    )
    
    # keep judge temperature at 0 so it stays objective
    judge_res = call_llm(
        judge_prompt, 
        system="You are an expert judge for mathematical and logical reasoning.",
        temperature=0.0,
        max_tokens=256
    )
    
    best_b = parse_best_branch(judge_res, num_b)
    
    # gotta map back to the candidate index (0-indexed)
    # we use the already extracted answer from the candidate, not the judges rewrite
    final_answer = candidates[best_b - 1]["extracted_answer"]
        
    print(f"judge picked branch {best_b}")
    print(f"final answer: {final_answer}\n")
    
    return {
        "final_answer": final_answer,
        "candidates": candidates,
        "raw_judgment": judge_res,
        "best_branch": best_b
    }



