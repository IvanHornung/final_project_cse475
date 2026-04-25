import re
from agent.llm import call_llm, get_call_count, MAX_CALLS_PER_QUESTION
from agent.strategies.chain_of_thought import cot_reason, extract_final_answer

# regex to grab the subquestions the model makes
def parse_subquestions(text: str) -> list:
    # this just looks for 'SUBQUESTION_X:' and grabs the rest of the line
    return re.findall(r"SUBQUESTION_\d+:\s*(.*)", text)

def decomposition(question: str, max_subquestions: int = 3) -> dict:
    """
    decomposition strategy: break the hard stuff into smaller pieces, 
    solve those, then combine them.
    """
    
    # we need to save at least one call for the final reflection pass later
    buffer = 1  
    current_count = get_call_count()
    remaining = MAX_CALLS_PER_QUESTION - current_count
    can_use = remaining - buffer
    
    # if we're low on calls, don't bother splitting - just do CoT and save time
    if can_use < 3:
        # fallback to cot if we're basically out of budget
        ans = cot_reason({"input": question}, print_cot_reasoning=False)
        return {
            "final_answer": ans,
            "subquestions": [],
            "subanswers": [],
            "raw_decomposition": "",
            "raw_synthesis": ans
        }
    
    # don't try to solve more sub-q's than we have calls for
    # (1 for decomp + 1 for synth means we have can_use - 2 for actual work)
    max_sq = min(max_subquestions, can_use - 2)
    
    print("--- starting decomposition--")
    
    # prompt to split the question up
    decomp_prompt = (
        f"Break the following question down into at most {max_sq} simpler subquestions "
        f"that need to be answered to solve the main question.\n\n"
        f"Question: {question}\n\n"
        f"Output exactly in this format:\n"
        f"SUBQUESTION_1: <first subquestion> \n"
        f"SUBQUESTION_2: <second subquestion>\n"
        f"Only include as many as needed."
    )
    
    # experts are better at splitting things up apparently
    decomp_res = call_llm(decomp_prompt, 
        system="You are an expert at breaking down complex problems. Output only the requested format."
    )
    
    subquestions = parse_subquestions(decomp_res)
    # just in case the model ignored the limit
    subquestions = subquestions[:max_sq]
    
    # handle case where the model messed up the formatting
    if not subquestions:
        # if the regex failed, just do a normal cot
        ans = cot_reason({"input": question}, print_cot_reasoning=False)
        return {
            "final_answer": ans,
            "subquestions": [],
            "subanswers": [],
            "raw_decomposition": decomp_res,
            "raw_synthesis": ans
        }
        
    subanswers = []
    for idx, sq in enumerate(subquestions, start=1):
        # just reuse the cot strategy for each smaller part
        # note: turning off the internal cot printing to keep things clean
        ans = cot_reason({"input": sq}, print_cot_reasoning=False)
        subanswers.append(ans)
        print(f"subanswer {idx}: {ans}")
        
    # now we pipe everything back into the final synthesis prompt
    synth_prompt = (
        f"Original Question: {question}\n\n"
        f"Subquestions and Answers:\n"
    )
    for q, a in zip(subquestions, subanswers):
        synth_prompt += f"Q: {q}\nA: {a}\n\n"
        
    synth_prompt += (
        f"Based on these subanswers, provide the final answer to the original question.\n"
        f"You must end your response with exactly 'FINAL_ANSWER: ' followed by your final answer."
    )
    
    # combine it all together
    synth_res = call_llm(synth_prompt, system="You are a careful solver. Synthesize the subanswers into a final answer.")
    final_answer = extract_final_answer(synth_res)
    
    print(f"final synthesis answer: {final_answer}\n")
    

    
    return {
        "final_answer": final_answer,
        "subquestions": subquestions,
        "subanswers": subanswers,
        "raw_decomposition": decomp_res,
        "raw_synthesis": synth_res
    }






