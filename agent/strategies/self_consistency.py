from agent.llm import call_llm, get_call_count, MAX_CALLS_PER_QUESTION
from agent.strategies.chain_of_thought import cot_reason, extract_final_answer

def self_consistency(question: str, k: int = 3) -> dict:
    """
    this is the self-consistency strategy.
    we just run cot a bunch of times and pick the answer that comes up most.
    it helps a lot when the model is being a bit random.
    """

    # need to save at least 1 call for the final reflection step
    buffer = 1  
    curr_count = get_call_count()
    left = MAX_CALLS_PER_QUESTION - curr_count
    can_use = left - buffer
    
    if (can_use <= 0):
        # if we're basically out of money just quit
        print("low budget fallback triggered")
        return {
            "final_answer": "Error: Budget exhausted",
            "votes": {"Error: Budget exhausted": 1},
            "raw_outputs": ["Budget exhausted"],
            "extracted_answers": ["Error: Budget exhausted"]
        }
        
    if can_use == 1:
        # dont bother with voting if we only have one shot left
        ans = cot_reason({"input":  question})
        return {
            "final_answer": ans,
            "votes": {ans: 1},
            "raw_outputs": [ans],
            "extracted_answers": [ans]
        }
        
    elif can_use == 2:
        k = 2
    else:
        # dont try to run more than we can afford
        k = min(k, can_use)
    
    prompt = (
        f"Think step by step and then answer.\n"
        f"You must end your response with 'FINAL_ANSWER: ' followed by your final answer.\n\n"
        f"{question}"
    )
    
    print("--- doing self-consistency check ---")
    
    raws = []
    extracted = []
    votes = {}
    
    for i in range( k ):
        # high temp helps get different paths
        res = call_llm(
            prompt,
            system="You are a careful solver. Reason step-by-step.",
            temperature=0.7
        )
        ans = extract_final_answer(res)
        
        raws.append(res)
        extracted.append(ans)
        
        # update the vote counts
        votes[ans] = votes.get(ans, 0) + 1
        
        print(f"attempt {i+1} got: {ans}")

    # tie breaking logic: earlier answer wins if votes are equal
    def get_rank(a):
        # count is primary, then we check which one came first
        return ( votes[a], -extracted.index(a))
        
    best = max(votes.keys(), key=get_rank)
    
    print(f"winner: {best}\n")

    res_dict = {
        "final_answer": best,
        "votes": votes,
        "raw_outputs": raws,
        "extracted_answers": extracted
    }

    return( res_dict )



