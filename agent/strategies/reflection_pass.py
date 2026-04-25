from agent.llm import call_llm

# simple helper to grab the verdict from the raw text
def extract_verdict(text: str) -> str:
    if "VERDICT:" in text:
        # split by verdict tag and take the next word basically
        line = text.split("VERDICT:")[-1].split("\n")[0].strip().lower()        #JEEZ
        if ( "incorrect" in line ):
            return "incorrect"
        elif "correct" in line:
            return "correct"
        elif "uncertain" in line:
            return "uncertain"
        return( line )
    return "uncertain"

def extract_final_answer(raw: str) -> str:
    #we told the model to use FINAL_ANSWER: so hopefully it did
    if "FINAL_ANSWER:" in raw:
        return raw.split("FINAL_ANSWER:")[-1].strip()
    return raw.strip()

def choose_reflected_answer(proposed: str, result: dict, allow_override: bool = False) -> str:
    """
    reflection can flag errors but we dont always want to trust it 
    over the original strategy since it can get confused too.
    """
    v = result.get("verdict", "uncertain")
    ans = result.get("final_answer", "").strip()
    raw = result.get("raw_output", "").lower()
    p = proposed.strip()

    if ( v == "correct"):
        return p

    if v == "incorrect":
        if not allow_override:
            # override is off so u just use the original guess
            return p

        # sanity check: if the verifier says the proposed answer in its own logic,
        # it probably actually liked it and just messed up the verdict tag.
        p_low = p.lower()
        if p_low  and  p_low in raw:
            return p

        if ans:
            return ans

    return p

def reflection_pass(question: str, proposed_answer: str) -> dict:
    '''
    this is one of the strat techniques.
    just a secondary check where u ask the model to look at the work again.
    helpful for catching dumb mistakes.
    '''


    prompt = (
        f"You are a verifier. Check if the proposed answer is correct for the given question.\n"
        f"Question:\n{question}\n\n"
        f"Proposed Answer:\n{proposed_answer}\n\n"
        f"Think step-by-step to verify the answer.\n"
        f"End your response with exactly:\n"
        f"VERDICT: correct/incorrect/uncertain\n"
        f"FINAL_ANSWER: <repeat the correct answer, provide a corrected answer if incorrect, or best available answer if uncertain>"
    )
    
    # strictly formatted verification call
    res = call_llm(prompt, system="You are a strict verifier. Follow the requested format exactly.")
    
    v = extract_verdict(res)
    ans = extract_final_answer(res)
    
    reflection_res = {
        "verdict": v,
        "final_answer": ans,
        "raw_output": res
    }
    
    # logic to decide if we keep the old answer or the new one
    final = choose_reflected_answer(proposed_answer, reflection_res, allow_override=False)
    
    print("\n--- reflection pass results ---")
    #print(f"Proposed: {proposed_answer}")
    print(f"verdict was: {v}")
    print(f"final verified answer: {final}\n")
    
    reflection_res["final_answer"] = final
    
    return( reflection_res )



