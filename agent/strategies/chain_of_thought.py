from agent.llm import call_llm
from typing import Dict, Any

# simple parser for the final answer
# honestly, sometimes the model forgets the prefix so we just fallback to the whole thing
def extract_final_answer(text: str) -> str:
    # look for the marker we told the LLM to use
    if "FINAL_ANSWER:" in text:
        parts = text.split("FINAL_ANSWER:")
        ans = parts[-1].strip()
        return ans
    
    # if it missed the tag, just return trimmed text and hope for the best
    return text.strip()

def cot_reason(question: Dict[str, Any], print_cot_reasoning: bool = True) -> str:
    """
    cot inference strategy - thinking step by step.
    this is the second technique we're trying. it's basically a one-shot cot.
    the model handles the reasoning, we just extract the answer at the end.
    """

    # instruction to make it actually do cot
    # the 'FINAL_ANSWER:' tag is super important for extraction luck
    prompt = (
        f"Think step by step and then answer.\n"
        f"You must end your response with 'FINAL_ANSWER: ' followed by your final answer.\n\n"
        f"{question.get('input', '')}"
    )

    # note: using a specific system prompt to nudge it towards better reasoning
    res = call_llm(prompt, system="You are a careful solver. Reason step-by-step.")
    
    answer = extract_final_answer(res)
    
    # just for debugging/logging in the terminal
    # if print_cot_reasoning:
    #     print("-" * 20)
    #     # print(f"Processing: {question.get('input', '')[:50]}...")
    #     print("RAW OUTPUT FROM LLM:")
    #     print(res)
    #     print("-" * 20)
        
    # print(f"Extracted Answer: {answer}")
    # print()
    
    return answer










