from agent.llm import call_llm
from typing import Dict, Any

def direct_answer(question: Dict[str, Any]) -> str:
    '''
    This is 1/8 inferencen-time strategies - and the simplest of them
    Just askign the agent here for a direct answer (zero-shot)
    Used for the more basic questions so we're not overextending, overcomplication, and overspending
    '''
    # added clause to make sure reasoning doesnt occur
    prompt = f"Answer the following question directly without reasoning:\n\n{question.get('input', '')}"
    return call_llm(prompt)



