import os
import requests
from dotenv import load_dotenv

# load up the env vars from .env
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
API_BASE = os.getenv("API_BASE", "https://openai.rc.asu.edu/v1")  
API_MODEL = os.getenv("MODEL_NAME", "qwen3-30b-a3b-instruct-2507")      
MAX_CALLS_PER_QUESTION = int(os.getenv("MAX_CALLS_PER_QUESTION", "20"))

# globally tracking how many times we hit the api
GLOBAL_CALL_COUNT = 0

def call_llm(
    prompt: str, 
    system: str = "You are a careful solver. Reply ONLY with the final answer, nothing else.", 
    temperature: float = 0.7, 
    max_tokens: int = 2048
) -> str:
    """
    calls the asu llm and tracks how many times u did it. 
    stops u if u go over the 20 call limit for a single question
    """
    global GLOBAL_CALL_COUNT
    if GLOBAL_CALL_COUNT >= MAX_CALLS_PER_QUESTION:
        # dont want to get kicked off the api
        raise RuntimeError(f"Exceeded max llm calls ({MAX_CALLS_PER_QUESTION}) for this q.")
    
    GLOBAL_CALL_COUNT += 1
    
    u = f"{API_BASE}/chat/completions"
    h = { 
        "Authorization": f"Bearer {API_KEY}", 
        "Content-Type":  "application/json",
    } 
    p = {
        "model": API_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    try:
        r = requests.post(u, headers=h, json=p, timeout=60) 
        if (r.status_code == 200):
            data = r.json()
            return data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        else:
            # print error if something went wrong
            print(f"llm error {r.status_code}: {r.text}")
            return "Error: Failed to get response from LLM"
    except Exception as e:
        # catch all errors so it doesnt just die mid-run
        print(f"request failed: {str(e)}")
        return "Error: Request failed"

def reset_call_count() -> None:  
    # clear the count between questions
    global GLOBAL_CALL_COUNT
    GLOBAL_CALL_COUNT = 0

def get_call_count() -> int:
    # check how many calls u used so far
    return GLOBAL_CALL_COUNT



