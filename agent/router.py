# router/policy layer
#cheap heuristics to figure out which strat to run first.
#we dont spend any llm calls here -- just regex and word matching.

import re
from typing import Dict, Any, List

from agent.llm import get_call_count, MAX_CALLS_PER_QUESTION

# strategy imports for the runner
from agent.strategies.direct import direct_answer
from agent.strategies.chain_of_thought import cot_reason
from agent.strategies.self_consistency import self_consistency
from agent.strategies.decomposition import decomposition
from agent.strategies.self_refine import self_refine
from agent.strategies.react_tools import react_with_tools
from agent.strategies.mini_tree_search import mini_tree_search


# 1. QUESTION CLASSIFIER (pure heuristics - zero LLM calls)

# pre-compiled regex for speed
# (needed help with these..)
_NUMBER_RE       = re.compile(r'\d')
_MC_CHOICES_RE   = re.compile(r'(?:^|\n)\s*[A-E]\s*[\.\)]', re.MULTILINE)
_MC_PAREN_RE     = re.compile(r'\([A-E]\)')
_MC_INLINE_RE    = re.compile(r'(?:^|\s)[A-E]\s*[\.\)]')   

def _has_numbers(text: str) -> bool:
    return bool(_NUMBER_RE.search(text))


def _is_multiple_choice(text: str) -> bool:
    # check for A. B. C. or (A) (B) (C) styles
    if _MC_CHOICES_RE.search(text)  or  _MC_PAREN_RE.search(text):
        return True
    # inline choices - need at least 2 to be sure
    if len(_MC_INLINE_RE.findall(text)) >= 2:
        return True
    return False


# and these...
_ARITHMETIC_WORDS = {
    "calculate", "total", "difference", "product", "sum", "average",
    "interest", "cost", "price", "revenue", "discount", "tax",
    "remainder", "divide", "multiply", "subtract", "add",
    "percent", "commission", "rate", "ratio", "profit", "loss",
    "how much", "how many", "what is the value",
}

_LOGIC_PHRASES = [
    "if ", "must be true", "must be", "cannot", "always", "at least", "exactly",
    "all of the following", "necessarily", "which of these", "logically",
    "valid argument", "invalid argument", "true or false",
    "therefore", "implies", "conclude", "syllogism",
    "passes the person", "who is lying", "which statement", "none of the above",
]

_MULTI_STEP_WORDS = {
    "every", "step", "remaining", "combined", "together", "in addition",
    "first", "then", "after", "before", "because", "total", "each",
    "subsequently", "finally", "next",
}

_AMBIGUOUS_PHRASES = [
    "most likely", "except", "not ", "least", "best ", "only ",
    "does not", "is not", "are not", "cannot be",
    "additional", "over ", "unless", "which of the following is not",
    "which is not", "all except", "none of", "false", "incorrect statement",
]

def _count_hits(text: str, patterns) -> int:
    # lowercase it all to match
    t = text.lower()
    if isinstance(patterns, set):
        return sum( 1 for w in patterns if w in t )
    return sum( 1 for p in patterns if p in t )


def classify_question(q: str) -> dict:
    """
    cheap heuristic classification to pick a starting strat.
    """
    text = q.strip()
    t_low = text.lower()
    words = text.split()
    w_count = len(words)
    s_count = len([s for s in re.split(r'[.?!]', text) if s.strip()])
    signals: List[str] = []

    has_nums = _has_numbers(text)
    is_mc = _is_multiple_choice(text)
    arith = _count_hits(text, _ARITHMETIC_WORDS)
    logic = _count_hits(text, _LOGIC_PHRASES)
    multi = _count_hits(text, _MULTI_STEP_WORDS)
    ambig = _count_hits(text, _AMBIGUOUS_PHRASES)

    # currency symbols usually mean math
    if '%' in text or '$' in text or '€' in text or '£' in text:
        arith += 1
        signals.append("currency_or_percent_symbol")

    # add flags based on hits - keeping it exactly like the original diagnostics
    if has_nums: signals.append("contains_numbers")
    if is_mc: signals.append("multiple_choice")
    
    if arith >= 2:
        signals.append("arithmetic_keywords")
    elif arith == 1:
        signals.append("some_arithmetic")
        
    if logic >= 2:
        signals.append("strong_logic")
    elif logic == 1:
        signals.append("some_logic")
        
    if multi >= 2: signals.append("multi_step_keywords")
    
    if ambig >= 2:
        signals.append("strong_ambiguity")
    elif ambig == 1:
        signals.append("some_ambiguity")
        
    if w_count > 80: signals.append("long_question")
    if s_count >= 4: signals.append("multi_sentence")

    # pick a type and a recommended starting point
    # using an if-elif chain here is important so we dont overwrite the type
    if is_mc and has_nums and arith >= 1:
        q_type, strat = "multiple_choice", "cot"
    elif has_nums and arith >= 1:
        q_type, strat = "arithmetic", "react_tools"
    elif is_mc:
        if (ambig >= 1 or logic >= 1):
            q_type, strat = "multiple_choice", "mini_tree_search"
        else:
            q_type, strat = "multiple_choice", "cot"
    elif logic >= 2:
        q_type, strat = "logic", "self_consistency"
    elif (multi >= 2) or (w_count > 80 and s_count >= 3):
        q_type, strat = "multi_step", "decomposition"
    elif ambig >= 2:
        q_type, strat = "ambiguous", "mini_tree_search"
    elif w_count <= 20 and not has_nums and logic == 0:
        q_type, strat = "textual", "direct"
    else:
        # fallback if nothing else hits
        q_type, strat = "unknown", "cot"
        #i like these tuple assignemnts. python is coooool

    # difficulty guess
    if w_count <= 25 and arith == 0 and logic == 0 and ambig == 0:
        diff = "easy"
    elif w_count > 80 or logic >= 2 or ambig >= 2 or multi >= 3:
        diff = "hard"
    else:
        diff = "medium"

    return {
        "question_type": q_type,
        "difficulty": diff,
        "recommended_strategy": strat,
        "signals": signals,
    }


# 2. ROUTING POLICY - ordered strategy list

# chains to try if the first one fails reflection
_STRATEGY_CHAINS: Dict[str, List[str]] = {
    "textual":          ["direct", "cot"],
    "arithmetic":       ["react_tools", "cot", "self_consistency"],
    "commonsense":      ["cot", "mini_tree_search"],
    "ambiguous":        ["mini_tree_search", "self_consistency", "cot"],
    "logic":            ["cot", "self_consistency", "mini_tree_search"],
    "multiple_choice":  ["cot", "mini_tree_search", "self_consistency"],
    "multi_step":       ["decomposition", "mini_tree_search", "self_consistency"],
    "unknown":          ["cot", "mini_tree_search", "self_consistency"],
}


def route_question(q: str) -> List[str]:
    # get the type then return the escalation chain
    info = classify_question(q)
    q_type = info["question_type"]
    rec = info["recommended_strategy"]

    chain = list(_STRATEGY_CHAINS.get(q_type, ["cot", "mini_tree_search"]))

    # put the recommendation first if it isnt already
    if rec and rec != chain[0] and rec in chain:
        chain.remove(rec)
        chain.insert(0, rec)
    elif (rec and rec not in chain):
        chain.insert(0, rec)

    return chain


# 3. BUDGET HELPERS

_STRATEGY_COST_ESTIMATES: Dict[str, int] = {
    "direct":            1,
    "cot":               1,
    "self_consistency":  3,
    "decomposition":     4,
    "self_refine":       3,
    "react_tools":       4,
    "mini_tree_search":  4,
}


def estimate_strategy_cost(name: str) -> int:
    return _STRATEGY_COST_ESTIMATES.get(name, 2)


def has_budget_for_strategy(name: str) -> bool:
    # strat cost + 1 for the mandatory reflection pass
    rem = MAX_CALLS_PER_QUESTION - get_call_count()
    req = estimate_strategy_cost(name) + 1   
    return (rem >= req)


# 4. STRATEGY RUNNER

def run_strategy(name: str, q: str) -> Any:
    # router to the actual python files
    if name == "direct":
        return direct_answer({"input": q})
    elif name == "cot": 
        return cot_reason({"input": q}, print_cot_reasoning=False)
    elif name == "self_consistency": 
        return self_consistency(q)
    elif name == "decomposition":
        return decomposition(q)
    elif name == "self_refine":
        return self_refine(q) 
    elif name == "react_tools":
        return react_with_tools(q)
    elif name == "mini_tree_search": 
        return mini_tree_search(q)
    else:
        # fallback just in case
        return direct_answer({"input": q})


def get_final_answer(res) -> str:
    # extract the string from whatever the strat returned
    if isinstance(res, dict):
        return res.get("final_answer", "")
    return str(res).strip()


# 5. ANSWER NORMALIZATION

def normalize_answer(ans: str) -> str:
    """
    # strips traces / markdown / latex to get a clean final answer
    """
    ans = ans.strip()

    # boxed extraction for math stuff
    box = re.search(r'\\boxed\{([^{}]+)\}', ans)
    if box:
        ans = box.group(1).strip()
        ans = ans.replace('\\', '').replace('$', '').strip()
        return( ans[:4995] )

    # try tags
    if "FINAL_ANSWER:" in ans:
        ans = ans.split("FINAL_ANSWER:")[-1].strip()

    # if its still long then keep thte answer as it is for coding questiosn
    if len(ans) > 500:
        # keep code as is though (specifically for code puzzles)
        code_markers = ('import ', 'from ', 'def ', 'class ', 'return ', 'print(')
        if any( m in ans for m in code_markers ):
            # just strip the markdown fences
            # needed help with thse. im not good with regex
            ans = re.sub(r'^```\w*\n?', '', ans)
            ans = re.sub(r'\n?```$', '', ans)
            ans = ans.strip()
        else:
            lines = [l.strip() for l in ans.strip().splitlines() if l.strip()]
            
            # try to find the "the answer is X" regex first
            # needed help witht this
            pat = re.search(r'(?:the\s+answer\s+is|therefore|thus|so\s+the\s+answer\s*=)\s*[:\s]*(.+)',ans, re.IGNORECASE)
            if pat:
                cand = pat.group(1).strip().rstrip('.')
                if len(cand) < 200: 
                    ans = cand
                elif lines:
                    # if the regex hit was too long, search backwards for a clean short line
                    for line in reversed(lines):
                        c = line.strip('- *#$`').strip()
                        # skip known filler words and lines that are too long/short
                        if (1 < len(c) < 100 and not c.startswith(('So ', 'But ', 'Wait', 'Let', 'Now')) and c != '```'):
                            ans = c
                            break
                    else:
                        ans = lines[-1]
            elif lines:
                # no regex hit - search through lines for something that looks like an answer
                for line in reversed(lines):
                    c = line.strip('- *#$`').strip()
                    if (1 < len(c) < 100 
                            and c not in ('```', '```python', '```json')
                            and not c.startswith(('So ', 'But ', 'Wait', 'Let', 'Now', '$$', '\\['))):
                        ans = c
                        break
                else:
                    ans = lines[-1]

    # clean up latex symbols / markdown
    if (ans.startswith('$') and ans.endswith('$')):
        ans = ans[1:-1].strip()
    
    # fractions and dots
    # (needed help w this)
    ans = re.sub(r'\\frac\{([^}]*)\}\{([^}]*)\}', r'\1/\2', ans)
    ans = re.sub(r'\\sqrt\{([^}]*)\}', r'sqrt(\1)', ans)
    ans = ans.replace('\\cdot', '*')

    # remove wrapping quotes
    if len(ans) >= 2:
        if (ans[0] == '"' and ans[-1] == '"')  or  (ans[0] == "'" and ans[-1] == "'"):
            ans = ans[1:-1].strip()

    # final length safeguard
    if len(ans) >= 5000:
        ans = ans[:4995] + "..."

    return( ans )
