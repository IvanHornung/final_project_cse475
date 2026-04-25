import ast
import operator
import re
import string

from agent.llm import call_llm, get_call_count, MAX_CALLS_PER_QUESTION
from agent.strategies.chain_of_thought import extract_final_answer


# THIS IS OUR TINY LOCAL TOOLBOX

def safe_math_eval(expr: str) -> str:
    #using ast because eval() is scary and we dont want to die
    ops = {
        ast.Add: operator.add,
         ast.Sub: operator.sub,
        ast.Mult: operator.mul,
         ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg
    }

    def _eval(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float) ):
                return node.value
            raise TypeError("only numeric constants allowed")

        elif isinstance(node, ast.BinOp):
            return ops[ type(node.op)]( _eval(node.left), _eval(node.right))
        elif isinstance(node, ast.UnaryOp):
            return ops[type(node.op)](_eval(node.operand))
        else:
            raise TypeError(f"unsupported ast node type {type(node)}")
    
    try:
        parsed = ast.parse(expr,mode='eval')
        res = _eval(parsed.body)
        return str(res)
    except Exception as e:
        return f"Error: {e}"

def tool_calculator(expression: str) -> str:
    return safe_math_eval(expression)

def tool_extract_numbers(text: str) -> str:
    #regex to find all numbers, even negatives and decimals
    nums = re.findall( r'-?\d+(?:\.\d+)?', text)
    if not nums:
        return "No numbers found."
    return ", ".join(nums)

def tool_compare_values(a: str, b: str) -> str:
    #hopefully these are actually numbers or itll crash
    try:
        val_a = float( a )
        val_b = float( b )
        if val_a  >  val_b:
            return f"{val_a} > {val_b}"
        elif val_a < val_b:
            return f"{val_a} < {val_b}"

        else:
            return f"{val_a} == {val_b}"
    except Exception as e:
        return f"Error: valid numeric arguments required. {e}"

def tool_normalize_text(text: str) -> str:
    #just basic formatting stuff
    t = text.lower()
    t = t.translate(str.maketrans('','', string.punctuation))
    return(  " ".join(t.split()) )


def run_tool(name: str, input_str: str) -> str:
    #simple router to call the right tool
    name = name.strip().lower()
    if name == "calculator":
        return tool_calculator(input_str)
    elif name == "extract_numbers":
        return tool_extract_numbers(input_str)
    elif name == "compare_values":

        #handle inputs carefully, either commas or spaces work
        if ',' in input_str:
            parts = input_str.split(",")
            return tool_compare_values(parts[0].strip(), parts[1].strip())
        else:
            parts = input_str.split()
            if len(parts)>=2:
                return tool_compare_values(parts[0],parts[1])
            return "Error: compare_values requires two arguments separated by comma or space."
    elif name == "normalize_text":
        return tool_normalize_text(input_str)

    else:
        return f"Error: Unknown tool '{name}'."

# END OF LOCAL TOOLBOX


#logic for reAct

def parse_action(text: str) -> dict:
    #we only want to find one action or else it gets confusing
    count = 0
    act, inp = None, None
    for line in text.split("\n"):
        if line.startswith("ACTION:"):
            #ex: ACTION: calculator
            count += 1
            if count == 1:
                act = line.split("ACTION:", 1)[1].strip()

        elif line.startswith("ACTION_INPUT:"):
            #ex: ACTION_INPUT: 10 + 20
            if count == 1 and inp is None:
                inp = line.split("ACTION_INPUT:", 1)[1].strip()
                inp = inp.strip('"').strip("'")
                
    if count > 1:
        return {"action": "INVALID_MULTIPLE", "action_input": ""}
        
    return {"action": act, "action_input": inp}

def react_with_tools(question: str, max_steps: int = 4) -> dict:
    """
    react strategy.
    combines reasoning with local actions to solve hard stuff.
    this one is heavy on the tokens 
    """

    #budget safety check
    buffer = 1
    remaining = MAX_CALLS_PER_QUESTION - get_call_count()
    calls_left = remaining - buffer
    
    if (calls_left <= 0):
        return {
            "final_answer": "Error: Budget exhausted",
            "steps": [],
            "tool_calls": 0
        }
        
    print("--- starting react with tools ---")
    
    #dont let it go over the limit we have left
    limit = min(max_steps, calls_left)
    
    history = ""
    steps = []
    tc = 0
    final_ans = ""
    last_raw = ""
    

    tools_desc = \
"""
1. calculator(expression: str) -> str : Evaluate arithmetic expression reliably (e.g. 5+10*2). Action input must be mathematical.
2. extract_numbers(text: str) -> str : Extract all numbers from text. Action input must be text.
3. compare_values(a: str, b: str) -> str : Compare two numbers. Action input must be two numbers, e.g., "1.5, 3.2".
4. normalize_text(text: str) -> str : Lowercase, strip punctuation, collapse whitespace. Action input must be text.
"""
    
    # this template is huge but u need to show the model how to act
    # capitalization helps for EMPHASIS
    prompt_template = (
        f"Solve the following question by using reasoning and tools.\n\n"
        f"Available tools:{tools_desc}\n\n"
        f"Question: {question}\n\n"
        f"ReAct Protocol Requirements:\n"
        f"At each step, output exactly ONE of the following:\n\n"
        f"Option 1, tool call:\n"
        f"THOUGHT: <your reasoning>\n"
        f"ACTION: <tool_name>\n"
        f"ACTION_INPUT: <tool_input>\n\n"
        f"Then stop. Do not include another ACTION. Do not include FINAL_ANSWER in the same response.\n\n"
        f"Option 2, final answer:\n"
        f"THOUGHT: <your reasoning>\n"
        f"FINAL_ANSWER: <the final answer>\n\n"
        f"Do not simulate tool outputs yourself. If you need calculation, call calculator and wait for OBSERVATION.\n\n"
        f"Here are the previous steps:\n{{scratchpad}}"
    )
    
    for i in range(limit):
        prompt = prompt_template.format(scratchpad=history)
        
        #one call per reasoning step
        res = call_llm(
            prompt,
            system="You are a ReAct reasoning agent. Use tools logically and strictly follow the formatting.",
            temperature=0.0
        )
        
        last_raw = res
        #print(f"step {i + 1} res: {res}")
        
        if "FINAL_ANSWER:" in res:
            final_ans = extract_final_answer(res)
            steps.append({
                "raw_output": res,
                "action": "",
                "action_input": "",
                "observation": "final_answer"
            })
            break
            
        todo = parse_action(res)
        act = todo["action"]
        inp = todo["action_input"]
        
        if (act == "INVALID_MULTIPLE"):
            obs = "Error: Only one ACTION allowed per step."
            print(f"step {i + 1} failed: multiple actions")
            
            steps.append({
                "raw_output": res, "action": "", "action_input": "", "observation": obs
            })
            
            history += f"\n{res}\nOBSERVATION: {obs}\n"
        elif act and inp is not None:
            obs = run_tool(act, inp)
            tc += 1
            
            print(f"step {i+1} tool call: {act}({inp}) -> {obs}")
            
            steps.append({
                "raw_output": res,
                "action": act,
                "action_input": inp,
                "observation": obs
            })
            
            #save for the next round
            history += f"\n{res}\nOBSERVATION: {obs}\n"
            if act.lower()  ==  "calculator" and  not obs.startswith("Error:"):
                history += "You may now provide FINAL_ANSWER if enough information is available.\n"
        else:
            obs = "Error: Invalid format. You must provide both ACTION and ACTION_INPUT, or FINAL_ANSWER."
            print(f"step {i+1} format error")
            
            steps.append({
                "raw_output": res,
                "action": act if act else "",
                "action_input": inp if inp else "",
                "observation": obs
            })
            
            history += f"\n{res}\nOBSERVATION: {obs}\n"
            
    if not final_ans:
        #if we timed out, try to grab whatever looks like an answer
        if "FINAL_ANSWER:" in last_raw:
            final_ans = extract_final_answer(last_raw)
        elif steps and steps[-1].get("observation") and not steps[-1]["observation"].startswith("Error:"):
            final_ans = steps[-1]["observation"]
        else:
            final_ans = last_raw.strip().split("\n")[-1]

    print(f"final answer from react: {final_ans}\n")
    
    return {
        "final_answer": final_ans,
        "steps": steps,
        "tool_calls": tc
    }



