import re
import ast
import operator as _op
import math
import long_responses as long
from difflib import SequenceMatcher
import datetime
import difflib
import random
import openai
from openai import OpenAI
import os

# Load OpenAI API key from environment variable to avoid exposing secrets in code.
# Set the env var `OPENAI_API_KEY` on your system instead of hard-coding the key.
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key) if api_key else None

def ask_gpt(user_input):
    """Try to get response from GPT-4. Falls back to local chatbot if API key is missing or fails."""
    if not client or not api_key:
        return get_response(user_input)
    
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": user_input}
            ],
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[INFO: GPT-4 request failed. Using local chatbot.]")
        return get_response(user_input)

def chatbot():
    while True:
        user_input = input("USER: ")
        if user_input.lower() in ["exit", "quit"]:
            print("CHAT_III: Goodbye!")
            break
        response = ask_gpt(user_input)
        print(f"CHAT_III: {response}")        

# Response cache to avoid recomputing same inputs
response_cache = {}

# Conversation context/memory
conversation_history = []
#Validate user input
def is_valid_input(user_input):
    if not user_input or not isinstance(user_input, str):
        return False
    if len(user_input.strip()) == 0:
        return False
    return True

def calculate_similarity(a, b):
    """Calculate similarity between two strings (0-1)"""
    return SequenceMatcher(None, a, b).ratio()


# --- Safe math evaluation -------------------------------------------------
# Allowed binary operators
_ALLOWED_BINOPS = {
    ast.Add: _op.add,
    ast.Sub: _op.sub,
    ast.Mult: _op.mul,
    ast.Div: _op.truediv,
    ast.Pow: _op.pow,
    ast.Mod: _op.mod,
}

# Allowed unary operators
_ALLOWED_UNARYOPS = {
    ast.UAdd: lambda x: x,
    ast.USub: _op.neg,
}

# Whitelisted math functions (from math module)
_MATH_FUNCS = {name: getattr(math, name) for name in (
    'sqrt', 'sin', 'cos', 'tan', 'log', 'log10', 'exp', 'fabs', 'floor', 'ceil', 'factorial',
    'degrees', 'radians') if hasattr(math, name)}

# Add some constants
_MATH_CONSTS = {'pi': math.pi, 'e': math.e}


def _eval_node(node):
    """Recursively evaluate an AST node in a safe restricted environment."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Num):  # Py<=3.7
        return node.n
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        op_type = type(node.op)
        if op_type in _ALLOWED_BINOPS:
            return _ALLOWED_BINOPS[op_type](left, right)
        raise ValueError('Operator not allowed')
    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        op_type = type(node.op)
        if op_type in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[op_type](operand)
        raise ValueError('Unary operator not allowed')
    if isinstance(node, ast.Call):
        # only allow direct function names (no attributes)
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in _MATH_FUNCS:
                args = [_eval_node(a) for a in node.args]
                return _MATH_FUNCS[func_name](*args)
        raise ValueError('Function calls not allowed or not whitelisted')
    if isinstance(node, ast.Name):
        if node.id in _MATH_CONSTS:
            return _MATH_CONSTS[node.id]
        raise ValueError('Name not allowed')
    if isinstance(node, ast.Expr):
        return _eval_node(node.value)
    raise ValueError('Unsupported expression')


def evaluate_math_expression(expr):
    """Safely evaluate a math expression string and return a number.

    Supports basic arithmetic, parentheses, **, %, and whitelisted math functions/constants.
    Raises ValueError on invalid or unsafe expressions.
    """
    # normalize caret to power and remove commas
    expr = expr.replace('^', '**')
    expr = expr.replace(',', '')
    # parse expression into AST
    try:
        tree = ast.parse(expr, mode='eval')
    except Exception as e:
        raise ValueError('Invalid expression') from e
    return _eval_node(tree.body)


def extract_expression_from_text(text):
    """Try to extract a math expression from free text.

    Removes common leading words like 'calculate', 'what is', etc.
    Returns the cleaned expression string or None if none detected.
    """
    low = text.lower().strip()
    # common prefixes
    low = re.sub(r"^(calculate|compute|what is|what's|evaluate|solve|find|answer|how much is|how many|how much)\s+", '', low)
    # normalize hyphens used in numbers (e.g., twenty-one)
    low = low.replace('-', ' ')

    # Convert English number words to digits (e.g., 'two' -> '2', 'twenty three' -> '23')
    def words_to_number(tokens):
        units = {
            'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
            'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
            'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14,
            'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19
        }
        tens = {
            'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50,
            'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90
        }
        scales = {'hundred': 100, 'thousand': 1000, 'million': 1000000, 'billion': 1000000000}

        total = 0
        current = 0
        i = 0
        # handle decimal point
        if 'point' in tokens:
            point_index = tokens.index('point')
            int_part = tokens[:point_index]
            frac_part = tokens[point_index+1:]
            int_val = words_to_number(int_part) if int_part else 0
            # convert frac words to digits (one two -> .12)
            frac_digits = []
            for w in frac_part:
                if w in units:
                    frac_digits.append(str(units[w]))
                elif w.isdigit():
                    frac_digits.append(w)
                else:
                    # stop or unexpected token
                    break
            if frac_digits:
                return float(str(int_val) + '.' + ''.join(frac_digits))
            return float(int_val)

        while i < len(tokens):
            w = tokens[i]
            if w in units:
                current += units[w]
            elif w in tens:
                current += tens[w]
            elif w == 'and':
                pass
            elif w in scales:
                scale = scales[w]
                if current == 0:
                    current = 1
                current *= scale
                total += current
                current = 0
            elif w.isdigit():
                current += int(w)
            else:
                # unknown word; cannot convert
                return None
            i += 1
        return total + current

    def convert_number_words_in_text(s):
        words = s.split()
        number_words = set([
            'zero','one','two','three','four','five','six','seven','eight','nine','ten',
            'eleven','twelve','thirteen','fourteen','fifteen','sixteen','seventeen','eighteen','nineteen',
            'twenty','thirty','forty','fifty','sixty','seventy','eighty','ninety',
            'hundred','thousand','million','billion','and','point'
        ])
        i = 0
        out_words = []
        while i < len(words):
            w = re.sub(r"[^a-z0-9]", '', words[i])
            if w in number_words:
                seq = [w]
                j = i + 1
                while j < len(words):
                    w2 = re.sub(r"[^a-z0-9]", '', words[j])
                    if w2 in number_words:
                        seq.append(w2)
                        j += 1
                    else:
                        break
                num = words_to_number(seq)
                if num is not None:
                    # format floats without trailing .0
                    if isinstance(num, float) and not num.is_integer():
                        out_words.append(str(num))
                    else:
                        out_words.append(str(int(num)))
                    i = j
                    continue
                else:
                    # couldn't convert; push the current token and continue
                    out_words.append(words[i])
                    i += 1
            else:
                out_words.append(words[i])
                i += 1
        return ' '.join(out_words)

    low = convert_number_words_in_text(low)
    # Replace common verbal operators with symbols
    replacements = [
        (r"\bplus\b", '+'),
        (r"\bminus\b", '-'),
        (r"\btimes\b", '*'),
        (r"\bx\b", '*'),
        (r"\bmultiplied by\b", '*'),
        (r"\bdivided by\b", '/'),
        (r"\bover\b", '/'),
        (r"\bmodulo\b", '%'),
        (r"\bmod\b", '%'),
        (r"\bto the power of\b", '**'),
        (r"\bpower of\b", '**'),
        (r"\bpower\b", '**'),
        (r"\bwhat is\b", ''),
    ]
    for patt, sub in replacements:
        low = re.sub(patt, sub, low)

    # If text contains at least one digit or math operator, consider it an expression
    if re.search(r'[0-9]', low) or any(op in low for op in ('+', '-', '*', '/', '^', '%', '**')):
        # remove words like 'please' and trailing punctuation
        cleaned = re.sub(r'please', '', low)
        cleaned = cleaned.strip(' .?')
        return cleaned
    return None

#Match user input to recognised words despite typos
def handle_typos(user_input, user_message, recognised_words, threshold=0.7):
    corrected = []
    for word in user_input:
        best_match = word
        best_score = threshold
        for recognized in recognised_words:
            score = calculate_similarity(word, recognized)
            if score > best_score:
                best_score = score
                best_match = recognized
        if best_score > threshold:
            corrected.append(best_match)
        else:
            corrected.append(word)
    return corrected

def message_probability(user_message, recognised_words, single_response=False, required_words=[]):
    message_certainty = 0
    has_required_words = True

    # Counts how mnay words are present in each predefined message
    for word in user_message:
        if word in recognised_words:
            message_certainty += 1

    # Calculates the percent of recognised words in a user message        
    percentage = float(message_certainty) / float(len(recognised_words))

    for word in required_words:
        if word not in user_message:
            has_required_words = False
            break   

    if has_required_words or single_response:
        return int(percentage * 100)
    else:
        return 0
    
def check_all_messages(message):
    highest_prob_list = {}

    def response(bot_response, list_of_words, single_response=False, required_words=[]):
        nonlocal highest_prob_list
        highest_prob_list[bot_response] = message_probability(message, list_of_words, single_response, required_words)

    # Responses--------------------------------------------------------------------------------------------------------
    response('Hello!👋', ['hello', 'hi', 'hey', 'sup', 'heyo'], single_response=True)
    response('I\'m doing fine, and you?😊', ['how', 'are', 'you', 'doing'], required_words=['how'])
    response('You\'re welcome!🙂', ['thank', 'thanks'], single_response=True)
    response('I don\'t eat, I am a bot obviously.',['what','do','you','eat'],single_response=True)
    response('I am a bot created to assist you.🤖',['Who','are','you'],single_response=True)
    response('I am here to help you answer your questions',['what','can','you','do'],single_response=True)
    response('Goodbye! Have a great day!👋',['bye','goodbye'],single_response=True)
    response('I am a bot created by Maxkarl.🤖',['created',],single_response=True)
    response('I am Jarvis your simple I chatbot', ['tell', 'me', 'your', 'name'], required_words=['name'])
    # Replace rephrase wording so users don't see bot 'thoughts'
    response("Sorry, I didn't catch that.", ['what', 'did', 'you', 'say'], single_response=True)
    response('I\'m here 24/7!', [ 'when', 'are', 'you','available'], required_words=['available'])
    response('I like talking to you!', ['do', 'you', 'like', 'me'], required_words=['like'])
    response('That\'s great! I love learning new things.😄', ['tell', 'me', 'something'], required_words=['tell','me','something'])
    response('I\'m sorry to hear that. How can I help?', ['sad', 'bad', 'upset', 'angry'], single_response=True)
    response('That sounds amazing! Tell me more!🎉', ['good', 'great', 'awesome', 'excellent'], single_response=True)
    response('I\'m not sure about that. Can you explain further?', ['explain', 'understand', 'mean'], required_words=['explain'])
    response('I appreciate the question! I\'m always learning.', ['what', 'do', 'you', 'think'], required_words=['think'])
    response('That\'s an interesting topic!', ['interesting', 'neat'], single_response=True)
    response('Sure! I\'d be happy to help with that.', ['help', 'assist', 'support'], single_response=True)
    response('I\'m not programmed to do that, but I can learn!', ['can', 'you', 'do', 'this'], required_words=['can'])
    response('Have a nice day! See you later!👋', ['see', 'you', 'later', 'bye'], required_words=['later'])
    response('I\'m always here if you need me.💪', ['need', 'you', 'help'], required_words=['need'])
    # Removed 'let me think' wording to avoid showing bot 'thoughts' in the UI
    response('That\'s a good question.', ['why', 'reason', 'cause'], required_words=['why','reason'])
    response('I\'m not sure, but I\'m learning every day!', ['i', 'don\'t', 'know'], required_words=['know'])
    response('It is cool right?💫🔥',['that' ,'is','cool'], required_words=['cool'])
     # Time request (handles typos with difflib)
    if difflib.get_close_matches("time", message, cutoff=0.8):
        return f"The current time is {datetime.datetime.now().strftime('%H:%M')}."
    # Date request
    if "date" in message:
        return f"Today’s date is {datetime.datetime.now().strftime('%A, %d %B %Y')}."
    # Joke
    if "joke" in message or "jokes" in message:
        jokes = [
            "Why don’t scientists trust atoms? Because they make up everything!😂",
            "I told my computer I needed a break, and it said 'No problem — I’ll go to sleep😂😂.'",
            "Why did the scarecrow win an award? Because he was outstanding in his field!😂😂🥀"
        ]
        return random.choice(jokes)

    # Motivational quotes
    if "motivate" in message or "quotes" in message or "quote" in message or "motivational" in message:
        quotes = [
            "Believe you can and you’re halfway there🔥.",
            "Don’t watch the clock; do what it does. Keep going 👨‍🦯🥀.",
            "Success is not final, failure is not fatal: it is the courage to continue that counts.💫💫💯"
        ]
        return random.choice(quotes)
    
    # Trivia
    if "trivia" in message or "fact" in message or"facts" in message:
        facts = [
            "Did you know? Honey never spoils.",
            "Bananas are berries, but strawberries aren’t.",
            "Octopuses have three hearts."
        ]
        return random.choice(facts)

    best_match = max(highest_prob_list, key=highest_prob_list.get)

    return long.unknown() if highest_prob_list[best_match] < 1 else best_match

# Getting the response given
def get_response(user_input):
    """Get bot response with validation and caching"""
    # Validate input
    if not is_valid_input(user_input):
        return "Please enter a valid message."
    # Try math evaluation first (e.g. 'calculate 2+2' or 'what is 5*(3+2)')
    expr = extract_expression_from_text(user_input)
    if expr:
        try:
            result = evaluate_math_expression(expr)
            # pretty-format result
            if isinstance(result, float):
                # remove insignificant trailing zeros
                result_str = ('{:.10f}'.format(result)).rstrip('0').rstrip('.')
            else:
                result_str = str(result)
            # Cache and history as usual
            response_cache[user_input] = result_str
            conversation_history.append({"user": user_input, "bot": result_str})
            return result_str
        except ValueError:
            # Return a math-specific failure message instead of falling back to general responses
            err_msg = "Sorry, I couldn't evaluate that expression."
            response_cache[user_input] = err_msg
            conversation_history.append({"user": user_input, "bot": err_msg})
            return err_msg

    # Check cache
    if user_input in response_cache:
        return response_cache[user_input]
    
    # Process input
    spilt_message = re.split(r'\s+|[,;?!.-]\s*', user_input.lower())
    spilt_message = [word for word in spilt_message if word]  # Remove empty strings
    
    response = check_all_messages(spilt_message)
    
    # Cache the response
    response_cache[user_input] = response
    
    # Store in conversation history
    conversation_history.append({"USER": user_input, "JARVIS": response})
    
    return response

def clear_cache():
    """Clear response cache"""
    global response_cache
    response_cache = {}

def get_conversation_history():
    """Get full conversation history"""
    return conversation_history

def clear_history():
    """Clear conversation history"""
    global conversation_history
    conversation_history = []

# Testing the response system
if __name__ == "__main__":
    import sys
    import io
    # Force UTF-8 output on Windows
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("🤖 Welcome to AI Chatbot III!".upper())
    print(" 'Clear' to clear history, 'Bye' to quit\n")
    
    while True:
        try:
            user_input = input('USER: ').strip().lower()
            
            if not user_input:
                continue
            
            if user_input.lower() == 'bye'or user_input.lower() == 'Bye':
                print('Goodbye!')
                break
            
            if user_input.lower() == 'clear' or user_input.lower() == 'Clear':
                clear_cache()
                clear_history()
                print('Cache and history cleared!\n')
                continue
            
            bot_response = get_response(user_input)
            print(f'JARVIS: {bot_response}\n')
            
        except KeyboardInterrupt:
            print('\nGoodbye!')
            break
        except TypeError as e:
            print(f"Error: {e}")
            continue