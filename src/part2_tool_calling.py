# %% [markdown]
# # EN4554 Assignment 1 — Part 2: LoRA fine-tuning a small LLM for tool calling
#
# **What this notebook does (about 30–45 min on a free Colab T4):**
# 1. Defines 5 Python tools (calculator, unit converter, and three lookups that use *made-up* data:
#    weather, stock price, calendar) and a minimal agent loop (generate → parse tool call → execute → feed back → stop on plain text).
# 2. Generates a template-based dataset: **600 training conversations** (500 tool + 100 no-tool) and a
#    **held-out test set of 100 requests** (80 tool + 20 no-tool) written with *different phrasings* (separate template lists).
# 3. Evaluates the untouched `Qwen/Qwen2.5-0.5B-Instruct` (plain prompt and an improved few-shot prompt).
# 4. LoRA-finetunes it (loss on assistant turns only), evaluates again on the same test set.
# 5. Reports call validity, call accuracy, abstention, task success, and a failure analysis.
#
# Runtime → Change runtime type → **T4 GPU**. Seed = 42.

# %%
#!pip -q install "transformers>=4.51,<5" "peft>=0.15" accelerate
#!pip -q uninstall -y torchao   # Colab ships an old torchao that makes recent peft refuse to build LoRA layers

# %%
import os, sys, re, json, math, random, ast, operator, time, datetime, copy
from collections import Counter, defaultdict
import numpy as np
import torch

SEED = 42
SMOKE = os.environ.get("SMOKE", "0") == "1"          # tiny CPU smoke test (local only)
USE_DRIVE = True                                      # checkpoint to Google Drive when on Colab
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed()

DEVICE = "cuda" if (torch.cuda.is_available() and os.environ.get("FORCE_CPU", "0") != "1") else "cpu"
IN_COLAB = "google.colab" in sys.modules
OUT_DIR = "outputs_part2"
if IN_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_DIR = "/content/drive/MyDrive/EN4554_part2"
os.makedirs(OUT_DIR, exist_ok=True)
print("device:", DEVICE, "| out:", OUT_DIR, "| smoke:", SMOKE)

# %% [markdown]
# ## 1. Tools (made-up data for the lookups, so the model *must* call the tool)

# %%
_rng = random.Random(1234)   # fixed "database" seed

CITIES = ["Paris", "London", "Tokyo", "New York", "Sydney", "Cairo", "Mumbai", "Toronto", "Berlin", "Madrid",
          "Rome", "Moscow", "Beijing", "Seoul", "Bangkok", "Dubai", "Singapore", "Nairobi", "Lima", "Oslo",
          "Colombo", "Kandy", "Lisbon", "Vienna", "Athens", "Dublin", "Chicago", "Jakarta", "Istanbul", "Galle"]
CONDITIONS = ["sunny", "cloudy", "rainy", "windy", "snowy", "foggy", "stormy", "overcast"]
WEATHER_DB = {c.lower(): {"city": c, "temp_c": _rng.randint(-5, 38), "condition": _rng.choice(CONDITIONS),
                          "humidity": _rng.randint(20, 95)} for c in CITIES}

COMPANIES = {"Apple": "AAPL", "Microsoft": "MSFT", "Google": "GOOGL", "Amazon": "AMZN", "Tesla": "TSLA",
             "Nvidia": "NVDA", "Meta": "META", "Netflix": "NFLX", "Intel": "INTC", "AMD": "AMD", "IBM": "IBM",
             "Oracle": "ORCL", "Adobe": "ADBE", "Salesforce": "CRM", "Uber": "UBER", "Spotify": "SPOT",
             "Disney": "DIS", "Nike": "NKE", "Coca-Cola": "KO", "PepsiCo": "PEP"}
STOCK_DB = {t: round(_rng.uniform(15, 950), 2) for t in COMPANIES.values()}

EVENT_TITLES = ["Team standup", "Dentist appointment", "Lunch with Sam", "Project review", "Gym session",
                "Call with mom", "Lab meeting", "Assignment deadline", "Movie night", "Flight to Colombo",
                "Guitar lesson", "Doctor's appointment", "Coffee with Nimal", "Thesis meeting"]
CALENDAR_DB = {}
for d in range(1, 32):
    n = _rng.choice([0, 1, 1, 2, 2, 3])
    hours = sorted(_rng.sample(range(8, 21), n))
    CALENDAR_DB[f"2026-12-{d:02d}"] = [{"time": f"{h:02d}:00", "title": t}
                                        for h, t in zip(hours, _rng.sample(EVENT_TITLES, n))]

UNIT_ALIASES = {"km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
                "mi": "mi", "mile": "mi", "miles": "mi", "kg": "kg", "kilogram": "kg", "kilograms": "kg",
                "kilos": "kg", "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb", "c": "c", "celsius": "c",
                "°c": "c", "degrees celsius": "c", "f": "f", "fahrenheit": "f", "°f": "f", "degrees fahrenheit": "f",
                "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m", "ft": "ft", "foot": "ft",
                "feet": "ft", "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l", "gal": "gal",
                "gallon": "gal", "gallons": "gal"}
LINEAR = {("km", "mi"): 0.621371, ("kg", "lb"): 2.20462, ("m", "ft"): 3.28084, ("l", "gal"): 0.264172}
UNITS = ["km", "mi", "kg", "lb", "c", "f", "m", "ft", "l", "gal"]

def norm_unit(u):
    return UNIT_ALIASES.get(str(u).strip().lower(), str(u).strip().lower())

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}

def safe_eval(expr):
    expr = str(expr).replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    def _ev(n):
        if isinstance(n, ast.Expression): return _ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(_ev(n.right)) > 50: raise ValueError("exponent too large")
            return _OPS[type(n.op)](_ev(n.left), _ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS: return _OPS[type(n.op)](_ev(n.operand))
        raise ValueError(f"unsupported expression: {expr}")
    return _ev(ast.parse(expr, mode="eval"))

def fmt_num(x):
    x = round(float(x), 4)
    return int(x) if x == int(x) else x

def calculator(expression):
    return {"expression": expression, "result": fmt_num(safe_eval(expression))}

def convert_units(value, from_unit, to_unit):
    a, b, v = norm_unit(from_unit), norm_unit(to_unit), float(value)
    if (a, b) == ("c", "f"): r = v * 9 / 5 + 32
    elif (a, b) == ("f", "c"): r = (v - 32) * 5 / 9
    elif (a, b) in LINEAR: r = v * LINEAR[(a, b)]
    elif (b, a) in LINEAR: r = v / LINEAR[(b, a)]
    elif a == b: r = v
    else: return {"error": f"cannot convert {from_unit} to {to_unit}"}
    return {"value": fmt_num(v), "from_unit": a, "to_unit": b, "result": round(r, 2)}

def get_weather(city):
    rec = WEATHER_DB.get(str(city).strip().lower())
    return dict(rec) if rec else {"error": f"no weather data for '{city}'"}

def get_stock_price(ticker):
    t = str(ticker).strip().upper()
    return {"ticker": t, "price_usd": STOCK_DB[t]} if t in STOCK_DB else {"error": f"unknown ticker '{ticker}'"}

def get_calendar_events(date):
    d = normalize_date(date)
    if d is None: return {"error": f"could not parse date '{date}', use YYYY-MM-DD"}
    return {"date": d, "events": CALENDAR_DB.get(d, [])}

def normalize_date(s):
    s = str(s).strip()
    for f in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d.%m.%Y", "%B %d, %Y", "%B %d %Y"):
        try: return datetime.datetime.strptime(s, f).strftime("%Y-%m-%d")
        except ValueError: pass
    return None

TOOL_FUNCS = {"calculator": calculator, "convert_units": convert_units, "get_weather": get_weather,
              "get_stock_price": get_stock_price, "get_calendar_events": get_calendar_events}
TOOL_NAMES = list(TOOL_FUNCS)

def execute_tool(name, args):
    if name not in TOOL_FUNCS: return {"error": f"unknown tool '{name}'"}
    try: return TOOL_FUNCS[name](**args)
    except Exception as e: return {"error": f"{type(e).__name__}: {e}"}

def _fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}

TOOL_SCHEMAS = [
    _fn("calculator", "Evaluate an arithmetic expression exactly. Supports + - * / ** % and parentheses.",
        {"expression": {"type": "string", "description": "Arithmetic expression, e.g. '(12 + 7) * 3'"}}, ["expression"]),
    _fn("convert_units", "Convert a value between units of length, mass, temperature or volume.",
        {"value": {"type": "number", "description": "The numeric value to convert"},
         "from_unit": {"type": "string", "enum": UNITS, "description": "Unit of the given value"},
         "to_unit": {"type": "string", "enum": UNITS, "description": "Target unit"}}, ["value", "from_unit", "to_unit"]),
    _fn("get_weather", "Get the current weather for a city from the internal weather service.",
        {"city": {"type": "string", "description": "City name, e.g. 'Paris'"}}, ["city"]),
    _fn("get_stock_price", "Get the latest price (USD) of a stock by its ticker symbol.",
        {"ticker": {"type": "string", "description": "Stock ticker symbol, e.g. 'AAPL'"}}, ["ticker"]),
    _fn("get_calendar_events", "List the user's calendar events on a given date.",
        {"date": {"type": "string", "description": "Date in YYYY-MM-DD format"}}, ["date"]),
]

SYSTEM_PROMPT = ("You are a helpful assistant with access to tools. Today's date is 2026-12-01. "
                 "Use a tool only when it is needed to answer; otherwise answer directly. "
                 "After receiving a tool result, answer the user using that result.")

# Improved prompt for the "is prompting enough?" comparison (no training, same model)
FEWSHOT_PROMPT = SYSTEM_PROMPT + """

Rules:
- Weather, stock prices and the user's calendar are private data: ALWAYS call the matching tool, never guess.
- For any arithmetic or unit conversion, call calculator / convert_units instead of computing in your head.
- For greetings, general knowledge, explanations or creative writing, do NOT call a tool.
- To call a tool, output exactly: <tool_call>
{"name": "<tool name>", "arguments": {...}}
</tool_call>
- Dates must be YYYY-MM-DD (the year is 2026). Tickers must be symbols (e.g. Apple -> AAPL). Units must be one of: km, mi, kg, lb, c, f, m, ft, l, gal.

Examples:
User: What's the weather in Rome?
Assistant: <tool_call>
{"name": "get_weather", "arguments": {"city": "Rome"}}
</tool_call>
User: What is 15% of 320?
Assistant: <tool_call>
{"name": "calculator", "arguments": {"expression": "15 / 100 * 320"}}
</tool_call>
User: Who wrote Hamlet?
Assistant: Hamlet was written by William Shakespeare."""

print(json.dumps(execute_tool("convert_units", {"value": 10, "from_unit": "km", "to_unit": "mi"})))
print(json.dumps(execute_tool("get_calendar_events", {"date": "2026-12-03"})))

# %% [markdown]
# ## 2. Data: template-generated, with disjoint phrasings for train and test

# %%
def ordinal(n):
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

UNIT_WORDS = {"km": ["kilometers", "km"], "mi": ["miles"], "kg": ["kilograms", "kg"], "lb": ["pounds", "lbs"],
              "c": ["degrees Celsius", "Celsius"], "f": ["degrees Fahrenheit", "Fahrenheit"],
              "m": ["meters", "metres"], "ft": ["feet"], "l": ["liters", "litres"], "gal": ["gallons"]}
UNIT_PAIRS = [("km", "mi"), ("mi", "km"), ("kg", "lb"), ("lb", "kg"), ("c", "f"), ("f", "c"),
              ("m", "ft"), ("ft", "m"), ("l", "gal"), ("gal", "l")]

TPL = {
 "get_weather": {
   "train": ["What's the weather like in {city}?", "How is the weather in {city} today?",
             "Tell me the current weather in {city}.", "Is it raining in {city} right now?",
             "What's the temperature in {city}?", "weather {city}", "Can you check the weather for {city}?",
             "I'm heading to {city}, what's the weather there?"],
   "test":  ["Do I need an umbrella in {city} today?", "Give me a quick forecast for {city}.",
             "How hot or cold is it in {city} at the moment?", "What are conditions like over in {city}?",
             "Planning a walk in {city} - how's it looking outside?"]},
 "get_stock_price": {
   "train": ["What's the stock price of {name}?", "How much is {ticker} trading at?",
             "Get me the current price of {ticker}.", "What is {name} stock at right now?", "Price of {ticker}?",
             "Look up {name} shares for me."],
   "test":  ["How much would one share of {name} cost me today?", "Check the latest quote for {ticker}.",
             "Where is {name}'s share price sitting?", "Quote me {ticker}, please."]},
 "get_calendar_events": {
   "train": ["What's on my calendar for {date}?", "Do I have any events on {date}?", "Show my schedule for {date}.",
             "What meetings do I have on {date}?", "List my appointments on {date}."],
   "test":  ["Am I free on {date}, or is something booked?", "Remind me what I've got planned for {date}.",
             "Anything on the agenda for {date}?"]},
 "convert_units": {
   "train": ["Convert {v} {fu} to {tu}.", "How many {tu} is {v} {fu}?", "What is {v} {fu} in {tu}?", "{v} {fu} to {tu}"],
   "test":  ["If something measures {v} {fu}, what would that be in {tu}?", "Express {v} {fu} in {tu}, please.",
             "Could you change {v} {fu} into {tu}?"]},
}
CALC_KINDS = {  # kind: (expression template, train phrasings, test phrasings)
 "add":   ("{a} + {b}", ["What is {a} plus {b}?", "Calculate {a} + {b}.", "How much is {a} + {b}?"],
                        ["Add {a} and {b}.", "What do I get if I sum {a} and {b}?"]),
 "sub":   ("{a} - {b}", ["What is {a} minus {b}?", "Compute {a} - {b}."],
                        ["Subtract {b} from {a}.", "Take {b} away from {a} - what's left?"]),
 "mul":   ("{a} * {b}", ["What is {a} times {b}?", "Calculate {a} * {b}.", "Multiply {a} by {b}."],
                        ["What's the product of {a} and {b}?", "{a} multiplied by {b} equals what?"]),
 "div":   ("{a} / {b}", ["What is {a} divided by {b}?", "Compute {a} / {b}."],
                        ["What's {a} over {b}?", "Share {a} equally among {b} people - how much each?"]),
 "combo": ("({a} + {b}) * {c}", ["What is ({a} + {b}) * {c}?", "Calculate ({a} + {b}) times {c}."],
                        ["Add {a} and {b}, then multiply the result by {c}."]),
 "pct":   ("{p} / 100 * {b}", ["What is {p}% of {b}?", "Find {p} percent of {b}."],
                        ["How much is a tip of {p} percent on a bill of {b}?"]),
 "pow":   ("{a} ** {e}", ["What is {a} to the power of {e}?"], ["What's {a} raised to the power {e}?"]),
}

# No-tool requests: (question, gold answer, keyword that a correct answer should contain or None)
NOTOOL_TRAIN = [
 ("Hi there!", "Hello! How can I help you today?", None),
 ("Thanks a lot for your help.", "You're welcome! Let me know if you need anything else.", None),
 ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare.", "shakespeare"),
 ("What is the capital of France?", "The capital of France is Paris.", "paris"),
 ("What is the capital of Japan?", "The capital of Japan is Tokyo.", "tokyo"),
 ("How many continents are there?", "There are seven continents.", "seven"),
 ("Why is the sky blue?", "The sky looks blue because air molecules scatter short (blue) wavelengths of sunlight more than long ones (Rayleigh scattering).", "scatter"),
 ("What does a stock exchange do?", "A stock exchange is a marketplace where shares of public companies are bought and sold.", None),
 ("Explain what Celsius means.", "Celsius is a temperature scale where water freezes at 0 degrees and boils at 100 degrees at sea level.", None),
 ("Write a short poem about rain.", "Soft rain on the roof,\na quiet silver whisper,\nthe thirsty earth smiles.", None),
 ("Tell me a joke.", "Why don't scientists trust atoms? Because they make up everything!", None),
 ("What is photosynthesis?", "Photosynthesis is the process plants use to turn sunlight, water and carbon dioxide into glucose and oxygen.", "sunlight"),
 ("Translate 'thank you' into Spanish.", "'Thank you' in Spanish is 'gracias'.", "gracias"),
 ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system.", "jupiter"),
 ("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci.", "vinci"),
 ("What is the formula for the area of a circle?", "The area of a circle is A = pi * r^2.", None),
 ("How do I make a cup of tea?", "Boil water, pour it over a tea bag or leaves, steep for 3-5 minutes, then remove the tea and add milk or sugar if you like.", None),
 ("What is machine learning?", "Machine learning is a field of AI where computers learn patterns from data instead of being explicitly programmed.", "data"),
 ("Can you recommend a good book?", "You might enjoy 'To Kill a Mockingbird' by Harper Lee - a classic about justice and growing up.", None),
 ("What's the boiling point of water in Celsius?", "Water boils at 100 degrees Celsius at sea level.", "100"),
 ("How many legs does a spider have?", "A spider has eight legs.", "eight"),
 ("What language is spoken in Brazil?", "The official language of Brazil is Portuguese.", "portuguese"),
 ("Give me a tip for staying productive.", "Try working in focused 25-minute blocks with short breaks in between (the Pomodoro technique).", None),
 ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au.", "au"),
 ("Who was the first person to walk on the moon?", "Neil Armstrong was the first person to walk on the moon, in 1969.", "armstrong"),
 ("What does CPU stand for?", "CPU stands for Central Processing Unit.", "central processing unit"),
 ("Describe a cat in one sentence.", "A cat is a small, curious, furry animal that loves naps and independence.", None),
 ("What is an even number?", "An even number is an integer that is divisible by 2, like 2, 4 or 6.", None),
 ("Say good morning in French.", "Good morning in French is 'bonjour'.", "bonjour"),
 ("What causes seasons on Earth?", "Seasons are caused by the tilt of Earth's axis as it orbits the Sun.", "tilt"),
 ("How are you today?", "I'm doing well, thank you for asking! How can I help you?", None),
 ("What is the tallest mountain in the world?", "Mount Everest is the tallest mountain above sea level.", "everest"),
 ("What is a noun?", "A noun is a word that names a person, place, thing or idea.", None),
 ("Name three primary colors.", "The three primary colors are red, blue and yellow.", "red"),
 ("Who discovered penicillin?", "Penicillin was discovered by Alexander Fleming in 1928.", "fleming"),
 ("What is the speed of light?", "The speed of light in a vacuum is about 299,792 kilometers per second.", "299"),
 ("What is inflation?", "Inflation is the general rise in prices over time, which reduces the purchasing power of money.", "price"),
 ("Write a one-line motivational quote.", "Small steps every day add up to big results.", None),
 ("What is the capital of Australia?", "The capital of Australia is Canberra.", "canberra"),
 ("What is DNA?", "DNA is the molecule that carries the genetic instructions of living organisms.", "genetic"),
 ("Which ocean is the largest?", "The Pacific Ocean is the largest ocean.", "pacific"),
 ("What does a thermometer measure?", "A thermometer measures temperature.", "temperature"),
 ("What is a leap year?", "A leap year has 366 days, with an extra day added in February, usually every four years.", "366"),
 ("Suggest a name for a pet dog.", "How about 'Max'? It's short, friendly and easy to call.", None),
 ("What is gravity?", "Gravity is the force by which objects with mass attract one another.", "force"),
 ("Can you explain what an API is?", "An API (Application Programming Interface) is a set of rules that lets different software programs talk to each other.", "interface"),
 ("Goodbye!", "Goodbye! Have a great day.", None),
 ("What's the opposite of 'hot'?", "The opposite of 'hot' is 'cold'.", "cold"),
 ("What is a calendar used for?", "A calendar is used to organise days, weeks and months and to keep track of dates and events.", None),
 ("What is the main ingredient in guacamole?", "The main ingredient in guacamole is avocado.", "avocado"),
]
NOTOOL_TEST = [
 ("Hey, good evening!", None),
 ("Who wrote the novel 1984?", "orwell"),
 ("What is the capital of Italy?", "rome"),
 ("Why do leaves change colour in autumn?", None),
 ("Write a haiku about the ocean.", None),
 ("What is the freezing point of water in Fahrenheit?", "32"),
 ("Explain what a share of stock represents.", None),
 ("How many days are there in a week?", "seven|7"),
 ("What is the chemical formula of water?", "h2o"),
 ("Who developed the theory of relativity?", "einstein"),
 ("Tell me a fun fact about octopuses.", None),
 ("What does a meteorologist do?", None),
 ("What is the plural of 'mouse'?", "mice"),
 ("Translate 'hello' into German.", "hallo"),
 ("Which planet is known as the Red Planet?", "mars"),
 ("I appreciate your assistance, cheers.", None),
 ("What is the smallest prime number?", "2|two"),
 ("Give me one tip for better sleep.", None),
 ("What is the difference between weather and climate?", None),
 ("Who invented the telephone?", "bell"),
]
NOTOOL_PREFIXES = ["", "Quick question: ", "Hey, ", "Please answer: ", "I was wondering - "]

# Held-out ENTITIES: test cities / companies / dates never appear in training, otherwise the fine-tuned model can
# simply memorise the (fixed) made-up database from the training answers and skip the tool.
_split_rng = random.Random(7)
TEST_CITIES = set(_split_rng.sample(CITIES, 8))
TEST_COMPANIES = set(_split_rng.sample(list(COMPANIES), 6))
TEST_DAYS = set(_split_rng.sample(range(2, 32), 9))
POOLS = {
    "train": {"cities": [c for c in CITIES if c not in TEST_CITIES],
              "companies": [c for c in COMPANIES if c not in TEST_COMPANIES],
              "days": [d for d in range(2, 32) if d not in TEST_DAYS]},
    "test": {"cities": sorted(TEST_CITIES), "companies": sorted(TEST_COMPANIES), "days": sorted(TEST_DAYS)},
}
print("held-out test cities:", sorted(TEST_CITIES), "| companies:", sorted(TEST_COMPANIES), "| Dec days:", sorted(TEST_DAYS))

def make_tool_item(tool, split, r):
    tpls = TPL[tool][split] if tool in TPL else None
    pool = POOLS[split]
    if tool == "get_weather":
        city = r.choice(pool["cities"]); w = WEATHER_DB[city.lower()]
        user = r.choice(tpls).format(city=city)
        call = {"name": tool, "arguments": {"city": city}}
        final = f"In {city} it is currently {w['temp_c']}°C and {w['condition']} (humidity {w['humidity']}%)."
        check = {"numbers": [w["temp_c"]], "strings": [w["condition"]], "mode": "any"}
    elif tool == "get_stock_price":
        name = r.choice(pool["companies"]); ticker = COMPANIES[name]
        user = r.choice(tpls).format(name=name, ticker=ticker)
        call = {"name": tool, "arguments": {"ticker": ticker}}
        final = f"{name} ({ticker}) is currently trading at ${STOCK_DB[ticker]:.2f}."
        check = {"numbers": [STOCK_DB[ticker]], "strings": [], "mode": "all"}
    elif tool == "get_calendar_events":
        d = r.choice(pool["days"]); iso = f"2026-12-{d:02d}"
        fmts = ([f"December {d}", iso, f"Dec {d}", f"December {d}, 2026"] if split == "train"
                else [f"the {ordinal(d)} of December", f"12/{d:02d}/2026", f"Dec {ordinal(d)}"])
        user = r.choice(tpls).format(date=r.choice(fmts))
        call = {"name": tool, "arguments": {"date": iso}}
        ev = CALENDAR_DB[iso]
        if ev:
            final = f"On {iso} you have: " + ", ".join(f"{e['time']} {e['title']}" for e in ev) + "."
            check = {"numbers": [], "strings": [e["title"].lower() for e in ev], "mode": "all"}
        else:
            final = f"You have no events on {iso} - your day is free."
            check = {"numbers": [], "strings": ["no event", "free", "nothing", "no scheduled", "don't have", "do not have", "no appointment", "no meeting"], "mode": "any"}
    elif tool == "convert_units":
        fu, tu = r.choice(UNIT_PAIRS)
        v = r.choice([r.randint(1, 500), round(r.uniform(1, 200), 1)])
        user = r.choice(tpls).format(v=v, fu=r.choice(UNIT_WORDS[fu]), tu=r.choice(UNIT_WORDS[tu]))
        call = {"name": tool, "arguments": {"value": v, "from_unit": fu, "to_unit": tu}}
        res = convert_units(v, fu, tu)["result"]
        final = f"{v} {UNIT_WORDS[fu][0]} is about {res} {UNIT_WORDS[tu][0]}."
        check = {"numbers": [res], "strings": [], "mode": "all"}
    elif tool == "calculator":
        kind = r.choice(list(CALC_KINDS)); expr_t, tr, te = CALC_KINDS[kind]
        vals = dict(a=r.randint(120, 9999), b=r.randint(13, 999), c=r.randint(3, 49), p=r.choice([5, 12, 15, 18, 20, 35]),
                    e=r.randint(3, 6))
        if kind == "pow": vals["a"] = r.randint(3, 25)
        expr = expr_t.format(**vals)
        user = r.choice(tr if split == "train" else te).format(**vals)
        call = {"name": tool, "arguments": {"expression": expr}}
        res = calculator(expr)["result"]
        final = f"The result is {res}."
        check = {"numbers": [res], "strings": [], "mode": "all"}
    return {"category": tool, "user": user, "gold_calls": [call], "final": final, "check": check}

def build_dataset(n_per_tool_train=100, n_notool_train=100, n_per_tool_test=16, seed=SEED):
    r = random.Random(seed)
    train, test = [], []
    for tool in TOOL_NAMES:
        train += [make_tool_item(tool, "train", r) for _ in range(n_per_tool_train)]
        test += [make_tool_item(tool, "test", r) for _ in range(n_per_tool_test)]
    for i in range(n_notool_train):
        q, a, kw = NOTOOL_TRAIN[i % len(NOTOOL_TRAIN)]
        pre = NOTOOL_PREFIXES[(i // len(NOTOOL_TRAIN)) % len(NOTOOL_PREFIXES)] if i >= len(NOTOOL_TRAIN) else ""
        train.append({"category": "none", "user": pre + q, "gold_calls": [], "final": a,
                      "check": {"keyword": kw}})
    for q, kw in NOTOOL_TEST:
        test.append({"category": "none", "user": q, "gold_calls": [], "final": None, "check": {"keyword": kw}})
    r.shuffle(train)
    # remove any accidental exact-string overlap between train and test requests
    tr_users = {x["user"].lower() for x in train}
    test = [x for x in test if x["user"].lower() not in tr_users]
    for i, x in enumerate(train): x["id"] = f"tr{i}"
    for i, x in enumerate(test): x["id"] = f"te{i}"
    return train, test

if SMOKE:
    train_data, test_data = build_dataset(4, 6, 2)
    test_data = test_data[:6] + [x for x in test_data if x["category"] == "none"][:3]
else:
    train_data, test_data = build_dataset()
print(f"train: {len(train_data)}  ({Counter(x['category'] for x in train_data)})")
print(f"test : {len(test_data)}  ({Counter(x['category'] for x in test_data)})")
json.dump({"train": train_data, "test": test_data}, open(f"{OUT_DIR}/dataset.json", "w", encoding="utf-8"), indent=1)
for x in test_data[:3] + test_data[-2:]: print(x["category"], "|", x["user"])

# %% [markdown]
# ## 3. Model + minimal agent loop

# %%
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(DEVICE)
model.generation_config.temperature = None; model.generation_config.top_p = None; model.generation_config.top_k = None
print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

def chat_ids(messages, add_generation_prompt=False, system=None):
    out = tok.apply_chat_template(messages, tools=TOOL_SCHEMAS, add_generation_prompt=add_generation_prompt, tokenize=True)
    return list(out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out)

TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
LOOKS_LIKE_CALL = re.compile(r'"name"\s*:\s*"(%s)"|\b(%s)\s*\(' % ("|".join(TOOL_NAMES), "|".join(TOOL_NAMES)))

def parse_tool_calls(text):
    """status: 'none' (plain answer) | 'valid' | 'invalid' (attempted a call but not in the expected format)."""
    blocks = TAG_RE.findall(text)
    if not blocks:
        if LOOKS_LIKE_CALL.search(text):
            return {"status": "invalid", "reason": "no_tags", "calls": [], "content": text}
        return {"status": "none", "calls": [], "content": text}
    calls = []
    for b in blocks:
        try:
            obj = json.loads(b)
        except Exception:
            return {"status": "invalid", "reason": "bad_json", "calls": [], "content": text}
        if not isinstance(obj, dict) or "name" not in obj:
            return {"status": "invalid", "reason": "bad_schema", "calls": [], "content": text}
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try: args = json.loads(args)
            except Exception: return {"status": "invalid", "reason": "bad_args", "calls": [], "content": text}
        if not isinstance(args, dict):
            return {"status": "invalid", "reason": "bad_args", "calls": [], "content": text}
        if obj["name"] not in TOOL_FUNCS:
            return {"status": "invalid", "reason": "unknown_tool", "calls": [{"name": obj["name"], "arguments": args}], "content": text}
        calls.append({"name": obj["name"], "arguments": args})
    content = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", text, flags=re.S).strip()
    return {"status": "valid", "calls": calls, "content": content}

@torch.no_grad()
def generate_batch(model, convs, bs=16, max_new_tokens=160):
    model.eval(); outs = []
    for i in range(0, len(convs), bs):
        texts = [tok.apply_chat_template(c, tools=TOOL_SCHEMAS, add_generation_prompt=True, tokenize=False) for c in convs[i:i + bs]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        outs += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]

def run_agent(model, items, system_prompt=SYSTEM_PROMPT, max_steps=3, bs=16):
    """Goal -> Act -> Observe loop, batched over requests. Stops on a plain-text answer or after max_steps."""
    convs = [[{"role": "system", "content": system_prompt}, {"role": "user", "content": it["user"]}] for it in items]
    recs = [{"id": it["id"], "outputs": [], "executed": [], "final": "", "first": None, "stop": None} for it in items]
    active = list(range(len(items)))
    for step in range(max_steps):
        if not active: break
        outs = generate_batch(model, [convs[i] for i in active], bs=bs)
        nxt = []
        for i, o in zip(active, outs):
            r = recs[i]; r["outputs"].append(o)
            p = parse_tool_calls(o)
            if step == 0: r["first"] = p
            if p["status"] == "none":
                r["final"], r["stop"] = o, "answer"; continue
            if p["status"] == "invalid":
                r["final"], r["stop"] = o, "invalid_call"; continue
            convs[i].append({"role": "assistant", "content": p["content"],
                             "tool_calls": [{"type": "function", "function": c} for c in p["calls"]]})
            for c in p["calls"]:
                res = execute_tool(c["name"], c["arguments"])
                r["executed"].append({"call": c, "result": res})
                convs[i].append({"role": "tool", "name": c["name"], "content": json.dumps(res)})
            nxt.append(i)
        active = nxt
    for i in active: recs[i]["stop"] = "max_steps"
    return recs

# quick demo of the loop
demo = run_agent(model, [{"id": "d0", "user": "What's the weather in Colombo?"}, {"id": "d1", "user": "Who wrote Hamlet?"}])
for d in demo: print(json.dumps(d, indent=1, ensure_ascii=False)[:800])

# %% [markdown]
# ## 4. Metrics
# * **call validity** – on tool-requiring requests: first model turn contains a parseable `<tool_call>{json}</tool_call>` naming a real tool.
# * **call accuracy** – on tool-requiring requests: right tool **and** right arguments (expressions compared by value, units/dates/tickers normalised).
# * **abstention** – on no-tool requests: the model answered without calling a tool.
# * **task success** – end-to-end: the final answer contains the correct value(s) (tool requests) / no tool call and the expected keyword (no-tool requests).

# %%
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")

def _num_close(x, y):
    return abs(x - y) <= max(0.01 * abs(y), 0.051)

def args_match(name, gold, pred):
    try:
        if name == "calculator":
            return _num_close(float(safe_eval(pred["expression"])), float(safe_eval(gold["expression"])))
        if name == "convert_units":
            return (abs(float(pred["value"]) - float(gold["value"])) < 1e-6 and norm_unit(pred["from_unit"]) == gold["from_unit"]
                    and norm_unit(pred["to_unit"]) == gold["to_unit"])
        if name == "get_weather":
            return str(pred["city"]).strip().lower() == gold["city"].lower()
        if name == "get_stock_price":
            return str(pred["ticker"]).strip().upper() == gold["ticker"]
        if name == "get_calendar_events":
            return normalize_date(pred["date"]) == gold["date"]
    except Exception:
        return False
    return False

def calls_match(gold_calls, pred_calls):
    if len(pred_calls) != len(gold_calls): return False
    used = set()
    for g in gold_calls:
        hit = next((j for j, p in enumerate(pred_calls) if j not in used and p["name"] == g["name"]
                    and args_match(g["name"], g["arguments"], p["arguments"])), None)
        if hit is None: return False
        used.add(hit)
    return True

def final_correct(item, text):
    t = (text or "").lower()
    ck = item["check"]
    if item["category"] == "none":
        kw = ck.get("keyword")
        return bool(t.strip()) and (kw is None or any(k in t for k in kw.split("|")))
    nums = []
    for s in NUM_RE.findall(t):
        try: nums.append(float(s.replace(",", "")))
        except ValueError: pass
    hits = [any(_num_close(n, float(y)) for n in nums) for y in ck["numbers"]]
    if item["category"] == "get_calendar_events" and ck["mode"] == "any":
        return any(s in t for s in ck["strings"])
    hits += [s in t for s in ck["strings"]]
    return any(hits) if ck["mode"] == "any" else all(hits)

def score(items, recs):
    rows = []
    for it, r in zip(items, recs):
        needs = it["category"] != "none"
        p = r["first"]
        attempted = p["status"] != "none"
        valid = p["status"] == "valid"
        acc = needs and valid and calls_match(it["gold_calls"], p["calls"])
        abst = (not needs) and not attempted
        success = final_correct(it, r["final"]) and (needs or abst)
        # failure category (one per item)
        if needs:
            if success and acc: cat = "ok"
            elif not attempted: cat = "missed_call (answered without tool)"
            elif not valid:
                cat = "wrong_tool" if p.get("reason") == "unknown_tool" else "wrong_format"
            elif {c["name"] for c in p["calls"]} != {g["name"] for g in it["gold_calls"]}: cat = "wrong_tool"
            elif not acc: cat = "wrong_argument"
            elif r["stop"] == "max_steps": cat = "looping (no final answer)"
            else: cat = "ignored_tool_result"
        else:
            if success: cat = "ok"
            elif attempted: cat = "unnecessary_call"
            else: cat = "wrong_direct_answer"
        rows.append(dict(id=it["id"], category=it["category"], needs=needs, attempted=attempted, valid=valid,
                         call_acc=acc, abstain=abst, success=success, fail_cat=cat))
    tool_rows = [x for x in rows if x["needs"]]; none_rows = [x for x in rows if not x["needs"]]
    m = lambda xs, k: 100.0 * sum(x[k] for x in xs) / max(1, len(xs))
    summary = {"call_validity": m(tool_rows, "valid"), "call_accuracy": m(tool_rows, "call_acc"),
               "abstention": m(none_rows, "abstain"), "task_success": m(rows, "success"),
               "task_success_tool": m(tool_rows, "success"), "task_success_notool": m(none_rows, "success"),
               "n_tool": len(tool_rows), "n_notool": len(none_rows)}
    return summary, rows

def per_tool_table(rows):
    out = {}
    for c in TOOL_NAMES + ["none"]:
        xs = [x for x in rows if x["category"] == c]
        if xs: out[c] = {k: round(100.0 * sum(x[k] for x in xs) / len(xs), 1) for k in ["valid", "call_acc", "abstain", "success"]}
    return out

# %% [markdown]
# ## 5. Baseline evaluation (untouched model) — plain prompt and improved few-shot prompt

# %%
t0 = time.time()
base_recs = run_agent(model, test_data, SYSTEM_PROMPT)
base_sum, base_rows = score(test_data, base_recs)
print(f"baseline ({time.time()-t0:.0f}s):", json.dumps(base_sum, indent=1))

fs_recs = run_agent(model, test_data, FEWSHOT_PROMPT)
fs_sum, fs_rows = score(test_data, fs_recs)
print("baseline + few-shot prompt:", json.dumps(fs_sum, indent=1))
json.dump({"base": base_recs, "fewshot": fs_recs}, open(f"{OUT_DIR}/baseline_records.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# %% [markdown]
# ## 6. LoRA fine-tuning (loss on assistant turns only)

# %%
from peft import LoraConfig, get_peft_model

def gold_messages(it):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": it["user"]}]
    if it["gold_calls"]:
        msgs.append({"role": "assistant", "content": "",
                     "tool_calls": [{"type": "function", "function": c} for c in it["gold_calls"]]})
        for c in it["gold_calls"]:
            msgs.append({"role": "tool", "name": c["name"], "content": json.dumps(execute_tool(c["name"], c["arguments"]))})
    msgs.append({"role": "assistant", "content": it["final"]})
    return msgs

def encode(it, max_len=1024):
    msgs = gold_messages(it)
    ids = chat_ids(msgs)
    labels = [-100] * len(ids)
    for i, m in enumerate(msgs):
        if m["role"] != "assistant": continue
        start = len(chat_ids(msgs[:i], add_generation_prompt=True))
        end_ids = chat_ids(msgs[:i + 1])
        assert ids[:len(end_ids)] == end_ids, "chat template is not prefix-stable"
        labels[start:len(end_ids)] = ids[start:len(end_ids)]   # assistant tokens incl. <|im_end|>
    return {"input_ids": ids[:max_len], "labels": labels[:max_len]}

train_enc = [encode(x) for x in train_data]
lens = [len(e["input_ids"]) for e in train_enc]
print(f"encoded {len(train_enc)} examples | tokens/example: mean {np.mean(lens):.0f}, max {max(lens)} | "
      f"supervised tokens/example: {np.mean([sum(l != -100 for l in e['labels']) for e in train_enc]):.0f}")
# show which tokens are supervised for one tool example
ex = next(e for e, x in zip(train_enc, train_data) if x["gold_calls"])
print(repr(tok.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100])))

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LR, EPOCHS, MICRO_BS, ACCUM = 2e-4, (1 if SMOKE else 2), (2 if SMOKE else 4), (1 if SMOKE else 2)
lcfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
set_seed()
model = get_peft_model(model, lcfg)
model.print_trainable_parameters()

def collate(batch):
    L = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id
    ids = torch.full((len(batch), L), pad); lab = torch.full((len(batch), L), -100); att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):   # right padding for training
        n = len(b["input_ids"]); ids[i, :n] = torch.tensor(b["input_ids"]); lab[i, :n] = torch.tensor(b["labels"]); att[i, :n] = 1
    return ids, att, lab

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
steps_per_epoch = math.ceil(len(train_enc) / (MICRO_BS * ACCUM))
total = steps_per_epoch * EPOCHS
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * total))) *
                                          0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
order_rng = random.Random(SEED)
loss_log = []; step = 0; t0 = time.time()
model.train()
for ep in range(EPOCHS):
    idx = list(range(len(train_enc))); order_rng.shuffle(idx)
    # sort within chunks by length to reduce padding
    batches = [idx[i:i + MICRO_BS] for i in range(0, len(idx), MICRO_BS)]
    for bi, b in enumerate(batches):
        ids, att, lab = (t.to(DEVICE) for t in collate([train_enc[j] for j in b]))
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / ACCUM
        scaler.scale(loss).backward()
        if (bi + 1) % ACCUM == 0 or bi == len(batches) - 1:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            loss_log.append(loss.item() * ACCUM)
            if step % 10 == 0 or SMOKE:
                print(f"ep {ep} step {step}/{total} loss {np.mean(loss_log[-10:]):.4f} lr {sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)")
    model.save_pretrained(f"{OUT_DIR}/lora_adapter")    # checkpoint each epoch (Drive on Colab)
print(f"training done in {time.time()-t0:.0f}s")

# %%
import matplotlib.pyplot as plt
plt.figure(figsize=(5, 3)); plt.plot(loss_log); plt.xlabel("optimizer step"); plt.ylabel("train loss (assistant tokens)")
plt.title("LoRA training loss"); plt.tight_layout(); plt.savefig(f"{OUT_DIR}/train_loss.png", dpi=150); plt.show()

# %% [markdown]
# ## 7. Evaluate the LoRA model on the same test set

# %%
lora_recs = run_agent(model, test_data, SYSTEM_PROMPT)
lora_sum, lora_rows = score(test_data, lora_recs)
print("LoRA:", json.dumps(lora_sum, indent=1))
json.dump({"lora": lora_recs}, open(f"{OUT_DIR}/lora_records.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

def md_table(rows_dict):
    keys = ["call_validity", "call_accuracy", "abstention", "task_success", "task_success_tool", "task_success_notool"]
    s = "| Model | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys) + "\n"
    for name, sm in rows_dict.items(): s += f"| {name} | " + " | ".join(f"{sm[k]:.1f}" for k in keys) + " |\n"
    return s

table = md_table({"Baseline (plain prompt)": base_sum, "Baseline + few-shot prompt": fs_sum, "LoRA (plain prompt)": lora_sum})
print(f"Test set: {base_sum['n_tool']} tool requests + {base_sum['n_notool']} no-tool requests (%)\n")
print(table)
print("Per-tool (baseline):", json.dumps(per_tool_table(base_rows)))
print("Per-tool (LoRA):    ", json.dumps(per_tool_table(lora_rows)))

# %% [markdown]
# ## 8. Failure analysis

# %%
def fail_counts(rows): return Counter(x["fail_cat"] for x in rows if x["fail_cat"] != "ok")
bc, fc, lc = fail_counts(base_rows), fail_counts(fs_rows), fail_counts(lora_rows)
cats = sorted(set(bc) | set(fc) | set(lc))
fa = "| Failure category | Baseline | Few-shot prompt | LoRA |\n|---|---|---|---|\n" + \
     "".join(f"| {c} | {bc.get(c,0)} | {fc.get(c,0)} | {lc.get(c,0)} |\n" for c in cats) + \
     f"| **total failures** | {sum(bc.values())} | {sum(fc.values())} | {sum(lc.values())} |\n"
print(fa)

# transitions: which baseline failures LoRA fixed, which persisted, which it introduced
trans = Counter()
for b, l in zip(base_rows, lora_rows):
    if b["fail_cat"] != "ok" and l["fail_cat"] == "ok": trans[("fixed", b["fail_cat"])] += 1
    elif b["fail_cat"] != "ok" and l["fail_cat"] != "ok": trans[("not fixed", f"{b['fail_cat']} -> {l['fail_cat']}")] += 1
    elif b["fail_cat"] == "ok" and l["fail_cat"] != "ok": trans[("introduced", l["fail_cat"])] += 1
tr_md = "| Transition | Category | Count |\n|---|---|---|\n" + "".join(f"| {k[0]} | {k[1]} | {v} |\n" for k, v in sorted(trans.items()))
print(tr_md)

def show_failures(name, rows, recs, n=12):
    print(f"\n==================== {name}: {sum(x['fail_cat'] != 'ok' for x in rows)} failures (showing {n}) ====================")
    shown = 0
    by_cat = defaultdict(list)
    for x, r, it in zip(rows, recs, test_data):
        if x["fail_cat"] != "ok": by_cat[x["fail_cat"]].append((x, r, it))
    # round-robin over categories so every category is represented
    while shown < n and any(by_cat.values()):
        for c in list(by_cat):
            if by_cat[c] and shown < n:
                x, r, it = by_cat[c].pop(0); shown += 1
                print(f"[{c}] ({it['category']}) USER: {it['user']}\n   gold call: {it['gold_calls']}\n   model turns: {[o[:200] for o in r['outputs']]}\n   final: {r['final'][:200]!r}")

show_failures("BASELINE", base_rows, base_recs)
show_failures("LoRA", lora_rows, lora_recs)

with open(f"{OUT_DIR}/results.md", "w", encoding="utf-8") as f:
    f.write(f"# Part 2 results (seed {SEED})\n\nTrain: {len(train_data)} conversations, test: {len(test_data)} requests\n\n")
    f.write(f"LoRA: r={LORA_R}, alpha={LORA_ALPHA}, dropout={LORA_DROPOUT}, lr={LR}, epochs={EPOCHS}, batch={MICRO_BS*ACCUM}, all linear proj\n\n")
    f.write(table + "\n\n## Failure categories\n\n" + fa + "\n\n## Baseline -> LoRA transitions\n\n" + tr_md)
    f.write("\n\nPer-tool baseline: " + json.dumps(per_tool_table(base_rows)) + "\n\nPer-tool LoRA: " + json.dumps(per_tool_table(lora_rows)) + "\n")
json.dump({"baseline": base_sum, "fewshot": fs_sum, "lora": lora_sum, "base_rows": base_rows, "fs_rows": fs_rows,
           "lora_rows": lora_rows}, open(f"{OUT_DIR}/results.json", "w", encoding="utf-8"), indent=1)
print(f"saved results to {OUT_DIR}/results.md and results.json")
