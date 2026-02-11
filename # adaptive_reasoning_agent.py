# adaptive_reasoning_agent.py
# Adaptive Reasoning Agent – reasoning depth adapts to network conditions

import time
import requests
import datetime
import random
from typing import Optional

# -------------------------------
#  CONFIG – CHANGE MODEL HERE
# -------------------------------
LLM_MODEL = "mistral-large-latest"   # or "gpt-4o-mini", "claude-3.5-sonnet", etc.
MISTRAL_API_KEY = "your_mistral_api_key_here"  # ← put your real key

# Latency thresholds (milliseconds)
LATENCY_FAST_THRESHOLD = 800   # > this → fast mode
LATENCY_DEEP_THRESHOLD = 300   # < this → deep mode

# -------------------------------
#  NETWORK LATENCY MEASUREMENT
# -------------------------------
def measure_latency(url: str = "https://1.1.1.1", samples: int = 3) -> float:
    """Return average round-trip latency in milliseconds"""
    times = []
    for _ in range(samples):
        try:
            start = time.perf_counter()
            requests.get(url, timeout=2.0)
            end = time.perf_counter()
            times.append((end - start) * 1000)
        except:
            times.append(9999.0)  # penalty for timeout/failure
    return sum(times) / len(times)


def get_reasoning_mode(latency_ms: float) -> str:
    if latency_ms > LATENCY_FAST_THRESHOLD:
        return "fast"
    elif latency_ms > LATENCY_DEEP_THRESHOLD:
        return "standard"
    else:
        return "deep"


# -------------------------------
#  FAKE LLM CALL – replace with real API
# -------------------------------
def call_llm(prompt: str, temperature: float = 0.4, max_tokens: int = 1200) -> str:
    """
    Replace this with your real LLM API call.
    For demonstration, we simulate responses.
    """
    # ← REAL IMPLEMENTATION EXAMPLE (Mistral):
    # from mistralai import Mistral
    # client = Mistral(api_key=MISTRAL_API_KEY)
    # resp = client.chat.complete(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}],
    #                             temperature=temperature, max_tokens=max_tokens)
    # return resp.choices[0].message.content.strip()

    # Simulated response (for testing without API key)
    if "deep" in prompt.lower():
        return f"[Deep reasoning simulation]\nStep 1: Analyzed premise...\nStep 2: Considered alternatives...\nFinal conclusion: {prompt[:40]} → answer is X"
    elif "standard" in prompt.lower():
        return f"[Standard CoT]\n1. Understand question\n2. Recall facts\nAnswer: {prompt[:40]} → Y"
    else:
        return f"Direct answer: {prompt[:40]} → Z"


# -------------------------------
#  REASONING STRATEGIES
# -------------------------------
def fast_thinking(question: str, context: str = "", tools: str = "") -> str:
    prompt = f"""Give a concise, high-quality answer.
No visible step-by-step reasoning.
Use this context if relevant: {context}
Tools output: {tools}

Question: {question}

Answer:"""
    return call_llm(prompt, temperature=0.45)


def standard_thinking(question: str, context: str = "", tools: str = "") -> str:
    prompt = f"""Think step by step, but keep reasoning short and clear.
1. Understand the question
2. Gather relevant facts
3. Reason logically
4. Conclude

Context: {context}
Tools: {tools}

Question: {question}

Reasoning:"""
    return call_llm(prompt, temperature=0.5, max_tokens=1000)


def deep_thinking(question: str, context: str = "", tools: str = "") -> str:
    # First pass – detailed analysis
    pass1 = call_llm(
        f"""Perform detailed multi-step reasoning.
- Break down the question
- List assumptions
- Explore 2–3 possible interpretations
- Evaluate evidence
- Consider counterarguments

Context: {context}
Tools: {tools}

Question: {question}

Detailed reasoning:""",
        temperature=0.6, max_tokens=800
    )

    # Second pass – critique & improve
    pass2 = call_llm(
        f"""You previously reasoned:
{pass1}

Now critically review your reasoning:
- Find logical gaps
- Check for missed perspectives
- Strengthen weak points
- Produce the strongest possible final answer

Improved reasoning and answer:""",
        temperature=0.45, max_tokens=1200
    )

    return pass2


# -------------------------------
#  SIMPLE TOOL ROUTING (examples)
# -------------------------------
def simple_tools(query: str) -> str:
    """Very basic tool router – extend as needed"""
    if "time" in query.lower() or "date" in query.lower():
        return f"Current time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    elif "weather" in query.lower():
        return "[Tool] Weather in current location: 28°C, partly cloudy (simulated)"
    elif "search" in query.lower():
        return "[Web search simulation] Found: example.com says XYZ"
    return ""


# -------------------------------
#  MAIN AGENT LOOP
# -------------------------------
def run_adaptive_agent():
    print("Adaptive Reasoning Agent started.")
    print("Reasoning depth adapts to network conditions.")
    print("Type your question or 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit", "q"]:
            print("Goodbye.")
            break
        if not user_input:
            continue

        # 1. Measure network
        latency_ms = measure_latency()
        mode = get_reasoning_mode(latency_ms)

        print(f"\n[Latency: {latency_ms:.0f} ms → using **{mode.upper()}** reasoning mode]")

        # 2. Optional tool calls
        tool_output = simple_tools(user_input)

        # 3. Choose reasoning strategy
        if mode == "fast":
            answer = fast_thinking(user_input, tools=tool_output)
        elif mode == "standard":
            answer = standard_thinking(user_input, tools=tool_output)
        else:  # deep
            answer = deep_thinking(user_input, tools=tool_output)

        # 4. Output
        print("\nAnswer:")
        print(answer)
        print("\n" + "─" * 80 + "\n")


if __name__ == "__main__":
    run_adaptive_agent()