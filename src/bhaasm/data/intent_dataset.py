from __future__ import annotations

import json
import random
from pathlib import Path

random.seed(42)

INTENT_TYPES = [
    "launch_app", "file_search", "web_search", "system_command",
    "chat", "query", "settings", "crypto_decode", "crypto_encode",
    "crypto_analyze", "forge_scan", "forge_reconstruct",
]

APP_IDS = [
    "forge", "call", "connect", "neural", "generate",
    "crypto", "financial", "studio", "mind", "settings",
]

PREFIXES = ["", "please ", "can you ", "I need to ", "hey bhaasm ", "bhaasm ",
            "could you ", "would you ", "I want to ", "help me "]

LAUNCH_TEMPLATES = {
    "forge": ["open forge", "launch forge", "start forge", "open the 3d scanner",
              "launch the reconstruction tool", "start 3d scanning", "open forge studio",
              "run forge", "activate forge", "show forge"],
    "call": ["start a call", "open call", "make a video call", "launch video call",
             "open webrtc", "start video chat", "call someone", "open phone app"],
    "connect": ["open connect", "launch connect", "open messaging", "start chat",
                "show my messages", "open contacts", "launch connect app"],
    "neural": ["open neural core", "launch neural", "start ai", "open the ai interface",
               "show neural", "launch neural core", "open bhaasm"],
    "generate": ["open generate", "start generation", "launch image generator",
                 "open the generator", "start creating", "open creative studio"],
    "crypto": ["open crypto", "launch crypto tools", "start crypto module",
               "open encryption tools", "launch crypto", "open cipher tools"],
    "financial": ["open finance", "show financial dashboard", "launch financial",
                  "open portfolio", "show my stocks", "open financial app"],
    "studio": ["open studio", "launch studio", "start 3d viewer", "open scene editor",
               "launch the studio app", "open holographic viewer"],
    "mind": ["open mind", "launch mind interface", "show hud", "start command center",
             "open mind app", "launch terminal", "open command interface"],
    "settings": ["open settings", "launch settings", "show preferences",
                 "change settings", "open configuration", "show options"],
}

OTHER_TEMPLATES = {
    "file_search": ["find my file", "search for document", "where is my project",
                    "find the report", "look for file", "search my files",
                    "locate the image", "find the config file"],
    "web_search": ["search the web", "look up online", "find information about",
                   "google something", "search the internet", "browse the web",
                   "find news about", "look up wikipedia"],
    "system_command": ["open browser", "open files", "show desktop", "lock screen",
                       "shutdown computer", "restart system", "open calculator",
                       "show system info", "open task manager"],
    "chat": ["hello", "hi there", "how are you", "tell me a joke",
             "what's up", "good morning", "hey", "how's it going",
             "nice to meet you", "who are you", "what can you do"],
    "query": ["what is the weather", "what time is it", "what's today's date",
              "how does this work", "explain the pipeline", "what is 3d reconstruction",
              "how do I scan", "what is gaussian splatting"],
    "crypto_decode": ["decode this message", "decrypt this text", "break this cipher",
                      "decode base64", "crack this code", "decrypt the message"],
    "crypto_encode": ["encode this", "encrypt this text", "hash this message",
                      "create a cipher", "encode in base64", "encrypt the data"],
    "crypto_analyze": ["analyze this cipher", "check encryption strength",
                       "evaluate crypto security", "scan for weak encryption",
                       "analyze hash strength", "check cipher security"],
    "forge_scan": ["scan my body", "start rotation scan", "begin 3d scan",
                   "scan for reconstruction", "start body scan", "run full scan"],
    "forge_reconstruct": ["reconstruct the model", "build 3d mesh",
                          "generate the 3d model", "reconstruct from scan",
                          "create the mesh", "build the final model"],
}


def generate_examples(count: int = 10000) -> list[dict]:
    examples = []
    intent_weights = {
        "launch_app": 0.30, "file_search": 0.05, "web_search": 0.05,
        "system_command": 0.08, "chat": 0.20, "query": 0.10,
        "settings": 0.05, "crypto_decode": 0.03, "crypto_encode": 0.03,
        "crypto_analyze": 0.03, "forge_scan": 0.04, "forge_reconstruct": 0.04,
    }

    intents = list(intent_weights.keys())
    weights = list(intent_weights.values())

    for _ in range(count):
        intent = random.choices(intents, weights=weights, k=1)[0]

        if intent == "launch_app" or intent == "settings":
            app = intent if intent == "settings" else random.choice(APP_IDS)
            template = random.choice(LAUNCH_TEMPLATES[app])
            text = random.choice(PREFIXES) + template
            record = {
                "text": text,
                "intent": "launch_app" if intent != "settings" else "settings",
                "target": app,
            }
        else:
            template = random.choice(OTHER_TEMPLATES[intent])
            text = random.choice(PREFIXES) + template
            record = {
                "text": text,
                "intent": intent,
                "target": None,
            }

        examples.append(record)

    random.shuffle(examples)
    return examples


def save_dataset(examples: list[dict], path: str = "data/bhaasm_intent_dataset.jsonl"):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"Saved {len(examples)} intent examples to {out}")
    print(f"  Intent distribution:")
    counts = {}
    for ex in examples:
        counts[ex["intent"]] = counts.get(ex["intent"], 0) + 1
    for intent, count in sorted(counts.items()):
        print(f"    {intent}: {count}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate BHAASM intent dataset")
    parser.add_argument("--count", type=int, default=10000, help="Number of examples")
    parser.add_argument("--output", type=str, default="data/bhaasm_intent_dataset.jsonl")
    args = parser.parse_args()

    examples = generate_examples(args.count)
    save_dataset(examples, args.output)


if __name__ == "__main__":
    main()
