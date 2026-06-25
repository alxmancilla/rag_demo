"""Generate a large synthetic knowledge base for scale-testing the demo.

Keeps the curated documents (data/documents.json) that the scripted demo
scenarios rely on, then appends thousands of realistic outdoor-gear documents
so vector search and reranking are exercised at scale.

Usage:
    python generate_data.py                 # 5000 synthetic + curated -> data/documents_5k.json
    python generate_data.py --count 10000 --out data/documents_10k.json
"""
import argparse
import json
import os
import random

HERE = os.path.dirname(__file__)
CURATED = os.path.join(HERE, "data", "documents.json")

CATEGORIES = {
    "backpacking tent": "lightweight backpacking and trekking",
    "sleeping bag": "cold-weather overnight camping",
    "trekking backpack": "multi-day trekking and travel",
    "headlamp": "trail running and after-dark camp tasks",
    "camp lantern": "lighting up the campsite and tent",
    "camp stove": "fast boiling and backcountry cooking",
    "water filter": "treating water from lakes and streams",
    "rain jacket": "wet and windy mountain weather",
    "hiking boots": "rugged trails and rocky terrain",
    "trekking poles": "stability on steep ascents and descents",
    "insulated jacket": "cold alpine starts and belays",
    "sleeping pad": "comfortable and insulated ground sleeping",
}
ADJ = ["Summit", "Glacier", "Voyager", "Trailblazer", "Basecamp", "Alpine",
       "Ridgeline", "Cascade", "Tundra", "Horizon", "Maverick", "Sequoia",
       "Aurora", "Pinnacle", "Drifter", "Outback", "Frontier", "Nomad"]
NOUN = ["Pro", "Ultra", "Lite", "XT", "Trek", "Expedition", "Trail", "Peak",
        "Zephyr", "Vortex", "Apex", "Endure", "Quest", "Element", "Storm"]
COLORS = ["slate gray", "forest green", "burnt orange", "midnight blue",
          "crimson", "sand tan", "charcoal", "teal", "olive", "ember red"]
MATERIALS = ["30D ripstop nylon", "recycled polyester", "Gore-Tex laminate",
             "DWR-coated nylon", "anodized aluminum", "Pertex shell fabric",
             "high-tenacity Cordura", "RipLock mesh"]
FEATURES = ["taped seams", "YKK zippers", "reinforced stress points",
            "a packable stuff sack", "adjustable compression straps",
            "an internal storage pocket", "reflective trim", "a roll-top closure",
            "ventilated panels", "tool-free adjustment"]
USES = ["thru-hiking", "weekend trips", "alpine expeditions", "casual camping",
        "fastpacking", "winter conditions", "shoulder-season trips", "travel"]


def _spec(rng, category):
    if "tent" in category:
        return f"sleeps {rng.randint(1, 4)} and packs to {rng.randint(2, 6)} liters"
    if "sleeping bag" in category:
        return f"is rated to {rng.choice([0, 10, 20, 30, 40])} degrees Fahrenheit"
    if "backpack" in category:
        return f"offers {rng.choice([35, 45, 55, 65, 75])} liters of capacity"
    if "headlamp" in category or "lantern" in category:
        return f"outputs {rng.choice([200, 400, 600, 800])} lumens"
    if "filter" in category:
        return f"flows at {rng.randint(1, 3)} liters per minute"
    return f"weighs about {rng.randint(3, 30) / 10:.1f} kg"


def _make_doc(rng, idx):
    category = rng.choice(list(CATEGORIES.keys()))
    use = CATEGORIES[category]
    model = f"{rng.choice(ADJ)} {rng.choice(NOUN)} {rng.randint(100, 999)}"
    color = rng.choice(COLORS)
    material = rng.choice(MATERIALS)
    f1, f2 = rng.sample(FEATURES, 2)
    price = rng.randint(39, 699)
    spec = _spec(rng, category)
    doctype = rng.choice(["overview", "specs", "materials", "care", "warranty", "faq"])
    title = f"{model} {category.title()}"
    if doctype == "overview":
        text = (f"The {model} is a {color} {category} built for {use}. "
                f"It {spec} and includes {f1} and {f2}.")
    elif doctype == "specs":
        text = (f"Specifications for the {model} {category}: {spec}, made from "
                f"{material}, finished in {color}, and priced at ${price}.")
    elif doctype == "materials":
        text = (f"The {model} {category} is constructed from {material} with "
                f"{f1} and {f2} for durability during {rng.choice(USES)}.")
    elif doctype == "care":
        text = (f"To care for the {model} {category}, hand wash in cold water and "
                f"air dry. Avoid bleach and high heat, which damage the {material}.")
    elif doctype == "warranty":
        text = (f"The {model} {category} carries our limited warranty against "
                f"defects in {material} and workmanship; wear and tear is excluded.")
    else:
        text = (f"Q: Is the {model} {category} good for {rng.choice(USES)}? "
                f"A: Yes, it {spec} and features {f1}, making it a reliable pick.")
    return {"id": f"syn_{idx:05d}", "title": title, "text": text}


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic demo data")
    parser.add_argument("--count", type=int, default=5000, help="Synthetic docs to add")
    parser.add_argument("--out", default=os.path.join(HERE, "data", "documents_5k.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    with open(CURATED, "r", encoding="utf-8") as fh:
        docs = json.load(fh)
    print(f"Loaded {len(docs)} curated documents.")

    docs.extend(_make_doc(rng, i) for i in range(args.count))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(docs, fh, indent=1)
    print(f"Wrote {len(docs)} documents to {args.out}.")


if __name__ == "__main__":
    main()
