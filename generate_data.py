"""Generate a large synthetic knowledge base for scale-testing the demo.

Keeps the curated documents (data/documents.json) that the scripted demo
scenarios rely on, then appends thousands of realistic industrial-component
documents (with supplier/region/version/doc_type metadata) so vector search
and reranking are exercised at scale.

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
    "ball bearing": "rotating motor and gearbox assemblies",
    "hydraulic pump": "high-pressure fluid power systems",
    "industrial valve": "process flow control in pipelines",
    "electric motor": "pumps, fans, and conveyor drives",
    "PLC controller": "factory automation and machine control",
    "proximity sensor": "position and presence detection on the line",
    "v-belt drive": "power transmission between pulleys",
    "shaft coupling": "connecting motor and load shafts",
    "air compressor": "supplying shop air and pneumatic tools",
    "gearbox": "speed reduction and torque multiplication",
    "safety relay": "machine-guarding and emergency-stop circuits",
    "cable gland": "sealing cable entries into enclosures",
}
SUPPLIERS = ["Cascade Fluid Power", "Tundra Bearings", "Ridgeline Drives",
             "Summit Power Tools", "Voyager Tools", "Meridian Controls",
             "Frontier Safety", "Pinnacle Motors", "Aurora Automation",
             "Nomad Pneumatics", "Sequoia Drives", "Horizon Sensors"]
REGIONS = ["US", "EU", "APAC", "LATAM", "global"]
SERIES = ["Summit", "Glacier", "Voyager", "Trailblazer", "Basecamp", "Alpine",
          "Ridgeline", "Cascade", "Tundra", "Horizon", "Maverick", "Sequoia",
          "Aurora", "Pinnacle", "Drifter", "Outback", "Frontier", "Nomad"]
GRADE = ["Pro", "Ultra", "HD", "XT", "Industrial", "Max", "Plus",
         "Premium", "Compact", "Precision"]
MATERIALS = ["cast iron", "316 stainless steel", "anodized aluminum",
             "chrome-moly steel", "glass-filled nylon", "ductile iron",
             "hardened alloy steel", "powder-coated steel"]
FEATURES = ["IP67-rated sealing", "a corrosion-resistant finish",
            "tool-free maintenance access", "vibration-dampening mounts",
            "an integrated thermal cutout", "DIN-rail mounting",
            "a self-aligning design", "grease-for-life lubrication",
            "overload protection", "a modular connector"]
APPLICATIONS = ["continuous-duty operation", "washdown environments",
                "high-vibration installations", "outdoor service",
                "hazardous-area zones", "food-grade lines", "high-cycle automation",
                "heavy industrial loads"]
DOC_TYPES = ["overview", "datasheet", "materials", "maintenance", "warranty",
             "compliance", "faq"]


def _spec(rng, category):
    if "bearing" in category:
        return (f"has a {rng.choice([20, 25, 30, 35, 40])} mm bore and a "
                f"{rng.choice([10, 14, 18, 22])} kN dynamic load rating")
    if "pump" in category:
        return (f"delivers {rng.choice([10, 20, 30, 45, 60])} GPM at up to "
                f"{rng.choice([2000, 3000, 4000, 5000])} PSI")
    if "valve" in category:
        return (f"is a {rng.choice(['1/2', '1', '2', '3', '4'])}-inch valve rated to "
                f"{rng.choice([150, 300, 600])} PSI")
    if "motor" in category:
        return (f"produces {rng.choice([1, 2, 5, 10, 20])} HP at "
                f"{rng.choice([1200, 1800, 3600])} RPM")
    if "controller" in category or "relay" in category or "sensor" in category:
        return (f"operates on {rng.choice([24, 48, 120, 240])} V and switches up to "
                f"{rng.choice([2, 5, 10])} A")
    if "compressor" in category:
        return (f"supplies {rng.choice([10, 18, 25, 40])} CFM at "
                f"{rng.choice([90, 125, 175])} PSI")
    if "belt" in category or "coupling" in category or "gearbox" in category:
        return (f"transmits up to {rng.choice([5, 10, 25, 50])} HP at a "
                f"{rng.choice(['5:1', '10:1', '20:1', '1:1'])} ratio")
    return f"weighs about {rng.randint(5, 250) / 10:.1f} kg"


def _make_doc(rng, idx):
    category = rng.choice(list(CATEGORIES.keys()))
    use = CATEGORIES[category]
    supplier = rng.choice(SUPPLIERS)
    model = f"{rng.choice(SERIES)}-{rng.choice(GRADE)} {rng.randint(100, 999)}"
    material = rng.choice(MATERIALS)
    f1, f2 = rng.sample(FEATURES, 2)
    price = rng.randint(29, 4999)
    spec = _spec(rng, category)
    doctype = rng.choice(DOC_TYPES)
    region = rng.choice(REGIONS)
    version = f"{rng.choice([2022, 2023, 2024, 2025])}.{rng.randint(1, 6)}"
    title = f"{model} {category.title()}"
    if doctype == "overview":
        text = (f"The {model} is a {category} from {supplier} built for {use}. "
                f"It {spec} and features {f1} and {f2}.")
    elif doctype == "datasheet":
        text = (f"Datasheet for the {model} {category}: it {spec}, is constructed "
                f"from {material}, and is priced at ${price} per unit.")
    elif doctype == "materials":
        text = (f"The {model} {category} is constructed from {material} with "
                f"{f1} and {f2} for reliability during {rng.choice(APPLICATIONS)}.")
    elif doctype == "maintenance":
        text = (f"To maintain the {model} {category}, inspect it on the scheduled "
                f"interval, keep the {material} surfaces clean, and replace wear parts "
                f"before failure.")
    elif doctype == "warranty":
        text = (f"The {model} {category} carries the {supplier} limited warranty "
                f"against defects in materials and workmanship; wear and improper "
                f"installation are excluded.")
    elif doctype == "compliance":
        text = (f"The {model} {category} from {supplier} meets applicable {region} "
                f"regulatory requirements; declarations of conformity are available "
                f"on request.")
    else:
        text = (f"Q: Is the {model} {category} suitable for {rng.choice(APPLICATIONS)}? "
                f"A: Yes, it {spec} and includes {f1}, making it a dependable choice.")
    return {
        "id": f"syn_{idx:05d}",
        "title": title,
        "text": text,
        "metadata": {
            "supplier": supplier,
            "region": region,
            "version": version,
            "doc_type": doctype,
            "category": category,
        },
    }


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
