import json

path = "c:/Users/pc/Desktop/Dev/MLE/fifa2026_predictor/notebooks/02_feature_engineering.ipynb"
with open(path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb.get("cells", []):
    if cell.get("cell_type") == "code":
        source = cell.get("source", [])
        for i, line in enumerate(source):
            # Fix 1: ensure flipped records include the date
            if '{"win": r["loss"], "gd": -r["gd"]}' in line:
                source[i] = line.replace(
                    '{"win": r["loss"], "gd": -r["gd"]}',
                    '{"win": r["loss"], "gd": -r["gd"], "date": r["date"]}'
                )

            # Fix 2: sort key — wrap in pd.Timestamp() to guarantee comparable type
            # Handles both the old x.get("date", 0) and x.get("date", pd.Timestamp(0)) variants
            if 'recent = sorted(past, key=lambda x: x.get("date"' in line:
                source[i] = line.replace(
                    line.strip(),
                    'recent = sorted(past, key=lambda x: pd.Timestamp(x["date"]))[-n:]'
                ).rstrip("\n") + "\n" if line.endswith("\n") else line.replace(
                    line.strip(),
                    'recent = sorted(past, key=lambda x: pd.Timestamp(x["date"]))[-n:]'
                )

            # Fix 3: use row["date"] instead of row.date to avoid Series attribute conflict
            if '"date": row.date' in line:
                source[i] = line.replace('"date": row.date', '"date": row["date"]')

with open(path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Notebook patched successfully!")
print("Changes applied:")
print("  1. Flipped H2H records now include 'date' field")
print("  2. Sort key uses pd.Timestamp(x[\"date\"]) for type-safe comparison")
print("  3. row[\"date\"] used instead of row.date to avoid pandas attribute conflict")
