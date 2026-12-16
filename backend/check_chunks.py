
import json
from pathlib import Path
from statistics import mean, median

data_dir = Path("../data/processed")
file = next(data_dir.glob("*_chunks_c900_o150.json"))

with open(file, "r", encoding="utf-8") as f:
    data = json.load(f)

chunks = data["chunks"]
lengths = [len(c["text"]) for c in chunks]

print("=== THONG KE CHUNKS ===")
print("Tong chunks:", len(chunks))
print("Trung binh:", round(mean(lengths), 1))
print("Trung vi:", median(lengths))
print("Ngan nhat:", min(lengths))
print("Dai nhat:", max(lengths))

print("\n=== CHUNKS DUOI 100 KY TU ===")
for c in chunks:
    if len(c["text"]) < 100:
        print(
            f"Trang {c['page_number']}: "
            f"{len(c['text'])} ky tu"
        )

print("\n=== DO DAI THEO TRANG ===")
for c in chunks:
    print(
        f"Trang {c['page_number']:02d} | "
        f"{len(c['text']):4d} ky tu | "
        f"{c['text'][:65]}"
    )
