import csv
import re
from pathlib import Path

def sanitize_name(name: str) -> str:
    name = re.sub(r"[^\w\s\-\.]", "", name, flags=re.UNICODE)
    name = re.sub(r"\s+", " ", name).strip()
    return name

def main():
    folder = Path("/root/ai-music-detection/my_audio").resolve()

    mp3_files = sorted(folder.glob("*.mp3"))
    if not mp3_files:
        print("❌ Aucun fichier MP3 trouvé.")
        return

    # Renommage temporaire pour éviter les collisions
    tmp_map = []
    for i, f in enumerate(mp3_files, start=1):
        tmp = f.with_name(f".__tmp__{i:03d}__.mp3")
        tmp_map.append((f, tmp))

    for old, tmp in tmp_map:
        old.rename(tmp)

    rows = []

    for i, (old, tmp) in enumerate(tmp_map, start=1):
        file_id = f"{i:03d}"
        original_name = sanitize_name(old.stem)
        new_name = f"{file_id}__{original_name}.mp3"
        new_path = folder / new_name

        tmp.rename(new_path)

        rows.append({
            "id": file_id,
            "old_filename": old.name,
            "new_filename": new_name,
            "path": str(new_path)
        })

    csv_path = folder / "mapping.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "old_filename", "new_filename", "path"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ {len(rows)} fichiers renommés")
    print(f"📄 CSV généré : {csv_path}")

if __name__ == "__main__":
    main()
