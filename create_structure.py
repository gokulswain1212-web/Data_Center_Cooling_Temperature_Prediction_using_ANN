from pathlib import Path


folders = (
    "data/raw",
    "data/processed",
    "notebooks",
    "models",
    "reports",
    "backend/data/raw",
    "backend/data/processed",
    "backend/models",
    "backend/notebooks",
    "frontend",
)

files = (
    "main.py",
    "requirements.txt",
    "README.md",
    "backend/main.py",
    "backend/train.py",
    "backend/requirements.txt",
    "frontend/app.py",
    "frontend/requirements.txt",
)

for folder in folders:
    Path(folder).mkdir(parents=True, exist_ok=True)
    print("Ensured folder:", folder)

for file in files:
    path = Path(file)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        print("Preserved existing file:", file)
    else:
        print("Created file:", file)

print("\nProject structure is ready.")
