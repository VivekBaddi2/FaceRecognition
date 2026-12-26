
from pathlib import Path
import face_recognition
import numpy as np

faces_dir = Path(__file__).resolve().parent / "Celebrity Faces Dataset"

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

known_face_encodings = []
known_face_names = []

for person_dir in sorted(faces_dir.iterdir()):

    if not person_dir.is_dir():
        continue

    name = person_dir.name.replace("_", " ").title()

    for image_path in person_dir.iterdir():

        if image_path.suffix.lower() not in image_extensions:
            continue

        image = face_recognition.load_image_file(str(image_path))
        encodings = face_recognition.face_encodings(image)

        if encodings:
            known_face_encodings.append(encodings[0])
            known_face_names.append(name)

        print(f"Processed: {image_path.name}")

np.savez_compressed(
    "face_data.npz",
    encodings=np.array(known_face_encodings),
    names=np.array(known_face_names)
)

print(f"\nTotal encodings generated: {len(known_face_encodings)}")
