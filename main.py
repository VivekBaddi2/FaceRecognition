
from pathlib import Path
import face_recognition
import cv2
import numpy as np

# Load celebrity images

data = np.load("face_data.npz")

known_face_encodings = data["encodings"]
known_face_names = data["names"].tolist()

print(f"Loaded {len(known_face_names)} face encodings!")

if not known_face_encodings.any():
    raise ValueError(f"No supported face images found")


# Start camera
video_capture = cv2.VideoCapture(0)

tolerance = 0.50

while True:
    ret, frame = video_capture.read()

    if not ret:
        continue

    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect all faces
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(
        rgb_small_frame, face_locations
    )

    # Process every detected face
    for face_location, face_encoding in zip(face_locations, face_encodings):

        # Compare face with known celebrities
        face_distances = face_recognition.face_distance(
            known_face_encodings, face_encoding
        )

        best_match_index = np.argmin(face_distances)
        best_distance = face_distances[best_match_index]

        # Identify person
        if best_distance <= tolerance:
            name = known_face_names[best_match_index]
        else:
            name = "Unknown"

        # print(f"{name}: {best_distance:.4f}")

        # Get face coordinates
        top, right, bottom, left = face_location

        # Scale coordinates back to original frame size
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw rectangle around face
        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        # Display name above face
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2

        text_x = left
        text_y = max(top - 10, 25)

        cv2.putText(
            frame,
            name,
            (text_x, text_y),
            font,
            font_scale,
            (255, 0, 0),
            thickness,
            cv2.LINE_AA
        )

    # Display camera frame
    cv2.imshow("Celebrity Recognition", frame)

    # Quit when pressed 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
