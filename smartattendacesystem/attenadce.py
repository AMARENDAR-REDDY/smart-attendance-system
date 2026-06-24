import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import pandas as pd

# Load dataset
path = 'dataset'
images = []
names = []

for student in os.listdir(path):
    student_folder = os.path.join(path, student)
    for file in os.listdir(student_folder):
        img = cv2.imread(f'{student_folder}/{file}')
        images.append(img)
        names.append(student)

def find_encodings(images):
    encode_list = []
    for img in images:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb)
        if encodings:
            encode_list.append(encodings[0])
    return encode_list

known_encodings = find_encodings(images)

cap = cv2.VideoCapture(0)
marked = []

while True:
    success, frame = cap.read()
    small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    faces = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, faces)

    for face_encoding, face_location in zip(encodings, faces):
        matches = face_recognition.compare_faces(known_encodings, face_encoding)
        face_distances = face_recognition.face_distance(known_encodings, face_encoding)
        best_match = np.argmin(face_distances)

        if matches[best_match]:
            name = names[best_match].capitalize()
            if name not in marked:
                marked.append(name)
                now = datetime.now()
                dt_string = now.strftime('%H:%M:%S')
                df = pd.DataFrame([[name, dt_string, "Present"]], columns=["Name", "Time", "Status"])
                df.to_csv('Attendance.csv', mode='a', header=not os.path.exists('Attendance.csv'), index=False)
                print(f"{name} marked present at {dt_string}")

    cv2.imshow("Smart Attendance System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
