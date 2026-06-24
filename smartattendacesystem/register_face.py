import cv2
import os

name = input("Enter student name: ")
folder = f'dataset/{name}'

if not os.path.exists(folder):
    os.makedirs(folder)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Register Face - Press 's' to save, 'q' to quit", frame)
    key = cv2.waitKey(1)
    
    if key == ord('s'):
        count += 1
        cv2.imwrite(f"{folder}/{count}.jpg", frame)
        print(f"Image {count} saved!")

    elif key == ord('q') or count >= 5:
        break

cap.release()
cv2.destroyAllWindows()
print("Face registration completed!")
