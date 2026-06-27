import face_recognition

img = face_recognition.load_image_file("known_faces/alice.jpg")
encodings = face_recognition.face_encodings(img)

if encodings:
    print("✅ Face encoding generated!")
else:
    print("❌ No face found.")
