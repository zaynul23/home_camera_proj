# generate_embeddings.py
print("working")
import face_recognition
import numpy as np
import os
import time
import pickle
import cv2
lt=int(input('1 for whitelist 0 for black'))
if lt:
    subpath='whitelist'
else:
    subpath='blacklist'
known_encodings = []
known_names = []
for file in os.listdir(r"dat\{}".format(subpath)):
    if file.endswith((".jpg", ".png")):
        print("in the loop")
        s=time.time()                       
        img = cv2.imread(r"dat\{0}\{1}".format(subpath,file))
        
        detector = cv2.CascadeClassifier(r"dat\haarcascades\haarcascade_frontalface_alt2.xml")
    
        x,y,w,h=detector.detectMultiScale(
            img,    
            scaleFactor=1.05,
            # outputRejectLevels=True
        )[0]
        
        
        e=time.time()
        
        print(e-s)
        s=time.time()                       
        top=0
        right=x+w
        bottom=y+h
        left=0
        encodings = face_recognition.face_encodings(img,[(top, right, bottom, left)],num_jitters=30,model="large ")
        # encodings = face_recognition.face_encodings(img,num_jitters=1,model="Large ")
        e=time.time()
        print(e-s)
        if encodings:
            known_encodings.append(encodings[0])
            known_names.append(os.path.splitext(file)[0])
        else:
            print(f"Warning: No face found in {file}")
known_encodings=np.array(known_encodings)
known_names=np.array(known_names)

# Save as structured NumPy array
with open(r"dat\known_embeds\{}.pkl".format(subpath),"wb") as f:
    pickle.dump({"encodings": known_encodings, "names": known_names},f)
    # pickle.dump([],f)
print(os.listdir(r"dat\known_embeds"))
# np.save(r"dat\known_embeds\{}.npy".format(subpath), {"encodings": known_encodings, "names": known_names})
# print(known_encodings.shape)
# print(e-s)