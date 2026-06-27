# import os
# os.environ["OMP_NUM_THREADS"] = "8"
# os.environ["MKL_NUM_THREADS"] = "8"
# os.environ["OPENBLAS_NUM_THREADS"] = "8"
# os.environ["NUMEXPR_NUM_THREADS"] = "8"


import cv2
import numpy as np
import math
import time
from typing import List,Dict
import face_recognition as FR
import pickle

import psutil, os


# import matplotlib.pyplot  as plt
# def show(img,cma='gray'):
#     fig=plt.figure(figsize=(12,10))
#     ax=fig.add_subplot(111)
#     ax.imshow(img,cma)

#     plt.show()
    
class Frameacounter:
    def __init__(self,framerate) -> None:
        self.framerate=framerate
        self.frameno=0
        self.last_FR=0
        self.lastFDCount=0
        self.scanning_iter=0
        
    def updateSI(self):
        self.scanning_iter=(self.scanning_iter+1)%5
    
    def canFD(self,FDC):
        return (FDC>self.lastFDCount) #or self.scanning_iter<4 #and (self.frameno> (self.last_FR+(self.framerate//2) +5 ))
    
    def canFR(self):
        return self.frameno>=self.last_FR+int(self.framerate*2)+5

    def update_lastFR(self):
        self.last_FR=self.frameno
        
        
class Point:
    def __init__(self,x,y):
        self.x=x
        self.y=y
    
    def __str__(self):
        return f"[{self.x},{self.y}]"
    def coords(self):
        return (self.x,self.y)

class Box: 
    def __init__(self,x:int,y:int,w:int,h:int):
        self.TL=Point(x,y)
        self.w=w
        self.h=h
        self.BL=Point(x,y+h)
        self.TR=Point(x+w,y)
        self.BR=Point(x+w,y+h)
        self.centre=Point(x+w//2,y+h//2)
        
    def __str__(self):
        
        return f"{self.TL} {self.TR} {self.BL} {self.BR}"
    

def nameread()->str : 
    return 'name1'



        
def betweenBox(b1,b2,axis=0):
    if ((b1.TL.x<=b2.TL.x and b2.TL.x<=b1.TR.x) or (b1.TL.x<=b2.TR.x and b2.TR.x<=b1.TR.x)):
        
        return True
    else:
        return False
    
def hypolen(s,w,inverse=False):
    if inverse:
        return abs(w/math.cos(((math.pi/2)-math.atan(s))))
        
    return abs(w/math.cos(math.atan(s)))

def dist(p1,p2):
    return math.sqrt(((p1.x-p2.x)**2)+((p1.y-p2.y)**2))

def slope(p1:Point  ,p2:Point) ->float:
    if  (p1.x-p2.x)!=0:
        return (p1.y-p2.y)/(p1.x-p2.x)
    else:
        return (p1.y-p2.y)/(1)
    
def closeproximity(b1,b2,aproxmin,multi):
    s=slope(b1.centre,b2.centre)
    
    if not (betweenBox(b1,b2,0)):
        base1=b1.w
        base2=b2.w
        inverse=False
    else:
        base1=b1.h
        base2=b2.h
        inverse=True
    
    # print("isbetweeb" ,betweenBox(b1,b2,0))
    
    hyp1=hypolen(s,base1,inverse)
    # print(hyp1)
    hyp2=hypolen(s,base2,inverse)
    # print(hyp2)
    hyp=hyp1+hyp2
    
    # print("total dist is",dist(b1.centre,b2.centre))
    if dist(b1.centre,b2.centre) >hyp+ aproxmin*multi:
        return False
    else:
        return True




def combiner(b1:Box,b2:Box,s:float):
    if s<0:
        sortedpo=sorted([b1.TR,b1.BL,b2.TR,b2.BL],key=lambda x: x.x)
        # TR=sortedpo[-2:].sort(key=lambda x: x.y)[-1]  
        # BL=sortedpo[:2].sort(key=lambda x: x.y)[0]  
        TR=min(sortedpo[-2:],   key=lambda x: x.y) 
        BL=max(sortedpo[:2],   key=lambda x: x.y) 
        return Box(BL.x,TR.y,TR.x-BL.x,BL.y-TR.y)
    
    else:
    
        sortedpo=sorted([b1.TL,b1.BR,b2.TL,b2.BR],key=lambda x: x.x)
        # print([i.x for  i in sortedpo])
        TL=min(sortedpo[:2],   key=lambda x: x.y) 
        BR=max(sortedpo[-2:],   key=lambda x: x.y) 
        # TL=sortedpo[:2].sort(key=lambda x: x.y)[-1] 
        # BR=sortedpo[-2:].sort(key=lambda x: x.y)[0]  
        return Box(TL.x,TL.y,BR.x-TL.x,BR.y-TL.y)
        
        



def coordsToBoxes(coordslist):
    return  [Box(*i) for i in coordslist]

def BoxesToCoords(boxlist:list[Box])->list[tuple[int,int,int,int]]:
            return [ (b.TL.x,b.TL.y,b.w,b.h) for b in boxlist ] 

def lessen_boxes(boxarray:list[Box],resolution=(1080,720)):
    for i in range(len(boxarray)):
        for j in range(i+1,len(boxarray)):
            while closeproximity(boxarray[i],boxarray[j],resolution[1],0.7):
                # print("i and j are ",i,j)   
                # print("while iteration")
                # print("pre change ",[ str(i) for i in boxarray])
                
                boxarray[i]=combiner(boxarray[i],boxarray[j],slope(boxarray[i].centre,boxarray[j].centre))
                
                boxarray.remove(boxarray[j])
                # print("post change",[ str(i) for i in boxarray])
                if j>len(boxarray)-1:
                    break
            if j>len(boxarray)-1:
                break
    # print("\n")
    return boxarray




def frame_large_countours(knnmask,minarea=5000,give_contours=False)->np.ndarray|tuple[np.ndarray, tuple[tuple, list[int]]]:
    cnt_indexes=[]
    rectangles=[]
    # kernal=np.ones((2,2))
    # fg=cv2.erode(knnmask.copy(),kernal,iterations=2)
    # fg=cv2.dilate(fg           ,kernal,iterations=2)
    cnts,hierarchy=cv2.findContours(knnmask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for i in range(len(cnts)):
            if hierarchy[0][i][3]==-1:
                if cv2.contourArea(cnts[i])>minarea:
                    rectangles.append(np.array(cv2.boundingRect(cnts[i])))
                    if give_contours:
                        cnt_indexes.append(i)
    if give_contours:
        return (np.array(rectangles),(cnts,cnt_indexes))
    return np.array(rectangles)
    

            
def detect_faces(rectangles:list[tuple[int, int, int, int]],frame,CasType=1,minstandard=25):

    
    
    cascades = {
             2:  r"dat\haarcascades\haarcascade_frontalface_alt2.xml",
        "alt2":  r"dat\haarcascades\haarcascade_frontalface_alt2.xml",
         "alt":  r"dat\haarcascades\haarcascade_frontalface_alt.xml",
             1:  r"dat\haarcascades\haarcascade_frontalface_alt.xml",
             0:  r"dat\haarcascades\haarcascade_frontalface_default.xml",
     "default":  r"dat\haarcascades\haarcascade_frontalface_default.xml",
             3:  r"dat\haarcascades\haarcascade_frontalface_alt_tree.xml",
    "alt_tree":  r"dat\haarcascades\haarcascade_frontalface_alt_tree.xml",
    }
    
    alldetectedfaces=[]
    cascade_path=cascades[CasType]
    detector = cv2.CascadeClassifier(cascade_path)
    
    for x,y,w,h in rectangles:
        facesqr=detector.detectMultiScale3(
            frame[y:y+h,x:x+w],    
            scaleFactor=1.05,
            outputRejectLevels=True
        )
        # show(frame[y:y+h,x:x+w])
        # show(frame[y:y+h,x:x+w])
        if len(facesqr[0]):
            
            face=(facesqr[0][facesqr[2]>minstandard])
            # print(facesqr[2])
            face[:,0:2]+=[x,y]
            alldetectedfaces.extend(face)
            
            
    return np.array(alldetectedfaces)
 
    
def give_embed_file(cam_name)->Dict:
    if w_or_b[cam_name]==1:
        with open(r"dat\known_embeds\whitelist.pkl","rb") as f:
            return pickle.load(f)
    else:
        with open(r"dat\known_embeds\blacklist.pkl","rb") as f:
            return pickle.load(f)
embedtimes=[]
def person_identifiction(alldetectedfaces:np.ndarray,     frame:np.ndarray  ,W_B_list:np.ndarray ,known_face_names:np.ndarray)->List[str]:   
    global embedtimes
    # print("entered person identification")
    s=time.time()
    embeds=FR.face_encodings(frame,alldetectedfaces,model="Large")
    embedtimes.append(time.time()-s)
    indentified_names=[]
    for  face_encoding in  embeds:
        # Compare with known faces
        # matches = FR.compare_faces(W_B_list, face_encoding, tolerance=0.6)
        # name = known_face_names[matches]

        # Find best match (minimum distance)
        face_distances = FR.face_distance(W_B_list, face_encoding)
        
        if face_distances.min()<0.6:
            best_match_index = face_distances.argmin()
            name=known_face_names[best_match_index]
            indentified_names.append( name)
        else:
            indentified_names.append("Unknown")
            
            
    # people=["name1"]
    return indentified_names





def coords_to_TRBL(coords:np.ndarray):
    res=[]
    for x,y,w,h in coords:
        res.append([y,x+w,y+h,x])
    return np.array(res)


w_or_b={'name1':1,'name2':0,'name3':1,'name4':1,}
name=nameread()
if w_or_b[name]:
    t=give_embed_file(name)
    checklist=t["encodings"]
    namelist=t["names"]
    
else:
    t=give_embed_file(name)
    checklist=t["encodings"]
    namelist=t["names"]
    
####################################################################################################################
####################################################################################################################
####################################################################################################################
# cap=cv2.VideoCapture(0) 
# cap=cv2.VideoCapture(r"dat\testdat\anirudhmoving.mp4")
# cap=cv2.VideoCapture(r"dat\testdat\camerafootage.mp4")
cap=cv2.VideoCapture(r"dat\testdat\roomwalk.mp4")




#show###################################################################################################################
####################################################################################################################
####################################################################################################################

knnsubstractor=cv2.createBackgroundSubtractorKNN(detectShadows=False)
ret,frame=cap.read()

if ret:
    fgcnted=np.zeros((frame.shape[0],frame.shape[1],3))
    minarea=int(frame.shape[1]*2)
    
    # print(minarea)
    # print(minarea/7.5)
else:
    fgcnted=np.zeros((1280,720,3))
    minarea=int(720*2)
    print("no ret")
    


frameobj=Frameacounter(cap.get(cv2.CAP_PROP_FPS))
s=time.time()
namesfoundcnt={"Zaynul":0,"Unknown":0}
detected_at=-15
while True:
    
    # print("hello")
    if cv2.waitKey(1)==ord('q'):
        break
    # if cv2.waitKey(0)==ord('k'):
    #     pass
    ret,frame=cap.read()
    if ret:
        frameobj.frameno+=1
        if frameobj.frameno==2:
            time.sleep(2)
            s=time.time()
            

        knnmask=knnsubstractor.apply(frame)

        # kernal=np.ones((2,2))
        kernal=np.ones((3,3))
        fg=cv2.erode(knnmask.copy(),kernal,iterations=2)
        fg=cv2.dilate(fg,           kernal,iterations=2)
        fg[np.abs(fg)<250]=0
        
        # tempfg=fg.copy()
        if fg[fg>0].size >knnmask.size*0.05:
            
            rectangles,(counturs,cntIndexes)=frame_large_countours(fg,minarea,give_contours=True)

            if len(rectangles):
                boxes=coordsToBoxes(rectangles)
                
                combined_rectangles=BoxesToCoords(lessen_boxes(boxes,fg.shape[:2]))
                
                grayframe=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                
                detected_faces=detect_faces(combined_rectangles,grayframe,CasType=2,minstandard=35)
                
                if frameobj.canFD(len(detected_faces)) or frameobj.canFR():
                    
                    frameobj.lastFDCount=len(detected_faces)
                    frameobj.update_lastFR()
                    frameobj.updateSI()
                    
                    peoplenames=person_identifiction(detected_faces,frame,checklist,namelist)
                    
                    # print(peoplenames)
                    # for x,y,w,h in detected_faces:
                    for indx  in range(len(detected_faces)):
                        x,y,w,h=detected_faces[indx]
                        frame=cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),4)
                
                        cv2.putText(frame,peoplenames[indx],(x+w//2,y),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,0),4)
                        # cv2.putText(tempfg,"person",(x+w//2,y),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,0),4)
                else:
                    if len(detected_faces)< frameobj.lastFDCount:
                        frameobj.lastFDCount=len(detected_faces)

                for x,y,w,h in combined_rectangles:
                    frame=cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),4)
                    # tempfg=cv2.rectangle(tempfg,(x,y),(x+w,y+h),(0,0,255),4)
            # for i in cntIndexes:
            #     cv2.drawContours(frame ,counturs,i,(0,255,0),3)
                # cv2.drawContours(tempfg,counturs,i,(0,255,0),3)
        # cv2.putText(tempfg,f"{tempfg[tempfg>0].size}",(100,100),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,0),4)
            
        cv2.imshow("camview",frame) 
        # cv2.imshow("fg",tempfg) 
        
        
        # if cv2.waitKey(0)==ord('k'):
        #     pass
        
        if cv2.waitKey(1)==ord('q'):
            e=time.time()
            print("timetaken",e-s)
            print(namesfoundcnt)
            p = psutil.Process(os.getpid())
            print("Threads used by this process:", p.num_threads())
            break         
        if frameobj.frameno==2400:
            e=time.time()
            print("timetaken",e-s)
            print(namesfoundcnt)
            p = psutil.Process(os.getpid())
            print("Threads used by this process:", p.num_threads())
            break
cv2.destroyAllWindows()
cap.release()
embedtimes=np.array(embedtimes)
print("avg embed time",embedtimes.mean())
print("min embed time",embedtimes.min())
print("max embed time",embedtimes.max())
p = psutil.Process(os.getpid())
print("Threads used by this process:", p.num_threads())

            
            
            





