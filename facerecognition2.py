import cv2
import os
import numpy as np

haarfile=cv2.data.haarcascades+"haarcascade_frontalface_default.xml"
datasets="Lessson 8/dataset"

(images, labels, names, id) = ([], [], {}, 0)

for (subdirs, dirs, files) in os.walk(datasets):
    for subdir in dirs:
        names[id] = subdir
        subjectpath = os.path.join(datasets, subdir)
        for filename in os.listdir(subjectpath):
            path = subjectpath + '/' + filename
            label = id
            images.append(cv2.imread(path, 0))
            labels.append(int(label))
        id += 1

(width, height) = (130, 100)

(images, labels) = [np.array(lis) for lis in [images, labels]]

model = cv2.face.LBPHFaceRecognizer_create()

model.train(images, labels)

face_cascade = cv2.CascadeClassifier(haarfile)

webcam = cv2.VideoCapture(0)

while True:
    (_,im)=webcam.read()
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    faces=face_cascade.detectMultiScale(gray,1.3,5)
    for (x,y,w,h) in faces:
        cv2.rectangle(im,(x,y),(x+w,y+h),(123,234,198),2)
        face=gray[y:y + h, x:x + w]
        faceresize=cv2.resize(face,(width,height))
        prediction=model.predict(faceresize)
        cv2.rectangle(im,(x,y),(x+w,y+h),(0,255,0),3)
        if prediction[1]<500:
            cv2.putText(im,names[prediction[0]]+" - "+str(prediction[1]),(x,y),cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,1,(255,0,0))
        else:
            cv2.putText(im,"Unidentified",(x,y),cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,1,(255,0,0))
    cv2.imshow("facedetection",im)

    key=cv2.waitKey(10)
    if key==27:
        break