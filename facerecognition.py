import cv2
import os

haar_file=cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
dataset="Lessson 8/dataset"
subdata="Aryan"
path=os.path.join(dataset,subdata)
if  not os.path.isdir(path):
    os.mkdir(path)
(width,height)=(130,100)
face_cascade=cv2.CascadeClassifier(haar_file)
webcam=cv2.VideoCapture(0)
count=1

while count<30:
    (_,im)=webcam.read()
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    faces=face_cascade.detectMultiScale(gray,1.3,4)
    for (x,y,w,h) in faces:
        cv2.rectangle(im,(x,y),(x+w,y+h),(200,175,90),2)
        face=gray[y:y+h,x:x+w]
        faceresize=cv2.resize(face,(width,height))
        cv2.imwrite(f'{path}/{count}.png',faceresize)
    count+=1
    cv2.imshow('Opencv',im)
    key=cv2.waitKey(10)
    if key==27:
        break