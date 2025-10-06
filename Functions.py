import cv2
class Function:
    def getFace(self):
        cap = cv2.VideoCapture(0)
        while(True):
            ret, frame = cap.read()
            grayImage=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
