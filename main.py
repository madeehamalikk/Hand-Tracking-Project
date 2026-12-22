import cv2
import time
import HandTrackingModule as htm


cap = cv2.VideoCapture(0)

detector = htm.HandDetector(max_hands=2)

pTime=0

while True:
    success, img = cap.read()

    if not success:
        break

    #detect hands and draw landmarks
    img = detector.findHands(img)

    #get landmark positions
    lmList, bbox = detector.findPosition(img)
    
    # #get index fingertip coordinates (landmark 8)
    # if lmList:
    #     print(lmList[8])

    #calculate FPS
    cTime=time.time()
    fps=1/(cTime-pTime)
    pTime=cTime

    cv2.putText(
        img, str(int(fps)), (10,30),
        cv2.FONT_HERSHEY_COMPLEX, 1, 
        (255,255,255), 1
    )

    cv2.imshow("Hand Tracking", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()

