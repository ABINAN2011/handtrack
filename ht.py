import cv2
import time
import os
import handtrackmodule as htm


wcam, hcam = 640, 480
cap = cv2.VideoCapture(0)
cap.set(3, wcam)
cap.set(4, hcam)

file_path = "fingerpic"
mylist = os.listdir(file_path)
print("Overlay images:", mylist)

overlay = []
for imgpath in mylist:
    image = cv2.imread(f"{file_path}/{imgpath}")
    resized_image = cv2.resize(image, (200, 200))
    overlay.append(resized_image)

print("Total overlays loaded:", len(overlay))


detector = htm.HandDetector(detectionCon=0.75)

tip_ids = [4, 8, 12, 16, 20]
ptime = 0

while True:
    success, vid = cap.read()
    if not success:
        print("Failed to capture frame...")
        break


    vid = detector.findHands(vid)
    lmlist = detector.getHandPosition(vid)


    if len(lmlist) >= 21:
        fingers = []


        if lmlist[tip_ids[0]][1] > lmlist[tip_ids[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)


        for id in range(1, 5):
            if lmlist[tip_ids[id]][2] < lmlist[tip_ids[id] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        totalfingers = fingers.count(1)
        print("Detected fingers:", totalfingers)

        if totalfingers > 0 and totalfingers <= len(overlay):
            h, w, c = overlay[totalfingers - 1].shape
            vid[0:h, 0:w] = overlay[totalfingers - 1]

        cv2.rectangle(vid, (20, 250), (170, 425), (0, 255, 0), cv2.FILLED)
        cv2.putText(vid, str(totalfingers), (45, 400),
                    cv2.FONT_HERSHEY_DUPLEX, 5, (250, 0, 0), 2)


    ctime = time.time()
    fps = 1 / (ctime - ptime)
    ptime = ctime

    cv2.putText(vid, f'FPS: {int(fps)}', (400, 50),
                cv2.FONT_HERSHEY_DUPLEX, 1, (250, 200, 0), 2)


    cv2.imshow("Finger Counter", vid)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
