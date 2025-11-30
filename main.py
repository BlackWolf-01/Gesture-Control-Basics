import cv2
import numpy as np

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Could not open webcam')
    exit()

while True:
    ret, frame = cap.read() #Captures frame by frame
    if not ret:
        print('Failed to capture image')
        break
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    #Define the range for skin color in HSV
    lower_skin = np.array([0,20,70], dtype= np.uint8)
    upper_skin = np.array([20, 255, 255], dtype= np.uint8)
    #Create a mask to detect skin color
    mask = cv2.inRange(hsv, lower_skin, upper_skin) 
    #Apply the mask to the frame
    result = cv2.bitwise_and(frame, frame, mask = mask)
    #Find the contours(Hand shape)
    contours, _ = cv2.findContours(mask, mode= cv2.RETR_EXTERNAL, method= cv2.CHAIN_APPROX_SIMPLE)
    #If contours are found draw them
    if contours:
        max_contour = max(contours, key= cv2.contourArea) #Gets the largest contour
        if cv2.contourArea(max_contour) > 500:
            #Draw the bounding box around the detected hand
            x,y,w,h = cv2.boundingRect(max_contour)
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0, 0, 255), 2)
            #Get the center of the hand for farther tracking
            center_x = int(x + w/ 2)
            center_y = int(y + h/ 2)
            cv2.circle(frame, (center_x, center_y), 5, (255, 0, 0), -1)
    cv2.imshow('Original Frame', frame)
    cv2.imshow('Filtered Frame', result)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()