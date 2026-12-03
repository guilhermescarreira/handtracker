import cv2

cap = cv2.VideoCapture(0) # the index '0' refers to the main camera of the laptop
                          # if there were other cameras connected via USB, the index would be 1 possibly

ok, frame = cap.read()  # "reads" the capture to see if it was successful (ok) and get the capture (frame)

print(ok, frame.shape)

cv2.imshow("test", frame)  # shows capture
cv2.waitKey(100)  # "0" (ms) waits until any key is pressed (returns key pressed if needed)

cap.release() # releases the camera device resource (software and hardware)
cv2.destroyAllWindows() # closes window opened by imshow