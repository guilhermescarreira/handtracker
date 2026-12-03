import cv2, sys, time
import mediapipe as mp
from pathlib import Path

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
  base_options=BaseOptions(model_asset_path=str(Path(__file__).parent / "hand_landmarker.task")),
  running_mode=RunningMode.VIDEO,
  num_hands = 2
)

cap = cv2.VideoCapture(0) # the index '0' refers to the main camera of the laptop
                          # if there were other cameras connected via USB, the index would be 1 possibly

if not cap.isOpened():
  sys.exit("Error while opening the camera")
  
ok, frame = cap.read()  # "reads" the capture to see if it was successful (ok) and get the capture (frame)
if ok:
  print(frame.shape)

with HandLandmarker.create_from_options(options) as landmarker: # handmarker model loads
  start = time.monotonic()
  
  while True:
    ok, frame = cap.read()  # "reads" the capture to see if it was successful (ok) and get the capture (frame)
    
    if not ok:
      break
    
    mirror_frame = cv2.flip(frame, 1) # 0 flips vertically; any positive flips horizontally; any negative flips both
    
    rgbframe = cv2.cvtColor(mirror_frame, cv2.COLOR_BGR2RGB) # converts capture BGR color format into used RGB format
    
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgbframe)
    
    current = time.monotonic()
    dilated = int((current - start) * 1000) # time since beginning
    
    result = landmarker.detect_for_video(image, dilated)
    print(len(result.hand_landmarks)) # prints number of hands on screen
    
    cv2.imshow("test", mirror_frame)  # shows capture (actually queues the frame)
    key = cv2.waitKey(25)   # the argument is how many ms it takes for the capture to be fixed on screen
                            # "0" (ms) waits until any key is pressed (returns key pressed if needed)
                            # this is what actually draws the capture on screen
    
    if key == ord('q'):
      break

cap.release() # releases the camera device resource (software and hardware)
cv2.destroyAllWindows() # closes window opened by imshow