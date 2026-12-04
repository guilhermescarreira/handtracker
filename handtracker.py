import cv2, sys, time
import mediapipe as mp
from pathlib import Path

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
HandLandmarkerConnections = mp.tasks.vision.HandLandmarksConnections

options = HandLandmarkerOptions(
  base_options=BaseOptions(model_asset_path=str(Path(__file__).parent / "hand_landmarker.task")),
  running_mode=RunningMode.VIDEO,
  num_hands = 2
)

font = cv2.FONT_HERSHEY_COMPLEX
scale = 0.8
thickness = 1
pad = 6
offset = 20
HAND_LINES = HandLandmarkerConnections.HAND_CONNECTIONS

def to_pixel(landmark, width, height):
  return int((1 - landmark.x) * width), int(landmark.y * height) # 1 - x because the mediapipe image is flipped from the one displayed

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
    
    rgbframe = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # converts capture BGR color format into used RGB format
                                                      # sending original (non-flipped) image to mediapipe for correctness of handedness
    
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgbframe)
    
    current = time.monotonic()
    timestamp_ms = int((current - start) * 1000) # time since beginning
    
    result = landmarker.detect_for_video(image, timestamp_ms)
    #print(len(result.hand_landmarks))     # prints number of hands on screen
                                          # result.hand_landmarks[i] are the 21 points of hand i
                                          # result.handedness[i] whether hand i is left or right
    
    height, width, _ = mirror_frame.shape                                  
    for i, hand in enumerate(result.hand_landmarks):
      side = (result.handedness[i][0].category_name).lower()
            
      for connection in HAND_LINES: # line loop
        coord_srt, coord_end = to_pixel(hand[connection.start], width, height), to_pixel(hand[connection.end], width, height)
        cv2.line(mirror_frame, coord_srt, coord_end, (255, 255, 0), 2)
      
      for landmark in hand: # dot loop
        coord = to_pixel(landmark, width, height)
      
        cv2.circle(mirror_frame, coord , 5, (255, 0, 0), 2) # draws a circle with frame, coords, radius, color, thickness
        # thickness = -1 means it's filled
      
      ## hand text
      (text_w, text_h), baseline = cv2.getTextSize(side, font, scale, thickness) # rectangle proportions
      
      wx, wy = to_pixel(hand[0], width, height)
      top_left = (wx, wy + offset)
      bottom_right = (top_left[0] + text_w + 2 * pad, top_left[1] + text_h + baseline + 2 * pad)
      cv2.rectangle(mirror_frame, top_left, bottom_right, (255, 0, 0), -1) # blue rectangle
      text_pos = (top_left[0] + pad, top_left[1] + pad + text_h)
      cv2.putText(mirror_frame, side, text_pos, font, scale, (255, 255, 255), thickness) # white text (which hand)
      
    
    cv2.imshow("test", mirror_frame)  # shows capture (actually queues the frame)
    key = cv2.waitKey(25)   # the argument is how many ms it takes for the capture to be fixed on screen
                            # "0" (ms) waits until any key is pressed (returns key pressed if needed)
                            # this is what actually draws the capture on screen
    
    if key == ord('q'):
      break

cap.release() # releases the camera device resource (software and hardware)
cv2.destroyAllWindows() # closes window opened by imshow