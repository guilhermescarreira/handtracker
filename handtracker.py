import cv2, sys, time, math, winsound
import mediapipe as mp
from pathlib import Path

### HAND LANDMARKS
# 0 -> wrist
# 1-2-3-4 -> thumb (cmc, mcp, ip, tip)
# 5-6-7-8 -> index (mcp, pip, dip, tip)
# 9-10-11-12 -> middle (mcp, pip, dip, tip)
# 13-14-15-16 -> ring (mcp, pip, dip, tip)
# 17-18-19-20 -> pinky (mcp, pip, dip, tip)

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

FONT = cv2.FONT_HERSHEY_COMPLEX
SCALE = 0.8
THICKNESS = 1
PAD = 6
OFFSET = 20
HAND_LINES = HandLandmarkerConnections.HAND_CONNECTIONS
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]
D12_SALUTE = [True, True, True, False, False]

SONG = str(Path(__file__).parent / "hg_whistle.wav")

def to_pixel(landmark, width, height):
  return int((1 - landmark.x) * width), int(landmark.y * height) # 1 - x because the mediapipe image is flipped from the one displayed

def fingers_up(hand, width, height):
  # order will be: index, middle, ring, pinky and thumb
  wrist = to_pixel(hand[0], width, height)
  
  fingers = []
  for tip, pip in FINGERS:
    tip_p = to_pixel(hand[tip], width, height)
    pip_p = to_pixel(hand[pip], width, height)
    fingers.append(math.dist(wrist, tip_p) > math.dist(wrist, pip_p))
  
  pinky_mcp = to_pixel(hand[17], width, height) # the thumb bends towards the pinky base (not really the wrist)
  thumb_tip = to_pixel(hand[4], width, height)
  thumb_ip = to_pixel(hand[3], width, height)
  fingers.append(math.dist(pinky_mcp, thumb_tip) > math.dist(pinky_mcp, thumb_ip))
  
  return fingers

cap = cv2.VideoCapture(0) # the index '0' refers to the main camera of the laptop
                          # if there were other cameras connected via USB, the index would be 1 possibly

if not cap.isOpened():
  sys.exit("Error while opening the camera")
  
ok, frame = cap.read()  # "reads" the capture to see if it was successful (ok) and get the capture (frame)
if ok:
  print(frame.shape)

with HandLandmarker.create_from_options(options) as landmarker: # handmarker model loads
  start = time.monotonic()
  was_saluting = False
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
    salute_now = False                                  
    for i, hand in enumerate(result.hand_landmarks):
      
      for connection in HAND_LINES: # line loop
        coord_srt, coord_end = to_pixel(hand[connection.start], width, height), to_pixel(hand[connection.end], width, height)
        cv2.line(mirror_frame, coord_srt, coord_end, (255, 255, 0), 2)
      
      for landmark in hand: # dot loop
        coord = to_pixel(landmark, width, height)
      
        cv2.circle(mirror_frame, coord , 5, (255, 0, 0), 2) # draws a circle with frame, coords, radius, color, thickness
        # thickness = -1 means it's filled
        
      fingers = fingers_up(hand, width, height)
        
      ## hand text
      side = (result.handedness[i][0].category_name).lower()
      text = side + ' ' + str(sum(fingers))
      
      if fingers == D12_SALUTE:
        salute_now = True
        text += ' HG'
    
      (text_w, text_h), baseline = cv2.getTextSize(text, FONT, SCALE, THICKNESS) # rectangle proportions
      
      wx, wy = to_pixel(hand[0], width, height)
      top_left = (wx, wy + OFFSET)
      bottom_right = (top_left[0] + text_w + 2 * PAD, top_left[1] + text_h + baseline + 2 * PAD)
      cv2.rectangle(mirror_frame, top_left, bottom_right, (255, 0, 0), -1) # blue rectangle
      text_pos = (top_left[0] + PAD, top_left[1] + PAD + text_h)
      cv2.putText(mirror_frame, text, text_pos, FONT, SCALE, (255, 255, 255), THICKNESS) # white text (which hand)
      
    if salute_now and not was_saluting:
      winsound.PlaySound(SONG, winsound.SND_FILENAME | winsound.SND_ASYNC)
    was_saluting = salute_now
    
    cv2.imshow("test", mirror_frame)  # shows capture (actually queues the frame)
    key = cv2.waitKey(25)   # the argument is how many ms it takes for the capture to be fixed on screen
                            # "0" (ms) waits until any key is pressed (returns key pressed if needed)
                            # this is what actually draws the capture on screen
    
    if key == ord('q'):
      break

cap.release() # releases the camera device resource (software and hardware)
cv2.destroyAllWindows() # closes window opened by imshow