import sys, time
import cv2
import mediapipe as mp

from handtrack.geometry import to_pixel
from handtrack.smoothing import HandState

# aliases simpler names to the API's actual names
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

class Tracker:
  def __init__(self, model_path, camera=0, num_hands=2):
    self.cap = cv2.VideoCapture(camera)  # index '0' refers to the main camera of the laptop
                                    # if there were other cameras connected via USB, the index could be different
    if not self.cap.isOpened(): sys.exit("Error while opening the camera")
    
    options = HandLandmarkerOptions(
      base_options=BaseOptions(model_asset_path=model_path),
      running_mode=RunningMode.VIDEO,
      num_hands = num_hands
    )
    self.landmarker = HandLandmarker.create_from_options(options)
    self.start = time.monotonic()
    self.hands = {}
    
  def read(self):
    ok, frame = self.cap.read()  # "reads" the capture to see if it was successful (ok) and get the capture (frame)
    if not ok: return None, []
    
    mirror_frame = cv2.flip(frame, 1) # 0 flips vertically; any positive flips horizontally; any negative flips both
    rgbframe = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # converts capture BGR color format into used RGB format
                                                      # sending original (non-flipped) image to mediapipe for correct hands
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgbframe)
    
    current = time.monotonic()
    timestamp_ms = int((current - self.start) * 1000) # time since beginning
    
    result = self.landmarker.detect_for_video(image, timestamp_ms)
    
    height, width, _ = mirror_frame.shape
    seen_hands = []
    
    seen_sides = set()
    for i, landmarks in enumerate(result.hand_landmarks):
        side = result.handedness[i][0].category_name.lower()
        seen_sides.add(side)

        if side not in self.hands:
            self.hands[side] = HandState(side)
        state = self.hands[side]

        raw = [to_pixel(lm, width, height) for lm in landmarks]
        state.smooth(raw, current)      # stores the result in state.points
        seen_hands.append(state)

    for lost_side in list(self.hands):  # forget hands not seen this frame
        if lost_side not in seen_sides:
            self.hands.pop(lost_side)

    return mirror_frame, seen_hands
          
  def close(self):
    self.cap.release()
    self.landmarker.close()
    
  def __enter__(self):
    return self                 # what "as tracker" receives

  def __exit__(self, exc_type, exc, tb):
      self.close()                # runs when the with-block ends, even after a crash