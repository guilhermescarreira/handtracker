import cv2, sys, time, winsound
import mediapipe as mp
import numpy as np
from pathlib import Path

from handtrack.config import (GREEN, D12_SALUTE, PINCH_THRESHOLD_MIN, PINCH_THRESHOLD_MAX, PALM_THRESHOLD_MIN, PALM_THRESHOLD_MAX)
from handtrack.geometry import to_pixel, to_int,  pinch_point
from handtrack.gestures import fingers_up, pinch_ratio, palm_cross, hysteresis
from handtrack.smoothing import HandState
from handtrack.drawing import draw_skeleton, draw_label, draw_legend, overlay_image

# aliases simpler names to the API's actual names
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

# mediapipe options: where to load the model from, what mode should it run on (IMAGE, VIDEO, LIVESTREAM) and number of hands
options = HandLandmarkerOptions(
  base_options=BaseOptions(model_asset_path=str(Path(__file__).parent / "hand_landmarker.task")),
  running_mode=RunningMode.VIDEO,
  num_hands = 2
)

SONG = str(Path(__file__).parent / "hg_whistle.wav")

def main():
  cap = cv2.VideoCapture(0) # the index '0' refers to the main camera of the laptop
                            # if there were other cameras connected via USB, the index would be 1 possibly

  if not cap.isOpened(): sys.exit("Error while opening the camera")

  with HandLandmarker.create_from_options(options) as landmarker: # handmarker model loads
    start = time.monotonic()
    was_saluting = False
    canvas = None
    hands = {}
    
    # button toggle
    show_skeleton = True
    show_label = True
    show_pinch = False
    allow_airdrawing = False
    allow_salute = False
    show_legend = True
    
    while True:
      ok, frame = cap.read()  # "reads" the capture to see if it was successful (ok) and get the capture (frame)
      if not ok: break
      
      if canvas is None: canvas = np.zeros_like(frame)
      
      mirror_frame = cv2.flip(frame, 1) # 0 flips vertically; any positive flips horizontally; any negative flips both
      rgbframe = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # converts capture BGR color format into used RGB format
                                                        # sending original (non-flipped) image to mediapipe for correct hands
      image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgbframe)
      
      current = time.monotonic()
      timestamp_ms = int((current - start) * 1000) # time since beginning
      
      result = landmarker.detect_for_video(image, timestamp_ms)
      #print(len(result.hand_landmarks))    # prints number of hands on screen
                                            # result.hand_landmarks[i] are the 21 points of hand i
                                            # result.handedness[i] whether hand i is 'left' or 'right'
      
      height, width, _ = mirror_frame.shape
      salute_now = False
      seen = set() # checks if hand is seen in current frame (if not, the previous landmarks are dropped)
                                
      for i, hand in enumerate(result.hand_landmarks):
        side = (result.handedness[i][0].category_name).lower()  
        seen.add(side) # 'side' [left|right] hand seen
        
        if side not in hands:
          hands[side] = HandState()
        state = hands[side]
        
        ### DETECTION ###
        
        ## SMOOTHING POINTS
        # raw points
        raw = [to_pixel(landmark, width, height) for landmark in hand]
        points = state.smooth(raw, current)
        
        fingers = fingers_up(points) # checks which fingers are up or down
        is_salute = fingers == D12_SALUTE
        
        ## PINCHING DETECTION
        ratio = pinch_ratio(points)
        # dead zone with hysteresis (prevent flickering)
        # pinch only happens below a certain threshold
        # pinch dot only disappears if it raises above a different threshold (to not flicker on a single threshold)
        state.pinch_open = hysteresis(state.pinch_open, ratio, PINCH_THRESHOLD_MIN, PINCH_THRESHOLD_MAX)
        is_pinching = state.pinch_open is False
        
        mid_pinch = None
        if is_pinching: mid_pinch = pinch_point(points)
          
        ## PALM FACE DETECTION
        cross_norm = palm_cross(points)
        # dead zone with hysteresis (prevent flickering)
        state.cross_positive = hysteresis(state.cross_positive, cross_norm, PALM_THRESHOLD_MIN, PALM_THRESHOLD_MAX)
        
        if state.cross_positive is None: is_facingcamera = None
        else: is_facingcamera = state.cross_positive == (side == 'right') # if cross is positive and right-hand or if cross is negative and left-hand
          
        ### ACTION ###
        if allow_salute and is_salute and is_facingcamera:
          salute_now = True
          
        if allow_airdrawing and is_pinching:
          if state.pen is not None:
            cv2.line(canvas, to_int(state.pen) , to_int(mid_pinch), GREEN, 2) # draw line between frame pinch dots in canvas
          state.pen = mid_pinch
        else:
          state.pen = None
          
        ### DRAWING ###
        if show_skeleton: draw_skeleton(mirror_frame, points)
        
        if show_pinch and is_pinching:
          cv2.circle(mirror_frame, to_int(mid_pinch) , 5, GREEN, 2) # draw middle point between thumb tip and index tip
        
        if show_label:
          if is_facingcamera is None:
            face = '?' 
          elif is_facingcamera:
            face = 'palm'
          else:
            face = 'away'
          ## HAND TEXT
          text = side                       # which hand is it
          text += ' ' + face                # is the hand facing the camera or not
          text += ' ' + str(sum(fingers))   # how many fingers are up
          
          draw_label(mirror_frame, points[0], text)
      
      for lost_side in list(hands): # cleaning previous landmarks if hand not seen in current frame
        if lost_side not in seen:
          hands.pop(lost_side)
          
      if allow_salute:
        if salute_now and not was_saluting: # avoids start playing song if hand stays in salute pose
          winsound.PlaySound(SONG, winsound.SND_FILENAME | winsound.SND_ASYNC)
        was_saluting = salute_now
      
      ## MASK AIR DRAWING
      output = overlay_image(mirror_frame, canvas)
      
      ## LEGEND BOX
      if show_legend: 
        legend = [
            ('s', 'skeleton', show_skeleton),
            ('l', 'label', show_label),
            ('p', 'pinch', show_pinch),
            ('d', 'drawing', allow_airdrawing),
            ('k', 'salute', allow_salute),
            ('c', 'clear', None),
            ('q', 'exit', None),
            ('z', 'hide', None)
        ]
        output = draw_legend(legend, output)
      
      ## DISPLAYING THE SCREENS
      cv2.imshow("Handtracker", output)  # shows capture (actually queues the frame)
      key = cv2.waitKey(25)   # the argument is how many ms it takes for the capture to be fixed on screen
                              # "0" (ms) waits until any key is pressed (returns key pressed if needed)
                              # this is what actually draws the capture on screen
      
      if key == ord('q'): break
      elif key == ord('c'): canvas = None
      elif key == ord('s'): show_skeleton = not show_skeleton
      elif key == ord('l'): show_label = not show_label
      elif key == ord('p'): show_pinch = not show_pinch
      elif key == ord('z'): show_legend = not show_legend
      elif key == ord('d'): allow_airdrawing = not allow_airdrawing
      elif key == ord('k'): allow_salute = not allow_salute

  cap.release() # releases the camera device resource (software and hardware)
  cv2.destroyAllWindows() # closes window opened by imshow
  
if __name__ == '__main__':
  main()