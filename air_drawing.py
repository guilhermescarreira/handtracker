import cv2
import numpy as np
from pathlib import Path

from handtrack.config import PINCH_THRESHOLD_MIN, PINCH_THRESHOLD_MAX, GREEN, FIST
from handtrack.geometry import pinch_point, to_int
from handtrack.gestures import pinch_ratio, hysteresis, fingers_up
from handtrack.drawing import overlay_image
from handtrack.tracker import Tracker

LANDMARKERPATH = str(Path(__file__).parent / "utils/hand_landmarker.task")

def main():
  canvas = None
  
  with Tracker(LANDMARKERPATH) as tracker:
    while True:
      frame, hands = tracker.read()
      
      if frame is None: break
      if canvas is None: canvas = np.zeros_like(frame)

      for hand in hands:
        state, points = hand, hand.points
        fingers = fingers_up(points)
        
        ratio = pinch_ratio(points)
        state.pinch_open = hysteresis(state.pinch_open, ratio, PINCH_THRESHOLD_MIN, PINCH_THRESHOLD_MAX)
        is_pinching = state.pinch_open is False

        if is_pinching: 
          mid_pinch = pinch_point(points)
          
          if state.pen is not None:
            cv2.line(canvas, to_int(state.pen) , to_int(mid_pinch), GREEN, 2) # draw line between frame pinch dots in canvas
          state.pen = mid_pinch
        else:
          state.pen = None
            
        if fingers == FIST and not is_pinching: canvas = np.zeros_like(frame)
         
      output = overlay_image(frame, canvas)
      
      cv2.imshow("Airdrawing", output)
      key = cv2.waitKey(25)
      
      if key == ord('q'): break
        
  cv2.destroyAllWindows()
  
if __name__ == '__main__':
  main()