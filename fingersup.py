import cv2
from pathlib import Path

from handtrack.config import FINGERS, FINGER_NAMES
from handtrack.gestures import fingers_up
from handtrack.drawing import draw_label, draw_fingerup_dists
from handtrack.tracker import Tracker

LANDMARKERPATH = str(Path(__file__).parent / "utils/hand_landmarker.task")

def main():
  finger = 0 # 0 is index, 1 is middle, 2 is ring, 3 is pinky and 4 is thumb
  
  with Tracker(LANDMARKERPATH) as tracker:
    while True:
      frame, hands = tracker.read()
      
      if frame is None: break

      for hand in hands:
        points = hand.points
        fingers = fingers_up(points)
        fname = FINGER_NAMES[finger]
        fingerup = fingers[finger]
        
        fpt1, fpt2, fpt3 = FINGERS[finger]
        draw_fingerup_dists(frame, points[fpt1], points[fpt2], points[fpt3], fingerup)

        ftext = 'up' if fingerup else 'down'
        text = fname + ' ' + ftext

        draw_label(frame, points[0], text)
        
      cv2.imshow("Fingersup", frame)
      key = cv2.waitKey(25)
      
      if key == ord('q'): break
      elif ord('1') <= key <= ord('5'): 
        finger = key - ord('1')        
  cv2.destroyAllWindows()
  
if __name__ == '__main__':
  main()