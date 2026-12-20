import cv2, winsound
import numpy as np
from pathlib import Path

from handtrack.config import (GREEN, D12_SALUTE, PINCH_THRESHOLD_MIN, PINCH_THRESHOLD_MAX, PALM_THRESHOLD_MIN, PALM_THRESHOLD_MAX)
from handtrack.geometry import to_int,  pinch_point
from handtrack.gestures import fingers_up, pinch_ratio, palm_cross, hysteresis
from handtrack.drawing import draw_skeleton, draw_label, draw_legend, overlay_image
from handtrack.tracker import Tracker

LANDMARKERPATH = str(Path(__file__).parent / "utils/hand_landmarker.task")

SONGPATH = str(Path(__file__).parent / "utils/hg_whistle.wav")

def main():
  was_saluting = False
  canvas = None
  
  # button toggle
  show_skeleton = True
  show_label = True
  show_pinch = False
  allow_airdrawing = False
  allow_salute = False
  show_legend = True
  
  with Tracker(LANDMARKERPATH) as tracker:
    while True:
      frame, hands = tracker.read()
      
      if frame is None: break
      if canvas is None: canvas = np.zeros_like(frame)
      
      salute_now = False
                                
      for hand in hands:
        state, side, points = hand, hand.side, hand.points
        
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
        if show_skeleton: draw_skeleton(frame, points)
        
        if show_pinch and is_pinching:
          cv2.circle(frame, to_int(mid_pinch) , 5, GREEN, 2) # draw middle point between thumb tip and index tip
        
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
          
          draw_label(frame, points[0], text)
          
      if allow_salute:
        if salute_now and not was_saluting: # avoids start playing song if hand stays in salute pose
          winsound.PlaySound(SONGPATH, winsound.SND_FILENAME | winsound.SND_ASYNC)
        was_saluting = salute_now
      
      ## MASK AIR DRAWING
      output = overlay_image(frame, canvas)
      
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

  cv2.destroyAllWindows() # closes window opened by imshow
  
if __name__ == '__main__':
  main()