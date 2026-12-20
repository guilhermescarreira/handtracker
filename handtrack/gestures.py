import math
from handtrack.config import FINGERS
from handtrack.geometry import hand_size

def fingers_up(points):
  # order will be: index, middle, ring, pinky and thumb
  fingers = []
  for base, pip, tip in FINGERS:
    base_p = points[base]
    pip_p = points[pip]
    tip_p = points[tip]
    fingers.append(math.dist(base_p, pip_p) < math.dist(base_p, tip_p))
  return fingers

def pinch_ratio(points):
  thumb_tip, index_tip = points[4], points[8]
  pinch = math.dist(thumb_tip, index_tip) # distance between thumb tip and index tip
  return pinch / hand_size(points)

def palm_cross(points):
  wrist_index = (points[5][0] - points[0][0], points[5][1] - points[0][1]) # vector between wrist and index knuckle
  wrist_pinky = (points[17][0] - points[0][0], points[17][1] - points[0][1]) # vector between wrist and pinky knuckle
  cross = wrist_index[0] * wrist_pinky[1] - wrist_index[1] * wrist_pinky[0] # cross product (changes signs depending if one is on the left/right of the other)
  return cross / hand_size(points)**2 # normalizes the cross product to avoid changing with scale of hand (closer or farther from camera)

def hysteresis(prev, value, low, high):
  # value < low  → prev = False
  # value > high → prev = True
  # otherwise    → keep what was prev
  # return prev
  if value < low: prev = False
  elif value > high: prev = True
  return prev