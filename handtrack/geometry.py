import math

def to_pixel(landmark, width, height):
  return (1 - landmark.x) * width, landmark.y * height # 1 - x because the mediapipe image is flipped from the one displayed

def to_int(landmark):
  return int(landmark[0]), int(landmark[1])

def hand_size(points):
  ind_knuck, pink_knuck = points[5], points[17]
  wrist, mid_knuck = points[0], points[9]
  reference_w = math.dist(ind_knuck, pink_knuck) # distance between index knuckle and pinky knuckle (stable when pinching)
  reference_h = math.dist(wrist, mid_knuck) # distance between wrist and middle knuckle (stable if hand sideways)
  return max(reference_w, reference_h, 1e-6) # compute reference from landmarks to adjust scale (avoids returning 0)

def pinch_point(points):
  return ((points[4][0] + points[8][0])/2, (points[4][1] + points[8][1])/2)