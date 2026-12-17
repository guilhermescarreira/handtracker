import math
from handtrack.config import SPEED_ALPHA, ALPHA_MIN, ALPHA_MAX, SPEED_SLOW, SPEED_FAST
from handtrack.geometry import hand_size

class HandState:
  def __init__(self):
    self.points = None          # was previous_landmarks[side]
    self.raw = None             # was prev_raw[side]
    self.smooth_speeds = None   # was prev_speed[side]
    self.last_time = None       # was last_seentime[side]
    self.pinch_open = None      # was pinch_open[side]
    self.cross_positive = None  # was cross_positive[side]
    self.pen = None             # was prev_pinch[side]
    
  def smooth(self, raw, current):
    reference = hand_size(raw)
    last_t = self.last_time
    elapsed = current - last_t if last_t is not None else None

    speeds = point_speeds(raw, self.raw, elapsed, reference)
    smooth_speeds, alphas = speeds_to_alphas(speeds, self.smooth_speeds)
    points = ema_points(raw, self.points, alphas)
    
    self.smooth_speeds = smooth_speeds
    self.raw = raw
    self.last_time = current
    self.points = points
    return points

def point_speeds(raw, prev_raw, elapsed, reference):
  speeds = []
  for j in range(len(raw)):
    if prev_raw and elapsed > 0 and reference > 0:
      distance = math.dist(raw[j], prev_raw[j])
      speed = (distance / reference) / elapsed
    else:
      speed = 0
    speeds.append(speed)
  return speeds

def speeds_to_alphas(speeds, prev_smooth):
  smooth_speeds = []
  alphas = []
  for j in range(len(speeds)):
    smooth_speed = speeds[j]
    if prev_smooth:
      smooth_speed = SPEED_ALPHA * smooth_speed + (1 - SPEED_ALPHA) * prev_smooth[j]
    smooth_speeds.append(smooth_speed)
    
    t = (smooth_speed - SPEED_SLOW) / (SPEED_FAST - SPEED_SLOW)
    t = max(0, min(1, t))
    
    alpha = ALPHA_MIN + t * (ALPHA_MAX - ALPHA_MIN) # alpha is calculated per landmark
    alphas.append(alpha)
  return smooth_speeds, alphas

def ema_points(raw, prev, alphas):
  points = []
  for j in range(len(raw)): # smoothing loop
    coord = raw[j]
    if prev: 
      oldcoord = prev[j]
      
      smoothcoordx = alphas[j] * coord[0] + (1 - alphas[j]) * oldcoord[0]
      smoothcoordy = alphas[j] * coord[1] + (1 - alphas[j]) * oldcoord[1]
      coord = (smoothcoordx, smoothcoordy)
      
    points.append(coord) # smoothed points (used rather than 'hand')
  return points