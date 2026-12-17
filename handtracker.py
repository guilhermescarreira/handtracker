import cv2, sys, time, math, winsound
import mediapipe as mp
from pathlib import Path
import numpy as np

### HAND LANDMARKS
# 0           -> wrist
# 1-2-3-4     -> thumb (cmc, mcp, ip, tip)
# 5-6-7-8     -> index (mcp, pip, dip, tip)
# 9-10-11-12  -> middle (mcp, pip, dip, tip)
# 13-14-15-16 -> ring (mcp, pip, dip, tip)
# 17-18-19-20 -> pinky (mcp, pip, dip, tip)
### GLOSSARY
# CMC = carpometacarpal (connects wrist bones [carpals] to long hand bones [metacarpals])
# MCP = metacarpophalangeal (where palm meets first finger bone [proximal phalanx])
# PIP = proximal interphalangeal (middle joint between proximal and middle finger bones)
# DIP = distal interphalangeal (joint closest to fingertips between middle and end finger bones)
# IP  = interphalangeal (single joint in thumb)
# TIP = finger tips
###

# aliases simpler names to the API's actual names
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
HandLandmarkerConnections = mp.tasks.vision.HandLandmarksConnections

# mediapipe options: where to load the model from, what mode should it run on (IMAGE, VIDEO, LIVESTREAM) and number of hands
options = HandLandmarkerOptions(
  base_options=BaseOptions(model_asset_path=str(Path(__file__).parent / "hand_landmarker.task")),
  running_mode=RunningMode.VIDEO,
  num_hands = 2
)

# colors:
WHITE = (255, 255, 255)
DARK_GREY = (30, 30, 30)

BLUE = (255, 0, 0)
GREEN = (0, 255, 0)
RED = (0, 0, 255)

CYAN = (255, 255, 0)
PURPLE = (255, 0, 255)
YELLOW = (0, 255, 255)

# variables for the text overlay
FONT = cv2.FONT_HERSHEY_COMPLEX
SCALE = 0.8
THICKNESS = 1
PAD = 6
OFFSET = 20
LINE_HEIGHT = 26

# hand lines (first ones has palm lines; second one has straight lines from wrist to mcp)
HAND_LINES = HandLandmarkerConnections.HAND_CONNECTIONS
NEW_HAND_LINES = HandLandmarkerConnections.HAND_INDEX_FINGER_CONNECTIONS \
                  + HandLandmarkerConnections.HAND_MIDDLE_FINGER_CONNECTIONS \
                  + HandLandmarkerConnections.HAND_RING_FINGER_CONNECTIONS \
                  + HandLandmarkerConnections.HAND_PINKY_FINGER_CONNECTIONS \
                  + HandLandmarkerConnections.HAND_THUMB_CONNECTIONS
                  
NEW_HAND_LINES.append(HandLandmarkerConnections.Connection(start=0, end=1))
NEW_HAND_LINES.append(HandLandmarkerConnections.Connection(start=0, end=5))
NEW_HAND_LINES.append(HandLandmarkerConnections.Connection(start=0, end=9))
NEW_HAND_LINES.append(HandLandmarkerConnections.Connection(start=0, end=13))
NEW_HAND_LINES.append(HandLandmarkerConnections.Connection(start=0, end=17))

# finger comparisons to know if they are up or not
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]
D12_SALUTE = [True, True, True, False, False] # index, middle and ring fingers up (pinky and thumb down)

SONG = str(Path(__file__).parent / "hg_whistle.wav")

SPEED_ALPHA = 0.5 # used for speed smoothing (with exponential moving average)
ALPHA_MIN = 0.4
ALPHA_MAX = 0.9
SPEED_SLOW = 0.4
SPEED_FAST = 1.5

PINCH_THRESHOLD_MIN = 0.17  # threshold minimum
PINCH_THRESHOLD_MAX = 0.25  # threshold maximum
PALM_THRESHOLD_MIN = -0.15
PALM_THRESHOLD_MAX = 0.15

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

def to_pixel(landmark, width, height):
  return (1 - landmark.x) * width, landmark.y * height # 1 - x because the mediapipe image is flipped from the one displayed

def to_int(landmark):
  return int(landmark[0]), int(landmark[1])

def fingers_up(points):
  # order will be: index, middle, ring, pinky and thumb
  wrist = points[0]
  
  fingers = []
  for tip, pip in FINGERS:
    tip_p = points[tip]
    pip_p = points[pip]
    fingers.append(math.dist(wrist, tip_p) > math.dist(wrist, pip_p))
  
  pinky_mcp = points[17] # the thumb bends towards the pinky base (not the wrist)
  #mid_wrist_pinky = ((wrist[0] + pinky_mcp[0])/2, (wrist[1] + pinky_mcp[1])/2)
  thumb_tip = points[4]
  thumb_ip = points[3]
  fingers.append(math.dist(pinky_mcp, thumb_tip) > math.dist(pinky_mcp, thumb_ip))
  
  return fingers

# drawing functions
def draw_skeleton(frame, points):
  ## BONE LINES
  for connection in HAND_LINES: # line loop
    coord_srt, coord_end = points[connection.start], points[connection.end]
    cv2.line(frame, to_int(coord_srt), to_int(coord_end), BLUE, 2)
  
  ## JOINT DOTS
  for point in points: # dot loop
    cv2.circle(frame, to_int(point) , 5, CYAN, 2) # draws a circle with frame, coords, radius, color, thickness
    # thickness is 2 but if thickness = -1 means it's filled
    
def draw_label(frame, anchor, text):
  (text_w, text_h), baseline = cv2.getTextSize(text, FONT, SCALE, THICKNESS) # text proportions to know background box size

  wx, wy = to_int(anchor)
  top_left = (wx, wy + OFFSET)
  bottom_right = (top_left[0] + text_w + 2 * PAD, top_left[1] + text_h + baseline + 2 * PAD)
  cv2.rectangle(frame, top_left, bottom_right, BLUE, -1) # blue rectangle
  text_pos = (top_left[0] + PAD, top_left[1] + PAD + text_h)
  cv2.putText(frame, text, text_pos, FONT, SCALE, WHITE, THICKNESS) # white text (which hand + # fingers)
  
def overlay_image(frame, canvas):
  drawn = canvas > 0 # True/False for each color channel
  mask = drawn.any(axis=2) # collapses all color channels into a single channel
  output = frame.copy()
  output[mask] = canvas[mask] # if there is a canvas pixel, the pixel shown is fully from canvas
  return output
  
def draw_legend(legend, frame):  
  lines = []
  for key, name, value in legend:
    text = f"[{key}] {name:<9}"
    (w, h), _ = cv2.getTextSize(text, FONT, SCALE, THICKNESS)
    lines.append((text, value, w, h))
  
  boxed = frame.copy()
  x0 = y0 = 10
  boxw = max(w for (_, _, w, _) in lines) + 2 * PAD
  boxh = len(lines) * LINE_HEIGHT + 2 * PAD
  cv2.rectangle(boxed, (x0, y0), (x0 + boxw, y0 + boxh), DARK_GREY, -1)
  frame = cv2.addWeighted(boxed, 0.6, frame, 0.4, 0) # adds opacity to the legend
  
  for n, (text, value, w, h) in enumerate(lines):
    y = y0 + PAD + h + n * LINE_HEIGHT               # bottom of line n: start at y0, add PAD, add h, then move down n lines
    if value is None: colour = WHITE
    elif value: colour = GREEN
    else: colour = RED
    cv2.putText(frame, text, (x0 + PAD, y), FONT, SCALE, colour, THICKNESS)
    
  return frame

# useful functions for detection
def hand_size(points):
  ind_knuck, pink_knuck = points[5], points[17]
  wrist, mid_knuck = points[0], points[9]
  reference_w = math.dist(ind_knuck, pink_knuck) # distance between index knuckle and pinky knuckle (stable when pinching)
  reference_h = math.dist(wrist, mid_knuck) # distance between wrist and middle knuckle (stable if hand sideways)
  return max(reference_w, reference_h, 1e-6) # compute reference from landmarks to adjust scale (avoids returning 0)

def pinch_ratio(points):
  thumb_tip, index_tip = points[4], points[8]
  pinch = math.dist(thumb_tip, index_tip) # distance between thumb tip and index tip
  return pinch / hand_size(points)

def palm_cross(points):
  wrist_index = (points[5][0] - points[0][0], points[5][1] - points[0][1]) # vector between wrist and index knuckle
  wrist_pinky = (points[17][0] - points[0][0], points[17][1] - points[0][1]) # vector between wrist and pinky knuckle
  cross = wrist_index[0] * wrist_pinky[1] - wrist_index[1] * wrist_pinky[0] # cross product (changes signs depending if one is on the left/right of the other)
  return cross / hand_size(points)**2 # normalizes the cross product to avoid changing with scale of hand (closer or farther from camera)

def pinch_point(points):
  return ((points[4][0] + points[8][0])/2, (points[4][1] + points[8][1])/2)

def hysteresis(prev, value, low, high):
  # value < low  → prev = False
  # value > high → prev = True
  # otherwise    → keep what was prev
  # return prev
  if value < low: prev = False
  elif value > high: prev = True
  return prev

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