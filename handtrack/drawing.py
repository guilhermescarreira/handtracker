import cv2
from handtrack.config import (
  HAND_LINES, WHITE, DARK_GREY, BLUE, GREEN, RED, CYAN, PURPLE, YELLOW,
  FONT, SCALE, THICKNESS, PAD, OFFSET, LINE_HEIGHT
)
from handtrack.geometry import to_int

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

def draw_fingerup_dists(frame, pt1, pt2, pt3, up):
  color1, color2 = (RED, GREEN) if up else (GREEN, RED)
  cv2.line(frame, to_int(pt1), to_int(pt2), color1, 2)
  cv2.line(frame, to_int(pt1), to_int(pt3), color2, 2)