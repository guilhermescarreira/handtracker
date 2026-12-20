import cv2
import mediapipe as mp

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

HandLandmarkerConnections = mp.tasks.vision.HandLandmarksConnections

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
FINGERS = [(0, 6, 8), (0, 10, 12), (0, 14, 16), (0, 18, 20), (17, 3, 4)]
FINGER_NAMES = ['index', 'middle', 'ring', 'pinky', 'thumb']
D12_SALUTE = [True, True, True, False, False] # index, middle and ring fingers up (pinky and thumb down)
FIST = [False, False, False, False, False]

SPEED_ALPHA = 0.5 # used for speed smoothing (with exponential moving average)
ALPHA_MIN = 0.4
ALPHA_MAX = 0.9
SPEED_SLOW = 0.4
SPEED_FAST = 1.5

PINCH_THRESHOLD_MIN = 0.17  # threshold minimum
PINCH_THRESHOLD_MAX = 0.25  # threshold maximum
PALM_THRESHOLD_MIN = -0.15
PALM_THRESHOLD_MAX = 0.15