import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time
import json
import os
from kalman_filter import KalmanFilter3D  # Add this import
import argparse

# Load settings from gesture_settings.json
settings_path = 'gesture_settings.json'
default_settings = {
    'sensitivity': 2.5,
    'show_help': True,
    'max_hands': 2,
    'detection_confidence': 0.75
}
if os.path.exists(settings_path):
    try:
        with open(settings_path, 'r') as f:
            loaded_settings = json.load(f)
            default_settings.update(loaded_settings)
    except Exception as e:
        print(f"Warning: Failed to load settings from {settings_path}: {e}")

# Config
SHOW_HELP = default_settings.get('show_help', True)
active = True
sensitivity = default_settings.get('sensitivity', 2.5)
screen_w, screen_h = pyautogui.size()
cursor_pos = np.array([screen_w / 2, screen_h / 2])

# Hand tracking for relative movement
last_hand_pos = None
hand_tracking_active = False

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=default_settings.get('max_hands', 2),
    min_detection_confidence=default_settings.get('detection_confidence', 0.75)
)
mp_draw = mp.solutions.drawing_utils

# Initialize Kalman Filter for smoothing hand position
kalman_filter = KalmanFilter3D()

# Cooldown timers to prevent spam
last_click_time = 0
last_right_click_time = 0
last_double_click_time = 0
last_scroll_up_time = 0
last_scroll_down_time = 0

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['rule', 'model'], default='rule', help='Gesture recognition mode')
args = parser.parse_args()

MODE = args.mode
print(f"Gesture recognition mode: {MODE}")

# If model mode, load gesture_model.h5
if MODE == 'model':
    try:
        from tensorflow.keras.models import load_model
        import cv2
        MODEL_PATH = 'gesture_model.h5'
        if not os.path.exists(MODEL_PATH):
            print('Custom model not found. Falling back to rule-based mode.')
            MODE = 'rule'
            model = None
        else:
            model = load_model(MODEL_PATH)
            print('Custom gesture model loaded.')
    except Exception as e:
        print(f'Failed to load custom model: {e}. Falling back to rule-based mode.')
        MODE = 'rule'
        model = None
else:
    model = None

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def get_finger_status(lm):
    fingers = []
    # Thumb - check if pointing down (y coordinate of tip is below base)
    # For both hands, we check if thumb tip is below thumb base
    thumb_down = lm[4][1] > lm[3][1]  # True if thumb tip is below thumb base
    fingers.append(thumb_down)
    # Index to pinky
    for i in [8, 12, 16, 20]:
        fingers.append(lm[i][1] < lm[i - 2][1])  # True if extended
    return fingers

def gesture_detect(lm, frame=None):
    if MODE == 'model' and model is not None and frame is not None:
        h, w = frame.shape[:2]
        x_min = max(0, min([pt[0] for pt in lm]) - 40)
        x_max = min(w, max([pt[0] for pt in lm]) + 40)
        y_min = max(0, min([pt[1] for pt in lm]) - 40)
        y_max = min(h, max([pt[1] for pt in lm]) + 40)
        hand_crop = frame[y_min:y_max, x_min:x_max]
        hand_crop = cv2.resize(hand_crop, (96, 96))
        # Do not convert to grayscale; keep as RGB
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        img = hand_crop.astype('float32')
        img = preprocess_input(img)
        img = np.expand_dims(img, axis=0)
        pred = model.predict(img)
        class_idx = np.argmax(pred)
        confidence = float(np.max(pred))
        class_names = get_class_names()
        if class_idx < len(class_names):
            gesture_label = class_names[class_idx]
            gesture_mapping = {
                'cursor_move': 'move',
                'left_click': 'left_click',
                'right_click': 'right_click',
                'scroll_up': 'scroll_up',
                'scroll_down': 'scroll_down'
            }
            mapped_gesture = gesture_mapping.get(gesture_label, None)
            print(f"Predicted: {gesture_label} (mapped: {mapped_gesture}), Confidence: {confidence:.2f}")
            return mapped_gesture
        else:
            print(f"Unknown gesture index {class_idx}, Confidence: {confidence:.2f}")
            return None
    # --- Rule-based fallback ---
    fingers = get_finger_status(lm)
    current_time = time.time()
    # Palm open (move) - all fingers extended except thumb
    if fingers == [False, True, True, True, True]:
        return "move"
    # Pinch (thumb + index close)
    elif distance(lm[4], lm[8]) < 40:
        return "left_click"
    # OK sign (thumb + index close, middle up, others down)
    elif (distance(lm[4], lm[8]) < 40 and 
          fingers[2] and  # middle up
          not fingers[3] and  # ring down
          not fingers[4]):  # pinky down
        return "double_click"
    # Peace sign (index + middle up, others down)
    elif (fingers[1] and  # index up
          fingers[2] and  # middle up
          not fingers[0] and  # thumb down
          not fingers[3] and  # ring down
          not fingers[4]):  # pinky down
        return "right_click"
    # Point up (index only)
    elif fingers == [False, True, False, False, False]:
        return "scroll_up"
    # Thumbs down (thumb down, others up)
    elif (fingers[0] and  # thumb down
          all(fingers[1:])):  # all other fingers up
        return "scroll_down"
    return None

def get_class_names():
    data_dir = 'gesture_data'
    if os.path.exists(data_dir):
        return sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    return []

def process_gesture(gesture, hand_side):
    """Process gestures with cooldown to prevent spam"""
    global last_click_time, last_right_click_time, last_double_click_time, last_scroll_up_time, last_scroll_down_time
    current_time = time.time()
    
    if gesture == "left_click":
        if current_time - last_click_time > 0.3:
            pyautogui.click()
            last_click_time = current_time
            print(f"🤏 {hand_side.capitalize()} hand: Left click")
    elif gesture == "double_click":
        if current_time - last_double_click_time > 0.5:
            pyautogui.doubleClick()
            last_double_click_time = current_time
            print(f"👌 {hand_side.capitalize()} hand: Double click")
    elif gesture == "right_click":
        if current_time - last_right_click_time > 0.3:
            pyautogui.rightClick()
            last_right_click_time = current_time
            print(f"✌️ {hand_side.capitalize()} hand: Right click")
    elif gesture == "scroll_up":
        if current_time - last_scroll_up_time > 0.2:
            pyautogui.scroll(30)
            last_scroll_up_time = current_time
            print(f"☝️ {hand_side.capitalize()} hand: Scroll up")
    elif gesture == "scroll_down":
        if current_time - last_scroll_down_time > 0.2:
            pyautogui.scroll(-30)
            last_scroll_down_time = current_time
            print(f"👎 {hand_side.capitalize()} hand: Scroll down")

def show_help():
    print("📋 Gesture Mappings (Works with both hands):")
    print("  🖐️  Palm open → Move cursor")
    print("  🤏 Pinch (thumb + index close) → Left click")
    print("  👌 OK sign → Double click")
    print("  ✌️  Peace sign → Right click")
    print("  ☝️  Point up → Scroll up")
    print("  👎 Thumbs down → Scroll down")
    print("\n🎨 Hand Identification:")
    print("  🟢 Green landmarks → Left hand")
    print("  🔴 Red landmarks → Right hand")
    print("  (Hands are identified by position - leftmost = left hand)\n")
    print("⌨️  Keyboard shortcuts:")
    print("  'a' → Toggle activation")
    print("  '+' → Increase sensitivity")
    print("  '-' → Decrease sensitivity")
    print("  'r' → Reset cursor position")
    print("  'h' → Show/hide help")
    print("  'q' → Quit")

def handle_relative_movement(lm, hand_side):
    """Handle relative cursor movement based on hand position changes"""
    global last_hand_pos, hand_tracking_active, cursor_pos
    # Get current hand position (palm center)
    current_hand_pos_3d = np.array([lm[9][0], lm[9][1], 0])  # Use 0 for z if not available
    # Smooth the hand position using Kalman Filter
    smoothed_hand_pos_3d = kalman_filter.process(current_hand_pos_3d)
    current_hand_pos = smoothed_hand_pos_3d[:2]  # Use only x, y for cursor
    if last_hand_pos is None:
        # First time seeing hand - initialize tracking
        last_hand_pos = current_hand_pos
        hand_tracking_active = True
        return
    if not hand_tracking_active:
        # Resume tracking when hand re-enters view
        last_hand_pos = current_hand_pos
        hand_tracking_active = True
        return
    # Calculate relative movement
    hand_movement = current_hand_pos - last_hand_pos
    # Apply sensitivity and convert to screen coordinates
    screen_movement_x = hand_movement[0] * (screen_w / 640) * sensitivity * 2.0
    screen_movement_y = hand_movement[1] * (screen_h / 480) * sensitivity * 2.0
    # Update cursor position
    new_cursor_x = cursor_pos[0] + screen_movement_x
    new_cursor_y = cursor_pos[1] + screen_movement_y
    # Keep cursor within screen bounds
    new_cursor_x = max(0, min(screen_w, new_cursor_x))
    new_cursor_y = max(0, min(screen_h, new_cursor_y))
    # Update cursor position
    cursor_pos = np.array([new_cursor_x, new_cursor_y])
    # Move cursor
    pyautogui.moveTo(cursor_pos[0], cursor_pos[1])
    # Update last hand position
    last_hand_pos = current_hand_pos

if SHOW_HELP:
    show_help()

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks and active:
        # Sort hands by x position (left hand on left side, right hand on right side)
        hand_data = []
        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            lm = [(int(pt.x * w), int(pt.y * h)) for pt in hand_landmarks.landmark]
            # Use wrist position (landmark 0) to determine hand side
            wrist_x = lm[0][0]
            hand_data.append((wrist_x, hand_landmarks, lm))
        
        # Sort by x position: leftmost is left hand, rightmost is right hand
        hand_data.sort(key=lambda x: x[0])
        
        for i, (wrist_x, hand_landmarks, lm) in enumerate(hand_data):
            hand_side = "left" if i == 0 else "right"
            gesture = gesture_detect(lm, frame if MODE == 'model' else None)

            # Display gesture text on screen
            if gesture:
                # Position text above the hand
                text_x = int(hand_landmarks.landmark[9].x * w)  # Palm center
                text_y = int(hand_landmarks.landmark[9].y * h) - 50  # Above palm
                
                # Choose color based on hand side
                color = (0, 255, 0) if hand_side == "left" else (255, 0, 0)  # Green for left, Red for right
                
                # Create gesture display text
                gesture_text = f"{hand_side.upper()}: {gesture}"
                
                # Add background rectangle for better text visibility
                (text_width, text_height), _ = cv2.getTextSize(gesture_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (text_x - 10, text_y - text_height - 10), 
                             (text_x + text_width + 10, text_y + 10), (0, 0, 0), -1)
                
                # Draw the gesture text
                cv2.putText(frame, gesture_text, (text_x, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Debug: Show finger status for both hands
            fingers = get_finger_status(lm)
            debug_text = f"Fingers: {fingers}"
            debug_y = int(hand_landmarks.landmark[9].y * h) + 30  # Below palm
            cv2.putText(frame, debug_text, (text_x, debug_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Process gestures
            if gesture == "move":
                handle_relative_movement(lm, hand_side)
            else:
                process_gesture(gesture, hand_side)

            # Draw landmarks with different colors for each hand
            color = (0, 255, 0) if hand_side == "left" else (255, 0, 0)  # Green for left, Red for right
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, 
                                 mp_draw.DrawingSpec(color=color, thickness=2, circle_radius=2),
                                 mp_draw.DrawingSpec(color=color, thickness=2))
    else:
        # No hands detected - reset tracking
        if hand_tracking_active:
            hand_tracking_active = False
            last_hand_pos = None

    cv2.imshow("🖱️ Gesture Mouse Control", frame)

    # Add status display at the top
    status_text = f"Status: {'🟢 ACTIVE' if active else '🔴 INACTIVE'} | Sensitivity: {sensitivity:.1f}"
    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Add instruction text
    instruction_text = "Press 'h' for help, 'q' to quit"
    cv2.putText(frame, instruction_text, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('a'):
        active = not active
        print("🟢 Activated" if active else "🔴 Deactivated")
    elif key == ord('+'):
        sensitivity += 0.1
        print(f"⚙️ Sensitivity: {sensitivity:.1f}")
    elif key == ord('-'):
        sensitivity = max(0.1, sensitivity - 0.1)
        print(f"⚙️ Sensitivity: {sensitivity:.1f}")
    elif key == ord('r'):
        cursor_pos = np.array([screen_w / 2, screen_h / 2])
        pyautogui.moveTo(*cursor_pos)
        # Reset hand tracking
        last_hand_pos = None
        hand_tracking_active = False
        print("🔄 Cursor reset")
    elif key == ord('h'):
        SHOW_HELP = not SHOW_HELP
        if SHOW_HELP:
            show_help()

cap.release()
cv2.destroyAllWindows()
