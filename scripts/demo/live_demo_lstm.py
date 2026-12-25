import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import torch

# Directory paths
ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DEFAULT_MODEL_NAME = "lstm_final.pt"

sys.path.append(str(SCRIPTS_DIR))
sys.path.append(str(SCRIPTS_DIR / "extraction"))
sys.path.append(str(SCRIPTS_DIR / "training"))
from features import frame_features
from extraction.landmarks_extraction import create_detectors, hands_to_arrays, pose_to_arrays

# Drawing and names of the signs are the same as in the MLP demo
from live_demo_mlp import draw_hands, DISPLAY_NAMES
# The network and its settings are the same as during training
from training.train_lstm import SignLSTM, MIN_SEQUENCE_FRAMES

# Constants to make code more readable
CAMERA_INDEX = 0
FPS = 30                    # frame rate of the training videos
SEGMENT_FRAMES = 45         # length of one sign window in segments.csv (1.5 s)
COUNTDOWN_S = 2.0           # time to move your hand from the keyboard
WINDOW_NAME = "CZJ LSTM demo (SPACE = sign, q = quit)"


# Loads the file saved by train_lstm.py
# Returns the neural-network and the dictionary with everything else (mean, std, class names...)
def load_model(model_path):
    saved = torch.load(model_path, map_location="cpu")
    model = SignLSTM(len(saved["class_names"]), saved["pooling"])

    model.load_state_dict(saved["weights"])
    model.eval() # turns dropout off

    return model, saved


# Detects hands and shoulders in one frame
# detectors: (hand detector, pose detector), timestamp_ms: must be higher than in the previous call
# Returns hands (2, 21, 3) and pose
def detect(frame, detectors, timestamp_ms):
    hand_detector, pose_detector = detectors
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    hand_result = hand_detector.detect_for_video(mp_image, timestamp_ms)
    pose_result = pose_detector.detect_for_video(mp_image, timestamp_ms)

    pose, pose_vis = pose_to_arrays(pose_result)
    hands, _, _ = hands_to_arrays(hand_result, pose, pose_vis)

    return hands, pose


# The webcam does not have to run at exactly 30 fps. This picks frame_count frames
# spaced 1/30 s apart (a frame is repeated when the camera is slower)
def resample_frames(frames, times, frame_count):
    chosen = []
    for i in range(frame_count):
        wanted_time = i / FPS
        best = 0

        # Find frame that was captured closest to the wanted_time
        for k in range(len(times)):
            if abs(times[k] - wanted_time) < abs(times[best] - wanted_time):
                best = k

        chosen.append(frames[best])

    return chosen


# Lets the LSTM guess one sign
# sequence: list of frames, a frame is 86 numbers
# Returns a list of (probability, sign), the most probable one first
def predict_sign(model, saved, sequence):
    frame_total = len(sequence)
    data = torch.zeros((1, frame_total, len(sequence[0])))
    for t in range(frame_total):
        # The same scaling that was used during training as well
        data[0][t] = (torch.from_numpy(sequence[t]) - saved["mean"]) / saved["std"]

    with torch.no_grad(): # When detection is performed gradient descent is not necessary
        scores = model(data, torch.tensor([frame_total])) # Performs classification upon captured frames
        # Turns 17 scores into 17 probabilities that add up to 100% ([2, 1, 0] to [67 %, 24 %, 9 %])
        probabilities = torch.softmax(scores[0], dim=0).tolist()

    # Create pairs (probability, sign)
    results = []
    for i in range(len(probabilities)):
        results.append((probabilities[i], saved["class_names"][i]))
    results.sort(reverse=True)

    return results


def main():
    # Choose which LSTM model should be used
    model_name = DEFAULT_MODEL_NAME
    if len(sys.argv) > 1:
        model_name = sys.argv[1]

    model_path = MODELS_DIR / model_name
    if not model_path.exists():
        print(f"ERR: model {model_path} doesn't exist")
        return

    model, saved = load_model(model_path)

    # The same number of frames the model was trained on
    window_frames = SEGMENT_FRAMES - saved["end_trim"]
    record_seconds = window_frames / FPS
    reaction_seconds = saved["shift_frames"] / FPS
    print(f"model: {model_name}   frames per sign: {window_frames}")

    # Face landmarks are not used
    hand_detector, face_detector, pose_detector = create_detectors()
    face_detector.close()
    detectors = (hand_detector, pose_detector)

    web_cam = cv2.VideoCapture(CAMERA_INDEX)
    if not web_cam.isOpened():
        print("Camera connection wasn't established")
        return

    # Program remembers it's state: idle -> countdown -> show -> idle
    state = "idle"
    state_start = 0.0
    timestamp_ms = 0 # VIDEO mode only needs increasing numbers,
    result_text = ""
    recorded_frames = []
    recorded_times = []

    # One iteration processed one frame from camera input
    while True:
        success, frame = web_cam.read()
        if not success:
            print("Couldn't read a frame from the camera")
            break

        # Make timestamp
        now = time.monotonic()
        # mirrored image only for the window, detection uses the original
        view = cv2.flip(frame, 1)

        if state == "show":
            # Store the pictures
            elapsed = now - state_start - reaction_seconds
            if elapsed >= 0:
                recorded_frames.append(frame)
                recorded_times.append(elapsed)
            cv2.putText(view, "SHOW!", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        else:
            timestamp_ms += 33
            hands, _ = detect(frame, detectors, timestamp_ms)
            draw_hands(view, hands)
            if state == "countdown":
                remaining = COUNTDOWN_S - (now - state_start)
                cv2.putText(view, f"GET READY {remaining:.1f}", (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
                if remaining <= 0:
                    state = "show"
                    state_start = now
                    recorded_frames = []
                    recorded_times = []
            else:
                cv2.putText(view, "SPACE = show a sign", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(view, result_text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

        cv2.imshow(WINDOW_NAME, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and state == "idle":
            state = "countdown"
            state_start = time.monotonic()

        # When recording is over, detect the landmarks and let the LSTM make a prediction
        if (state == "show") and (now - state_start >= reaction_seconds + record_seconds) and recorded_frames:
            cv2.putText(view, "processing...", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.imshow(WINDOW_NAME, view)
            cv2.waitKey(1) # It takes a while for LSTM to make a prediction

            height, width, _ = frame.shape
            sequence = []
            for picture in resample_frames(recorded_frames, recorded_times, window_frames):
                timestamp_ms += 33
                hands, pose = detect(picture, detectors, timestamp_ms)
                features = frame_features(hands, pose, width, height)
                # frames without hands are skipped just like during the training
                if features is not None:
                    sequence.append(features)

            if len(sequence) < MIN_SEQUENCE_FRAMES:
                result_text = "no hands seen"
                print("No hands (or shoulders) were visible")
            else:
                results = predict_sign(model, saved, sequence)
                best_probability, best_sign = results[0]
                result_text = f"{DISPLAY_NAMES.get(best_sign, best_sign)} {best_probability:.0%}"

                # The terminal shows the three best guesses
                line = f"frames used: {len(sequence)}/{window_frames}   "
                for probability, sign in results[:3]:
                    line += f"{sign} {probability:.0%}   "
                print(line)

            state = "idle"

    web_cam.release()
    hand_detector.close()
    pose_detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
