import argparse
import csv
import ctypes
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import time
import numpy as np

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"

# Directory paths
RAW_VIDEOS_DIR = DATA_DIR / "raw_videos"
LANDMARKS_DIR = DATA_DIR / "landmarks"
# CSV file paths
RECORDINGS_CSV = DATA_DIR / "recordings.csv"
SEGMENTS_CSV = DATA_DIR / "segments.csv"
# External videos
EXTERNAL_DIR = DATA_DIR / "external"
EXTERNAL_VIDEOS_DIR = EXTERNAL_DIR / "videos"
EXTERNAL_LANDMARKS_DIR = EXTERNAL_DIR / "landmarks"
EXTERNAL_CSV = EXTERNAL_DIR / "external_segments.csv"
# Dictio videos
DICTIO_DIR = Path(r"E:\bakalarka\dictio")
DICTIO_CSV = EXTERNAL_DIR / "dictio_vyber.csv"
# Log of finished and failed videos, kept on C: so it survives a disconnected external disk
LOG_PATH = DATA_DIR / "extraction_log.txt"
# Hands, Face and Pose model paths
MODELS_DIR = ROOT / "models"

# MediaPipe models
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
FACE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_full.task"
# Of all the models, only pose model has versions, I'm using "full"
POSE_MODEL_NAME = "full"

# Names of the three input cameras
CAMERA_NAMES = ["stred", "lava", "prava"]

# Threshold is set to low so uncertain detections are kept as well
MIN_CONFIDENCE = 0.3

# Constants to make code more readable
LEFT_SLOT = 0
RIGHT_SLOT = 1
HAND_WRIST = 0

# Within pose landmarks, I'm only interested in 11-22 where left_wrist=15 and right_wrist=16
POSE_IDX = list(range(11, 23))
POSE_LEFT_WRIST = POSE_IDX.index(15)
POSE_RIGHT_WRIST = POSE_IDX.index(16)
MIN_WRIST_VISIBILITY = 0.5

# Print progress every 300 processed frames to know if extraction is going well
PROGRESS_EVERY_FRAMES = 300

# Only frames around the shown signs are processed (the long pauses are skipped)
# 15 frames = 0.5 s before the prompt, 30 frames = 1 s after the sign (training window ends at +15)
FRAMES_BEFORE_SIGN = 15
FRAMES_AFTER_SIGN = 30
# If the video ends this many frames (or more) too early, the result is not saved
MAX_MISSING_FRAMES = 30
# After a failure the remaining videos are tried again, e.g. when the disk was disconnected
MAX_ATTEMPTS = 3
WAIT_BEFORE_RETRY_S = 60
# Used only for the time estimate printed by --dry-run (processed / skipped frames per second)
ESTIMATED_EXTRACT_FPS = 10.5
ESTIMATED_SKIP_FPS = 100.0

# Within face landmarks, I'm only interested in lips and refference points
lip_points = set()
for connection in vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS:
    lip_points.add(connection.start)
    lip_points.add(connection.end)

LIP_IDX = sorted(lip_points)
FACE_REF_IDX = [33, 133, 362, 263, 1, 152] # eye corners, nose tip and chin
FACE_IDX = LIP_IDX + FACE_REF_IDX

# Output CSV files column names
RECORDINGS_HEADER = ["recording", "participant", "input", "type", "camera", "width", "height",
                     "fps", "mirrored", "pose_model", "mediapipe", "note"]
SEGMENTS_HEADER = ["recording", "start", "end", "label", "mode"]

#Creates hand, pose and face detectors
def create_detectors():
    # Options for hands detector
    hand_options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=MIN_CONFIDENCE,
        min_hand_presence_confidence=MIN_CONFIDENCE,
        min_tracking_confidence=MIN_CONFIDENCE
        # result_callback
    )
    # Options for face detector
    face_options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=MIN_CONFIDENCE,
        min_face_presence_confidence=MIN_CONFIDENCE,
        min_tracking_confidence=MIN_CONFIDENCE
        # output_face_blendshapes
        # output_facial_transformation_matrixes
        # result_callback
    )
    # Options for pose detector
    pose_options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=MIN_CONFIDENCE,
        min_pose_presence_confidence=MIN_CONFIDENCE,
        min_tracking_confidence=MIN_CONFIDENCE
        # output_segmentation_masks
    )

    # Create detectors
    hand_detector = vision.HandLandmarker.create_from_options(hand_options)
    face_detector = vision.FaceLandmarker.create_from_options(face_options)
    pose_detector = vision.PoseLandmarker.create_from_options(pose_options)

    return hand_detector, face_detector, pose_detector

# Reads <prefix>_frames.csv
# Returns {camera_name: np.array of frame times in ms}
def load_frame_times(csv_path):
    times_for_each_camera = {}
    for name in CAMERA_NAMES:
        times_for_each_camera[name] = []

    with open(csv_path, "r", newline="", encoding="utf-8") as csv_file:
        csv_reader = csv.DictReader(csv_file)
        for row in csv_reader:
            camera = row["camera"]
            # Row i of a camera must belong to frame i of its video
            if int(row["frame"]) != len(times_for_each_camera[camera]):
                raise ValueError(f"{csv_path.name}: unexpected frame number in row {row}")
            times_for_each_camera[camera].append(float(row["t_ms"]))

    for name in CAMERA_NAMES:
        times_for_each_camera[name] = np.array(times_for_each_camera[name], dtype=np.float64)

    return times_for_each_camera

# Reads <prefix>_events.csv
# Returns [{"label": "A", "start_ms": 9280.3, "end_ms": 10791.1}, ...]
def load_events(csv_path):
    # Array of dictionaries for each captured sign
    events = []

    # utf-8-sig: the file starts with an invisible BOM mark craeted by recrding script
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as csv_file:
        csv_reader = csv.DictReader(csv_file)
        for row in csv_reader:
            events.append({
                "label": row["label"],
                "start_ms": float(row["start_ms"]),
                "end_ms": float(row["end_ms"]),
            })

    return events

# Reads external_segments.csv
# Returns {(video_name, crop, mirrored): [(start_frame, end_frame, label), ...]}
def load_external_segments(csv_path):
    groups = {}

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as csv_file:
        csv_reader = csv.DictReader(csv_file)
        for row in csv_reader:
            mirrored = (row["zrkadlene"] == "1")
            key = (row["video"], row["vyrez"], mirrored)

            if key not in groups:
                groups[key] = []

            segment = (int(row["start_frame"]), int(row["end_frame"]), row["label"])
            groups[key].append(segment)

    return groups

# Runs all 3 detectors on one frame and returns results
def detect_frame(detectors, frame_bgr, timestamp_ms):
    hand_detector, face_detector, pose_detector = detectors

    # OpenCV produces BGR format while MediaPipe requires RGB wrapped as mp.Image
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    hand_result = hand_detector.detect_for_video(mp_image, timestamp_ms)
    pose_result = pose_detector.detect_for_video(mp_image, timestamp_ms)
    face_result = face_detector.detect_for_video(mp_image, timestamp_ms)

    return hand_result, face_result, pose_result

# Creates two separate arrays from detected pose results
# pose(12, 3) and pose_vis(12, )
def pose_to_arrays(pose_result):
    # Initialize arrays with NaN values
    pose = np.full((len(POSE_IDX), 3), np.nan, dtype=np.float32)
    pose_vis = np.full(len(POSE_IDX), np.nan, dtype=np.float32)

    # Check if any landmarks were detected
    if len(pose_result.pose_landmarks) == 0:
        return pose, pose_vis

    detected_person = pose_result.pose_landmarks[0]
    index = 0
    for landmark_index in POSE_IDX:
        landmark = detected_person[landmark_index]
        pose[index] = [landmark.x, landmark.y, landmark.z]
        pose_vis[index] = landmark.visibility
        index += 1

    return pose, pose_vis

# Creates three separate arrays from detected hand results
# hands(2, 21, 3), hands_world(2, 21, 3) and hands_score (2, )
def hands_to_arrays(hand_result, pose, pose_vis):
    # Initialize arrays with NaN values
    hands = np.full((2, 21, 3), np.nan, dtype=np.float32)
    hands_world = np.full((2, 21, 3), np.nan, dtype=np.float32)
    hands_score = np.full(2, np.nan, dtype=np.float32)

    # Check if any landmarks were detected
    if not hand_result.hand_landmarks:
        return hands, hands_world, hands_score

    # Determine which hand is left and which is right
    slots = assign_slots(hand_result, pose, pose_vis)

    for hand_index, slot in enumerate(slots):
        for point_index, landmark in enumerate(hand_result.hand_landmarks[hand_index]):
            hands[slot, point_index] = [landmark.x, landmark.y, landmark.z]

        for point_index, landmark in enumerate(hand_result.hand_world_landmarks[hand_index]):
            hands_world[slot, point_index] = [landmark.x, landmark.y, landmark.z]

        hands_score[slot] = hand_result.handedness[hand_index][0].score

    return hands, hands_world, hands_score

# Creates one array from detected face results
# face(46, 3) with lips + reference points of eyes, chin and nose
def face_to_array(face_result):
    # Initialize array with NaN values
    face = np.full((len(FACE_IDX), 3), np.nan, dtype=np.float32)

    # Check if any landmarks were detected
    if not face_result.face_landmarks:
        return face

    all_points = face_result.face_landmarks[0]
    for i, point_index in enumerate(FACE_IDX):
        landmark = all_points[point_index]
        face[i] = [landmark.x, landmark.y, landmark.z]

    return face

"""
Decides into which slot each detected hand belongs

This function is called only when pose landmarks is unbale to differentiate
hands with at lest 50% certainty. Function Uses MediaPipe's left/right labels

Returns one slot per detected hand
"""
def slots_from_labels(hand_result):
    slots = []

    # Recorded videos are not mirrored and MP assumes that the input is mirrored
    for hand_labels in hand_result.handedness:
        best_label = hand_labels[0].category_name
        if best_label == "Left":
            slots.append(RIGHT_SLOT)
        else:
            slots.append(LEFT_SLOT)

    # When two hands are in frame, check if both are detected as left and right
    if (len(slots) == 2) and (slots[0] == slots[1]):
        if slots[0] == LEFT_SLOT:
            free_slot = RIGHT_SLOT
        else:
            free_slot = LEFT_SLOT

        # The less certain hand is probably the wrong one
        score_hand_0 = hand_result.handedness[0][0].score
        score_hand_1 = hand_result.handedness[1][0].score
        if score_hand_0 < score_hand_1:
            slots[0] = free_slot
        else:
            slots[1] = free_slot

    return slots


"""
Decides the slot of every detected hand

This is the primary function while the previous one is used just in case
pose landmarker is unable to classify the hands correctly
"""
def assign_slots(hand_result, pose, pose_vis):
    hand_count = len(hand_result.hand_landmarks)

    # Store landmarks of wrists that can be trusted (handles NaN correctly)
    trusted_wrists = {}
    if pose_vis[POSE_LEFT_WRIST] >= MIN_WRIST_VISIBILITY:
        trusted_wrists[LEFT_SLOT] = pose[POSE_LEFT_WRIST]
    if pose_vis[POSE_RIGHT_WRIST] >= MIN_WRIST_VISIBILITY:
        trusted_wrists[RIGHT_SLOT] = pose[POSE_RIGHT_WRIST]

    # When none can be trusted, invoke the backup function
    if not trusted_wrists:
        return slots_from_labels(hand_result)

    # Find the closest pair (detected hand, trusted pose wrist)
    best_distance = None
    best_hand = None
    best_slot = None
    for hand_index in range(hand_count):
        wrist_landmark = hand_result.hand_landmarks[hand_index][HAND_WRIST]
        for slot, pose_wrist in trusted_wrists.items():
            distance = np.hypot(wrist_landmark.x - pose_wrist[0], wrist_landmark.y - pose_wrist[1])
            if (best_distance is None) or (distance < best_distance):
                best_distance = distance
                best_hand = hand_index
                best_slot = slot

    slots = []
    for hand_index in range(hand_count):
        slots.append(None)

    slots[best_hand] = best_slot
    if hand_count == 2:
        if best_hand == 0:
            other_hand = 1
        else:
            other_hand = 0

        if best_slot == LEFT_SLOT:
            other_slot = RIGHT_SLOT
        else:
            other_slot = LEFT_SLOT

        slots[other_hand] = other_slot

    return slots

# Returns boolean per video frame: True = the frame is close to a shown sign and will be processed
def wanted_frames(segments, frame_count, process_everything):
    wanted = np.zeros(frame_count, dtype=bool)

    if process_everything:
        for frame in range(frame_count):
            wanted[frame] = True
        return wanted

    for start, end, label in segments:
        first = max(start - FRAMES_BEFORE_SIGN, 0)
        last = min(end + FRAMES_AFTER_SIGN, frame_count)
        for frame in range(first, last):
            wanted[frame] = True

    return wanted

# Used for external videos
# Cuts out one half of the frame and un-mirrors
# crop parameter represents what part of the frame is relevant (whole, left half, right half)
def prepare_frame(frame, crop, mirrored):
    half_width = frame.shape[1] // 2

    if crop == "lava":
        frame = frame[:, :half_width]
    elif crop == "prava":
        frame = frame[:, half_width:]

    if mirrored:
        frame = cv2.flip(frame, 1)

    return frame

# Runs detection on the wanted frames (segments) of one video, the other frames stay NaN
# Returns a dictionary with all arrays that go into the .npz file
def extract_video(video_path, timestamps_ms, wanted, crop="cele", mirrored=False):
    frame_count = len(timestamps_ms)

    # One row per frame, initialize arrays with NaN values
    hands = np.full((frame_count, 2, 21, 3), np.nan, dtype=np.float32)
    hands_world = np.full((frame_count, 2, 21, 3), np.nan, dtype=np.float32)
    hands_score = np.full((frame_count, 2), np.nan, dtype=np.float32)
    pose = np.full((frame_count, len(POSE_IDX), 3), np.nan, dtype=np.float32)
    pose_vis = np.full((frame_count, len(POSE_IDX)), np.nan, dtype=np.float32)
    face = np.full((frame_count, len(FACE_IDX), 3), np.nan, dtype=np.float32)

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise IOError(f"Unable to open {video_path.name}")
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # New detectors for every video - VIDEO mode needs timestamps that keep growing
    detectors = create_detectors()
    previous_timestamp_ms = -1
    start_time = time.perf_counter()

    wanted_count = int(np.count_nonzero(wanted))
    processed_count = 0

    frame_index = 0
    while frame_index < frame_count:
        # grab() only moves to the next frame, retrieve() converts it into an image
        if not video.grab():
            break

        if not wanted[frame_index]:
            frame_index += 1
            continue

        read_successfully, frame = video.retrieve()
        if not read_successfully:
            break

        # External videos are cropped / un-mirrored, width and height must match the new image
        frame = prepare_frame(frame, crop, mirrored)
        height = frame.shape[0]
        width = frame.shape[1]

        # MediaPipe needs milliseconds parameter as progressively increasing integer value
        timestamp_ms = int(round(timestamps_ms[frame_index]))
        if timestamp_ms <= previous_timestamp_ms:
            timestamp_ms = previous_timestamp_ms + 1
        previous_timestamp_ms = timestamp_ms

        hand_result, face_result, pose_result = detect_frame(detectors, frame, timestamp_ms)

        # Handle pose results first to determine handedness
        frame_pose, frame_pose_vis = pose_to_arrays(pose_result)
        frame_hands, frame_hands_world, frame_hands_score = hands_to_arrays(
            hand_result, frame_pose, frame_pose_vis)

        pose[frame_index] = frame_pose
        pose_vis[frame_index] = frame_pose_vis
        hands[frame_index] = frame_hands
        hands_world[frame_index] = frame_hands_world
        hands_score[frame_index] = frame_hands_score
        face[frame_index] = face_to_array(face_result)

        frame_index += 1
        processed_count += 1

        # Print progress every 300 processed frames
        if processed_count % PROGRESS_EVERY_FRAMES == 0:
            elapsed_s = time.perf_counter() - start_time
            frames_per_s = processed_count / elapsed_s
            remaining_min = (wanted_count - processed_count) / frames_per_s / 60
            print(f"    {video_path.stem}: {processed_count:5}/{wanted_count} snímok   "
                  f"{frames_per_s:4.1f} snímok/s   zostáva {remaining_min:4.1f} min", flush=True)

    # A video that ends too early (disconnected disk, damaged file) must not be saved as finished
    if frame_count - frame_index >= MAX_MISSING_FRAMES:
        raise IOError(f"{video_path.name}: only {frame_index} of {frame_count} frames could be read")

    # The video must have exactly as many frames as frames.csv has rows
    extra_frame_exists = video.grab()
    if frame_index < frame_count or extra_frame_exists:
        print(f"WARNING: {video_path.name}: video and frames.csv have different frame counts")

    video.release()
    for detector in detectors:
        detector.close()

    # Real fps = number of gaps between frames / duration in seconds
    duration_s = (timestamps_ms[-1] - timestamps_ms[0]) / 1000
    real_fps = (frame_count - 1) / duration_s

    return {
        "timestamps_ms": timestamps_ms,
        "processed": wanted,
        "hands": hands,
        "hands_world": hands_world,
        "hands_score": hands_score,
        "pose": pose,
        "pose_vis": pose_vis,
        "pose_idx": np.array(POSE_IDX, dtype=np.int16),
        "face": face,
        "face_idx": np.array(FACE_IDX, dtype=np.int16),
        "width": width,
        "height": height,
        "fps": real_fps,
    }

# Saves all arrays into one .npz file
# Writes a temporary file first, so an interrupted run never leaves a half-written .npz
def save_npz(npz_path, arrays):
    temporary_path = npz_path.with_name(npz_path.stem + "_tmp.npz")
    np.savez_compressed(temporary_path, **arrays)
    temporary_path.replace(npz_path)

# Converts sign times (ms) to frame indices of one camera
def events_to_segments(events, timestamps_ms):
    segments = []

    for event in events:
        # First frame at or after the start, first frame after the end
        start = int(np.searchsorted(timestamps_ms, event["start_ms"], side="left"))
        end = int(np.searchsorted(timestamps_ms, event["end_ms"], side="right"))

        if end > start:
            segments.append((start, end, event["label"]))
        else:
            print(f"WARNING: sign {event['label']} has no frames, skipping")

    return segments

# Replaces all rows of one recording in csv table while keeping rows of other recordings
def update_csv(csv_path, header, recording, new_rows):
    kept_rows = []

    if csv_path.exists():
        with open(csv_path, "r", newline="", encoding="utf-8-sig") as csv_file:
            csv_reader = csv.reader(csv_file)
            # Reads the first row of the table
            file_header = next(csv_reader, None)

            # Check if the correct csv path is passed as parameter
            if (file_header is not None) and (file_header != header):
                raise ValueError(f"{csv_path.name} has different columns: {file_header}")

            # Read the rest of the records in the csv file
            for row in csv_reader:
                if (len(row) > 0) and (row[0] != recording):
                    kept_rows.append(row)

    # Temporary file first and then replace, so the table is never half-written
    temporary_path = csv_path.with_name(csv_path.stem + "_tmp.csv")
    with open(temporary_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(header)
        csv_writer.writerows(kept_rows)
        csv_writer.writerows(new_rows)
    temporary_path.replace(csv_path)

# Finds all recorded rounds in raw_videos folder by corresponding events.csv file name
def find_rounds(videos_dir, participant_filter):
    prefixes = []

    # Iterate through all file names, that ends with "_events.csv"
    for events_path in sorted(videos_dir.glob("*_events.csv")):
        prefix = events_path.name.removesuffix("_events.csv") # "R04_kolo3_events.csv" to """R04_kolo3"
        participant = prefix.split("_")[0] # "R04_kolo3_events.csv" to "R04"
        if (participant_filter is None) or (participant == participant_filter):
            prefixes.append(prefix)

    return prefixes

# Prints a message and appends it to the log file
def log(message):
    line = f"{time.strftime('%d.%m. %H:%M:%S')}  {message}"
    print(line, flush=True)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as log_file:
            log_file.write(line + "\n")
    except OSError:
        pass

# Tells Windows not to fall asleep while this program is running
def keep_computer_awake():
    if os.name == "nt":
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

# Extracts one video and saves its .npz
# With --workers this function runs in a separate process
# Returns width, height and fps of the video
def extract_one(task):
    arrays = extract_video(task["video_path"], task["timestamps_ms"], task["wanted"], task.get("crop", "cele"), task.get("mirrored", False))
    save_npz(task["npz_path"], arrays)
    return arrays["width"], arrays["height"], arrays["fps"]

# Writes the rows of one finished recording into recordings.csv and segments.csv
# If the script is used for landmarks extraction upon external videos from youtube
# nothing is written
def write_tables(task, width, height, fps):
    # External videos are not written into the tables, used for testing purposes only
    if task.get("external", False):
        return

    recording = task["recording"]
    recording_row = [recording, task["participant"], task["video_path"].name, task["type"], task["camera"],
                     width, height, f"{fps:.2f}", 0, POSE_MODEL_NAME, mp.__version__, ""]
    update_csv(task["recordings_csv"], RECORDINGS_HEADER, recording, [recording_row])

    segment_rows = []
    for start, end, label in task["segments"]:
        segment_rows.append([recording, start, end, label, "prompt"])
    update_csv(task["segments_csv"], SEGMENTS_HEADER, recording, segment_rows)

# Extracts all tasks, in one process or in several processes at once
# Returns the list of tasks which failed
def run_tasks(tasks, workers):
    failed = []
    done_count = 0

    if workers == 1:
        for task in tasks:
            log(f"{task['recording']}: extracting")
            try:
                width, height, fps = extract_one(task)
                write_tables(task, width, height, fps)
                done_count += 1
                log(f"{task['recording']}: DONE ({done_count}/{len(tasks)})")
            except Exception as error:
                log(f"{task['recording']}: FAILED - {error}")
                failed.append(task)
        return failed

    # Several videos at once, the csv tables are written only here in the main process
    with ProcessPoolExecutor(max_workers=workers) as pool:
        future_tasks = {}
        for task in tasks:
            future_tasks[pool.submit(extract_one, task)] = task

        for future in as_completed(future_tasks):
            task = future_tasks[future]
            try:
                width, height, fps = future.result()
                write_tables(task, width, height, fps)
                done_count += 1
                log(f"{task['recording']}: DONE ({done_count}/{len(tasks)})")
            except Exception as error:
                log(f"{task['recording']}: FAILED - {error}")
                failed.append(task)

    return failed

# Builds one task for every group of external_segments.csv which still has to be extracted
def find_external_tasks(overwrite, process_everything):
    tasks = []
    groups = load_external_segments(EXTERNAL_CSV)

    for key in groups:
        video_name, crop, mirrored = key
        segments = groups[key]
        recording = f"{Path(video_name).stem}_{crop}"
        video_path = EXTERNAL_VIDEOS_DIR / video_name
        npz_path = EXTERNAL_LANDMARKS_DIR / f"{recording}.npz"

        if not video_path.exists():
            log(f"ERR: {video_name} doesn't exist, skipping")
            continue
        if npz_path.exists() and (not overwrite):
            continue

        video = cv2.VideoCapture(str(video_path))
        frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS)
        video.release()

        # These videos have no frames.csv, frame times are computed from fps
        timestamps_ms = np.zeros(frame_count, dtype=np.float64)
        for frame in range(frame_count):
            timestamps_ms[frame] = frame * 1000 / fps

        task = {
            "recording": recording,
            "video_path": video_path,
            "npz_path": npz_path,
            "timestamps_ms": timestamps_ms,
            "wanted": wanted_frames(segments, frame_count, process_everything),
            "crop": crop,
            "mirrored": mirrored,
            "external": True,
        }
        tasks.append(task)

    return tasks

# Builds one task for every Dictio video which still has to be extracted
def find_dictio_tasks(overwrite):
    # {file name: full path, ...} of all videos in the folder and its subfolders
    video_paths = {}
    for video in DICTIO_DIR.rglob("*.mp4"):
        video_paths[video.name] = video

    tasks = []
    with open(DICTIO_CSV, "r", newline="", encoding="utf-8-sig") as csv_file:
        csv_reader = csv.DictReader(csv_file)
        for row in csv_reader:
            if row["zdroj"] != "Dictio":
                continue

            # Every row has a front and a side video
            for video_name in row["video_predne"], row["video_bocne"]:
                if video_name == "":
                    continue
                if video_name not in video_paths:
                    log(f"ERR: {video_name} doesn't exist, skipping")
                    continue

                recording = f"{Path(video_name).stem}_cele"
                npz_path = EXTERNAL_LANDMARKS_DIR / f"{recording}.npz"
                if npz_path.exists() and (not overwrite):
                    continue

                video = cv2.VideoCapture(str(video_paths[video_name]))
                frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = video.get(cv2.CAP_PROP_FPS)
                video.release()

                if frame_count < 2 or fps <= 0:
                    log(f"ERR: {video_name} can't be read, skipping")
                    continue

                # Just like other external videos, there's no frames.csv, frame times are computed from fps instead
                timestamps_ms = np.zeros(frame_count, dtype=np.float64)
                for frame in range(frame_count):
                    timestamps_ms[frame] = frame * 1000 / fps

                task = {
                    "recording": recording,
                    "video_path": video_paths[video_name],
                    "npz_path": npz_path,
                    "timestamps_ms": timestamps_ms,
                    # One video is one sign, so all frames are processed
                    "wanted": wanted_frames([], frame_count, True),
                    "external": True,
                }
                tasks.append(task)

    return tasks

# Runs all tasks, tries the failed ones again and logs the result
def run_with_retries(tasks, workers):
    run_start_time = time.perf_counter()

    # Try and when something fails try again
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if not tasks:
            break
        if attempt > 1:
            log(f"attempt {attempt}: {len(tasks)} videos left, waiting {WAIT_BEFORE_RETRY_S} s")
            time.sleep(WAIT_BEFORE_RETRY_S)
        tasks = run_tasks(tasks, workers)

    run_h = (time.perf_counter() - run_start_time) / 3600
    if tasks:
        log(f"FINISHED with {len(tasks)} failed videos after {run_h:.1f} h - run the same command again")
    else:
        log(f"FINISHED, everything extracted in {run_h:.1f} h")

def main():
    parser = argparse.ArgumentParser(description="Extracts MediaPipe landmarks from recorded videos")
    parser.add_argument("--participant", help="only this participant, e.g. R04 (default: all)")
    parser.add_argument("--camera", choices=CAMERA_NAMES, help="only this camera (default: all)")
    parser.add_argument("--overwrite", action="store_true", help="extract again even if the .npz already exists")
    parser.add_argument("--videos-dir", type=Path, default=RAW_VIDEOS_DIR,
                        help="where the recorded videos are, e.g. external disk")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR,
                        help="where landmarks/ and the csv tables go, e.g. external disk")
    parser.add_argument("--workers", type=int, default=1, help="how many videos are processed at once")
    parser.add_argument("--full", action="store_true", help="process every frame, not only around the signs")
    parser.add_argument("--dry-run", action="store_true", help="only count the work and estimate the time")
    parser.add_argument("--external", action="store_true", help="extract the videos of external_segments.csv")

    args = parser.parse_args()

    if args.external:
        EXTERNAL_LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
        tasks = find_external_tasks(args.overwrite, args.full)
        tasks = tasks + find_dictio_tasks(args.overwrite)
        print(f"external videos to extract: {len(tasks)}")
        if not args.dry_run:
            keep_computer_awake()
            run_with_retries(tasks, args.workers)
        return

    videos_dir = args.videos_dir
    output_dir = args.output_dir
    landmarks_dir = output_dir / "landmarks"
    recordings_csv = output_dir / "recordings.csv"
    segments_csv = output_dir / "segments.csv"
    landmarks_dir.mkdir(parents=True, exist_ok=True)

    if args.camera is None:
        cameras = CAMERA_NAMES
    else:
        cameras = [args.camera]

    prefixes = find_rounds(videos_dir, args.participant)
    if not prefixes:
        print("ERR: no recordings found")
        return

    keep_computer_awake()

    # Every round is read only once
    frame_times = {}
    events = {}
    for prefix in prefixes:
        try:
            frame_times[prefix] = load_frame_times(videos_dir / f"{prefix}_frames.csv")
            events[prefix] = load_events(videos_dir / f"{prefix}_events.csv")
        except (OSError, ValueError, KeyError) as error:
            log(f"{prefix}: FAILED to read csv files - {error}")

    # Collect the videos that still have to be extracted
    # All "stred" videos go first, so one complete camera is ready as soon as possible
    tasks = []
    done_before = 0
    total_frames = 0
    wanted_total = 0
    for camera in cameras:
        for prefix in prefixes:
            if prefix not in events:
                continue

            participant = prefix.split("_")[0]
            # differentiate between "kolo" and "round"
            round_name = prefix.split("_")[1]
            recording = f"{prefix}_{camera}"
            video_path = videos_dir / f"{recording}.avi"
            npz_path = landmarks_dir / f"{recording}.npz"
            timestamps_ms = frame_times[prefix][camera]

            if not video_path.exists():
                log(f"ERR: {video_path.name} doesn't exist, skipping")
                continue
            if len(timestamps_ms) < 2:
                log(f"ERR: {recording}: no frame times, skipping")
                continue

            segments = events_to_segments(events[prefix], timestamps_ms)
            task = {
                "recording": recording,
                "participant": participant,
                "type": round_name.rstrip("0123456789"),
                "camera": camera,
                "video_path": video_path,
                "npz_path": npz_path,
                "timestamps_ms": timestamps_ms,
                "segments": segments,
                "recordings_csv": recordings_csv,
                "segments_csv": segments_csv,
            }

            # Skip what is already done, only make sure it is written in the csv tables
            if npz_path.exists() and (not args.overwrite):
                done_before += 1
                if not args.dry_run:
                    with np.load(npz_path) as stored:
                        width = int(stored["width"])
                        height = int(stored["height"])
                        fps = float(stored["fps"])
                    write_tables(task, width, height, fps)
                continue

            task["wanted"] = wanted_frames(segments, len(timestamps_ms), args.full)
            total_frames += len(timestamps_ms)
            wanted_total += int(np.count_nonzero(task["wanted"]))
            tasks.append(task)

    hours = (wanted_total / ESTIMATED_EXTRACT_FPS + (total_frames - wanted_total) / ESTIMATED_SKIP_FPS) / 3600
    print(f"rounds: {len(prefixes)}   already extracted videos: {done_before}   videos to extract: {len(tasks)}")
    print(f"frames in these videos: {total_frames}   frames to process: {wanted_total}")
    print(f"estimated time with 1 worker: {hours:.1f} h  (rough guess, more workers are faster)")
    if args.dry_run:
        return

    run_with_retries(tasks, args.workers)


if __name__ == "__main__":
    main()
