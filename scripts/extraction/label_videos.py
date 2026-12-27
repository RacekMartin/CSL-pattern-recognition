import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
# openCv is unable to display characters like "á"
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent.parent
SEGMENTS_CSV = ROOT / "data" / "external" / "external_segments.csv"
COLUMNS = ["video", "cast", "poradie", "zdroj", "znakujuci", "label", "variant", "start_ms", "end_ms",
           "start_frame", "end_frame", "vyrez", "zrkadlene", "pohlad"]

LETTERS = ["A", "Á", "B", "C", "Č", "D", "Ď", "E", "É", "Ě", "F", "G", "H", "CH",
           "I", "Í", "J", "K", "L", "M", "N", "Ň", "O", "Ó", "P", "Q", "R", "Ř",
           "S", "Š", "T", "Ť", "U", "Ú", "Ů", "V", "W", "X", "Y", "Ý", "Z", "Ž"]
# Order in Kristy's video: first without diacritics, then with diacritics
LETTERS_PLAIN = ["A", "B", "C", "D", "E", "F", "G", "H", "CH", "I", "J", "K", "L",
                 "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
LETTERS_DIACRITICS = ["Á", "Č", "Ď", "É", "Ě", "Í", "Ň", "Ó", "Ř", "Š", "Ť", "Ú",
                      "Ů", "Ý", "Ž"]
VARIANT_LETTERS = ["B", "C", "Č", "E", "É", "Ě", "O", "Ó"]
NUMBERS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
           "11", "12", "13", "14", "15", "16", "17", "18", "19", "20"]
WORDS_MARKETA = ["PLZEŇ", "ŠTĚPÁN", "OLDŘICH", "RŮŽIČKA", "MAXWELL"]
WORDS_KRISTY = ["NOTEBOOK", "SAKO", "TRAMVAJ", "SLUNCE", "SLADKÉ BRAMBORY",
                "HOSPODÁŘSTVÍ"]
# Which variant each signer shows (from the selection table)
SIGNER_VARIANT = {"Markéta": "Z", "Kristy": "Z", "Matej": "M", "Tomáš": ""}

# Parts of the videos: who signs and from which second the video starts
PARTS = {
    "marketa": {"people": ["Markéta"], "start": 0},
    "marketa_slova": {"people": ["Markéta"], "start": 0},
    "kristy_dvaja": {"people": ["Kristy", "Matej"], "start": 108},
    "kristy_matej": {"people": ["Matej"], "start": 298},
    "kristy_kristy": {"people": ["Kristy"], "start": 354},
    "kristy_slova": {"people": ["Matej"], "start": 452},
    "cisla": {"people": ["Tomáš"], "start": 0},
}

# Width of the displayed picture in pixels
VIEW_W = 1280
# How many past frames are kept, so it is possible to step back (10 s at 30 fps)
BUFFER_SIZE = 300
SPEEDS = [1.0, 0.5, 0.25]
FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)


# Reads all rows saved so far (empty list when the file doesn't exist yet)
def load_rows():
    rows = []
    if SEGMENTS_CSV.exists():
        with open(SEGMENTS_CSV, newline="", encoding="utf-8-sig") as csv_file:
            for row in csv.DictReader(csv_file):
                rows.append(row)
    return rows


# Writes the whole table again
def save_rows(rows):
    SEGMENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SEGMENTS_CSV, "w", newline="", encoding="utf-8-sig") as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=COLUMNS)
        csv_writer.writeheader()
        csv_writer.writerows(rows)


# Returns the list of signs of one part, in the order they appear in the video
def build_signs(part):
    signs = []
    if part == "marketa":
        signs = LETTERS + NUMBERS
    elif part == "marketa_slova" or part == "kristy_slova":
        words = WORDS_MARKETA
        if part == "kristy_slova":
            words = WORDS_KRISTY
        # Every word twice: slowly and fluently
        for word in words:
            signs.append(word + "_pomaly")
            signs.append(word + "_plynulo")
    elif part == "kristy_dvaja":
        signs = LETTERS_PLAIN + LETTERS_DIACRITICS
    elif part == "kristy_matej" or part == "kristy_kristy":
        signs = LETTERS_PLAIN
    elif part == "cisla":
        for number in range(1, 21):
            signs.append(str(number))
    return signs


# Creates one row of the table for one person
def make_row(video_name, part, index, sign, signer, crop, flip_variant,
             start_frame, end_frame, fps):
    variant = ""
    label = sign
    if sign in VARIANT_LETTERS:
        variant = SIGNER_VARIANT[signer]
        # Key "V": the signer shows the other variant than usual
        if flip_variant and variant == "M":
            variant = "Z"
        elif flip_variant and variant == "Z":
            variant = "M"
        label = sign + "_" + variant

    # Markéta's videos come from a front camera, so they are mirrored
    source = "Kristy"
    mirrored = 0
    if part.startswith("marketa"):
        source = "Markéta"
        mirrored = 1

    return {"video": video_name, "cast": part, "poradie": index, "zdroj": source,
            "znakujuci": signer, "label": label, "variant": variant,
            "start_ms": round(start_frame * 1000 / fps),
            "end_ms": round(end_frame * 1000 / fps),
            "start_frame": start_frame, "end_frame": end_frame,
            "vyrez": crop, "zrkadlene": mirrored, "pohlad": "predny"}


# Finds the saved row of one sign and one person, returns None when there is none
def find_row(rows, video_name, part, index, signer):
    for row in rows:
        if (row.get("video") == video_name and row.get("cast") == part
                and str(row.get("poradie")) == str(index) and row.get("znakujuci") == signer):
            return row
    return None


# Moves to the frame "target" and returns the number of the frame really reached
def go_to(capture, frames, first_frame, target):
    # Read forward until the target frame is in the buffer
    while target > first_frame + len(frames) - 1:
        read_successfully, frame = capture.read()
        if not read_successfully:
            break
        height = frame.shape[0] * VIEW_W // frame.shape[1]
        frames.append(cv2.resize(frame, (VIEW_W, height)))
        # Forget the oldest frame
        if len(frames) > BUFFER_SIZE:
            frames.pop(0)
            first_frame += 1

    # Stay inside the buffer
    target = max(target, first_frame)
    target = min(target, first_frame + len(frames) - 1)
    return target, first_frame


# Picture of the frame with a text panel above it
def build_window(frame, lines, crop):
    picture = frame.copy()
    height = picture.shape[0]
    # Red rectangle around the chosen half
    if crop == "lava":
        cv2.rectangle(picture, (0, 0), (VIEW_W // 2, height - 1), (0, 0, 255), 3)
    elif crop == "prava":
        cv2.rectangle(picture, (VIEW_W // 2, 0), (VIEW_W - 1, height - 1), (0, 0, 255), 3)

    panel = Image.new("RGB", (VIEW_W, 150), (0, 0, 0))
    draw = ImageDraw.Draw(panel)
    for i in range(len(lines)):
        draw.text((15, 6 + i * 35), lines[i], font=FONT, fill=(255, 255, 255))
    panel = cv2.cvtColor(np.array(panel), cv2.COLOR_RGB2BGR)

    return np.vstack([panel, picture])


def main():
    parser = argparse.ArgumentParser(description="Marks signs in an external video.")
    parser.add_argument("part", choices=list(PARTS), help="ktora cast videa")
    parser.add_argument("video", type=Path, help="cesta k videu")
    parser.add_argument("--start", type=float, help="od ktorej sekundy zacat")
    args = parser.parse_args()

    signs = build_signs(args.part)
    people = PARTS[args.part]["people"]
    video_name = args.video.name

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        print(f"ERR: neda sa otvorit {args.video}")
        return
    fps = capture.get(cv2.CAP_PROP_FPS)

    # Continue where the previous run of this part ended
    rows = load_rows()
    sign_index = 0
    start_second = PARTS[args.part]["start"]
    last_row = None             # Row of the furthest sign of this part
    for row in rows:
        if row.get("video") == video_name and row.get("cast") == args.part:
            if last_row is None or int(row["poradie"]) >= int(last_row["poradie"]):
                last_row = row
    if last_row is not None:
        sign_index = int(last_row["poradie"])
        start_second = max(0, int(last_row["end_frame"]) / fps - 1)
        # All people of this sign done = go to the next one
        all_done = True
        for person in people:
            if find_row(rows, video_name, args.part, sign_index, person) is None:
                all_done = False
        if all_done:
            sign_index += 1
    if args.start is not None:
        start_second = args.start

    # Skip the beginning of the video (grab = read without decoding the picture)
    first_frame = int(start_second * fps)
    for i in range(first_frame):
        capture.grab()

    frames = []                 # Buffer of the last frames
    position, first_frame = go_to(capture, frames, first_frame, first_frame)
    if not frames:
        print("ERR: video nema ziadne snimky od zadaneho casu")
        return

    crops = ["cele", "lava", "prava"]
    crop_index = 0
    speed_index = 0
    start_frame = None          # Set after the first SPACE
    flip_variant = False
    paused = True

    cv2.namedWindow("Labeling", cv2.WINDOW_AUTOSIZE)

    while True:
        loop_start = time.perf_counter()
        # Two people: the crop is given by the person, not by the key "C"
        crop = crops[crop_index]
        if len(people) == 2:
            crop = "cele"

        # What to mark now
        if sign_index < len(signs):
            sign = signs[sign_index]
            waiting = []
            for person in people:
                if find_row(rows, video_name, args.part, sign_index, person) is None:
                    waiting.append(person)
            if waiting:
                info = "caka na: " + ", ".join(waiting)
            else:
                info = "uz oznacene (nove znacenie ho prepise)"
            if sign in VARIANT_LETTERS:
                shown = []
                for person in people:
                    row = make_row(video_name, args.part, 0, sign, person, "", flip_variant, 0, 0, fps)
                    shown.append(person + " " + row["label"])
                info = info + "   varianty: " + ", ".join(shown)
        else:
            sign = "koniec zoznamu (Q)"
            info = ""

        if start_frame is None:
            keys_text = "SPACE = zaciatok znaku"
        elif len(people) == 2:
            keys_text = "K = koniec (Kristy)   M = koniec (Matej)"
        else:
            keys_text = "SPACE = koniec znaku"

        lines = [
            f"Znak: {sign}   ({min(sign_index + 1, len(signs))}/{len(signs)})   {keys_text}",
            info,
            f"cas {position / fps:.2f} s   rychlost {SPEEDS[speed_index]}x   vyrez: {crop}",
            "P pauza  A/D snimka  J/L 2 s  O +10 s  S rychlost  N/B znak  R spat  V variant  C vyrez  Q koniec",
        ]
        cv2.imshow("Labeling", build_window(frames[position - first_frame], lines, crop))

        # Wait for a key; during playback the wait sets the speed
        if paused:
            wait_ms = 30
        else:
            frame_ms = 1000 / fps / SPEEDS[speed_index]
            spent_ms = (time.perf_counter() - loop_start) * 1000
            wait_ms = max(1, int(frame_ms - spent_ms))
        key = cv2.waitKey(wait_ms) & 0xFF

        target = position
        if not paused:
            target = position + 1

        # Person whose sign ends by this key press
        finished = None
        finished_crop = crop
        if start_frame is not None and position > start_frame:
            if len(people) == 1 and key == ord(" "):
                finished = people[0]
            elif len(people) == 2 and key == ord("k"):
                finished = people[0]            # Kristy sits on the left
                finished_crop = "lava"
            elif len(people) == 2 and key == ord("m"):
                finished = people[1]            # Matej sits on the right
                finished_crop = "prava"

        if finished is not None:
            old_row = find_row(rows, video_name, args.part, sign_index, finished)
            if old_row is not None:
                rows.remove(old_row)
            rows.append(make_row(video_name, args.part, sign_index, signs[sign_index], finished,
                                 finished_crop, flip_variant, start_frame, position, fps))
            save_rows(rows)
            start_frame = None

            # Next sign only when everybody has shown this one
            all_done = True
            for person in people:
                if find_row(rows, video_name, args.part, sign_index, person) is None:
                    all_done = False
            if all_done:
                sign_index += 1
        elif key == ord(" ") and start_frame is None and sign_index < len(signs):
            start_frame = position
        elif key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused
        elif key == ord("a"):
            paused = True
            target = position - 1
        elif key == ord("d"):
            paused = True
            target = position + 1
        elif key == ord("j"):
            target = position - int(2 * fps)
        elif key == ord("l"):
            target = position + int(2 * fps)
        elif key == ord("o"):
            target = position + int(10 * fps)
        elif key == ord("s"):
            speed_index = (speed_index + 1) % len(SPEEDS)
        elif key == ord("c"):
            crop_index = (crop_index + 1) % len(crops)
        elif key == ord("v"):
            flip_variant = not flip_variant
        elif key == ord("n"):
            sign_index = min(sign_index + 1, len(signs))
            start_frame = None
        elif key == ord("b"):
            sign_index = max(sign_index - 1, 0)
            start_frame = None
        elif key == ord("r"):
            paused = True
            if start_frame is not None:
                # Forget the start of the current sign
                target = start_frame - int(fps)
                start_frame = None
            else:
                # Delete the last saved row of this part and jump before it
                for i in range(len(rows) - 1, -1, -1):
                    if rows[i].get("video") == video_name and rows[i].get("cast") == args.part:
                        sign_index = int(rows[i]["poradie"])
                        target = int(rows[i]["start_frame"]) - int(fps)
                        rows.pop(i)
                        save_rows(rows)
                        break

        position, first_frame = go_to(capture, frames, first_frame, target)

    capture.release()
    cv2.destroyAllWindows()
    print(f"Ulozene do: {SEGMENTS_CSV}")


if __name__ == "__main__":
    main()
