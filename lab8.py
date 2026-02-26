import cv2
import numpy as np
import os

# PART 1 - Display only the blue channel
def transform_image():
    image_path = 'variant-4.jpeg'
    img = cv2.imread(image_path)

    if img is None:
        print("Image error.")
        return

    b, g, r = cv2.split(img)

    blue_only = cv2.merge([b, g * 0, r * 0])

    cv2.imshow('PART 1 - Display only the blue channel', blue_only)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# PART 2 - Track the marker
def marker_tracker():
    marker_path = 'ref-point.jpg'

    template = cv2.imread(marker_path, 0)
    if template is None:
        print("Marker error.")
        return

    h_template, w_template = template.shape

    cap = cv2.VideoCapture(0)

    # Cam settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    threshold = 0.6

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Cam error")
            break

        height, width, _ = frame.shape
        center_screen_x = width // 2

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray_frame, template, cv2.TM_CCOEFF_NORMED)
        loc = np.where(res >= threshold)

        marker_detected = False
        marker_center_x = 0

        if len(loc[0]) > 0:
            pt = (loc[1][0], loc[0][0])
            marker_center_x = pt[0] + w_template // 2
            marker_center_y = pt[1] + h_template // 2
            marker_detected = True
            cv2.rectangle(frame, pt, (pt[0] + w_template, pt[1] + h_template), (0, 255, 0), 2)
            cv2.circle(frame, (marker_center_x, marker_center_y), 5, (0, 0, 255), -1)

        # Message about marker position
        if marker_detected:
            if marker_center_x > center_screen_x:
                status = "Marker on the right"
                color = (0, 255, 0)
            else:
                status = "Marker on the left"
                color = (0, 0, 255)
        else:
            status = "Marker not found"
            color = (255, 255, 255)

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow('PART 2 - Track the marker', frame)

        key = cv2.waitKey(1)
        if key != -1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    transform_image()
    marker_tracker()