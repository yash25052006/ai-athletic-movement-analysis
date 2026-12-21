import cv2

source = r"sample_videos\running_demo.mp4"
output = r"sample_videos\running_demo_720p.mp4"

cap = cv2.VideoCapture(source)

if not cap.isOpened():
    raise RuntimeError("Could not open source video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

scale = min(1280 / width, 720 / height, 1)
new_width = int(width * scale) // 2 * 2
new_height = int(height * scale) // 2 * 2

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(output, fourcc, fps, (new_width, new_height))

if not writer.isOpened():
    raise RuntimeError("Could not create output video")

count = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    resized = cv2.resize(frame, (new_width, new_height))
    writer.write(resized)
    count += 1

cap.release()
writer.release()

print("Compression complete")
print("Output:", output)
print("Resolution:", new_width, "x", new_height)
print("FPS:", fps)
print("Frames:", count)
