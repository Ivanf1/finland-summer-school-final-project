import cv2

cap = cv2.VideoCapture(0)

def on_click(event, x, y, flags, param):
	if event == cv2.EVENT_LBUTTONDOWN:
		hsv = cv2.cvtColor(param["frame"], cv2.COLOR_BGR2HSV)
		print(f"HSV at ({x},{y}): {hsv[y, x]}")

state = {"frame": None}
cv2.namedWindow("pick")
cv2.setMouseCallback("pick", on_click, state)

while True:
	ok, frame = cap.read()
	if not ok:
    		break
	state["frame"] = frame
	cv2.imshow("pick", frame)
	if cv2.waitKey(1) & 0xFF == ord("q"):
        	break

cap.release()
cv2.destroyAllWindows()
