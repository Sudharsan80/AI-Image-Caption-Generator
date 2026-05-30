import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("digit_model.h5")

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    # Flip for mirror view
    frame = cv2.flip(frame, 1)

    # Draw ROI box
    x1, y1, x2, y2 = 100, 100, 300, 300
    roi = frame[y1:y2, x1:x2]

    # Preprocess ROI
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(blur, 120, 255, cv2.THRESH_BINARY_INV)

    # Resize to 28x28
    img = cv2.resize(thresh, (28,28))
    img = img / 255.0
    img = img.reshape(1,28,28,1)

    # Prediction
    pred = model.predict(img)
    digit = np.argmax(pred)

    # Display
    cv2.putText(frame, f"Digit: {digit}", (100, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)

    cv2.imshow("Digit Recognition", frame)
    cv2.imshow("Threshold", thresh)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
