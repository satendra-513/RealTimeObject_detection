import cv2
import nanocamera as nano
import numpy as np
import Jetson.GPIO as GPIO
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import GlobalAveragePooling2D

class CompatibleGlobalAvgPool(GlobalAveragePooling2D):
    def _init_(self, **kwargs):
        kwargs.pop("keepdims", None)
        super()._init_(**kwargs)

model = load_model("Test1.h5", custom_objects={"GlobalAveragePooling2D": CompatibleGlobalAvgPool})

GPIO.setmode(GPIO.BOARD)
GPIO.setwarnings(False)
gpio_pin = 12
# Set the chosen GPIO pin as an output pin.
GPIO.setup(gpio_pin, GPIO.OUT)
# Ensure the GPIO pin is initially set to LOW (off).
GPIO.output(gpio_pin, GPIO.LOW)

if _name_ == '_main_':
    # --- Camera Setup (Jetson CSI Camera specific) ---
    camera = nano.Camera(flip=2, width=640, height=480, fps=30)
    # Check if the camera is ready to capture frames.
    print("CSI Camera Ready? :", camera.isReady())
    # Loop while the camera is ready to capture.
    while camera.isReady():
        try:
            # Read a frame from the camera.
            frame = camera.read()

            img = cv2.resize(frame, (256, 256))
            img = cv2.GaussianBlur(img, (3, 3), 0)
            img = cv2.medianBlur(img, 3)
            img = np.expand_dims(img, axis=0)
            y_pred_probs = model.predict(img)
            y_pred = (y_pred_probs > 0.5).astype(int).flatten()
            # Print the raw prediction (0 or 1).
            print("Prediction:", y_pred)

            # --- GPIO Control and Status Output ---
            # Check the first element of the prediction array.
            if y_pred[0] == 1:
                # If prediction is 1 (object detected), set GPIO pin to HIGH.
                GPIO.output(gpio_pin, GPIO.HIGH)
                print("GPIO HIGH")
                print("Object detected: successful") # Added success message
            else:
                # If prediction is 0 (no object detected), set GPIO pin to LOW.
                GPIO.output(gpio_pin, GPIO.LOW)
                print("GPIO LOW")
                print("No object detected: not successful") # Added not successful message

            # --- Display Frame ---
            # Display the live camera feed in a window named "Video Frame".
            cv2.imshow("Video Frame", frame)

            # Check for 'q' key press to exit the loop.
            cv2.waitKey(25)  # waits for 25 milliseconds.
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break

        # Handle KeyboardInterrupt (Ctrl+C) to gracefully exit the loop.
        except KeyboardInterrupt:
            print("\nExiting script...")
            break
        except Exception as e:
            # Catch any other unexpected errors during the loop
            print(f"An error occurred: {e}")
            break

    # --- Cleanup ---
    camera.release()
    del camera
    GPIO.cleanup()
    cv2.destroyAllWindows()