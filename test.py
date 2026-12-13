import cv2

print("OpenCV version:", getattr(cv2, "__version__", "Unknown"))
print("Imported from:", cv2.__file__)
print("Module contents:", dir(cv2)[:30])
print("CascadeClassifier exists:", hasattr(cv2, "CascadeClassifier"))