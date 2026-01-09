import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_saved_model(r"E:\android_app\final_model\mobilenet_50")

# Optional but recommended
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open("mobilenet_50.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ ocr_digits.tflite created")