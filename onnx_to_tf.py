import onnx
from onnx_tf.backend import prepare

onnx_model = onnx.load(r"E:\android_app\final_model\model.onnx")
tf_rep = prepare(onnx_model)

tf_rep.export_graph("mobilenet_50")
print("✅ TensorFlow SavedModel exported")