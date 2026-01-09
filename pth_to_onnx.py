import torch
import timm

IMG_SIZE = 224
DEVICE = "cpu"

# --------------------
# LOAD CHECKPOINT
# --------------------
ckpt = torch.load(r"E:\android_app\final_model\mobilenet_50.pth", map_location="cpu")

label_map = ckpt["labels"]
NUM_CLASSES = len(label_map)

print("Number of classes:", NUM_CLASSES)

# --------------------
# CREATE MODEL
# --------------------
model = timm.create_model(
    "mobilenetv3_small_100",
    pretrained=False,
    num_classes=NUM_CLASSES
)

model.load_state_dict(ckpt["model"])
model.eval()

# --------------------
# EXPORT ONNX
# --------------------
dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=13,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    dynamo=False   
)

print("✅ ONNX export successful")

