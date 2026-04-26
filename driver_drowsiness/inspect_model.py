from tensorflow.keras.models import load_model

# Load your model
model = load_model("models/eye_model.h5",compile=False)   # change name if needed

# 1. Input shape
print("Input shape:", model.input_shape)

# 2. Output shape
print("Output shape:", model.output_shape)

# 3. Full summary
model.summary()