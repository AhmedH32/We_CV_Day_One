import io
import os

import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image
from torchvision import models, transforms

app = Flask(__name__)
CORS(app)

# 1. Define classes
class_names = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

# 2. Build the ConvNeXt-Base architecture
print("Loading architecture: ConvNeXt-Base...")
model = models.convnext_base(weights=None)

# Dynamically replace the classifier head
for i, module in enumerate(model.classifier):
    if isinstance(module, nn.Linear):
        num_features = module.in_features
        model.classifier[i] = nn.Linear(num_features, len(class_names))
        break

# 3. Load the Base model checkpoint
checkpoint_path = 'convnext_base_intel.pth'

if os.path.exists(checkpoint_path):
    print(f"Found checkpoint at {checkpoint_path}. Processing weights...")
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    
    # Version-agnostic state_dict mapping
    new_state_dict = {}
    local_classifier_keys = [k for k in model.state_dict().keys() if k.startswith('classifier.')]
    checkpoint_classifier_keys = [k for k in state_dict.keys() if k.startswith('classifier.')]

    for k, v in state_dict.items():
        if k.startswith('features.'):
            new_state_dict[k] = v

    # Shape-match to ensure Base weights fit the Base architecture
    for local_key in local_classifier_keys:
        local_tensor = model.state_dict()[local_key]
        suffix = local_key.split('.')[-1]
        for ckpt_key in checkpoint_classifier_keys:
            if ckpt_key.endswith(suffix):
                ckpt_tensor = state_dict[ckpt_key]
                if ckpt_tensor.shape == local_tensor.shape:
                    new_state_dict[local_key] = ckpt_tensor
                    break
                    
    model.load_state_dict(new_state_dict, strict=False) # strict=False handles potential minor head discrepancies
    print("Weights loaded successfully!")
else:
    print(f"ERROR: Checkpoint file '{checkpoint_path}' not found!")

model.eval()

# 4. Transformations
img_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files.get('file') or request.files.get('image') or list(request.files.values())[0]
    if not file:
        return jsonify({'error': 'No image uploaded'}), 400
        
    try:
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        tensor = img_transforms(image).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            
        return jsonify(probs.cpu().tolist())
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)