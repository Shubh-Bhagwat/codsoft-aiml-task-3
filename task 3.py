# Install required libraries:
# pip install transformers torch pillow

import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

def generate_caption(image_path: str) -> str:
    """
    Generate a caption for the given image using BLIP (Hugging Face model).
    :param image_path: Path to the input image
    :return: Generated caption as string
    """

    # Load pre-trained BLIP model and processor
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    # Open the image
    image = Image.open(image_path).convert("RGB")

    # Preprocess image
    inputs = processor(image, return_tensors="pt")

    # Generate caption
    with torch.no_grad():
        output = model.generate(**inputs, max_length=30)

    # Decode caption
    caption = processor.decode(output[0], skip_special_tokens=True)
    return caption


if __name__ == "__main__":
    image_path = "test.jpg"  # replace with your image path
    caption = generate_caption(image_path)
    print(f"Generated Caption: {caption}")
