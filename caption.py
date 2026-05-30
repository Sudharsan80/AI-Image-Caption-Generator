import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import matplotlib.pyplot as plt

class CaptionModel:
    def __init__(self):
        print("[INFO] Loading model...")

        self.processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )

        self.model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        

        print(f"[INFO] Model loaded on {self.device}")

    def generate_caption(self, image):
        inputs = self.processor(image, return_tensors="pt").to(self.device)

        output = self.model.generate(
            **inputs,
            max_length=30,
            num_beams=5,
            early_stopping=True
        )

        caption = self.processor.decode(output[0], skip_special_tokens=True)
        return caption



class ImageHandler:
    def __init__(self, image_path):
        self.image_path = image_path

    def load_image(self):
        try:
            image = Image.open(self.image_path).convert("RGB")
            print("[INFO] Image loaded successfully")
            return image
        except Exception as e:
            print("[ERROR] Unable to load image:", e)
            return None

    def display_image(self, image, caption=None):
        plt.imshow(image)
        plt.axis("off")

        if caption:
            plt.title(caption, fontsize=12)

        plt.show()



class ImageCaptionApp:
    def __init__(self, image_path):
        self.image_handler = ImageHandler(image_path)
        self.caption_model = CaptionModel()

    def run(self):
        print("\n[INFO] Starting Application...\n")

        image = self.image_handler.load_image()
        if image is None:
            return

        print("[INFO] Generating caption...")
        caption = self.caption_model.generate_caption(image)

        print("\n✅ GENERATED CAPTION:")
        print("--------------------------------")
        print(caption)
        print("--------------------------------")

        self.image_handler.display_image(image, caption)

if __name__ == "__main__":
    IMAGE_PATH = "ducati.jpg"  

    app = ImageCaptionApp(IMAGE_PATH)
    app.run()
