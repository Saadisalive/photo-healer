import requests
from io import BytesIO
from PIL import Image
from config import API_key

MODEL = "facebook/detr-resnet-50"
API_URl = f"https://router.huggingface.co/hf-inference/models/{MODEL}"
HEADERS = {"Authorization": f"Bearer {API_key}"}

def generate_inpainting_image(prompt, image_path, mask_path):
    with open(image_path, "rb") as img_f:
        image_data = img_f.read()
    with open(mask_path, "rb") as mask_f:
        mask_data = mask_f.read()

    payload = {"inputs": prompt}
    files = {
        "image": ("image.png", image_data, "image/png"),
        "mask": ("mask.png", mask_data, "image/png")
    }

    r = requests.post(API_URl, headers=HEADERS, data=payload, files=files)
    if r.status_code == 200:
        return Image.open(BytesIO(r.content))
    raise Exception(f"API request failed with status code {r.status_code}: {r.text}")

def main():
    print("========Vintage Photo Healer========")
    prompt = input("Enter your restoration prompt (or type 'exit'):\n ").strip()
    if prompt.lower() == 'exit':
        print("Exiting the program. Goodbye!")
        return
    
    try:
        fixed = generate_inpainting_image(prompt, "old_photo.png", "old_photo_mask.png")
        fixed.show()

        if input("Save the restored image? (yes/no): ").strip().lower() == 'yes':
            fixed.save("restored_photo.png")
            print("Image saved as restored_photo.png")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
    