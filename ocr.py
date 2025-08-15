import cv2
import easyocr
import pandas as pd
import numpy as np
import re

def preprocess_image(path):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {path}")

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(grayscale, h=10)
    clahe_processor = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe_processor.apply(denoised)
    scaled = cv2.resize(enhanced, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    return scaled

def run_ocr(image):
    ocr_engine = easyocr.Reader(['en'], gpu=False)
    raw_results = ocr_engine.readtext(image)

    names, nums = [], []

    for _, detected_text, confidence in raw_results:
        cleaned_text = re.sub(r'[^\w\s\-]', '', detected_text.strip())

        if confidence > 0.4 and len(cleaned_text) > 1:
            if re.match(r'^[A-Za-z\s\-]+$', cleaned_text):
                names.append(cleaned_text)
            elif re.match(r'^\d{1,4}$', cleaned_text):
                nums.append(cleaned_text)

    return names, nums

def align_and_save(names, nums, output_file):
    max_entries = max(len(names), len(nums))
    names.extend([''] * (max_entries - len(names)))
    nums.extend([''] * (max_entries - len(nums)))

    result_df = pd.DataFrame({
        'Characters': names,
        'Numbers': nums
    })
    result_df.to_csv(output_file, index=False)
    print(f"✅ Results saved to {output_file}")

def main():
    input_image = 'input_image.png'
    output_csv = 'characters_numbers_output.csv'

    print("🔧 Preprocessing the image...")
    processed_img = preprocess_image(input_image)

    print("🔍 Running OCR on the image...")
    characters, numbers = run_ocr(processed_img)

    print(f"📊 Extracted {len(characters)} character entries and {len(numbers)} number entries.")

    print("💾 Saving results to CSV...")
    align_and_save(characters, numbers, output_csv)

if __name__ == "__main__":
    main()