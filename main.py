from PIL import Image
import numpy as np
import cv2
import os
import time

def main():
    # 0. Setup and Check Input
    input_filename = "input.jpg"
    if not os.path.exists(input_filename):
        print(f"Error: {input_filename} not found! Please put an image in this folder.")
        return

    print(f"[Server] Loading Whole Slide Image ({input_filename})...")
    try:
        original_image = Image.open(input_filename) 
    except Exception as e:
        print(f"Could not open image: {e}")
        return
        
    width, height = original_image.size
    print(f"[Server] Resolution: {width}x{height} pixels")

    # 1. Decompose Image (The Master's Job)
    # Splitting horizontally into 2 Regions (A and B)
    midpoint = height // 2
    box_top = (0, 0, width, midpoint)
    box_bottom = (0, midpoint, width, height)

    print("[Server] Decomposing slide into distributed tiles...")
    top_strip = original_image.crop(box_top)
    bottom_strip = original_image.crop(box_bottom)

    # --- WORKER LOGIC: Tissue Density Heatmap ---
    def generate_heatmap(pil_image):
        # A. Convert Pillow Image to OpenCV format (NumPy array)
        img_array = np.array(pil_image)
        
        # B. Convert to Grayscale (needed for thresholding)
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array

        # C. Create a Binary Mask using Otsu's Method
        # This statistically separates tissue (white) from background (black)
        # We use this mask to ensure the empty glass slide remains black
        val, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # D. Apply the Heatmap (Pseudocoloring)
        # 'JET' is the standard medical rainbow map. 
        # It maps dark pixels to Blue and bright pixels to Red/Yellow.
        heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
        
        # E. Apply the Mask
        # Cut out the background so only the tissue is colored
        final_output = cv2.bitwise_and(heatmap, heatmap, mask=mask)

        # F. Convert back to Pillow format
        # OpenCV uses BGR, Pillow uses RGB, so we must convert colors
        final_output = cv2.cvtColor(final_output, cv2.COLOR_BGR2RGB)
        return Image.fromarray(final_output)
    # ---------------------------------------------------

    # 2. Simulate Distributed Processing
    print("[Worker 1] Calculating Tissue Density Map (Region A)...")
    time.sleep(0.5) # Simulate network/processing latency
    processed_top = generate_heatmap(top_strip)
    
    print("[Worker 2] Calculating Tissue Density Map (Region B)...")
    time.sleep(0.5)
    processed_bottom = generate_heatmap(bottom_strip)

    # 3. Aggregation (The Master's Job)
    print("[Server] Aggregating analyzed regions...")
    final_image = Image.new('RGB', (width, height))
    
    # Stitch them back together
    final_image.paste(processed_top, box_top)
    final_image.paste(processed_bottom, box_bottom)

    # 4. Save and Display
    output_filename = "heatmap_output.jpg"
    final_image.save(output_filename)
    print(f"[Server] Analysis Complete. Saved to {output_filename}")
    
    final_image.show()

if __name__ == "__main__":
    main()