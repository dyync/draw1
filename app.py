import gradio as gr
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import logging
import os
from datetime import datetime
import time

# Set up logging
LOG_PATH = './logs'
LOGFILE_CONTAINER = f'{LOG_PATH}/logfile_container_image_to_drawing.log'
os.makedirs(os.path.dirname(LOGFILE_CONTAINER), exist_ok=True)
logging.basicConfig(
    filename=LOGFILE_CONTAINER, 
    level=logging.INFO, 
    format='[%(asctime)s - %(name)s - %(levelname)s - %(message)s]'
)
logging.info(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] started logging in {LOGFILE_CONTAINER}')

# Global model variable
current_model = None

def load_model():
    """Load the Image-to-Drawing model"""
    global current_model
    try:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_model] trying to load Image-to-Drawing model')
        
        if current_model is None:
            # Import and load the model from Hugging Face
            from transformers import AutoModelForImageToImage, AutoProcessor
            
            model_name = "amirgame197/Image-to-Drawing"
            current_model = AutoModelForImageToImage.from_pretrained(model_name)
            current_processor = AutoProcessor.from_pretrained(model_name)
            
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_model] [success] Model loaded successfully!')
            return current_model, current_processor
    
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_model] [error] Failed to load model: {e}')
        raise

def convert_image_to_drawing(input_image):
    """Convert input image to drawing style"""
    try:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert_image_to_drawing] starting conversion...')
        start_time = time.time()
        
        # Load model and processor
        model, processor = load_model()
        
        # Preprocess the input image
        if isinstance(input_image, np.ndarray):
            input_image = Image.fromarray(input_image)
        
        # Process the image
        inputs = processor(images=input_image, return_tensors="pt")
        
        # Generate output
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Post-process the output
        output_image = outputs.reconstruction.data.squeeze().cpu().numpy()
        output_image = (output_image * 255).astype(np.uint8)
        
        # Convert to PIL Image
        if output_image.ndim == 3 and output_image.shape[0] == 3:
            output_image = output_image.transpose(1, 2, 0)
        
        output_pil = Image.fromarray(output_image)
        
        processing_time = time.time() - start_time
        
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert_image_to_drawing] finished conversion in {processing_time:.2f}s')
        logging.info(f'Conversion completed in {processing_time:.2f}s')
        
        return output_pil
        
    except Exception as e:
        error_msg = f'Error converting image: {e}'
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert_image_to_drawing] [error]: {error_msg}')
        logging.error(error_msg)
        raise gr.Error(error_msg)

def process_image(input_image):
    """Main processing function for Gradio interface"""
    try:
        if input_image is None:
            raise gr.Error("Please upload an image first")
        
        result = convert_image_to_drawing(input_image)
        return result
        
    except Exception as e:
        error_msg = f"Processing error: {str(e)}"
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [process_image] [error]: {error_msg}')
        raise gr.Error(error_msg)

# Create Gradio interface
with gr.Blocks(title="Image to Drawing Converter", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎨 Image to Drawing Converter")
    gr.Markdown("Convert your images into artistic drawings using the amirgame197/Image-to-Drawing model")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="Input Image", type="pil")
            process_btn = gr.Button("Convert to Drawing", variant="primary")
        
        with gr.Column():
            output_image = gr.Image(label="Drawing Output", type="pil")
    
    # Examples
    gr.Examples(
        examples=[
            ["example1.jpg"],  # You can add example images in the same directory
            ["example2.jpg"],
        ],
        inputs=input_image,
        outputs=output_image,
        fn=process_image,
        cache_examples=False,
    )
    
    # Connect the button
    process_btn.click(
        fn=process_image,
        inputs=input_image,
        outputs=output_image,
        api_name="convert"
    )
    
    # Status indicator
    status = gr.Textbox(label="Status", value="Ready", interactive=False)

if __name__ == "__main__":
    # Pre-load the model when the app starts
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] Pre-loading model...')
    try:
        load_model()
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] Model pre-loaded successfully!')
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] Failed to pre-load model: {e}')
    
    # Launch Gradio app
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] Starting Gradio server...')
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )