#!/usr/bin/env python3
"""
Streamlit Neural Style Transfer Application
A modern, interactive UI for neural style transfer using PyTorch
"""

import sys
import warnings

# Fix numpy recursion issues
sys.setrecursionlimit(10000)
warnings.filterwarnings("ignore", category=UserWarning)

import streamlit as st
import torch
import numpy as np
import os
import tempfile
import shutil
from PIL import Image
import time
import uuid
from datetime import datetime

# Import the existing neural style transfer modules
import utils.utils as utils
from neural_style_transfer import neural_style_transfer

# Page configuration
st.set_page_config(
    page_title="Neural Style Transfer",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 3rem;
    }
    .image-container {
        text-align: center;
        margin: 1rem 0;
    }
    .result-container {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        margin: 2rem 0;
        border: 2px solid #e9ecef;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🎨 Neural Style Transfer</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Transform your images with artistic styles using deep learning</p>', unsafe_allow_html=True)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        model = st.selectbox(
            "Model Architecture",
            ["vgg19", "vgg16"],
            index=0,
            help="VGG19 is recommended for better results"
        )
        
        # Optimizer selection
        optimizer = st.selectbox(
            "Optimizer",
            ["lbfgs", "adam"],
            index=0,
            help="L-BFGS is faster and usually gives better results"
        )
        
        # Image height
        height = st.slider(
            "Image Height (pixels)",
            min_value=256,
            max_value=1024,
            value=400,
            step=64,
            help="Higher resolution takes longer but may give better results"
        )
        
        # Initialization method
        init_method = st.selectbox(
            "Initialization Method",
            ["content", "style", "random"],
            index=0,
            help="Content: Start with content image (recommended)\nStyle: Start with style image\nRandom: Start with random noise"
        )
        
        st.markdown("---")
        st.header("🎛️ Advanced Parameters")
        
        # Content weight
        content_weight = st.slider(
            "Content Weight",
            min_value=1000.0,
            max_value=1000000.0,
            value=100000.0,
            step=1000.0,
            format="%.0f",
            help="Higher values preserve more content structure"
        )
        
        # Style weight
        style_weight = st.slider(
            "Style Weight",
            min_value=100.0,
            max_value=100000.0,
            value=30000.0,
            step=100.0,
            format="%.0f",
            help="Higher values apply more style"
        )
        
        # Total variation weight
        tv_weight = st.slider(
            "Total Variation Weight",
            min_value=0.1,
            max_value=10.0,
            value=1.0,
            step=0.1,
            help="Higher values reduce noise and artifacts"
        )
        
        # Show current settings
        st.markdown("---")
        st.header("📊 Current Settings")
        st.json({
            "Model": model,
            "Optimizer": optimizer,
            "Height": f"{height}px",
            "Init Method": init_method,
            "Content Weight": f"{content_weight:.0f}",
            "Style Weight": f"{style_weight:.0f}",
            "TV Weight": f"{tv_weight:.1f}"
        })
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📸 Upload Images")
        
        # Content image upload
        content_file = st.file_uploader(
            "Choose a content image",
            type=['png', 'jpg', 'jpeg'],
            help="This is the image that will be styled"
        )
        
        if content_file is not None:
            content_image = Image.open(content_file)
            st.image(content_image, caption="Content Image", use_column_width=True)
            
            # Show image info
            st.info(f"**Content Image Info:**\n- Size: {content_image.size}\n- Mode: {content_image.mode}\n- Format: {content_file.type}")
    
    with col2:
        st.header("🎨 Choose Style")
        
        # Style image upload
        style_file = st.file_uploader(
            "Choose a style image",
            type=['png', 'jpg', 'jpeg'],
            help="This is the artistic style to apply"
        )
        
        if style_file is not None:
            style_image = Image.open(style_file)
            st.image(style_image, caption="Style Image", use_column_width=True)
            
            # Show image info
            st.info(f"**Style Image Info:**\n- Size: {style_image.size}\n- Mode: {style_image.mode}\n- Format: {style_file.type}")
    
    # Process button
    if content_file is not None and style_file is not None:
        st.markdown("---")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 Generate Style Transfer", type="primary", use_container_width=True):
                process_style_transfer(content_file, style_file, {
                    'model': model,
                    'optimizer': optimizer,
                    'height': height,
                    'init_method': init_method,
                    'content_weight': content_weight,
                    'style_weight': style_weight,
                    'tv_weight': tv_weight
                })
    else:
        st.info("👆 Please upload both content and style images to begin!")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; margin-top: 2rem;'>
        <p>Built with ❤️ using Streamlit and PyTorch</p>
        <p>Neural Style Transfer implementation based on Gatys et al. (2016)</p>
    </div>
    """, unsafe_allow_html=True)

def process_style_transfer(content_file, style_file, config):
    """Process the style transfer with progress tracking"""
    
    # Create temporary directories
    temp_dir = tempfile.mkdtemp()
    content_dir = os.path.join(temp_dir, 'content-images')
    style_dir = os.path.join(temp_dir, 'style-images')
    output_dir = os.path.join(temp_dir, 'output-images')
    
    os.makedirs(content_dir, exist_ok=True)
    os.makedirs(style_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Save uploaded files
        content_filename = f"content_{uuid.uuid4()}.{content_file.name.split('.')[-1]}"
        style_filename = f"style_{uuid.uuid4()}.{style_file.name.split('.')[-1]}"
        
        content_path = os.path.join(content_dir, content_filename)
        style_path = os.path.join(style_dir, style_filename)
        
        # Save images
        content_image = Image.open(content_file)
        style_image = Image.open(style_file)
        
        content_image.save(content_path)
        style_image.save(style_path)
        
        # Prepare configuration
        optimization_config = {
            'content_images_dir': content_dir,
            'style_images_dir': style_dir,
            'output_img_dir': output_dir,
            'content_img_name': content_filename,
            'style_img_name': style_filename,
            'height': config['height'],
            'content_weight': config['content_weight'],
            'style_weight': config['style_weight'],
            'tv_weight': config['tv_weight'],
            'optimizer': config['optimizer'],
            'model': config['model'],
            'init_method': config['init_method'],
            'saving_freq': -1,  # Only save final result
            'img_format': (4, '.jpg')
        }
        
        # Show progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Create a placeholder for the result
        result_placeholder = st.empty()
        
        # Start processing
        status_text.text("🔄 Initializing neural network...")
        progress_bar.progress(10)
        
        # Check if CUDA is available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device_text = "GPU" if torch.cuda.is_available() else "CPU"
        st.info(f"🖥️ Using {device_text} for processing")
        
        status_text.text("🎨 Processing style transfer...")
        progress_bar.progress(30)
        
        # Run the neural style transfer
        start_time = time.time()
        result_path = neural_style_transfer(optimization_config)
        end_time = time.time()
        
        progress_bar.progress(90)
        status_text.text("💾 Saving result...")
        
        # Find the generated image
        generated_files = []
        for root, dirs, files in os.walk(result_path):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    generated_files.append(os.path.join(root, file))
        
        if not generated_files:
            st.error("❌ No output image was generated. Please try again with different parameters.")
            return
        
        # Get the most recent file
        latest_file = max(generated_files, key=os.path.getctime)
        
        # Load and display the result
        result_image = Image.open(latest_file)
        
        progress_bar.progress(100)
        status_text.text("✅ Complete!")
        
        # Display results
        st.markdown('<div class="result-container">', unsafe_allow_html=True)
        st.header("🎉 Style Transfer Complete!")
        
        # Show processing time
        processing_time = end_time - start_time
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Processing Time", f"{processing_time:.1f}s")
        with col2:
            st.metric("Device Used", device_text)
        with col3:
            st.metric("Output Size", f"{result_image.size[0]}×{result_image.size[1]}")
        
        # Display the result
        st.image(result_image, caption="Generated Style Transfer", use_column_width=True)
        
        # Download button
        st.download_button(
            label="📥 Download Result",
            data=open(latest_file, 'rb').read(),
            file_name=f"style_transfer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg",
            mime="image/jpeg"
        )
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Clean up
        time.sleep(2)
        progress_bar.empty()
        status_text.empty()
        
    except Exception as e:
        st.error(f"❌ Error during processing: {str(e)}")
        st.exception(e)
    
    finally:
        # Clean up temporary files
        try:
            shutil.rmtree(temp_dir)
        except:
            pass

if __name__ == "__main__":
    main()
