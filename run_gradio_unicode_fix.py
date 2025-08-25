import os
import sys
import shutil
import uuid

# Set conda environment PATH
conda_env_path = "/root/miniconda3/envs/latentsync"
os.environ["PATH"] = f"{conda_env_path}/bin:" + os.environ.get("PATH", "")

import gradio as gr
from pathlib import Path
from scripts.inference import main
from omegaconf import OmegaConf
import argparse
from datetime import datetime
import tempfile

CONFIG_PATH = Path("configs/unet/stage2_512.yaml")
CHECKPOINT_PATH = Path("checkpoints/latentsync_unet.pt")


def safe_copy_file(source_path, extension):
    """Copy file to temp location with safe ASCII name"""
    safe_name = str(uuid.uuid4()) + extension
    safe_path = f"temp/{safe_name}"
    os.makedirs("temp", exist_ok=True)
    shutil.copy2(source_path, safe_path)
    return safe_path


def process_video(
    video_path,
    audio_path,
    guidance_scale,
    inference_steps,
    seed,
):
    if video_path is None or audio_path is None:
        return None
    
    try:
        print(f"Original video path: {video_path}")
        print(f"Original audio path: {audio_path}")
        
        # Create safe copies of input files
        video_ext = os.path.splitext(video_path)[1]
        audio_ext = os.path.splitext(audio_path)[1]
        
        safe_video_path = safe_copy_file(video_path, video_ext)
        safe_audio_path = safe_copy_file(audio_path, audio_ext)
        
        print(f"Safe video path: {safe_video_path}")
        print(f"Safe audio path: {safe_audio_path}")
        
        # Load config
        config = OmegaConf.load(CONFIG_PATH)
        
        # Create output path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"temp/output_{timestamp}.mp4"
        
        # Create args object with all required parameters
        class Args:
            def __init__(self):
                self.unet_config_path = str(CONFIG_PATH)
                self.inference_ckpt_path = str(CHECKPOINT_PATH)
                self.video_path = safe_video_path
                self.audio_path = safe_audio_path
                self.video_out_path = output_path
                self.guidance_scale = guidance_scale
                self.inference_steps = inference_steps
                self.seed = seed if seed >= 0 else 1247
                self.temp_dir = "temp"
                self.enable_deepcache = False
                
        args = Args()
        
        print(f"Processing with safe paths...")
        print(f"Output will be saved to: {output_path}")
        
        # Run inference
        result = main(config, args)
        
        # Check if output file was created
        if os.path.exists(output_path):
            print(f"Video generated successfully: {output_path}")
            return output_path
        else:
            print("No output video file was created")
            # Check what files are in temp directory
            if os.path.exists("temp"):
                temp_files = os.listdir("temp")
                print(f"Files in temp directory: {temp_files}")
            return None
        
    except Exception as e:
        print(f"Error during processing: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        # Clean up temporary files
        try:
            if 'safe_video_path' in locals() and os.path.exists(safe_video_path):
                os.remove(safe_video_path)
            if 'safe_audio_path' in locals() and os.path.exists(safe_audio_path):
                os.remove(safe_audio_path)
        except:
            pass


with gr.Blocks(
    title="LatentSync: Audio-driven Lip Sync",
    theme=gr.themes.Default(),
) as demo:
    gr.HTML(
        """
        <div style='text-align: center; margin-bottom: 20px;'>
        <h1>🎥 LatentSync: Audio-driven Lip Sync</h1>
        <p>Upload a video and audio file to generate a lip-synced video</p>
        <p><strong>⚡ Powered by RTX 4090 + CUDA</strong></p>
        <p><em>🔧 Unicode filename support enabled</em></p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Input")
            video_input = gr.Video(label="Input Video", height=300)
            audio_input = gr.Audio(label="Input Audio", type="filepath")

            gr.Markdown("### Parameters")
            guidance_scale = gr.Slider(
                minimum=1.0,
                maximum=3.0,
                value=1.5,
                step=0.1,
                label="Guidance Scale",
                info="Higher values may improve quality but reduce diversity",
            )
            inference_steps = gr.Slider(
                minimum=20,
                maximum=50,
                value=30,
                step=1,
                label="Inference Steps",
                info="More steps generally mean higher quality but slower generation",
            )
            seed = gr.Slider(
                minimum=-1,
                maximum=2147483647,
                value=42,
                step=1,
                label="Seed",
                info="Set to -1 for random seed",
            )

        with gr.Column(scale=1):
            gr.Markdown("### Output")
            video_output = gr.Video(label="Generated Video", height=300)

    with gr.Row():
        process_btn = gr.Button(
            "🚀 Generate Lip Sync Video",
            variant="primary",
            size="lg"
        )
        clear_btn = gr.Button("🗑️ Clear", variant="secondary")

    process_btn.click(
        fn=process_video,
        inputs=[
            video_input,
            audio_input,
            guidance_scale,
            inference_steps,
            seed,
        ],
        outputs=video_output,
    )
    
    clear_btn.click(
        lambda: (None, None, None),
        outputs=[video_input, audio_input, video_output]
    )

if __name__ == "__main__":
    print(f"🚀 Starting LatentSync with Unicode support")
    print(f"FFmpeg available: {os.path.exists('/root/miniconda3/envs/latentsync/bin/ffmpeg')}")
    
    demo.launch(
        server_name="0.0.0.0", 
        server_port=7860, 
        share=True,
        inbrowser=False,
        show_error=True
    )
