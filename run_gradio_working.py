import os
import sys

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
        # Load config
        config = OmegaConf.load(CONFIG_PATH)
        
        # Create output path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"temp/output_{timestamp}.mp4"
        
        # Create temp directory if it doesn't exist
        os.makedirs("temp", exist_ok=True)
        
        # Create args object with all required parameters
        class Args:
            def __init__(self):
                self.unet_config_path = str(CONFIG_PATH)
                self.inference_ckpt_path = str(CHECKPOINT_PATH)
                self.video_path = video_path
                self.audio_path = audio_path
                self.video_out_path = output_path
                self.guidance_scale = guidance_scale
                self.inference_steps = inference_steps
                self.seed = seed if seed >= 0 else 1247
                self.temp_dir = "temp"
                self.enable_deepcache = False
                
        args = Args()
        
        print(f"Processing video: {video_path}")
        print(f"Processing audio: {audio_path}")
        print(f"Output will be saved to: {output_path}")
        
        # Check if ffmpeg is available
        ffmpeg_path = "/root/miniconda3/envs/latentsync/bin/ffmpeg"
        print(f"FFmpeg path: {ffmpeg_path}")
        print(f"FFmpeg exists: {os.path.exists(ffmpeg_path)}")
        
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
    print(f"Current PATH: {os.environ['PATH']}")
    print(f"FFmpeg available: {os.path.exists('/root/miniconda3/envs/latentsync/bin/ffmpeg')}")
    
    demo.launch(
        server_name="0.0.0.0", 
        server_port=7860, 
        share=True,
        inbrowser=False,
        show_error=True
    )
