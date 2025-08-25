import gradio as gr
from pathlib import Path
from scripts.inference import main
from omegaconf import OmegaConf
import argparse
from datetime import datetime
import os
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
        
        # Create args object
        class Args:
            def __init__(self):
                self.video_path = video_path
                self.audio_path = audio_path
                self.guidance_scale = guidance_scale
                self.inference_steps = inference_steps
                self.seed = seed if seed >= 0 else None
                self.checkpoint = str(CHECKPOINT_PATH)
                self.output_dir = "./temp"
                self.device = "cuda"
                
        args = Args()
        
        # Create temp directory if it doesn't exist
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Run inference
        result = main(config, args)
        return result
        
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

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0", 
        server_port=7860, 
        share=True,
        inbrowser=False
    )
