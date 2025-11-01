
import gradio as gr
import numpy as np
from PIL import Image
from src.transforms import melt, bend, twist, bounce, cartoon, chain
from src.utils import to_rgb

def apply_style(
    img, style, 
    melt_strength, melt_wavelength, melt_phase, melt_gravity,
    bend_mag, bend_center, twist_angle, pivot_x, pivot_y,
    bounce_radius, bounce_intensity, center_x, center_y,
    edge_ksize, color_ksize, bilateral_iters
):
    if img is None:
        return None

    import numpy as np
    from PIL import Image

    # ensure correct types for OpenCV
    melt_strength = float(melt_strength)
    melt_wavelength = float(melt_wavelength)
    melt_phase = float(melt_phase)
    melt_gravity = float(melt_gravity)
    bend_mag = float(bend_mag)
    bend_center = float(bend_center)
    twist_angle = float(twist_angle)
    pivot_x = float(pivot_x); pivot_y = float(pivot_y)
    bounce_radius = float(bounce_radius)
    bounce_intensity = float(bounce_intensity)
    center_x = float(center_x); center_y = float(center_y)
    edge_ksize = int(edge_ksize); color_ksize = int(color_ksize)
    bilateral_iters = int(bilateral_iters)

    try:
        if style == "Melt":
            out = melt(img, strength=melt_strength, wavelength=melt_wavelength,
                       phase=melt_phase, gravity=melt_gravity)
        elif style == "Bend (vertical)":
            out = bend(img, bend_mag=bend_mag, center=bend_center, vertical=True)
        elif style == "Bend (horizontal)":
            out = bend(img, bend_mag=bend_mag, center=bend_center, vertical=False)
        elif style == "Twist":
            out = twist(img, angle_deg=twist_angle, pivot=(pivot_x, pivot_y))
        elif style == "Bounce (bulge/pinch)":
            out = bounce(img, radius=bounce_radius, intensity=bounce_intensity,
                         center=(center_x, center_y))
        elif style == "Cartoonize":
            out = cartoon(img, edge_ksize=edge_ksize, color_ksize=color_ksize, iters=bilateral_iters)
        else:
            out = np.array(img)

        return Image.fromarray(to_rgb(out))

    except Exception as e:
        print("⚠️ ERROR >>", e)
        err = Image.new("RGB", (512,512), (255,200,200))
        import PIL.ImageDraw as Draw
        d = Draw.Draw(err)
        d.text((10,10), f"Error:\n{str(e)}", fill=(120,0,0))
        return err


with gr.Blocks(title="Optical Illusion Furniture Generator") as demo:
    gr.Markdown("# 🪄 Optical Illusion Furniture Generator — v1\nUpload a furniture photo and try a trompe-l'œil style.")
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Upload furniture image", image_mode="RGB")
            style = gr.Dropdown(
                ["Melt", "Bend (vertical)", "Bend (horizontal)", "Twist", "Bounce (bulge/pinch)", "Cartoonize"],
                value="Bend (vertical)", label="Style"
            )
            with gr.Accordion("Parameters", open=True):
                melt_strength = gr.Slider(0, 80, 30, step=1, label="Melt strength")
                melt_wavelength = gr.Slider(40, 300, 120, step=1, label="Melt wavelength")
                melt_phase = gr.Slider(0, 6.283, 0.0, step=0.05, label="Melt phase (radians)")
                melt_gravity = gr.Slider(0.0, 1.2, 0.6, step=0.05, label="Melt gravity")
                bend_mag = gr.Slider(0.0, 0.6, 0.25, step=0.01, label="Bend magnitude")
                bend_center = gr.Slider(0.0, 1.0, 0.5, step=0.01, label="Bend center")
                twist_angle = gr.Slider(-25, 25, 12, step=1, label="Twist angle (deg)")
                pivot_x = gr.Slider(0.0, 1.0, 0.5, step=0.01, label="Pivot X")
                pivot_y = gr.Slider(0.0, 1.0, 0.2, step=0.01, label="Pivot Y")
                bounce_radius = gr.Slider(0.1, 0.9, 0.4, step=0.01, label="Bounce radius")
                bounce_intensity = gr.Slider(-0.6, 0.6, 0.35, step=0.01, label="Bounce intensity (+bulge, -pinch)")
                center_x = gr.Slider(0.0, 1.0, 0.5, step=0.01, label="Center X")
                center_y = gr.Slider(0.0, 1.0, 0.6, step=0.01, label="Center Y")
                edge_ksize = gr.Slider(3, 11, 5, step=2, label="Edge kernel")
                color_ksize = gr.Slider(5, 15, 9, step=2, label="Color kernel")
                bilateral_iters = gr.Slider(1, 4, 2, step=1, label="Bilateral iterations")
            run_btn = gr.Button("Generate")
        with gr.Column():
            output_img = gr.Image(type="pil", label="Result")
    run_btn.click(
        apply_style, 
        inputs=[input_img, style, melt_strength, melt_wavelength, melt_phase, melt_gravity,
                bend_mag, bend_center, twist_angle, pivot_x, pivot_y,
                bounce_radius, bounce_intensity, center_x, center_y,
                edge_ksize, color_ksize, bilateral_iters],
        outputs=output_img
    )
    gr.Examples(
        examples=[["assets/demo_cabinet.png", "Bend (vertical)"], ["assets/demo_cabinet.png", "Melt"]],
        inputs=[input_img, style],
        label="Try with a demo cabinet"
    )

if __name__ == "__main__":
    demo.launch()
