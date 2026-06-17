"""
Z-Image Turbo GGUF Extension for Stable Diffusion WebUI Forge
Adds a dedicated tab for generating images using Z-Image Turbo GGUF models via diffusers.
Uses a memory-efficient 3-stage pipeline that loads one component at a time to fit in 16GB RAM.
"""
import os
import gc
import torch
import torch.nn.functional as _F
import gradio as gr
import numpy as np
from contextlib import contextmanager
from datetime import datetime
from zipfile import ZipFile
from PIL import Image

from modules import script_callbacks, paths, shared
from modules.ui_components import ToolButton
from modules import util as webui_util
import modules.infotext_utils as parameters_copypaste

# ---------------------------------------------------------------------------
# PyTorch 2.4 compatibility: diffusers 0.36.0 passes `enable_gqa` to
# scaled_dot_product_attention, but that kwarg was added in PyTorch 2.5+.
# Scoped context manager: only patches SDPA during Z-Image generation,
# leaving the main Forge safetensors pipeline unaffected.
# ---------------------------------------------------------------------------
@contextmanager
def _sdpa_compat_context():
    """Temporarily strip unsupported SDPA kwargs (e.g. enable_gqa) for diffusers 0.36 on PyTorch 2.4."""
    _orig_sdpa = _F.scaled_dot_product_attention

    def _patched(*args, **kwargs):
        kwargs.pop('enable_gqa', None)
        return _orig_sdpa(*args, **kwargs)

    _F.scaled_dot_product_attention = _patched
    try:
        yield
    finally:
        _F.scaled_dot_product_attention = _orig_sdpa

MODEL_DIR = os.path.abspath(os.path.join(paths.models_path, "Stable-diffusion"))
LOCAL_PIPELINE_DIR = os.path.abspath(os.path.join(paths.models_path, "z-image-turbo"))
GGUF_EXTENSIONS = [".gguf"]


def find_gguf_models():
    models = []
    if not os.path.isdir(MODEL_DIR):
        return models
    for root, _dirs, files in os.walk(MODEL_DIR):
        for f in files:
            if any(f.lower().endswith(ext) for ext in GGUF_EXTENSIONS):
                full = os.path.join(root, f)
                rel = os.path.relpath(full, MODEL_DIR)
                models.append(rel)
    return sorted(models)


def _check_local_pipeline(path):
    index = os.path.join(path, "model_index.json")
    if not os.path.isfile(index):
        return False
    for sub in ["text_encoder", "tokenizer", "vae", "scheduler"]:
        if not os.path.isdir(os.path.join(path, sub)):
            return False
    return True


def _get_source_path():
    if _check_local_pipeline(LOCAL_PIPELINE_DIR):
        return LOCAL_PIPELINE_DIR, True
    return "Tongyi-MAI/Z-Image-Turbo", False


def _free_memory():
    gc.collect()
    torch.cuda.empty_cache()


def _get_output_dir():
    return os.path.join(paths.data_path, "outputs", "z-image")


def _get_log_dir():
    return os.path.join(_get_output_dir(), "log", "images")


def _open_output_folder():
    """Open the Z-Image output directory in the file manager."""
    d = _get_output_dir()
    os.makedirs(d, exist_ok=True)
    webui_util.open_folder(d)


def _extract_image(item):
    """Extract PIL Image from a gallery item.
    Handles all Gradio 4.x formats: dict, tuple, str, PIL Image."""
    if item is None:
        return None
    # Unwrap nested list
    if isinstance(item, list):
        if not item:
            return None
        item = item[0]
    # Gradio 4.36+ tuple: (filepath_or_url, caption)
    if isinstance(item, tuple) and len(item) >= 2:
        item = item[0]
    # Gradio 4.36+ dict: {"path": "...", "url": "...", ...}
    if isinstance(item, dict):
        path = item.get("path") or item.get("name") or item.get("url")
        if not path:
            return None
        path = path.rsplit('?', 1)[0]
        if os.path.isfile(path):
            return Image.open(path)
        return None
    # String filepath
    if isinstance(item, str):
        path = item.rsplit('?', 1)[0]
        if os.path.isfile(path):
            return Image.open(path)
        return None
    # PIL Image
    if isinstance(item, Image.Image):
        return item
    return None


def _format_infotext(prompt, negative_prompt, seed, width, height, steps, cfg, model_name):
    """Format generation info as an A1111-compatible string for the paste system."""
    parts = [prompt]
    if negative_prompt:
        parts.append(f"Negative prompt: {negative_prompt}")
    params = (f"Steps: {int(steps)}, CFG scale: {cfg}, "
              f"Seed: {int(seed)}, Size: {int(width)}x{int(height)}, "
              f"Model: {model_name}")
    parts.append(params)
    return "\n".join(parts)


def _save_z_images(gallery, do_zip, index):
    """Save selected gallery image(s) to the dedicated log/images directory."""
    if not gallery:
        return gr.File.update(value=[], visible=False), "<p>No images to save.</p>"

    log_dir = _get_log_dir()
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Determine which images to save
    idx = int(index) if index else 0
    if idx >= 0 and idx < len(gallery):
        to_save = [gallery[idx]]
    else:
        to_save = list(gallery)

    filenames = []
    fullfns = []
    for i, item in enumerate(to_save):
        img = _extract_image(item)
        if img is None:
            print(f"[Z-Image] Save: skipping gallery item {i} (type={type(item).__name__})")
            continue
        fname = f"zimage_{ts}_{i}.png"
        fpath = os.path.join(log_dir, fname)
        img.save(fpath)
        filenames.append(fname)
        fullfns.append(fpath)

    if not filenames:
        return gr.File.update(value=[], visible=False), "<p>No valid images to save.</p>"

    # Optionally create ZIP
    if do_zip and len(filenames) > 0:
        zip_path = os.path.join(log_dir, f"zimage_{ts}.zip")
        with ZipFile(zip_path, "w") as zf:
            for fn in fullfns:
                zf.write(fn, os.path.basename(fn))
        fullfns.insert(0, zip_path)

    msg = f"<p>Saved: {', '.join(filenames)}</p>"
    return gr.File.update(value=fullfns, visible=True), msg


def _encode_prompt(tokenizer, text_encoder, prompt, device, max_seq_len=512):
    prompts = [prompt] if isinstance(prompt, str) else prompt
    for i, p in enumerate(prompts):
        messages = [{"role": "user", "content": p}]
        prompts[i] = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
    text_inputs = tokenizer(prompts, padding="max_length", max_length=max_seq_len,
                            truncation=True, return_tensors="pt")
    input_ids = text_inputs.input_ids.to(device)
    masks = text_inputs.attention_mask.to(device).bool()
    with torch.no_grad():
        hidden = text_encoder(input_ids=input_ids, attention_mask=masks,
                              output_hidden_states=True).hidden_states[-2]
    return [hidden[i][masks[i]] for i in range(len(hidden))]


def _calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096,
                     base_shift=0.5, max_shift=1.15):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def generate_image(
    model_path, prompt, negative_prompt, width, height, steps,
    guidance_scale, seed, batch_size, use_cpu_offload, compute_dtype_str,
):
    if not model_path:
        return None, "Please select a model.", ""
    if not prompt or prompt.strip() == "":
        return None, "Please enter a prompt.", ""

    model_full_path = os.path.join(MODEL_DIR, model_path)
    if not os.path.isfile(model_full_path):
        return None, f"Model not found: {model_full_path}", ""

    if seed < 0:
        seed = torch.randint(0, 2**32 - 1, (1,)).item()
    seed = int(seed)

    compute_dtype = torch.float16 if compute_dtype_str == "float16" else torch.bfloat16
    width, height, steps = int(width), int(height), int(steps)
    guidance_scale = float(guidance_scale)
    batch_size = int(batch_size)
    device = torch.device("cuda")

    source_path, is_local = _get_source_path()
    load_kwargs = {"local_files_only": True} if is_local else {}

    print(f"[Z-Image] Source: {'local' if is_local else 'HuggingFace'}")
    print(f"[Z-Image] Generating: '{prompt[:80]}...', {width}x{height}, steps={steps}, seed={seed}")

    # Heavy objects that must be freed even on error
    text_encoder = None
    tokenizer = None
    transformer = None
    scheduler = None
    vae = None
    latents = None
    prompt_embeds = []
    negative_embeds = []

    with _sdpa_compat_context():
        try:
            # ================================================================
            # STAGE 1: Text Encoding (~8 GB RAM, then freed)
            # ================================================================
            print("[Z-Image] [1/3] Loading text encoder + tokenizer...")
            from transformers import Qwen3Model
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                source_path, subfolder="tokenizer", **load_kwargs)
            text_encoder = Qwen3Model.from_pretrained(
                source_path, subfolder="text_encoder",
                torch_dtype=compute_dtype, **load_kwargs,
            )
            text_encoder.to(device)

            print("[Z-Image] [1/3] Encoding prompt...")
            prompt_embeds = _encode_prompt(tokenizer, text_encoder, prompt, device)

            do_cfg = guidance_scale > 1.0
            if do_cfg:
                neg = negative_prompt if negative_prompt else ""
                negative_embeds = _encode_prompt(tokenizer, text_encoder, neg, device)

            prompt_embeds = [e.cpu() for e in prompt_embeds]
            negative_embeds = [e.cpu() for e in negative_embeds]

            del text_encoder, tokenizer
            text_encoder = None
            tokenizer = None
            _free_memory()
            print("[Z-Image] [1/3] Text encoding done, text encoder freed.")

            # ================================================================
            # STAGE 2: Transformer Denoising (~4 GB RAM for GGUF)
            # ================================================================
            print("[Z-Image] [2/3] Loading GGUF transformer...")
            from diffusers import ZImageTransformer2DModel, GGUFQuantizationConfig
            from diffusers import FlowMatchEulerDiscreteScheduler

            transformer = ZImageTransformer2DModel.from_single_file(
                model_full_path,
                quantization_config=GGUFQuantizationConfig(compute_dtype=compute_dtype),
                dtype=compute_dtype,
            )
            transformer.to(device)

            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                source_path, subfolder="scheduler", **load_kwargs)

            vae_scale_factor = 8
            lat_h = 2 * (height // (vae_scale_factor * 2))
            lat_w = 2 * (width // (vae_scale_factor * 2))
            in_channels = transformer.config.in_channels

            generator = torch.Generator(device="cpu").manual_seed(seed)
            latents = torch.randn(
                (batch_size, in_channels, lat_h, lat_w),
                generator=generator, device="cpu", dtype=torch.float32,
            )

            image_seq_len = (lat_h // 2) * (lat_w // 2)
            mu = _calculate_shift(image_seq_len)
            scheduler.sigma_min = 0.0
            scheduler.set_timesteps(steps, device="cpu", mu=mu)
            timesteps = scheduler.timesteps

            prompt_embeds = [e.to(device) for e in prompt_embeds]
            if do_cfg:
                negative_embeds = [e.to(device) for e in negative_embeds]

            print(f"[Z-Image] [2/3] Denoising {len(timesteps)} steps...")
            latents = latents.to(device)

            for i, t in enumerate(timesteps):
                timestep = t.expand(latents.shape[0])
                timestep = (1000 - timestep) / 1000
                t_norm = timestep[0].item()

                current_cfg = guidance_scale
                if do_cfg and t_norm > 1.0:
                    current_cfg = 0.0
                apply_cfg = do_cfg and current_cfg > 0

                if apply_cfg:
                    lat_input = latents.to(compute_dtype)
                    lat_input = lat_input.repeat(2, 1, 1, 1)
                    pe_input = prompt_embeds + negative_embeds
                    ts_input = timestep.repeat(2)
                else:
                    lat_input = latents.to(compute_dtype)
                    pe_input = prompt_embeds
                    ts_input = timestep

                ts_input = ts_input.to(device)
                lat_input = lat_input.unsqueeze(2)
                lat_list = list(lat_input.unbind(dim=0))

                with torch.no_grad():
                    model_out = transformer(lat_list, ts_input, pe_input, return_dict=False)[0]

                if apply_cfg:
                    pos_out = model_out[:batch_size]
                    neg_out = model_out[batch_size:]
                    noise_pred = []
                    for j in range(batch_size):
                        pos = pos_out[j].float()
                        neg = neg_out[j].float()
                        pred = pos + current_cfg * (pos - neg)
                        noise_pred.append(pred)
                    noise_pred = torch.stack(noise_pred, dim=0)
                else:
                    noise_pred = torch.stack([m.float() for m in model_out], dim=0)

                noise_pred = noise_pred.squeeze(2)
                noise_pred = -noise_pred

                # Warn only if model output is corrupted
                if bool(torch.isnan(noise_pred).any()) or bool(torch.isinf(noise_pred).any()):
                    print(f"  [Z-Image] WARNING: Step {i+1} produced NaN/Inf — output may be corrupted")

                # Clamp extreme noise values
                noise_pred = torch.clamp(noise_pred, -1000, 1000)
                noise_pred = torch.nan_to_num(noise_pred, nan=0.0, posinf=1000.0, neginf=-1000.0)

                latents = scheduler.step(
                    noise_pred.to(torch.float32).cpu(), t, latents.cpu(), return_dict=False
                )[0].to(device)

                print(f"  Step {i+1}/{len(timesteps)} done")

            latents = latents.cpu()
            latents = torch.nan_to_num(latents, nan=0.0, posinf=100.0, neginf=-100.0)
            del transformer, scheduler
            transformer = None
            _free_memory()
            print("[Z-Image] [2/3] Denoising done, transformer freed.")

            # ================================================================
            # STAGE 3: VAE Decoding (~160 MB RAM)
            # ================================================================
            print("[Z-Image] [3/3] Loading VAE for decoding...")
            from diffusers import AutoencoderKL

            vae = AutoencoderKL.from_pretrained(
                source_path, subfolder="vae",
                torch_dtype=torch.float32, **load_kwargs,
            )
            vae.to(device)

            latents_dec = latents.to(device).to(vae.dtype)
            latents_dec = (latents_dec / vae.config.scaling_factor) + vae.config.shift_factor

            with torch.no_grad():
                decoded = vae.decode(latents_dec, return_dict=False)[0]

            decoded = decoded.float().clamp(-1, 1)
            decoded = ((decoded + 1) / 2 * 255).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
            images = [Image.fromarray(decoded[i]) for i in range(decoded.shape[0])]

            del vae
            vae = None
            _free_memory()
            print("[Z-Image] [3/3] Decoding done, VAE freed.")

        except Exception as e:
            import traceback
            traceback.print_exc()
            return None, f"Generation failed: {e}", ""

        finally:
            # Guarantee cleanup even on crash — ensures Forge safetensors
            # pipeline can run afterwards without leftover GPU allocations
            for _obj_name in ('text_encoder', 'tokenizer', 'transformer', 'scheduler', 'vae'):
                _obj = locals().get(_obj_name)
                if _obj is not None:
                    del _obj
            for _t_name in ('latents', 'prompt_embeds', 'negative_embeds'):
                _t = locals().get(_t_name)
                if _t is not None:
                    del _t
            _free_memory()

    # Save
    output_dir = os.path.join(paths.data_path, "outputs", "z-image")
    os.makedirs(output_dir, exist_ok=True)
    for i, img in enumerate(images):
        fpath = os.path.join(output_dir, f"zimage_{seed}_{i}.png")
        img.save(fpath)
        print(f"[Z-Image] Saved: {fpath}")

    info = (f"Generated {len(images)} image(s) | seed={seed} | "
            f"{width}x{height} | steps={steps} | cfg={guidance_scale}\n"
            f"Saved to: {output_dir}")
    # A1111-compatible infotext for paste system (send to img2img/extras)
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    infotext = _format_infotext(prompt, negative_prompt, seed, width, height,
                                steps, guidance_scale, model_name)
    return images, info, infotext


def on_ui_tabs():
    gguf_models = find_gguf_models()

    with gr.Blocks(analytics_enabled=False) as z_image_interface:
        with gr.Row():
            with gr.Column(scale=1):
                model_dropdown = gr.Dropdown(
                    choices=gguf_models,
                    value=gguf_models[0] if gguf_models else None,
                    label="Z-Image GGUF Model",
                    info="GGUF models found in models/Stable-diffusion/",
                )
                btn_refresh_models = gr.Button("Refresh Models", size="sm")

                prompt_box = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the image you want to generate...",
                    lines=4,
                )
                negative_prompt_box = gr.Textbox(
                    label="Negative Prompt (optional)",
                    placeholder="Things to avoid...",
                    lines=2,
                )

                with gr.Row():
                    width_slider = gr.Slider(
                        minimum=256, maximum=2048, step=64, value=1024, label="Width")
                    height_slider = gr.Slider(
                        minimum=256, maximum=2048, step=64, value=1024, label="Height")

                with gr.Row():
                    steps_slider = gr.Slider(
                        minimum=1, maximum=50, step=1, value=9, label="Steps",
                        info="9 is recommended for Turbo (results in 8 DiT forwards)")
                    cfg_slider = gr.Slider(
                        minimum=0.0, maximum=10.0, step=0.1, value=0.0, label="Guidance Scale",
                        info="0.0 for Turbo models")

                with gr.Row():
                    seed_input = gr.Number(
                        value=-1, label="Seed", info="-1 for random", precision=0)
                    batch_slider = gr.Slider(
                        minimum=1, maximum=4, step=1, value=1, label="Batch Size")

                with gr.Accordion("Advanced Options", open=False):
                    _is_pascal = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 7
                    _default_dtype = "bfloat16"
                    _dtype_info = ("bfloat16 (recommended). float16 produces NaN with GGUF on Pascal GPUs!"
                                   if _is_pascal else
                                   "bfloat16 for all GPUs. float16 may produce NaN with GGUF.")
                    compute_dtype_radio = gr.Radio(
                        choices=["bfloat16", "float16"], value=_default_dtype,
                        label="Compute Dtype",
                        info=_dtype_info)

                btn_generate = gr.Button("Generate", variant="primary", size="lg")

            with gr.Column(scale=1):
                output_gallery = gr.Gallery(
                    label="Output", columns=2, height=600, object_fit="contain")

                # ---- Action buttons row (mirrors main txt2img output panel) ----
                with gr.Row(elem_classes="image-buttons"):
                    btn_open_folder = ToolButton(
                        '\U0001f4c2',  # 📂
                        elem_id='z_image_open_folder',
                        tooltip="Open images output directory.")
                    btn_save = ToolButton(
                        '\U0001f4be',  # 💾
                        elem_id='save_z_image',
                        tooltip=f"Save image to dedicated directory (outputs/z-image/log/images).")
                    btn_save_zip = ToolButton(
                        '\U0001f5c3\ufe0f',  # 🗃️
                        elem_id='save_zip_z_image',
                        tooltip="Save zip archive with images to dedicated directory.")
                    btn_send_img2img = ToolButton(
                        '\U0001f5bc\ufe0f',  # 🖼️
                        elem_id='z_image_send_to_img2img',
                        tooltip="Send image and generation parameters to img2img tab.")
                    btn_send_extras = ToolButton(
                        '\U0001f4d0',  # 📐
                        elem_id='z_image_send_to_extras',
                        tooltip="Send image and generation parameters to extras tab.")

                # Hidden components for save/download
                download_files = gr.File(
                    None, file_count="multiple", interactive=False,
                    show_label=False, visible=False, elem_id='download_files_z_image')
                save_log = gr.HTML(elem_id='save_log_z_image')

                # Hidden infotext for paste system (send to img2img/extras)
                z_infotext = gr.Textbox(visible=False, elem_id='z_image_infotext')

                # Hidden gallery index tracker (set by JS, read by Python)
                _z_img_idx = gr.Number(value=0, visible=False, elem_id='z_image_gallery_idx')

                output_info = gr.Textbox(label="Info", lines=3, interactive=False)

        # ---- Wire button clicks ----
        # All buttons use _js ONLY to set the hidden index.  The gallery
        # data is always passed unmodified to avoid Gradio 4.40 re-validation
        # errors on the Gallery data model.

        # Helper JS: write selected_gallery_index() to the hidden Number,
        # then pass through all other inputs unchanged.
        # n_args = number of inputs the Python fn expects (excluding the index)
        # _js receives (input1, input2, ..., inputN, current_idx)
        # returns [input1, input2, ..., inputN, new_idx]
        def _idx_js(n_args):
            # Build a JS function that passes inputs through and sets the last
            # arg (the hidden index) to selected_gallery_index().
            # args: (a0, a1, ..., aN-1, idx)
            params = ", ".join(f"a{i}" for i in range(n_args))
            return f"({params}, idx) => [{params}, selected_gallery_index()]"

        # Generate: outputs gallery + info text + hidden infotext
        btn_generate.click(
            fn=generate_image,
            inputs=[
                model_dropdown, prompt_box, negative_prompt_box,
                width_slider, height_slider, steps_slider, cfg_slider,
                seed_input, batch_slider,
                gr.Checkbox(value=True, visible=False),
                compute_dtype_radio,
            ],
            outputs=[output_gallery, output_info, z_infotext])

        # Refresh models
        btn_refresh_models.click(
            fn=lambda: gr.update(choices=find_gguf_models()),
            inputs=[], outputs=[model_dropdown])

        # Open output folder
        btn_open_folder.click(
            fn=_open_output_folder,
            inputs=[], outputs=[])

        # Save image (no zip)
        btn_save.click(
            fn=_save_z_images,
            _js=_idx_js(2),
            inputs=[output_gallery, gr.Checkbox(value=False, visible=False), _z_img_idx],
            outputs=[download_files, save_log],
            show_progress=False,
        )

        # Save ZIP archive
        btn_save_zip.click(
            fn=_save_z_images,
            _js=_idx_js(2),
            inputs=[output_gallery, gr.Checkbox(value=True, visible=False), _z_img_idx],
            outputs=[download_files, save_log],
            show_progress=False,
        )

        # Register send-to-img2img and send-to-extras with the paste system

        # --- Send to img2img: manual wiring for image + text ---
        # The img2img init image is a ForgeCanvas whose background is a
        # LogicalImage (gr.Textbox that stores base64).  We wire image
        # transfer + text paste + tab switch manually.
        import base64 as _b64
        from io import BytesIO as _BIO

        _img2img_init_img = parameters_copypaste.paste_fields["img2img"]["init_img"]
        _img2img_fields = parameters_copypaste.paste_fields["img2img"]["fields"]

        def _send_image_to_img2img(gallery, idx):
            """Extract selected gallery image and send as base64 to img2img LogicalImage."""
            if not gallery:
                print("[Z-Image] Send to img2img: empty gallery")
                return gr.update()
            i = int(idx) if idx else 0
            if i < 0 or i >= len(gallery):
                i = 0
            img = _extract_image(gallery[i])
            if img is None:
                print(f"[Z-Image] Send to img2img: could not extract image from gallery[{i}] "
                      f"(type={type(gallery[i]).__name__})")
                return gr.update()
            img = img.convert("RGBA")
            buf = _BIO()
            img.save(buf, format="PNG")
            b64 = "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode("utf-8")
            print(f"[Z-Image] Send to img2img: sent {img.size[0]}x{img.size[1]} image ({len(b64)} bytes base64)")
            return b64

        # Image transfer click: JS sets hidden index, Python reads full gallery
        btn_send_img2img.click(
            fn=_send_image_to_img2img,
            _js=_idx_js(1),
            inputs=[output_gallery, _z_img_idx],
            outputs=[_img2img_init_img],
            show_progress=False,
        )

        # Text paste via connect_paste
        parameters_copypaste.connect_paste(
            btn_send_img2img, _img2img_fields, z_infotext,
            override_settings_component=None, tabname="img2img")

        # Tab switch
        btn_send_img2img.click(
            fn=None, _js="switch_to_img2img",
            inputs=None, outputs=None, show_progress=False)

        # --- Send to extras: use the auto-connect system (works for gr.Image) ---
        parameters_copypaste.register_paste_params_button(
            parameters_copypaste.ParamBinding(
                paste_button=btn_send_extras,
                tabname="extras",
                source_image_component=output_gallery,
            ))

    return [(z_image_interface, "Z-Image Turbo", "z_image_turbo_tab")]


script_callbacks.on_ui_tabs(on_ui_tabs)
