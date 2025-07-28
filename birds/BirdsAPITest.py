import base64
import requests
import os
import json
from tqdm import tqdm
import zipfile

def eval(zip_dir, out_dir, zip_name):
    extract_to = os.path.splitext(zip_name)[0]

    # Create folder and extract
    with zipfile.ZipFile(os.path.join(zip_dir, zip_name), 'r') as zip_ref:
        zip_ref.extractall(extract_to)

    print(f"✅ Extracted to: {extract_to}")

    # === CONFIG ===
    # API_KEY = "YOUR_OPENROUTER_API_KEY"
    # API_KEY = "YOUR_OPENROUTER_API_KEY"
    API_KEY = "YOUR_OPENROUTER_API_KEY"
    MODEL = "qwen/qwen2.5-vl-72b-instruct"
    OUTPUT_JSON = os.path.join(out_dir, zip_name[:-4]+".json")

    # === Image Preprocessing ===
    def image_to_data_uri(image_path):
        with open(image_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode('utf-8')
        ext = image_path.split('.')[-1].lower()
        mime = "jpeg" if ext in ["jpg", "jpeg"] else ext
        return f"data:image/{mime};base64,{encoded}"

    def ask_openrouter(data_uri, prompt, api_key):
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://yourdomain.com",
            "X-Title": "VLMBatchAnalyzer"
        }

        payload = {
            "model": MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}}
                ]
            }]
        }

        response = requests.post("https://openrouter.ai/api/v1/chat/completions",
                                 headers=headers, json=payload)

        try:
            result = response.json()
            if "choices" in result:
                return result["choices"][0]["message"]["content"]
            else:
                print("[!] Error in OpenRouter response:", result)
                return None
        except Exception as e:
            print("[!] Request exception:", e)
            return None

    # === Boxed prompt with object labeling ===
    def generate_object_labeling_with_boxes(image_name: str, json_path: str = "results.json") -> str:
        with open(json_path, 'r') as f:
            data = json.load(f)

        if image_name not in data:
            return f"Image '{image_name}' not found in the JSON file."

        box_info = data[image_name]
        box_string = json.dumps(box_info, indent=2)

        prompt = f"""This image contains several regions of interest marked with green bounding boxes, each labeled with a unique box ID (1 through 5) and an associated importance score.

Focus especially on the content inside these boxes to ensure no detail is missed, but do not limit yourself to the boxes — examine the entire image.

Your task:
- Label **all visible objects** you see, both inside and outside the bounding boxes.
- Do **not** include any box ID, importance score, or extra explanations — just list the object names.

Bounding box data:
{box_string}
"""


        return prompt

    # === Iterate over images ===
    output = {}
    extract_to = os.path.join(extract_to, "content", extract_to)
    image_files = os.listdir(os.path.join(extract_to, 'boxed'))

    # Load existing output if resuming
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, "r") as f:
            output = json.load(f)
    else:
        output = {}

    image_files = os.listdir(os.path.join(extract_to, 'boxed'))

    for filename in tqdm(image_files[89:]):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            if filename in output:
                print(f"⏭️ Skipping already processed file: {filename}")
                continue

            main_img = os.path.join(extract_to, "main", filename)
            boxed_img = os.path.join(extract_to, "boxed", filename)

            # Convert to data URIs
            original_uri = image_to_data_uri(main_img)
            boxed_uri = image_to_data_uri(boxed_img)

            # Call API once per image
            object_prompt_original = "Label everything in the image without any explanation."
            object_response_original = ask_openrouter(original_uri, object_prompt_original, API_KEY)

            object_prompt_boxed = generate_object_labeling_with_boxes(
                filename, os.path.join(extract_to, "boxed", "results.json")
            )
            object_response_boxed = ask_openrouter(boxed_uri, object_prompt_boxed, API_KEY)

            output[filename] = {
                "object_labels_original": {
                    "instruction": object_prompt_original,
                    "output": object_response_original
                },
                "object_labels_boxed": {
                    "instruction": object_prompt_boxed,
                    "output": object_response_boxed
                }
            }

            # Write to file immediately
            with open(OUTPUT_JSON, "w") as f:
                json.dump(output, f, indent=2)

            print(f"✅ Saved results for {filename}")


if __name__ == "__main__":
    # files = os.listdir("Birds")
    # for file in files:
    #     if file.endswith('.zip'):
    eval("", "", "Birds.zip")
