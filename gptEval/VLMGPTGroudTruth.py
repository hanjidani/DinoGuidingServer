import base64
import requests
import os
import json
from tqdm import tqdm
import zipfile

# === Input file name ===
zip_file = "Birds.zip"
# out_file = input("Enter output directory: ")
extract_to = os.path.splitext(zip_file)[0]

# Extract zip
with zipfile.ZipFile(zip_file, 'r') as zip_ref:
    zip_ref.extractall(extract_to)
print(f"✅ Extracted to: {extract_to}")

# === CONFIG ===
API_KEY = "YOUR_OPENROUTER_API_KEY"
MODEL = "qwen/qwen2.5-vl-72b-instruct"
ROOT_PATH = "/content"
BOXED_PATH = "/content/boxed"
# MODEL = "qwen/qwen2.5-vl-72b-instruct:free"
OUTPUT_JSON = "partnet.json"

# === Utility ===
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
        "X-Title": "Partnet Eval"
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

def generate_vlm_prompt(image_name: str, json_path: str = "results.json") -> str:
    with open(json_path, 'r') as f:
        data = json.load(f)

    if image_name not in data:
        return f"Image '{image_name}' not found in the JSON file."

    box_info = data[image_name]
    box_string = json.dumps(box_info, indent=2)

    prompt = f"""This image contains multiple regions of interest detected using a mathematical model. Each region is associated with an importance score (higher means more visually important).

Use this information to focus your attention on the most important parts of the image when creating the description.

However, **do not mention bounding boxes, coordinates, region IDs, or the concept of boxes at all** in your output. The goal is to generate a natural, holistic caption that subtly reflects the importance of these regions without explicitly referencing them.

Metadata to guide your focus (not to be mentioned):
{box_string}

Now, describe the image as naturally and insightfully as possible, emphasizing the most important content."""
    return prompt

# === Main Processing ===

# Adjust path after extraction
extract_to = os.path.join(extract_to, "content", extract_to)

# Load or initialize output
if os.path.exists(OUTPUT_JSON):
    with open(OUTPUT_JSON, "r") as f:
        output = json.load(f)
else:
    output = {}

# Process images
random_files = os.listdir(os.path.join(extract_to, 'boxed'))

for filename in tqdm(random_files):
    if filename in output:
        continue  # Skip already processed

    if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        main_img = os.path.join(extract_to, "main", filename)
        boxed_img = os.path.join(extract_to, "boxed", filename)

        try:
            original_uri = image_to_data_uri(main_img)
            boxed_uri = image_to_data_uri(boxed_img)

            main_prompt = "Describe the image."
            original_response = ask_openrouter(original_uri, main_prompt, API_KEY)

            boxed_prompt = generate_vlm_prompt(filename, os.path.join(extract_to, "boxed", "results.json"))
            boxed_response = ask_openrouter(boxed_uri, boxed_prompt, API_KEY)

            output[filename] = {
                "original": {
                    "instruction": main_prompt,
                    "output": original_response
                },
                "boxed": {
                    "instruction": boxed_prompt,
                    "output": boxed_response
                }
            }

            # Save after each image
            with open(OUTPUT_JSON, "w") as f:
                json.dump(output, f, indent=2)

        except Exception as e:
            print(f"[!] Failed to process {filename}: {e}")

print(f"\n✅ All results saved to {OUTPUT_JSON}")
