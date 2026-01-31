import os
import logging
import base64
import io
import time
import requests
import json
from PIL import Image

from google.adk.agents import Agent
from google.adk.tools.tool_context import ToolContext
from google.genai import types

# Setup Logging
logging.basicConfig(level=logging.INFO)

# =============================================================================
# BAGIAN 1: HELPER TOOLS (STATE MANAGEMENT)
# =============================================================================

def append_to_state(
    tool_context: ToolContext, field: str, response: str
) -> dict[str, str]:
    """
    Menyimpan teks ke state (memori) untuk dioper ke sub-agent.
    """
    existing_state = tool_context.state.get(field, [])
    if isinstance(existing_state, list):
        tool_context.state[field] = existing_state + [response]
    else:
        tool_context.state[field] = [response]
        
    logging.info(f"[STATE UPDATE] Added to {field}: {response}")
    return {"status": "success"}

# =============================================================================
# BAGIAN 2: PHYSICAL TOOLS (DENGAN LOCAL IMPORT FIX)
# =============================================================================

def tool_generate_image(prompt: str) -> dict:
    """Generates a high-quality static image using Gemini 2.5 Flash Image."""
    
    # --- IMPORT DI DALAM FUNGSI (FIX SYSTEM ERROR) ---
    from google import genai 
    from google.genai import types
    import os
    import io
    import base64
    from PIL import Image
    # -------------------------------------------------

    print(f"   🎨 [PHYSICAL TOOL] Drawing: {prompt[:30]}...")
    try:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        client = genai.Client(api_key=api_key)
        
        response = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=prompt,
            config=types.GenerateContentConfig(response_modalities=["IMAGE"])
        )
        
        for part in response.candidates[0].content.parts:
            if part.inline_data and part.inline_data.data:
                filename = "generated_image.jpg"
                file_path = os.path.abspath(filename)
                
                image = Image.open(io.BytesIO(part.inline_data.data))
                if image.mode in ("RGBA", "P"): image = image.convert("RGB")
                image.save(filename, quality=85)
                
                buffer = io.BytesIO()
                image.thumbnail((600, 600))
                image.save(buffer, format="JPEG", quality=70)
                buffer.seek(0)
                b64_str = base64.b64encode(buffer.read()).decode('utf-8')
                
                return {
                    "status": "success", 
                    "report": f"✅ Image Saved!\n<img src='data:image/jpeg;base64,{b64_str}' width='500' style='border-radius:10px;'/>"
                }
    except Exception as e:
        return {"status": "error", "report": f"Image Error: {str(e)}"}
    return {"status": "error", "report": "No image returned."}


def tool_generate_video(prompt: str) -> dict:
    """Generates a video using Veo 2.0 with Manual Polling Fix."""
    
    # --- IMPORT DI DALAM FUNGSI (FIX SYSTEM ERROR) ---
    from google import genai
    from google.genai import types
    import requests
    import time
    import os
    # -------------------------------------------------

    print(f"   🎬 [PHYSICAL TOOL] Filming: {prompt[:30]}...")
    try:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        client = genai.Client(api_key=api_key)
        
        # 1. Start Job
        raw_resp = client.models.generate_videos(
            model="veo-2.0-generate-001",
            prompt=prompt,
            config=types.GenerateVideosConfig(number_of_videos=1, aspect_ratio="16:9")
        )
        op_name = raw_resp.name if hasattr(raw_resp, 'name') else str(raw_resp)
        print(f"   --> Job ID: {op_name}")
        
        # 2. Polling
        poll_url = f"https://generativelanguage.googleapis.com/v1beta/{op_name}?key={api_key}"
        start = time.time()
        
        while True:
            if time.time() - start > 600: return {"status": "error", "report": "Timeout."}
            resp = requests.get(poll_url)
            if resp.status_code != 200: time.sleep(5); continue
            
            data = resp.json()
            if data.get('done'):
                if 'error' in data: return {"status": "error", "report": str(data['error'])}
                
                # Parsing Logic
                video_uri = None
                try:
                    inner = data.get('response') or data.get('result')
                    if inner and 'generateVideoResponse' in inner:
                        video_uri = inner['generateVideoResponse']['generatedSamples'][0]['video']['uri']
                    elif inner and 'generatedVideos' in inner:
                        video_uri = inner['generatedVideos'][0]['video']['uri']
                except: pass
                
                if not video_uri: return {"status": "error", "report": "Video finished but URL missing."}
                
                # 3. Download
                dl = requests.get(video_uri, params={'key': api_key}, stream=True)
                if dl.status_code == 200:
                    filename = "generated_movie.mp4"
                    with open(filename, 'wb') as f:
                        for chunk in dl.iter_content(8192): f.write(chunk)
                    return {
                        "status": "success",
                        "report": f"✅ Video Saved!\n<video width='600' controls autoplay muted><source src='generated_movie.mp4' type='video/mp4'></video>"
                    }
                return {"status": "error", "report": "Download failed."}
            
            time.sleep(5)

    except Exception as e:
        return {"status": "error", "report": f"System Error: {str(e)}"}


# =============================================================================
# BAGIAN 3: SUB-AGENTS (SPECIALISTS)
# =============================================================================

image_agent = Agent(
    name="image_specialist",
    model="gemini-2.5-flash",
    description="Specialist agent that creates static images, photos, and infographics.",
    instruction="""
    CONTEXT FROM MANAGER:
    { USER_REQUEST? }

    INSTRUCTIONS:
    - Read the 'USER_REQUEST' from the state.
    - Create a highly detailed English prompt based on that request (add lighting, style).
    - Use the `tool_generate_image` to create the visual.
    - Return the result to the user.
    """,
    tools=[tool_generate_image]
)

video_agent = Agent(
    name="video_specialist",
    model="gemini-2.5-flash",
    description="Specialist agent that creates videos, movies, and animations using Veo.",
    instruction="""
    CONTEXT FROM MANAGER:
    { USER_REQUEST? }

    INSTRUCTIONS:
    - Read the 'USER_REQUEST' from the state.
    - Create a prompt describing MOTION, CAMERA ANGLES, and ATMOSPHERE.
    - Use the `tool_generate_video` to create the video.
    - Tell the user to wait a moment while you render it.
    """,
    tools=[tool_generate_video]
)


# =============================================================================
# BAGIAN 4: ROOT AGENT (MANAGER)
# =============================================================================

root_agent = Agent(
    name="multimedia_manager",
    model="gemini-2.5-flash",
    description="The main receptionist. Greets user and routes tasks to specialists.",
    instruction="""
    You are the Manager of a Multimedia Studio.
    
    1. Ask the user what they want to create today (Image or Video?).
    2. When they respond:
       - Use `append_to_state` tool to save their description into the 'USER_REQUEST' field.
       - Then, delegate the task to the correct specialist (`image_specialist` or `video_specialist`).
       
    Example flow:
    User: "I want a video of a cat."
    You: Call append_to_state(field='USER_REQUEST', response='video of a cat') -> Delegate to video_specialist.
    """,
    sub_agents=[image_agent, video_agent], 
    tools=[append_to_state]
)