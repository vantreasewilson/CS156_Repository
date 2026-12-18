#COLAB SCRIPT


#import dependencies
import json
import os
from google.colab import output
from IPython.display import HTML, display

#mount drive
from google.colab import drive
drive.mount("/content/drive")

#display to import handwriting
canvas_html = """
<div style="font-family: Arial, sans-serif; border: 1px solid #ccc; padding: 15px; width: 430px; background: #f9f9f9;">
  <div style="margin-bottom: 10px;">
    <label><b>Label:</b> </label>
    <input type="text" id="label_input" placeholder="e.g., a, 7, hello" style="padding: 4px; font-size: 14px;">
  </div>
  <canvas id="hw_canvas" width="400" height="400" style="border: 2px solid #333; background: white; cursor: crosshair; touch-action: none;"></canvas>
  <div style="margin-top: 10px;">
    <button onclick="saveSample()" style="background: #4CAF50; color: white; border: none; padding: 8px 16px; cursor: pointer; font-size: 14px;">Save Sample</button>
    <button onclick="clearCanvas()" style="background: #e0e0e0; border: none; padding: 8px 16px; cursor: pointer; font-size: 14px; margin-left: 5px;">Clear</button>
    <span id="status" style="margin-left: 10px; font-size: 13px; color: #333;"></span>
  </div>
</div>

<script>
  const canvas = document.getElementById('hw_canvas');
  const ctx = canvas.getContext('2d');
  ctx.lineWidth = 4;
  ctx.lineCap = 'round';
  ctx.strokeStyle = 'black';

  let drawing = false;
  let strokes = [];
  let currentStroke = [];
  let startTime = null;

  function getPos(e) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top
    };
  }

  canvas.addEventListener('pointerdown', (e) => {
    drawing = true;
    if (startTime === null) startTime = performance.now();
    currentStroke = [];
    const pos = getPos(e);
    ctx.beginPath();
    ctx.moveTo(pos.x, pos.y);
    recordPoint(pos.x, pos.y);
  });

  canvas.addEventListener('pointermove', (e) => {
    if (!drawing) return;
    const pos = getPos(e);
    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
    recordPoint(pos.x, pos.y);
  });

  canvas.addEventListener('pointerup', () => {
    if (!drawing) return;
    drawing = false;
    if (currentStroke.length > 0) {
      strokes.push(currentStroke);
      currentStroke = [];
    }
  });

  function recordPoint(x, y) {
    const normX = Math.round((x / 400.0) * 10000) / 10000;
    const normY = Math.round((y / 400.0) * 10000) / 10000;
    const t = Math.round(((performance.now() - startTime) / 1000.0) * 10000) / 10000;
    currentStroke.push([normX, normY, t]);
  }

  function clearCanvas() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    strokes = [];
    currentStroke = [];
    startTime = null;
  }

  function saveSample() {
    const label = document.getElementById('label_input').value.trim();
    if (!label) {
      alert("Please enter a label before saving.");
      return;
    }
    if (strokes.length === 0) {
      alert("Canvas is empty.");
      return;
    }
    google.colab.kernel.invokeFunction('notebook.save_handwriting', [label, strokes], {});
    document.getElementById('status').innerText = `Saved '${label}' (${strokes.length} strokes)`;
    clearCanvas();
  }
</script>
"""

#store handwriting samples
def save_handwriting(label, strokes):
  filename = "/content/drive/MyDrive/2026_2027/cs156/assignment_3/handwriting_samples.json" #file where handwriting will be stored

  # Ensure the target folder exists so it doesn't fail silently
  os.makedirs(os.path.dirname(filename), exist_ok=True)

  sample_data = {"text": label, "strokes": strokes}

  if os.path.exists(filename):
    with open(filename, "r") as f:
      try:
        data = json.load(f)
      except json.JSONDecodeError:
        data = []
  else:
    data = []

  data.append(sample_data)

  with open(filename, "w") as f:
    json.dump(data, f, indent=2)

  # Confirm in Colab's execution log that the file actually wrote to Drive
  print(f"Successfully saved '{label}' ({len(data)} total samples) to Drive.")


output.register_callback("notebook.save_handwriting", save_handwriting)
display(HTML(canvas_html))
