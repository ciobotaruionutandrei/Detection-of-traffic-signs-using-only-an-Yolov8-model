from ultralytics import YOLO
import cv2
import os

# --- Căi ---
model_path = r"C:\Users\usera228\Downloads\my_model (2)\my_model.pt"
image_path = r"C:\Users\usera228\Downloads\my_model (2)\Captura de ecran 2025-11-28 212433.jpg"
output_path = r"C:\Users\usera228\Downloads\my_model (2)\rezultat_debug.jpg"

os.makedirs(os.path.dirname(output_path), exist_ok=True)

# --- Parametri ---
CONF_THRESHOLD = 0.3  # prag redus pentru debugging

priority_labels = {
    "Semafor galben": 100,
    "Stop": 90,
    "Cedează trecerea": 80,
    "Limitare de viteză": 70,
    "Semafor roșu": 60,
    "Semafor verde": 50,
    "Trecere de pietoni": 40,
    "Sens unic": 30,
    "Sens Giratoriu": 30,
    "Lucrari": 20,
    "Accesul interzis": 20
}

colors = {
    "Semafor galben": (0, 255, 255),
    "Stop": (0, 0, 255),
    "Cedează trecerea": (255, 0, 0),
    "Limitare de viteză": (0, 255, 0),
    "Semafor roșu": (0, 0, 200),
    "Semafor verde": (0, 200, 0),
    "Trecere de pietoni": (255, 255, 0),
    "Sens unic": (255, 100, 0),
    "Sens Giratoriu": (0, 255, 100),
    "Lucrari": (0, 100, 255),
    "Accesul interzis": (255, 0, 255)
}

def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2]-box1[0])*(box1[3]-box1[1])
    box2_area = (box2[2]-box2[0])*(box2[3]-box2[1])
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

# --- Încarcă imaginea ---
img = cv2.imread(image_path)
model = YOLO(model_path)
results = model(image_path)

# --- Debug: afișează toate detectările ---
print("Toate detectările (inclusiv sub threshold):")
for box in results[0].boxes:
    cls_id = int(box.cls[0])
    label = model.names[cls_id]
    conf = float(box.conf[0])
    print(f"{label}: {conf:.2f}")

# --- Lista finală filtrată pentru desenare ---
final_boxes = []

for box in results[0].boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    conf = float(box.conf[0])
    cls_id = int(box.cls[0])
    label = model.names[cls_id]

    if conf < CONF_THRESHOLD:
        continue  # poți comenta această linie ca să vezi absolut toate detectările

    skip = False
    for i, b in enumerate(final_boxes):
        if iou([x1, y1, x2, y2], b['box']) > 0.5:
            if conf > b['conf'] or (conf == b['conf'] and priority_labels.get(label,0) > priority_labels.get(b['label'],0)):
                final_boxes[i] = {'box':[x1,y1,x2,y2],'label':label,'conf':conf}
            skip = True
            break
    if not skip:
        final_boxes.append({'box':[x1,y1,x2,y2],'label':label,'conf':conf})

# --- Desenare ---
for b in final_boxes:
    x1, y1, x2, y2 = b['box']
    label = b['label']
    conf = b['conf']
    color = colors.get(label, (0,255,0))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {conf:.2f}"
    cv2.putText(img, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

cv2.imwrite(output_path, img)
print(f"Imaginea debug a fost salvată: {output_path}")
