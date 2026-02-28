from flask import Flask, request, jsonify, send_file, render_template
from ultralytics import YOLO
import cv2
import numpy as np
import os
from datetime import datetime
from PIL import Image, ImageEnhance
from shapely.geometry import Point, Polygon
import json
import pandas as pd

# Tambahkan moviepy
from moviepy.editor import VideoFileClip

app = Flask(__name__)

# === Folder model ===
MODEL_FOLDER = "models"
AVAILABLE_MODELS = {
    "yolov11n": "yolo11n.pt", 
    "yolov11s": "yolo11s.pt", 
    "yolov11m": "yolo11m.pt", 
}

MODEL_CACHE = {}
def get_model(model_choice):
    model_path = AVAILABLE_MODELS.get(model_choice, AVAILABLE_MODELS['yolov11n'])
    if model_path not in MODEL_CACHE:
        MODEL_CACHE[model_path] = YOLO(model_path)
    return MODEL_CACHE[model_path]

# === Folder penyimpanan ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Ambil lokasi file app.py berada
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")
RESULT_VIDEO_FOLDER = os.path.join(RESULT_FOLDER, "video")
EXCEL_PATH = os.path.join(RESULT_FOLDER, "report_detection.xlsx")
RESULT_VIDEO_FOLDER = os.path.join(RESULT_FOLDER, "video")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs(RESULT_VIDEO_FOLDER, exist_ok=True)

print(f"[DEBUG] RESULT_VIDEO_FOLDER: {RESULT_VIDEO_FOLDER}") # Tambahkan ini untuk debugging
print(f"[DEBUG] UPLOAD_FOLDER: {UPLOAD_FOLDER}")
print(f"[DEBUG] RESULT_FOLDER: {RESULT_FOLDER}")

# === Route minimal ===
@app.route('/')
def home():
    return "Flask YOLOv11 backend running."

# === Enhancement helper (UPDATE: Ditambahkan metode baru) ===
def apply_enhancement(image, method):
    if method is None or method == "none":
        return image
    
    # Konversi ke PIL untuk enhancement dasar
    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    if method == "brightness":
        enhancer = ImageEnhance.Brightness(img_pil)
        img_pil = enhancer.enhance(1.3)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    elif method == "contrast":
        enhancer = ImageEnhance.Contrast(img_pil)
        img_pil = enhancer.enhance(1.5)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    elif method == "sharpness":
        enhancer = ImageEnhance.Sharpness(img_pil)
        img_pil = enhancer.enhance(2.0)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    elif method == "saturation":
        # Menambah saturasi warna
        enhancer = ImageEnhance.Color(img_pil)
        img_pil = enhancer.enhance(1.5)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    # Operasi OpenCV
    elif method == "clahe":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        merged = cv2.merge((cl, a, b))
        return cv2.cvtColor(cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)
    
    elif method == "histogram_eq":
        # HE (Histogram Equalization)
        img_yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    
    elif method == "gamma":
        # Gamma Correction
        gamma = 1.5
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma * 255).astype("uint8") for i in np.arange(0, 256)])
        return cv2.LUT(image, table)

    elif method == "unsharp":
        # Unsharp Masking (Mempertajam detail)
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
        return cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
    
    elif method == "bilateral":
        # Bilateral Filter (Menghaluskan tapi menjaga tepi)
        return cv2.bilateralFilter(image, 9, 75, 75)

    return image

def is_inside_polygon(x, y, polygon_points):
    poly = Polygon(polygon_points)
    return poly.contains(Point(x, y))

# === Route Download Report ===
@app.route('/get_report', methods=['GET'])
def get_report():
    excel_path = os.path.join(RESULT_FOLDER, "report_detection.xlsx")
    if os.path.exists(excel_path):
        return send_file(excel_path, as_attachment=True, download_name="laporan_deteksi.xlsx")
    else:
        return jsonify({"error": "Laporan belum tersedia"}), 404

# === Image detection endpoint ===
@app.route('/detect', methods=['POST'])
def detect_objects():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        method = request.form.get('enhancement', None)
        model_choice = request.form.get('model_choice', 'yolov11n')
        polygon_json = request.form.get('polygon', None)
        
        if not file:
            return jsonify({'error': 'No file selected'}), 400
        
        print(f"[INFO] Processing image with model {model_choice} and enhancement {method}")

        model = get_model(model_choice)

        filename = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + file.filename
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        image_orig = cv2.imread(filepath)
        if image_orig is None:
            return jsonify({'error': 'Cannot read image file'}), 400

        # Deteksi sebelum enhancement
        results_before = model(image_orig, verbose=False)
        count_before = len(results_before[0].boxes)

        # Terapkan enhancement (jika ada)
        image_proc = image_orig.copy()
        if method and method != "none":
            image_proc = apply_enhancement(image_proc, method)

        results = model(image_proc, verbose=False, imgsz=640)
        annotated = results[0].plot()
        count_after = len(results[0].boxes)

        roi_count_before = None
        roi_count_after = None
        if polygon_json:
            try:
                polygon_points = json.loads(polygon_json)
                polygon_points = [(int(p[0]), int(p[1])) for p in polygon_points]
                poly_np = np.array(polygon_points, dtype=np.int32)
                cv2.polylines(annotated, [poly_np], True, (0,0,255), 2)

                def count_in_roi(result_obj):
                    c = 0
                    for b in result_obj[0].boxes.xyxy.cpu().numpy():
                        x1,y1,x2,y2 = b
                        cx = int((x1+x2)/2)
                        cy = int((y1+y2)/2)
                        if is_inside_polygon(cx, cy, polygon_points):
                            c += 1
                    return c

                roi_count_before = count_in_roi(results_before)
                roi_count_after = count_in_roi(results)
            except Exception as e:
                print(f"[WARN] Error processing polygon: {e}")

        result_path = os.path.join(RESULT_FOLDER, "detected_" + filename)
        cv2.imwrite(result_path, annotated)

        try:
            excel_path = os.path.join(RESULT_FOLDER, "report_detection.xlsx")
            row = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "filename": filename,
                "model": model_choice,
                "enhancement": method,
                "total_before": int(count_before),
                "total_after": int(count_after),
                "roi_before": roi_count_before,
                "roi_after": roi_count_after
            }
            if os.path.exists(excel_path):
                df = pd.read_excel(excel_path)
                df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            else:
                df = pd.DataFrame([row])
            df.to_excel(excel_path, index=False)
        except Exception as e:
            print(f"[WARN] Excel write failed: {e}")

        return jsonify({
            'count_before': int(count_before),
            'count_after': int(count_after),
            'roi_before': roi_count_before,
            'roi_after': roi_count_after,
            'result_path': result_path.replace("\\", "/"),
            'model_used': model_choice
        })

    except Exception as e:
        print(f"[ERROR] Exception in /detect: {e}")
        return jsonify({'error': str(e)}), 500
    
# ...existing code...

# ...existing code...

@app.route('/track_video', methods=['POST'])
def track_video():
    if 'file' not in request.files:
        return jsonify({'error': 'No video uploaded'}), 400

    file = request.files['file']
    polygon_json = request.form.get('polygon', None)
    model_choice = request.form.get('model_choice', 'yolov11n')
    enhancement = request.form.get('enhancement', None)

    if polygon_json is None:
        return jsonify({'error': 'Polygon ROI not provided'}), 400

    try:
        polygon_points = json.loads(polygon_json)
        polygon_points = [(int(p[0]), int(p[1])) for p in polygon_points]
    except Exception as e:
        return jsonify({'error': 'Format polygon tidak valid', 'detail': str(e)}), 400

    filename = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + file.filename
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    model = get_model(model_choice)

    cap = cv2.VideoCapture(filepath)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # TEMP OUTPUT (RAW)
    temp_out_name = "temp_" + filename.rsplit(".", 1)[0] + ".avi"
    temp_output_path = os.path.join(RESULT_VIDEO_FOLDER, temp_out_name)
    
    # Gunakan codec yang pasti bisa ditulis (XVID atau MJPG)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))

    counted_ids = set()
    total_count = 0
    frame_count = 0

    print(f"[INFO] Processing video: {filename} | FPS: {fps} | Size: {width}x{height}")

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        frame_count += 1

        # Enhancement per frame
        if enhancement and enhancement != "none":
            frame_bgr = apply_enhancement(frame_bgr, enhancement)

        results = model.track(frame_bgr, persist=True, verbose=False)
        boxes = results[0].boxes
        
        if boxes.id is not None:
            track_ids = boxes.id.int().cpu().tolist()
            xyxy = boxes.xyxy.cpu().numpy().astype(int)

            for box, track_id in zip(xyxy, track_ids):
                x1, y1, x2, y2 = box
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                if track_id not in counted_ids and is_inside_polygon(cx, cy, polygon_points):
                    counted_ids.add(track_id)
                    total_count += 1

                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame_bgr, f"ID {track_id}", (x1, y1 - 8), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Draw polygon
        cv2.polylines(frame_bgr, [np.array(polygon_points, dtype=np.int32)], 
                     True, (0, 0, 255), 2)
        cv2.putText(frame_bgr, f"COUNT: {total_count}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        out.write(frame_bgr)

    cap.release()
    out.release()

    print(f"[INFO] Frames processed: {frame_count} | Total count: {total_count}")

    # ========== KONVERSI KE MP4 H.264 WEB-COMPATIBLE ==========
    final_out_name = "tracked_" + filename.rsplit(".", 1)[0] + ".mp4"
    final_output_path = os.path.join(RESULT_VIDEO_FOLDER, final_out_name)

    try:
        print(f"[INFO] Converting to web-compatible MP4...")
        clip = VideoFileClip(temp_output_path)
        clip.write_videofile(
            final_output_path,
            codec='libx264',
            audio=False,
            preset='medium',
            ffmpeg_params=['-pix_fmt', 'yuv420p']  # Penting untuk kompatibilitas browser
        )
        clip.close()
        print(f"[INFO] Conversion complete: {final_output_path}")
    except Exception as e:
        print(f"[ERROR] MoviePy conversion failed: {e}")
        # Fallback: Gunakan ffmpeg langsung via subprocess
        import subprocess
        subprocess.run([
            'ffmpeg', '-i', temp_output_path,
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            '-preset', 'medium', '-crf', '23',
            final_output_path, '-y'
        ])

    # Cleanup
    try:
        os.remove(filepath)
        os.remove(temp_output_path)
    except Exception as e:
        print(f"[WARN] Cleanup failed: {e}")

    response_data = {
        "status": "success",
        "count": int(total_count),
        "result_video": f"/get_result_video/{final_out_name}",
        "frame_processed": frame_count
    }
    
    print(f"[DEBUG] Response JSON: {response_data}")
    return jsonify(response_data)

@app.route('/get_result_video/<filename>', methods=['GET'])
def get_result_video(filename):
    video_path = os.path.join(RESULT_VIDEO_FOLDER, filename)
    if os.path.exists(video_path):
        return send_file(video_path, mimetype='video/mp4')
    else:
        return jsonify({"error": "Video tidak ditemukan"}), 404

@app.route('/get_result_image/<filename>', methods=['GET'])
def get_result_image(filename):
    img_path = os.path.join(RESULT_FOLDER, filename)
    if os.path.exists(img_path):
        return send_file(img_path, mimetype='image/jpeg')
    else:
        return jsonify({"error": "Gambar tidak ditemukan"}), 404

if __name__ == '__main__':
    app.run(debug=False, host="127.0.0.1", port=5000)