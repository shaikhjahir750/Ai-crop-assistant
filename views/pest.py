import streamlit as st
import os
import cv2
import json
from PIL import Image
from ultralytics import YOLO
from datetime import datetime

def pest_detection_page(
    lang, show_navigation, current_dir, insert_pest_outbreak, 
    upload_image, get_supabase_client
):
    show_navigation()
    pest_label = "Pest Detection" if lang == "en" else ("कीट का पता लगाना" if lang == "hi" else "कीटक शोध")
    st.title(f"🐞 {pest_label}")
    
    try:
        pest_model = YOLO(os.path.join(current_dir, "models", "pest_detection_Models", "pest_detection_yolo_model1", "weights", "best.pt"))
    except Exception as e:
        st.error(f"Error loading pest model: {e}")
        return
        
    outbreak_threshold = st.number_input("Pest Outbreak Threshold (count)", min_value=1, value=5, step=1)
    
    upload_msg = "Upload an image for Pest Detection" if lang == "en" else "कीट का पता लगाने के लिए एक छवि अपलोड करें"
    uploaded_file = st.file_uploader(upload_msg, type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        btn_label = "Analyze Image" if lang == "en" else "छवि का विश्लेषण करें"
        if st.button(btn_label):
            with st.spinner("Analyzing..."):
                results = pest_model(image)
                st.subheader("Detection Results")
                res_plotted = results[0].plot()
                result_img = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                st.image(result_img, caption="Bounding Boxes", use_column_width=True)
                
                boxes = results[0].boxes
                total_pests = len(boxes)
                
                st.subheader("Pest Count Summary")
                st.write(f"**Total Pests Detected:** {total_pests}")
                
                pest_counts = {}
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    class_name = pest_model.names[cls_id]
                    pest_counts[class_name] = pest_counts.get(class_name, 0) + 1
                
                for pest, count in pest_counts.items():
                    st.write(f"- {pest}: {count}")
                
                st.divider()
                outbreak_declared = bool(total_pests >= outbreak_threshold)
                if outbreak_declared:
                    st.error(f"🚨 **OUTBREAK DECLARED!** The total pest count ({total_pests}) exceeds the threshold ({outbreak_threshold}).")
                else:
                    st.success(f"✅ **NO OUTBREAK.** The total pest count ({total_pests}) is below the threshold ({outbreak_threshold}).")
                    
                # Save to Supabase
                try:
                    if insert_pest_outbreak is not None and get_supabase_client is not None and get_supabase_client():
                        with st.spinner("Syncing to Supabase..."):
                            temp_pest_path = os.path.join(current_dir, "temp_pest_img.jpg")
                            image.save(temp_pest_path)
                            filename = f"pest_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
                            image_url = upload_image(temp_pest_path, filename) if upload_image else None
                            
                            user_id = st.session_state.user['id'] if st.session_state.user else None
                            
                            payload = {
                                "user_id": user_id,
                                "pest_count": total_pests,
                                "outbreak_declared": outbreak_declared,
                                "detected_pests": pest_counts,  # Supabase python client will convert dict to jsonb
                                "image_url": image_url
                            }
                            insert_pest_outbreak(payload)
                        st.success("Successfully synced to database.")
                    else:
                        st.info("Database client not detected.")
                except Exception as e:
                    st.error(f"Database error: {str(e)}")
