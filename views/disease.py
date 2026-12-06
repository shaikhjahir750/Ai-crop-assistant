import streamlit as st
import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from datetime import datetime
from translations import get_text

def disease_detection_page(
    lang, show_navigation, disease_model, idx_to_class, device, 
    UPLOAD_FOLDER, get_gemini_response, STATIC_DISEASE_MAP, normalize_str,
    insert_crop_disease_analysis, upload_image, get_supabase_client
):
    show_navigation()
    
    st.title(get_text("disease_detection_title", lang))
    
    if disease_model is None:
        st.error("❌ Disease detection model is not loaded. Please check if the model file exists in the models folder.")
        return

    # Simple instructions
    with st.expander(get_text("how_to_use", lang)):
        st.write(get_text("disease_step1", lang))
        st.write(get_text("disease_step2", lang))
        st.write(get_text("disease_step3", lang))
        st.write(get_text("disease_step4", lang))

    # Simple file upload
    uploaded_file = st.file_uploader(get_text("upload_leaf_img", lang), type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        temp_path = os.path.join(UPLOAD_FOLDER, uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())

        # Display image
        st.image(temp_path, caption=get_text("uploaded_image_caption", lang), use_column_width=True)
        
        col1, col2 = st.columns([2, 1])
        with col2:
            analyze_button = st.button(get_text("analyze", lang), use_container_width=True)
        
        if analyze_button:
            try:
                with st.spinner(get_text("analyzing_image", lang)):
                    # PyTorch Image Preprocessing
                    img = Image.open(temp_path).convert('RGB')
                    transform = transforms.Compose([
                        transforms.Resize((224, 224)),
                        transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                    ])
                    img_tensor = transform(img).unsqueeze(0).to(device)

                    with torch.no_grad():
                        outputs = disease_model(img_tensor)
                        probs = torch.nn.functional.softmax(outputs, dim=1)[0].cpu().numpy()

                    top_idx = int(np.argmax(probs))
                    label = idx_to_class[top_idx]
                    confidence = float(probs[top_idx])

                    # Display results clearly
                    st.subheader(get_text("results", lang))
                    st.info(get_text("detected_condition", lang, label=label))
                    st.write(get_text("confidence_level", lang, confidence=confidence * 100))

                    st.subheader(get_text("recommendations", lang))
                    gemini_tips = None
                    if label == "Healthy":
                        st.success(get_text("healthy_msg", lang))
                        st.write(get_text("healthy_desc", lang))
                    elif confidence >= 0.15:
                        if confidence >= 0.25:
                            st.warning(get_text("warning_high_conf", lang, label=label, confidence=confidence*100))
                        else:
                            st.warning(get_text("warning_possible", lang, label=label, confidence=confidence*100))
                            
                        with st.spinner(get_text("generating_ai_tips", lang)):
                            lang_name = "English" if lang == "en" else ("Hindi" if lang == "hi" else "Marathi")
                            severity = "High" if confidence > 0.8 else ("Medium" if confidence > 0.5 else "Low")
                            st.write(f"**Severity:** {severity}")
                            prompt = f"A plant is affected by the disease '{label}' with a {severity} severity level. Provide a brief 3-point list of actionable recommendations, treatments, or specific organic/chemical remedy names (e.g., names of specific fungicides/pesticides/bio-fertilizers) to manage this plant disease based on its severity. Keep the response short, concise, and in markdown format. Write the response in {lang_name}."
                            try:
                                gemini_tips = get_gemini_response(prompt)
                            except Exception as e:
                                gemini_tips = None
                            
                        if gemini_tips:
                            st.markdown(get_text("ai_treatment_plan", lang))
                            st.markdown(gemini_tips)
                        else:
                            # Fallback using parsed static guide
                            parts = label.split(" - ")
                            crop = parts[0].strip().lower()
                            disease = parts[1].strip().lower()
                            
                            crop_options = [crop]
                            if "(" in crop:
                                cleaned_crop = crop.split("(")[0].strip()
                                paren_crop = crop.split("(")[1].replace(")", "").strip()
                                crop_options.extend([cleaned_crop, paren_crop])
                                
                            static_data = None
                            for co in crop_options:
                                norm_disease = normalize_str(disease)
                                for (map_crop, map_disease), content in STATIC_DISEASE_MAP.items():
                                    norm_map_disease = normalize_str(map_disease)
                                    if map_crop == co and (norm_disease == norm_map_disease or norm_disease in norm_map_disease or norm_map_disease in norm_disease):
                                        static_data = content
                                        break
                                if static_data:
                                    break
                                    
                            if static_data:
                                static_title = "📋 Static Reference Recommendations"
                                if lang == "hi":
                                    static_title = "📋 स्थिर संदर्भ सिफारिशें"
                                elif lang == "mr":
                                    static_title = "📋 स्थिर संदर्भ शिफारसी"
                                st.markdown(f"### {static_title}")
                                
                                tips_title = "🛠️ Cultivation Tips"
                                if lang == "hi":
                                    tips_title = "🛠️ खेती के टिप्स"
                                elif lang == "mr":
                                    tips_title = "🛠️ शेतीसाठी टिप्स"
                                st.markdown(f"**{tips_title}:**\n{static_data['tips']}")
                                
                                fert_title = "🌱 Fertilizer Recommendation"
                                if lang == "hi":
                                    fert_title = "🌱 उर्वरक की सिफारिश"
                                elif lang == "mr":
                                    fert_title = "🌱 खतांची शिफारस"
                                st.markdown(f"**{fert_title}:**\n{static_data['fertilizer']}")
                            else:
                                st.write(get_text("fallback_tip1", lang))
                                st.write(get_text("fallback_tip2", lang))
                            
                        if confidence >= 0.6:
                            st.info(get_text("extension_info", lang))
                        else:
                            st.info(get_text("retake_info", lang))
                    else:
                        st.success(get_text("low_confidence_msg", lang))
                        st.write(get_text("low_confidence_desc", lang))

                # Additional short messages
                if label == "Healthy":
                    st.success(get_text("healthy_success", lang))
                elif label == "Powdery":
                    st.warning(get_text("powdery_warning", lang))
                elif label == "Rust":
                    st.warning(get_text("rust_warning", lang))

                # Attempt to save prediction to Supabase
                try:
                    if insert_crop_disease_analysis is not None and get_supabase_client is not None and get_supabase_client():
                        with st.spinner("Syncing to Supabase..."):
                            # Upload image
                            filename = f"disease_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
                            image_url = upload_image(temp_path, filename) if upload_image else None
                            
                            user_id = st.session_state.user['id'] if st.session_state.user else None
                            severity = "High" if confidence > 0.8 else ("Medium" if confidence > 0.5 else "Low")
                            
                            payload = {
                                "user_id": user_id,
                                "disease_name": label,
                                "severity": severity,
                                "confidence": float(confidence),
                                "image_url": image_url,
                                "ai_recommendation": gemini_tips if gemini_tips else "Static Data Used"
                            }
                            insert_crop_disease_analysis(payload)
                        st.success(get_text("sync_success", lang))
                    else:
                        st.info("Database client not detected.")
                except Exception as e:
                    st.error(f"Database error: {str(e)}")

            except Exception as e:
                st.error(get_text("prediction_failed", lang, error=str(e)))
