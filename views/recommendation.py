import streamlit as st
import numpy as np
import requests
from datetime import datetime, timedelta
from translations import get_text

IDEAL_NPK = {
    'rice': {'N': 90, 'P': 40, 'K': 40},
    'maize': {'N': 100, 'P': 40, 'K': 30},
    'jute': {'N': 60, 'P': 30, 'K': 30},
    'cotton': {'N': 100, 'P': 40, 'K': 40},
    'coconut': {'N': 50, 'P': 20, 'K': 50},
    'papaya': {'N': 50, 'P': 50, 'K': 50},
    'orange': {'N': 50, 'P': 20, 'K': 20},
    'apple': {'N': 50, 'P': 20, 'K': 50},
    'muskmelon': {'N': 80, 'P': 40, 'K': 40},
    'watermelon': {'N': 80, 'P': 40, 'K': 40},
    'grapes': {'N': 40, 'P': 40, 'K': 80},
    'mango': {'N': 50, 'P': 20, 'K': 40},
    'banana': {'N': 100, 'P': 40, 'K': 100},
    'pomegranate': {'N': 50, 'P': 20, 'K': 40},
    'lentil': {'N': 20, 'P': 40, 'K': 20},
    'blackgram': {'N': 20, 'P': 40, 'K': 20},
    'mungbean': {'N': 20, 'P': 40, 'K': 20},
    'mothbeans': {'N': 20, 'P': 40, 'K': 20},
    'pigeonpeas': {'N': 20, 'P': 40, 'K': 20},
    'kidneybeans': {'N': 20, 'P': 40, 'K': 20},
    'chickpea': {'N': 20, 'P': 40, 'K': 20},
    'coffee': {'N': 80, 'P': 30, 'K': 60}
}

def get_fertilizer_recommendation(crop_name, user_n, user_p, user_k, lang):
    crop = crop_name.lower()
    ideal = IDEAL_NPK.get(crop, {'N': 50, 'P': 50, 'K': 50})
    recs = []
    
    if user_n < ideal['N'] - 10:
        if lang == "hi":
            recs.append("🌱 **नाइट्रोजन** कम है। नाइट्रोजन युक्त उर्वरक डालें जैसे **यूरिया (46% N)**, **अमोनियम सल्फेट**, या **अमोनियम नाइट्रेट** (रासायनिक), या **ब्लड मील / कम्पोस्ट** (जैविक)।")
        elif lang == "mr":
            recs.append("🌱 **नायट्रोजन** कमी आहे. नायट्रोजनयुक्त खत घाला जसे की **युरिया (46% N)**, **अमोनियम सल्फेट**, किंवा **अमोनियम नायट्रेट** (रासायनिक), किंवा **ब्लड मील / कंपोस्ट** (सेंद्रिय).")
        else:
            recs.append("🌱 **Nitrogen** is low. Add a Nitrogen-rich fertilizer such as **Urea (46% N)**, **Ammonium Sulfate**, or **Ammonium Nitrate** (chemical), or **Blood Meal / Compost** (organic).")
    elif user_n > ideal['N'] + 15:
        if lang == "hi":
            recs.append("⚠️ **नाइट्रोजन** बहुत अधिक है! अधिक एन-उर्वरक (जैसे यूरिया) डालने से बचें क्योंकि यह फलने को रोक सकता है।")
        elif lang == "mr":
            recs.append("⚠️ **नायट्रोजन** जास्त आहे! जास्त एन-खते (जसे की युरिया) घालणे टाळा कारण यामुळे फळ यायला अडथळा येऊ शकतो.")
        else:
            recs.append("⚠️ **Nitrogen** is too high! Avoid adding more N-fertilizers (like Urea) as it may stunt fruiting.")
        
    if user_p < ideal['P'] - 10:
        if lang == "hi":
            recs.append("🌱 **फास्फोरस** कम है। फास्फोरस युक्त उर्वरक डालें जैसे **सिंगल सुपरफॉस्फेट (SSP)**, **डाई-अमोनियम फॉस्फेट (DAP)** (रासायनिक), या **बोन मील** (जैविक)।")
        elif lang == "mr":
            recs.append("🌱 **फॉस्फरस** कमी आहे. फॉस्फरसयुक्त खत घाला जसे की **सिंगल सुपरफॉस्फेट (SSP)**, **डाय-अमोनियम फॉस्फेट (DAP)** (रासायनिक), किंवा **बोन मील** (सेंद्रिय).")
        else:
            recs.append("🌱 **Phosphorus** is low. Add Phosphorus-rich fertilizer such as **Single Superphosphate (SSP)**, **Di-ammonium Phosphate (DAP)** (chemical), or **Bone Meal** (organic).")
    elif user_p > ideal['P'] + 15:
        if lang == "hi":
            recs.append("⚠️ **फास्फोरस** अधिक है। जस्ता/लोहे की कमी को रोकने के लिए पी-उर्वरक (जैसे डीएपी या एसएसपी) डालने से बचें।")
        elif lang == "mr":
            recs.append("⚠️ **फॉस्फरस** जास्त आहे. जस्त/लोहाची कमतरता रोखण्यासाठी पी-खते (जसे की डीएपी किंवा एसएसपी) घालणे टाळा.")
        else:
            recs.append("⚠️ **Phosphorus** is high. Avoid P-fertilizers (like DAP or SSP) to prevent zinc/iron deficiency.")
        
    if user_k < ideal['K'] - 10:
        if lang == "hi":
            recs.append("🌱 **पोटेशियम** कम है। पोटेशियम युक्त उर्वरक डालें जैसे **म्यूरिएट ऑफ पोटाश (MOP)**, **पोटेशियम सल्फेट (SOP)** (रासायनिक), या **केल्प मील / लकड़ी की राख** (जैविक)।")
        elif lang == "mr":
            recs.append("🌱 **पोटॅशियम** कमी आहे. पोटॅशियमयुक्त खत घाला जसे की **म्युरिएट ऑफ पोटॅश (MOP)**, **पोटॅशियम सल्फेट (SOP)** (रासायनिक), किंवा **केल्प मील / लाकडाची राख** (सेंद्रिय).")
        else:
            recs.append("🌱 **Potassium** is low. Add Potassium-rich fertilizer such as **Muriate of Potash (MOP)**, **Potassium Sulfate (SOP)** (chemical), or **Kelp Meal / Wood Ash** (organic).")
    elif user_k > ideal['K'] + 15:
        if lang == "hi":
            recs.append("⚠️ **पोटेशियम** अधिक है। पोषक तत्वों के जमाव को रोकने के लिए के-उर्वरक (जैसे एमओपी) डालने से बचें।")
        elif lang == "mr":
            recs.append("⚠️ **पोटॅशियम** जास्त आहे. पोषक घटकांचे ब्लॉकेज रोखण्यासाठी के-खते (जसे की एमओपी) घालणे टाळा.")
        else:
            recs.append("⚠️ **Potassium** is high. Avoid K-fertilizers (like MOP) to prevent nutrient lock-out.")
        
    if not recs:
        if lang == "hi":
            recs.append("✅ इस फसल के लिए मिट्टी का एनपीके स्तर इष्टतम सीमा में है! नियमित खाद डालना जारी रखें।")
        elif lang == "mr":
            recs.append("✅ या पिकासाठी मातीचे एनपीके पातळी इष्टतम मर्यादेत आहे! नियमित कंपोस्ट खत घालणे सुरू ठेवा.")
        else:
            recs.append("✅ Soil NPK levels are in the optimal range for this crop! Maintain regular composting.")
        
    return recs

def fetch_weather(city_name):
    try:
        # 1. Geocode the city using Open-Meteo
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city_name}&count=1&format=json"
        geo_res = requests.get(geo_url).json()
        if 'results' not in geo_res or len(geo_res['results']) == 0:
            return None, None, None
        
        lat = geo_res['results'][0]['latitude']
        lon = geo_res['results'][0]['longitude']
        
        # 2. Get past 40 days date range
        end_date = datetime.now() - timedelta(days=1)
        start_date = end_date - timedelta(days=40)
        
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        
        # 3. Fetch historical weather
        hist_url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={start_str}&end_date={end_str}&daily=temperature_2m_mean,precipitation_sum,relative_humidity_2m_mean&timezone=auto"
        res = requests.get(hist_url).json()
        
        if 'daily' in res:
            daily = res['daily']
            temps = [t for t in daily.get('temperature_2m_mean', []) if t is not None]
            rains = [r for r in daily.get('precipitation_sum', []) if r is not None]
            hums = [h for h in daily.get('relative_humidity_2m_mean', []) if h is not None]
            
            avg_temp = sum(temps) / len(temps) if temps else 0
            avg_hum = sum(hums) / len(hums) if hums else 0
            total_rain = sum(rains) if rains else 0
            
            return avg_temp, avg_hum, total_rain
            
        return None, None, None
    except Exception as e:
        return None, None, None

def crop_recommendation_page(
    lang, show_navigation, crop_model, get_gemini_response, 
    STATIC_CROP_MAP, insert_crop_recommendation, get_supabase_client
):
    show_navigation()

    st.title(get_text("crop_rec_title", lang))

    if crop_model is None:
        st.error("❌ Crop recommendation model is not loaded. Please check if the model file exists in the models folder.")
        return

    # Simple instructions in expander
    with st.expander(get_text("how_to_use", lang)):
        st.write(get_text("crop_rec_step1", lang))
        st.write(get_text("crop_rec_step2", lang))
        st.write(get_text("crop_rec_step3", lang))
        st.write(get_text("crop_rec_step4", lang))

    # Two main sections
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(get_text("soil_parameters", lang))
        N = st.number_input(get_text("nitrogen", lang), 0, 200, 50, help=get_text("mg_kg", lang))
        P = st.number_input(get_text("phosphorus", lang), 0, 200, 50, help=get_text("mg_kg", lang))
        K = st.number_input(get_text("potassium", lang), 0, 200, 50, help=get_text("mg_kg", lang))
        ph = st.number_input(get_text("soil_ph", lang), 0.0, 14.0, 6.5)
    
    with col2:
        st.subheader(get_text("environmental_conditions", lang))
        city = st.text_input(get_text("auto_fetch_weather", lang), placeholder=get_text("weather_placeholder", lang))
        
        # Initialize default session states for weather
        if 'temp_val' not in st.session_state:
            st.session_state.temp_val = 25.0
        if 'hum_val' not in st.session_state:
            st.session_state.hum_val = 60.0
        if 'rain_val' not in st.session_state:
            st.session_state.rain_val = 100.0
            
        if st.button(get_text("fetch_climate_data", lang), use_container_width=True):
            if city:
                with st.spinner(get_text("getting_weather_data", lang, city=city)):
                    t, h, r = fetch_weather(city)
                    if t is not None:
                        st.session_state.temp_val = float(t)
                        st.session_state.hum_val = float(h)
                        st.session_state.rain_val = float(r)
                        st.success(get_text("weather_loaded_success", lang, city=city))
                    else:
                        st.error(get_text("weather_load_failed", lang))
        
        temperature = st.number_input(get_text("temperature", lang), 0.0, 50.0, key="temp_val", help="°C")
        humidity = st.number_input(get_text("humidity", lang), 0.0, 100.0, key="hum_val", help="%")
        rainfall = st.number_input(get_text("rainfall", lang), 0.0, 500.0, key="rain_val", help="mm")

    # Show only the top recommendation
    k = 1

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        analyze = st.button(get_text("get_recommendation", lang), use_container_width=True)

    current_input = (float(N), float(P), float(K), float(temperature), float(humidity), float(ph), float(rainfall))

    if analyze:
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        try:
            with st.spinner(get_text("analyzing_conditions", lang)):
                recommendations = []
                if hasattr(crop_model, 'predict_proba'):
                    probs = crop_model.predict_proba(input_data)[0]
                    classes = list(crop_model.classes_)
                    sorted_idx = np.argsort(probs)[::-1]
                    for idx in sorted_idx[:k]:
                        recommendations.append((classes[idx], float(probs[idx])))
                else:
                    pred = crop_model.predict(input_data)[0]
                    recommendations.append((pred, 1.0))

                # store results in session_state so slider changes won't clear them
                st.session_state['last_recommendations'] = recommendations
                st.session_state['last_input'] = current_input
                st.session_state['last_k'] = k
                
                # Insert top recommendation to Supabase
                try:
                    if insert_crop_recommendation is not None and get_supabase_client is not None and get_supabase_client():
                        user_id = st.session_state.user['id'] if st.session_state.user else None
                        top_crop = recommendations[0][0] if recommendations else "None"
                        payload = {
                            "user_id": user_id,
                            "nitrogen": float(current_input[0]),
                            "phosphorus": float(current_input[1]),
                            "potassium": float(current_input[2]),
                            "temperature": float(current_input[3]),
                            "humidity": float(current_input[4]),
                            "soil_ph": float(current_input[5]),
                            "rainfall": float(current_input[6]),
                            "recommended_crop": top_crop,
                            "fertilizer_recommendation": "Will be generated by AI/Static logic below."
                        }
                        insert_crop_recommendation(payload)
                except Exception as e:
                    print(f"Failed to sync crop recommendation to Supabase: {e}")

        except Exception as e:
            st.error(get_text("model_pred_failed", lang, error=str(e)))
            st.error(get_text("model_pred_failed_desc", lang))

    # Display stored recommendations (if any)
    if st.session_state.get('last_recommendations'):
        last_recs = st.session_state['last_recommendations']
        last_input = st.session_state.get('last_input')
        last_k = st.session_state.get('last_k', k)

        # warn if inputs changed since recommendation
        if last_input != current_input:
            st.warning(get_text("inputs_changed_warning", lang))

        st.subheader(get_text("recommended_crop_title", lang))
        for crop_name, prob in last_recs[:k]:
            st.success(get_text("recommended_crop_result", lang, crop_name=crop_name, prob=prob*100))

        st.subheader(get_text("cultivation_tips_title", lang))
        
        for crop_name, prob in last_recs[:k]:
            st.markdown(f"### 🌾 **{crop_name.capitalize()}**")
            
            with st.spinner(get_text("generating_ai_guide", lang, crop_name=crop_name)):
                lang_name = "English" if lang == "en" else ("Hindi" if lang == "hi" else "Marathi")
                prompt = f"The user wants to grow '{crop_name}'. Their soil conditions are: Nitrogen: {current_input[0]} mg/kg, Phosphorus: {current_input[1]} mg/kg, Potassium: {current_input[2]} mg/kg, pH: {current_input[5]}. The temperature is {current_input[3]}°C with {current_input[4]}% humidity. Provide a short 3-point cultivation tip and a brief tailored fertilizer recommendation based on these specific soil metrics, naming specific fertilizers (e.g., Urea, Single Superphosphate (SSP), Muriate of Potash (MOP), DAP, or organic composts) that should be applied. Keep it concise in markdown. Write the response in {lang_name}."
                try:
                    gemini_tips = get_gemini_response(prompt)
                except Exception as e:
                    gemini_tips = None
                
            if gemini_tips:
                st.markdown(get_text("ai_cultivation_guide", lang))
                st.markdown(gemini_tips)
            else:
                # Fallback using parsed static guide
                crop_key = crop_name.lower().strip()
                static_data = STATIC_CROP_MAP.get(crop_key)
                if static_data:
                    static_title = "📋 Static Reference Cultivation Guide"
                    if lang == "hi":
                        static_title = "📋 स्थिर संदर्भ खेती गाइड"
                    elif lang == "mr":
                        static_title = "📋 स्थिर संदर्भ शेती मार्गदर्शक"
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
                    st.write(get_text("fallback_cult_tip1", lang))
                    st.write(get_text("fallback_cult_tip2", lang))
                    st.write(get_text("fallback_cult_tip3", lang))
                
            # Embed Fallback Fertilizer logic dynamically based on current user inputs
            fert_recs = get_fertilizer_recommendation(crop_name, current_input[0], current_input[1], current_input[2], lang)
            with st.expander(get_text("fertilizer_plan_title", lang, crop_name=crop_name.capitalize())):
                for rec in fert_recs:
                    st.write(rec)
