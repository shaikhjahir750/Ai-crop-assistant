import os
import sys
import re
import io
import streamlit as st
from dotenv import load_dotenv

# Ensure parent directory is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Load environment variables
dotenv_path = os.path.join(parent_dir, ".env")
load_dotenv(dotenv_path=dotenv_path, override=True)
api_key = os.getenv("GEMINI_API_KEY2") or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

# Import chat function from chatBot.farmBot with auto-reload
try:
    import importlib
    import chatBot.farmBot
    importlib.reload(chatBot.farmBot)
    from chatBot.farmBot import chat_with_aerobot
except Exception as e:
    chat_with_aerobot = None
    import_error = str(e)
else:
    import_error = None

# Streamlit mic recorder for speech-to-text
try:
    from streamlit_mic_recorder import speech_to_text
except Exception:
    speech_to_text = None

# Google Text-to-Speech
try:
    from gtts import gTTS
except Exception:
    gTTS = None


def extract_clean_text(content) -> str:
    """Extract plain text string from str or list of dict parts (e.g. [{'text': '...'}])."""
    if isinstance(content, str):
        trimmed = content.strip()
        if (trimmed.startswith("[{'text':") or trimmed.startswith('[{"text":')) and (trimmed.endswith("}]")):
            try:
                import ast
                parsed = ast.literal_eval(trimmed)
                if isinstance(parsed, list):
                    return "".join(p.get("text", "") for p in parsed if isinstance(p, dict)).strip()
            except Exception:
                pass
        return content
    elif isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                parts.append(p.get("text", ""))
            else:
                parts.append(str(p))
        return "".join(parts).strip()
    return str(content)


def clean_markdown_for_speech(text: str) -> str:
    """Strip markdown formatting for clean, natural speech pronunciation."""
    cleaned = extract_clean_text(text)
    cleaned = re.sub(r'[*_#`~]', '', cleaned)
    cleaned = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', cleaned)
    cleaned = re.sub(r'[-•]\s+', '', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()


def generate_speech_audio(text: str, lang: str = "en") -> bytes | None:
    """Generate MP3 audio bytes using gTTS."""
    if not gTTS or not text:
        return None
    try:
        clean_text = clean_markdown_for_speech(text)
        tts_lang = lang if lang in ["mr", "hi", "en"] else "en"
        tts = gTTS(text=clean_text, lang=tts_lang, slow=False)
        audio_fp = io.BytesIO()
        tts.write_to_fp(audio_fp)
        audio_fp.seek(0)
        return audio_fp.getvalue()
    except Exception as e:
        print(f"TTS Generation Error: {e}")
        return None


def render_browser_tts_button(text: str, lang: str, button_id: str):
    """Fallback browser-native Web Speech API reader."""
    clean_text = clean_markdown_for_speech(text).replace('"', '\\"').replace("'", "\\'")
    lang_code = "mr-IN" if lang == "mr" else ("hi-IN" if lang == "hi" else "en-US")
    html_code = f"""
    <div style="margin-top: 6px;">
        <button id="btn_{button_id}" onclick="readOutLoud_{button_id}()" 
            style="background: rgba(0, 230, 118, 0.15); border: 1px solid #00e676; 
                   color: #00e676; padding: 4px 12px; border-radius: 6px; 
                   cursor: pointer; font-size: 13px; font-weight: 600; display: inline-flex; align-items: center; gap: 6px;">
            🔊 Read via Browser Voice
        </button>
        <script>
            function readOutLoud_{button_id}() {{
                if ('speechSynthesis' in window) {{
                    window.speechSynthesis.cancel();
                    var msg = new SpeechSynthesisUtterance("{clean_text}");
                    msg.lang = "{lang_code}";
                    msg.rate = 1.0;
                    window.speechSynthesis.speak(msg);
                }} else {{
                    alert("Your browser does not support voice playback.");
                }}
            }}
        </script>
    </div>
    """
    st.components.v1.html(html_code, height=45)


def apply_farmbot_theme():
    """Apply consistent styling matching AI Crop Assistant dark glassmorphism theme."""
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif !important;
        }
        
        /* Modern glowing buttons */
        .stButton > button {
            background: linear-gradient(135deg, #00e676, #1de9b6);
            color: #121212 !important;
            border-radius: 8px;
            border: none;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
            transition: all 0.3s ease;
            font-weight: 600;
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 12px rgba(0, 230, 118, 0.4);
            color: #000 !important;
        }
        
        /* Fixed scrollable chat container box */
        div[data-testid="stVerticalBlock"]:has(> div[data-testid="stChatMessage"]) {
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            background: rgba(18, 20, 24, 0.6);
            padding: 1rem;
        }
        
        /* Right-side User Chat Bubble styling */
        div[data-testid="column"]:has(div[data-testid="chatAvatarIcon-user"]),
        div[data-testid="column"]:has(span:contains("👨‍🌾")) {
            display: flex;
            justify-content: flex-end;
        }
        
        div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-user"]),
        div[data-testid="stChatMessage"]:has(span:contains("👨‍🌾")) {
            background: linear-gradient(135deg, rgba(0, 230, 118, 0.15), rgba(29, 233, 182, 0.08)) !important;
            border: 1px solid rgba(0, 230, 118, 0.35) !important;
            border-radius: 16px 16px 4px 16px !important;
            box-shadow: 0 2px 8px rgba(0, 230, 118, 0.1);
        }
        
        /* Left-side AI Chat Bubble styling */
        div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-assistant"]),
        div[data-testid="stChatMessage"]:has(span:contains("🌱")) {
            background: rgba(28, 31, 38, 0.85) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 16px 16px 16px 4px !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
        }
        
        /* Custom scrollbar for chat box */
        div[data-testid="stVerticalBlockBorderWrapper"] ::-webkit-scrollbar {
            width: 6px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] ::-webkit-scrollbar-thumb {
            background: rgba(0, 230, 118, 0.3);
            border-radius: 4px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] ::-webkit-scrollbar-thumb:hover {
            background: rgba(0, 230, 118, 0.6);
        }
        
        /* Fixed bottom bar container */
        .farmbot-dock {
            position: sticky;
            bottom: 0;
            background: rgba(14, 17, 23, 0.95);
            backdrop-filter: blur(12px);
            padding: 8px 0 4px 0;
            z-index: 99;
            border-top: 1px solid rgba(255, 255, 255, 0.06);
        }

        /* Perfect midline vertical alignment for text input & mic row */
        div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]) {
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            margin-top: 6px !important;
            margin-bottom: 4px !important;
        }
        
        div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]) div[data-testid="column"] {
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            margin: 0 !important;
            padding: 0 !important;
        }

        div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]) div[data-testid="stChatInput"] {
            width: 100% !important;
            margin: 0 !important;
        }
        
        div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]) iframe {
            display: block !important;
            margin: 0 !important;
            padding: 0 !important;
            border: none !important;
            transform: translateY(2px);
        }
        
        /* Speaker button styling */
        .speaker-btn {
            background: transparent;
            border: 1px solid #00e676;
            color: #00e676;
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 12px;
            transition: all 0.2s ease;
        }
        </style>
    """, unsafe_allow_html=True)


def chatbot_page(lang: str = "en", show_navigation=None):
    """
    FarmBot Chatbot View: Supports multi-lingual text & voice input with TTS readout.
    Can be run as part of the main Streamlit application or standalone.
    """
    if show_navigation:
        show_navigation()

    apply_farmbot_theme()

    # Determine language: use global lang if running inside main app, or show dropdown if standalone
    lang_labels = {"मराठी": "mr", "हिन्दी": "hi", "English": "en"}
    
    if show_navigation:
        # Integrated with main app: uses global language from app.py sidebar selector
        current_lang = lang if lang in ["mr", "hi", "en"] else "en"
        col_title, col_clear = st.columns([4, 1], vertical_alignment="center")
        with col_title:
            st.title("🌾 FarmBot — AI Agriculture Advisor")
            caption_text = {
                "mr": "पीक संरक्षण, रोग, खते व हवामानावर आधारित शेती सल्ला मिळवा.",
                "hi": "फसल सुरक्षा, रोग, उर्वरक और मौसम संबंधी कृषि सलाह प्राप्त करें।",
                "en": "Ask questions about plant diseases, crop care, soil health, fertilizers, and weather-based farming."
            }.get(current_lang, "Ask questions about plant diseases, crop care, soil health, fertilizers, and weather-based farming.")
            st.caption(caption_text)
        with col_clear:
            clear_label = "🗑️ साफ करा" if current_lang == "mr" else ("🗑️ चैट साफ़ करें" if current_lang == "hi" else "🗑️ Clear Chat")
            if st.button(clear_label, use_container_width=True):
                st.session_state.farmbot_messages = []
                st.session_state.farmbot_langchain_history = []
                st.session_state.last_processed_voice = None
                if "active_tts_audio" in st.session_state:
                    del st.session_state.active_tts_audio
                st.rerun()
    else:
        # Standalone runner: provide language dropdown
        lang_code_to_idx = {"mr": 0, "hi": 1, "en": 2}
        default_lang_idx = lang_code_to_idx.get(lang, 2)
        col_title, col_lang, col_clear = st.columns([3, 1.2, 0.8], vertical_alignment="center")
        with col_title:
            st.title("🌾 FarmBot — AI Agriculture Advisor")
            st.caption("Ask questions about plant diseases, crop care, soil health, fertilizers, and weather-based farming.")
        with col_lang:
            selected_lang_label = st.selectbox(
                "🌐 Language / भाषा",
                options=list(lang_labels.keys()),
                index=default_lang_idx,
                key="farmbot_lang_select"
            )
            current_lang = lang_labels[selected_lang_label]
        with col_clear:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.farmbot_messages = []
                st.session_state.farmbot_langchain_history = []
                st.session_state.last_processed_voice = None
                if "active_tts_audio" in st.session_state:
                    del st.session_state.active_tts_audio
                st.rerun()

    # Voice prompt labels depending on selected language
    if current_lang == "mr":
        start_prompt = "🎤 बोला"
        stop_prompt = "⏹ थांबा"
        chat_input_placeholder = "तुमचा शेतीविषयक प्रश्न इथे टाईप करा..."
    elif current_lang == "hi":
        start_prompt = "🎤 बोलिए"
        stop_prompt = "⏹ रोकिए"
        chat_input_placeholder = "अपना कृषि संबंधी प्रश्न यहाँ लिखें..."
    else:
        start_prompt = "🎤 Speak"
        stop_prompt = "⏹ Stop"
        chat_input_placeholder = "Type your agriculture or crop question here..."

    # Initialize session state for conversation
    if "farmbot_messages" not in st.session_state:
        st.session_state.farmbot_messages = [
            {
                "role": "assistant",
                "content": (
                    "नमस्कार शेतकरी मित्र! मी ॲग्रीडायग्नोस सहाय्यक आहे. मी पीक संरक्षण, रोग, खते व हवामान याविषयी मार्गदर्शन करू शकतो. आपण टाइप करून किंवा खालील माईक द्वारे विचारू शकता.\n\n"
                    "नमस्ते किसान भाई! मैं एग्रीडायग्नोस सहायक हूँ। आप मुझसे फसल सुरक्षा, रोग, उर्वरक और मौसम संबंधी प्रश्न पूछ सकते हैं।\n\n"
                    "Hello! I am your AgriDiagnose Assistant. How can I help with your crops or farm today?"
                ),
                "tokens": None
            }
        ]

    if "farmbot_langchain_history" not in st.session_state:
        st.session_state.farmbot_langchain_history = []

    if "last_processed_voice" not in st.session_state:
        st.session_state.last_processed_voice = None

    # SCROLLABLE CHAT BOX CONTAINER (Fixed height, scrolls internally, keeping chats in the box)
    chat_box = st.container(height=520)
    with chat_box:
        for idx, msg in enumerate(st.session_state.farmbot_messages):
            content_display = extract_clean_text(msg["content"])
            if msg["role"] == "user":
                # USER MESSAGE: Aligned to the RIGHT side
                col_space, col_user = st.columns([1.2, 4.8])
                with col_user:
                    with st.chat_message("user", avatar="👨‍🌾"):
                        st.markdown(content_display)
            else:
                # AI MESSAGE: Aligned to the LEFT side
                col_ai, col_space = st.columns([4.8, 1.2])
                with col_ai:
                    with st.chat_message("assistant", avatar="🌱"):
                        st.markdown(content_display)

                        # Token usage stats if available
                        if msg.get("tokens") and msg["tokens"].get("total_tokens"):
                            st.caption(
                                f"📊 Tokens: {msg['tokens']['total_tokens']} "
                                f"(Prompt: {msg['tokens']['input_tokens']} | Output: {msg['tokens']['output_tokens']})"
                            )

                        # Action Bar with Speaker Button
                        col_btn, col_audio = st.columns([1.2, 2.8], vertical_alignment="center")
                        with col_btn:
                            listen_label = "🔊 Read Out / ऐका" if current_lang == "mr" else (
                                "🔊 Read Out / सुनें" if current_lang == "hi" else "🔊 Listen"
                            )
                            if st.button(listen_label, key=f"speak_btn_{idx}", use_container_width=True):
                                with st.spinner("Generating voice..."):
                                    audio_bytes = generate_speech_audio(content_display, lang=current_lang)
                                    if audio_bytes:
                                        st.session_state["active_tts_audio"] = {
                                            "msg_idx": idx,
                                            "audio": audio_bytes
                                        }
                                        st.rerun()
                                    else:
                                        st.warning("TTS audio generation failed. Using browser speech...")
                                        st.session_state[f"fallback_tts_{idx}"] = True

                        # Audio playback
                        active_audio = st.session_state.get("active_tts_audio")
                        if active_audio and active_audio.get("msg_idx") == idx:
                            with col_audio:
                                st.audio(active_audio["audio"], format="audio/mp3", autoplay=True)

                        # Fallback browser voice
                        if st.session_state.get(f"fallback_tts_{idx}"):
                            render_browser_tts_button(content_display, current_lang, str(idx))

    # PROCESSING NOTIFICATION PLACEHOLDER (Appears right above the fixed input bar)
    notification_placeholder = st.empty()

    # FIXED BOTTOM INPUT BAR (Text input on Left, Mic button beside it on Right)
    st.markdown("<div class='farmbot-dock'>", unsafe_allow_html=True)
    col_input, col_mic = st.columns([5.8, 1.2], vertical_alignment="center")

    with col_input:
        typed_input = st.chat_input(chat_input_placeholder, key="farmbot_chat_input")

    voice_text = None
    with col_mic:
        if speech_to_text:
            voice_text = speech_to_text(
                language=current_lang,
                start_prompt=start_prompt,
                stop_prompt=stop_prompt,
                just_once=True,
                use_container_width=True,
                key="farmbot_stt_mic",
            )
    st.markdown("</div>", unsafe_allow_html=True)

    # Determine user question from either voice input or text chat_input
    user_query = None

    # Check if voice input was received
    if voice_text and voice_text.strip() and voice_text != st.session_state.last_processed_voice:
        st.session_state.last_processed_voice = voice_text
        user_query = voice_text.strip()
        notification_placeholder.info(f"🎤 **Recognized Voice:** {user_query}")

    # Check if text input was submitted
    if typed_input and typed_input.strip():
        user_query = typed_input.strip()

    # Process question through LangChain farmBot
    if user_query:
        if chat_with_aerobot is None:
            notification_placeholder.error(f"❌ Could not load FarmBot backend: {import_error}")
        else:
            # 1. Add User message
            st.session_state.farmbot_messages.append({
                "role": "user",
                "content": user_query,
                "tokens": None
            })

            # 2. Invoke FarmBot with spinner shown directly above the input bar
            with notification_placeholder:
                with st.spinner("🌾 FarmBot is analyzing... / कृषी सल्ला तयार होत आहे..."):
                    try:
                        bot_reply, token_stats = chat_with_aerobot(
                            question=user_query,
                            chat_history=st.session_state.farmbot_langchain_history,
                            max_history_turns=6
                        )
                    except Exception as ex:
                        bot_reply = f"⚠️ Error generating response: {ex}"
                        token_stats = None

            # 3. Add Assistant response
            st.session_state.farmbot_messages.append({
                "role": "assistant",
                "content": bot_reply,
                "tokens": token_stats
            })

            # Auto-generate TTS audio for the new assistant response
            audio_bytes = generate_speech_audio(bot_reply, lang=current_lang)
            if audio_bytes:
                st.session_state["active_tts_audio"] = {
                    "msg_idx": len(st.session_state.farmbot_messages) - 1,
                    "audio": audio_bytes
                }

            st.rerun()


# Standalone runner for testing directly with: streamlit run views/chatbot.py
if __name__ == "__main__":
    st.set_page_config(
        page_title="🌾 FarmBot - AI Agriculture Assistant",
        page_icon="🌱",
        layout="wide"
    )
    chatbot_page(lang="mr")
